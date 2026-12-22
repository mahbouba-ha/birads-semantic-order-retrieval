"""Progressive extraction stages and their engineering gates.

Stages are nested, so nothing streamed in an early stage is streamed again later; every view goes into one bank.
  0 connectivity      4 views   (1 malignant mass + 1 benign calcification lesion, both views; subset of stage 1)
  1 image integrity   20 views  (10 two-view lesions from the TRAINING partitions:
                                 mass: 2 benign, 1 benign-without-callback, 2 malignant, all from pilot patients;
                                 calcification: the same mix from the calcification training partition)
                                 + the full mammogram of each lesion's CC view, for the lesion-correspondence check only
  2 technical pilot   100 views (stage 1 + 80 further pilot mass views); includes a deliberate interruption and resume
  3 scientific pilot  462 views streamed = the 452 views of the protocol's scientific pilot (mass training, 240 patients)
                      + the 10 calcification views of stage 1, which are ENGINEERING INTEGRITY SAMPLES only: they are
                      in the bank but never in the pilot cohort (notebook 02b filters to the 452 and asserts it).
                      -> methodology notebooks -> the protocol's pilot stop rule
  4 full extraction   3,568 views (every CSV row, test partitions included). Nothing is evaluated on test views
                      until the confirmatory step.
Gates are engineering checks; the only scientific criterion used (gate 3) is the protocol's own pilot stop rule.
"""
import json, time
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 20261214
STAGES = {0: "connectivity", 1: "image integrity", 2: "technical pilot", 3: "scientific pilot", 4: "full extraction"}


def _two_view_lesions(rm):
    c = rm.groupby("lesion_id").view_id.count()
    return rm[rm.lesion_id.isin(c[c == 2].index)]


def select_views(rm, stage, pilot_patients, seed=SEED):
    """View ids for a stage (cumulative). rm = results/idc_mapping/idc_row_map.csv as a DataFrame."""
    rng = np.random.default_rng(seed)
    pilot = rm[(rm.task == "mass") & (rm.partition == "train") & rm.patient_id.isin(pilot_patients)]
    calc = rm[(rm.task == "calc") & (rm.partition == "train")]
    def pick(df, path, n):
        les = sorted(_two_view_lesions(df[df.pathology == path]).lesion_id.unique())
        return list(rng.choice(les, size=min(n, len(les)), replace=False))
    lesions = []
    for df in (pilot, calc):
        for path, n in (("BENIGN", 2), ("BENIGN_WITHOUT_CALLBACK", 1), ("MALIGNANT", 2)):
            lesions += pick(df, path, n)
    s1 = rm[rm.lesion_id.isin(lesions)].view_id.tolist()
    if stage == 1:
        return s1
    if stage == 0:
        path = dict(zip(rm.lesion_id, rm.pathology))
        first_mass = next(l for l in lesions if "|mass" in l and path[l] == "MALIGNANT"); first_calc = next(l for l in lesions if "|calc" in l and path[l] == "BENIGN")
        return rm[rm.lesion_id.isin([first_mass, first_calc])].view_id.tolist()
    if stage == 2:
        rest = sorted(set(pilot.view_id) - set(s1)); extra = list(np.random.default_rng(seed + 2).choice(rest, size=80, replace=False))
        return s1 + extra
    if stage == 3:
        return sorted(set(s1) | set(pilot.view_id))
    if stage == 4:
        return rm.view_id.tolist()
    raise ValueError(stage)


def view_roles(rm, pilot_patients):
    """Role of every view in the staged extraction: scientific pilot, engineering integrity sample, or full cohort."""
    s1 = set(select_views(rm, 1, pilot_patients)); pilot = set(rm[(rm.task == "mass") & (rm.partition == "train") & rm.patient_id.isin(pilot_patients)].view_id)
    first = {}
    for s in range(5):
        for v in select_views(rm, s, pilot_patients):
            first.setdefault(v, s)
    role = ["scientific pilot (452-view mass cohort)" if v in pilot else ("engineering integrity sample (stage 1 calcification)" if v in s1 else "full cohort (stage 4)")
            for v in rm.view_id]
    return pd.DataFrame({"view_id": rm.view_id, "first_stage": [first[v] for v in rm.view_id], "role": role})


def transfer_estimate(rm, view_ids, idx_sizes, full=False, full_views="CC"):
    """MB to stream for these views, from IDC's series sizes (exact, not a measurement). idx_sizes: SeriesInstanceUID -> MB."""
    d = rm[rm.view_id.isin(set(view_ids))]
    s = sorted(set(u for t in d.cand_series_uids for u in str(t).split("|")))
    mb = float(sum(idx_sizes.get(u, 0) for u in s))
    fm = float(sum(idx_sizes.get(u, 0) for u in d[d.view == full_views].full_series_uid.unique())) if full else 0.0
    return {"views": int(len(d)), "roi_and_crop_MB": round(mb, 1), "full_mammogram_MB": round(fm, 1), "total_MB": round(mb + fm, 1)}


def gates_path(bank):
    return Path(bank) / "stage_gates.json"


def load_gates(bank):
    p = gates_path(bank)
    return json.load(open(p)) if p.exists() else {}


def require_previous(bank, stage, override_reason=None):
    """Refuse to start a stage unless the previous stage's gate passed (or an override with a reason is logged)."""
    if stage == 0:
        return True
    g = load_gates(bank).get(str(stage - 1))
    if g and g.get("passed"):
        return True
    if override_reason:
        gs = load_gates(bank); gs.setdefault("overrides", []).append({"stage": stage, "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "reason": override_reason})
        json.dump(gs, open(gates_path(bank), "w"), indent=1); return True
    raise RuntimeError(f"Stage {stage - 1} ({STAGES[stage - 1]}) has not passed its gate. Run it and its gate check first "
                       f"(or set OVERRIDE_REASON to a written reason, which is logged in stage_gates.json).")


def check_gate(bank, stage, view_ids, encoders, extra=None, row_map=None):
    """Engineering checks for one stage, from the bank's own records. Writes stage_gates.json and returns the result.
    With row_map (idc_row_map.csv), an object's study is checked against both study folders of its CSV row (crop and
    ROI mask): the CSV can give a role the other object's study (package 1.3.2; one such row in CBIS-DDSM, whose two
    objects pixel identification tells apart correctly). Such swaps are listed in the gate record."""
    bank = Path(bank); V = pd.read_parquet(bank / "views.parquet"); I = pd.read_parquet(bank / "instances.parquet")
    V = V[V.view_id.isin(set(view_ids))]; I = I[I.view_id.isin(set(view_ids))].copy()
    swaps = []
    if row_map is not None and "StudyInstanceUID" in I:
        rm = pd.read_csv(row_map).set_index("view_id")
        cs = I.view_id.map(rm.crop_study_uid).astype(str); ms = I.view_id.map(rm.mask_study_uid).astype(str) if "mask_study_uid" in rm else cs
        st = I.StudyInstanceUID.astype(str); I["chk_study_uid"] = (st == cs) | (st == ms)
        role_study = np.where(I.label == "mask", ms, cs); sw = (st != role_study) & I.chk_study_uid & (cs != ms)
        swaps = sorted(set(I.view_id[sw]))
    vids = list(np.load(bank / "view_ids.npy")); ok = V[V.status == "ok"]
    checks = {
        "all_stage_views_attempted": len(V) == len(set(view_ids)),
        "no_view_waiting_for_retry": not V.status.str.startswith("retry").any(),
        "identification_failures_at_most_2pct": (len(V) - len(ok)) <= 0.02 * max(len(V), 1) if stage >= 2 else len(ok) == len(V),
        "objects_read": len(I) > 0,
        "no_md5_mismatch": not V.status.str.contains("MD5 mismatch").any(),   # a mismatch stops the view; coverage is reported below
        "every_object_uid_and_identity_ok": bool((I.chk_series_uid & I.chk_study_uid & I.chk_patient_side_view_abn).all()),
        "sop_instance_uids_unique": bool(I.SOPInstanceUID.is_unique),
        "no_unknown_pixel_class": not (I.label == "unknown").any(),
        "crops_smaller_than_masks": bool(ok.chk_crop_smaller_than_mask.all()) if len(ok) else False,
    }
    for e in encoders:
        f = bank / f"embeddings__{e}.npy"
        if not f.exists():
            checks[f"embeddings_present__{e}"] = False; continue
        E = np.load(f); rows = [vids.index(v) for v in ok.view_id if v in vids]; X = E[rows]
        checks[f"embeddings_finite__{e}"] = bool(np.isfinite(X).all())
        checks[f"embeddings_vary_across_views__{e}"] = bool(len(X) < 2 or (X.std(0) > 0).any())
    if extra:
        checks.update(extra)
    res = {"stage": stage, "name": STAGES[stage], "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "views": len(set(view_ids)),
           "views_ok": int(len(ok)), "checks": {k: bool(v) for k, v in checks.items()}, "passed": all(bool(v) for v in checks.values()),
           "failed": [k for k, v in checks.items() if not v],
           "md5_coverage": float(I.md5_checked_against_store.mean()) if len(I) else 0.0,   # share of objects whose store listing gave an MD5 (S3 multipart ETags give none)
           "failed_views": V.loc[V.status != "ok", ["view_id", "status"]].to_dict("records"),
           "csv_crop_mask_study_swaps": swaps}
    gs = load_gates(bank); gs[str(stage)] = res; json.dump(gs, open(gates_path(bank), "w"), indent=1, default=str)
    return res
