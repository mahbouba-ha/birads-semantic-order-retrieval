"""Post hoc checks requested in the pre-submission review (22 Dec 2026), from stored outputs only.

Type (a) analyses in the sense of the post-hoc-analysis skill: no test query is ranked again, no model is refitted on
test data, no key, gallery, encoder or threshold changes, and no gate is touched. Everything here was computed after
unblinding and is descriptive.

Reads
  results/real/confirmatory/attempt_0/{test_within_tie_per_query.csv, gates.json, comparison_all_keys.csv,
                                       comparison_backbones.csv}       (outputs of the single locked run)
  results/real/development/dev_arrays_{mass,calc}.npz                  (development out-of-fold logits and concepts)
  the feature bank's training-partition labels (through confirm.assemble) and the four case-description CSVs
Writes results/real/post_hoc/reviewer_checks/{checks.json, strata_annotation.csv, dev_calibrated_auroc.csv,
                                              tie_block_fields.csv}

1. Wiring: the H1 and HI estimates and their intervals are reproduced exactly from the per-query file (same seeds as
   notebook 09) before anything new is computed.
2. Bootstrap unit: H1 and HI with one cluster per person (raw CSV patient id) instead of the task-prefixed id the
   protocol specifies; counts the patients who contribute both a mass and a calcification query.
3. Bootstrap seeds: why the descriptive comparison tables print slightly different intervals for the same keys.
4. Query strata by annotation completeness (both descriptor fields recorded or not), soft concepts and the HI baseline.
5. Tie-block composition: for eligible test queries, the share of top-block gallery lesions compared on one field only.
6. Development calibration: per-concept AUROC of the fused logits (as HF uses) and of the calibrated probabilities
   (one Platt map per view count, amendment A5), with the 1-view and 2-view counts per concept.

Usage: CBIS_CSV_DIR=<four CSVs> python scripts/22_reviewer_checks_from_stored_outputs.py
"""
import json, os, sys
from pathlib import Path

import numpy as np, pandas as pd, yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import cbisret as cr, confirm as cf  # noqa: E402

NOTE = "post hoc, descriptive, computed after unblinding from stored outputs; no gate"
CFG = yaml.safe_load(open(ROOT / "config" / "frozen_protocol.yaml")); B = CFG["statistics"]["bootstrap"]["B"]
CSV_DIR = os.environ["CBIS_CSV_DIR"]
BANK = Path(os.environ.get("CBIS_FEATURE_BANK", ROOT / "results" / "real_idc" / "bank"))
CD = ROOT / "results" / "real" / "confirmatory" / "attempt_0"; DEV = ROOT / "results" / "real" / "development"
OUT = ROOT / "results" / "real" / "post_hoc" / "reviewer_checks"; OUT.mkdir(parents=True, exist_ok=True)
G = json.load(open(CD / "gates.json")); SEL = json.load(open(DEV / "development_selection.json"))
SOFT, BASE = "soft concepts | resnet18", f"embedding | {G['HI']['baseline']}"
PQ = pd.read_csv(CD / "test_within_tie_per_query.csv")
W = PQ.pivot_table(index=["task", "query", "patient"], columns="key", values="auc").reset_index()
W["person"] = W.patient.str.split("|").str[1]
out = {"note": NOTE}


def ci(d):
    return {k: d[k] for k in ("estimate", "ci95_low", "ci95_high", "lower_one_sided_95", "n")}


# 1. wiring: notebook 09 used seed 11 for H1 and 13 for HI
h1 = cf.boot_mean(W[SOFT].values, W.patient.values, B, 11); hi = cf.boot_mean((W[SOFT] - W[BASE]).values, W.patient.values, B, 13)
for name, mine in (("H1", h1), ("HI", hi)):
    for k in ("estimate", "ci95_low", "ci95_high", "lower_one_sided_95"):
        assert abs(mine[k] - G[name]["estimate"][k]) < 1e-12, f"{name} {k} not reproduced"
out["wiring"] = "H1 and HI estimates and intervals reproduced to 1e-12 from test_within_tie_per_query.csv (seeds 11 and 13)"

# 2. one bootstrap cluster per person
both = sorted(set(W[W.task == "mass"].person) & set(W[W.task == "calc"].person))
out["bootstrap_unit"] = {
    "queries": int(len(W)), "task_prefixed_clusters": int(W.patient.nunique()), "person_clusters": int(W.person.nunique()),
    "persons_with_mass_and_calc_queries": len(both),
    "H1_person_clusters": ci(cf.boot_mean(W[SOFT].values, W.person.values, B, 11)),
    "HI_person_clusters": ci(cf.boot_mean((W[SOFT] - W[BASE]).values, W.person.values, B, 13)),
    "H1_locked": ci(G["H1"]["estimate"]), "HI_locked": ci(G["HI"]["estimate"])}

# 3. seeds of the descriptive tables (notebook 09: comparison of all keys seed 31; backbones seeds 32 and 33)
cmp_ = pd.read_csv(CD / "comparison_all_keys.csv").set_index("key")
bb = pd.read_csv(CD / "comparison_backbones.csv").set_index("encoder")
r18 = [float(x) for x in bb.loc[G["HI"]["baseline"], "r18_ci95"].strip("()").split(",")]
out["bootstrap_seeds"] = {
    "H1_gate_seed11": [G["H1"]["estimate"]["ci95_low"], G["H1"]["estimate"]["ci95_high"]],
    "soft_concepts_in_key_table_seed31": [float(cmp_.loc[SOFT, "ci95_low"]), float(cmp_.loc[SOFT, "ci95_high"])],
    "HI_gate_seed13": [G["HI"]["estimate"]["ci95_low"], G["HI"]["estimate"]["ci95_high"]],
    "HI_in_backbone_table_seed33": r18,
    "explanation": "same estimate, independent bootstrap draws (B = 2000); the intervals differ by Monte Carlo error only"}

# 4. strata by annotation completeness of the query
attr = []
for task in ("mass", "calc"):
    L = cr.lesion_table(cr.load_rows(CSV_DIR, task, "test"), task)
    f1, f2 = cr.FIELDS[task]
    attr.append(pd.DataFrame({"query": L.lesion_id, "complete": ((L[f"{f1}_recorded"] == 1) & (L[f"{f2}_recorded"] == 1)).astype(int)}))
W = W.merge(pd.concat(attr), on="query", how="left", validate="one_to_one"); assert W.complete.notna().all()
rows = []
for si, (sname, sel) in enumerate({"both fields recorded": W.complete == 1, "a field not recorded": W.complete == 0}.items()):
    D = W[sel]
    for ki, k in enumerate((SOFT, BASE)):
        r = cf.boot_mean(D[k].values, D.patient.values, B, 500 + 10 * si + ki)
        rows.append({"stratum": sname, "key": k, **ci(r)})
    r = cf.boot_mean((D[SOFT] - D[BASE]).values, D.patient.values, B, 600 + si)
    rows.append({"stratum": sname, "key": "difference (soft minus embedding)", **ci(r)})
ST = pd.DataFrame(rows); ST["note"] = NOTE; ST.to_csv(OUT / "strata_annotation.csv", index=False)

# 5. tie-block composition (descriptors only, no image)
tb = []
for task in ("mass", "calc"):
    Lte = cr.lesion_table(cr.load_rows(CSV_DIR, task, "test"), task); Ltr = cr.lesion_table(cr.load_rows(CSV_DIR, task, "train"), task)
    J = cf.key_rect(Lte, Ltr, task, "observed_fields")
    blocks = cf.tie_blocks(J, Lte.patient_id.values, Ltr.patient_id.values, Lte.y.values, Ltr.y.values)
    f1, f2 = cr.FIELDS[task]
    rq = np.c_[Lte[f"{f1}_recorded"].values, Lte[f"{f2}_recorded"].values]; rg = np.c_[Ltr[f"{f1}_recorded"].values, Ltr[f"{f2}_recorded"].values]
    for q, b in enumerate(blocks):
        if not b["eligible"]:
            continue
        shared = (rq[q][None, :] * rg[b["blk"]]).sum(1)
        tb.append({"task": task, "query": Lte.lesion_id.values[q], "block": len(b["blk"]), "top_J": float(J[q, b["blk"][0]]),
                   "share_compared_on_one_field": float((shared == 1).mean()), "query_complete": int(rq[q].sum() == 2)})
TB = pd.DataFrame(tb); TB["note"] = NOTE; TB.to_csv(OUT / "tie_block_fields.csv", index=False)
assert len(TB) == len(W), "eligible queries from descriptors differ from the per-query file"
out["tie_blocks"] = {"eligible_queries": int(len(TB)),
                     "queries_with_any_one_field_member": int((TB.share_compared_on_one_field > 0).sum()),
                     "mean_share_one_field_members": float(TB.share_compared_on_one_field.mean()),
                     "queries_top_J_1": int((TB.top_J == 1).sum())}

# 6. development calibration: AUROC of fused logits vs calibrated probabilities (training partition, out of fold)
dv = []
for task in ("mass", "calc"):
    Dp, voc, _ = cf.assemble(CSV_DIR, BANK, task, [cf.PRIMARY], parts=("train",)); D = Dp["train"]; L = D["L"]
    A = np.load(DEV / f"dev_arrays_{task}.npz", allow_pickle=True)
    assert list(A["lesion_id"]) == list(L.lesion_id), "development arrays and lesion table are out of order"
    rz = cr.concept_report(1 / (1 + np.exp(-A[f"Z__{cf.PRIMARY}"])), D["Yl"], D["Ml"], voc, L.n_views.values)
    rq = cr.concept_report(A[f"Q__{cf.PRIMARY}"], D["Yl"], D["Ml"], voc, L.n_views.values)
    t = rz[["concept", "lesions_recorded", "positives", "n_1view", "n_2view"]].copy()
    t["auroc_fused_logits"] = rz.auroc.values; t["auroc_calibrated_A5"] = rq.auroc.values; t["task"] = task; dv.append(t)
DV = pd.concat(dv, ignore_index=True)
MINPOS = CFG["concept_model"]["min_positive_lesions_for_reporting"]; rep = DV[DV.positives >= MINPOS]
assert abs(rep.auroc_fused_logits.median() - G["HF"]["median_oof_auroc_pooled"]) < 1e-12, "HF median not reproduced"
DV["note"] = NOTE; DV.to_csv(OUT / "dev_calibrated_auroc.csv", index=False)
out["calibration_dev"] = {"reportable_concepts": int(len(rep)),
                          "HF_median_fused_logits": float(rep.auroc_fused_logits.median()),
                          "HF_median_calibrated_A5": float(rep.auroc_calibrated_A5.median()),
                          "max_abs_auroc_change": float((rep.auroc_calibrated_A5 - rep.auroc_fused_logits).abs().max()),
                          "concepts_below_0.60_calibrated": rep[rep.auroc_calibrated_A5 < 0.60].concept.tolist()}

json.dump(out, open(OUT / "checks.json", "w"), indent=1, default=float)
print(json.dumps({k: v for k, v in out.items() if k != "note"}, indent=1, default=float))
print(ST.drop(columns="note").round(4).to_string(index=False))
