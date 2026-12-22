"""Descriptor-only checks that fix the protocol before any image is seen.

Outputs (results/protocol_descriptor_only/):
  series_manifest_from_csv.csv  - every DICOM series the four CSVs reference (the authoritative download list)
  crop_mask_series_layout.csv   - whether crop and mask sit in the same series, per subset
  pilot_patients.csv            - the seeded pilot patient list (mass training)
  pilot_concept_counts.csv      - per-concept positives / recorded / missing in the pilot (lesion and view level)
  eligible_queries.csv          - queries with a pathology-mixed top tie group (test queries vs training gallery)
  band_mode_check.csv           - exploratory band variant: share of banded queries and worst primary-key violation
  h1_power_semisynthetic.csv    - power to detect within-tie AUC 0.55 with the real test queries (semi-synthetic concepts)
Usage: python scripts/00_protocol_descriptor_checks.py --csv-dir <dir with the four CSVs>
"""
import argparse, sys, json
from pathlib import Path
import numpy as np, pandas as pd, yaml
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import cbisret as cr
from scipy.stats import norm

ap = argparse.ArgumentParser(); ap.add_argument("--csv-dir", required=True)
ap.add_argument("--out", default=str(Path(__file__).resolve().parents[1] / "results" / "protocol_descriptor_only"))
ap.add_argument("--power-reps", type=int, default=40)
ap.add_argument("--only-pooled-power", action="store_true")
a = ap.parse_args()
cfg = yaml.safe_load(open(Path(__file__).resolve().parents[1] / "config" / "frozen_protocol.yaml"))
out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

rows = {(t, s): cr.load_rows(a.csv_dir, t, s) for t in ("mass", "calc") for s in ("train", "test")}


def pooled_power():
    """H1 pooled over mass and calcification test queries (equal weight per query, patient bootstrap)."""
    from sklearn.metrics import roc_auc_score
    prep = {}
    for t in ("mass", "calc"):
        Ltr = cr.lesion_table(rows[(t, "train")], t); Lte = cr.lesion_table(rows[(t, "test")], t)
        Lall = pd.concat([Ltr.assign(part="train"), Lte.assign(part="test")], ignore_index=True)
        voc = cr.vocabulary(rows[(t, "train")], t); C, _ = cr.lesion_label_matrix(Lall, t, voc)
        J = cr.primary_key(Lall, t, "observed_fields"); y = Lall.y.values.astype(float); g = Lall.patient_id.values
        A = (C * y[:, None]).sum(0) + .5; Bq = (C * (1 - y)[:, None]).sum(0) + .5; Cq = ((1 - C) * y[:, None]).sum(0) + .5; Dq = ((1 - C) * (1 - y)[:, None]).sum(0) + .5
        prep[t] = (C, J, y, g, np.where(Lall.part == "train")[0], np.where(Lall.part == "test")[0], np.sign(np.log(A * Dq / (Bq * Cq))), C.mean(0).clip(1e-3, 1 - 1e-3))
    res = []
    for shift in (0.10, 0.15, 0.20, 0.25):
        hits, aucs = 0, []
        for rep in range(a.power_reps):
            per_q, grp = [], []
            for t, (C, J, y, g, tr, te, sign, prev) in prep.items():
                r = np.random.default_rng(5000 + rep + (0 if t == "mass" else 777)); beta = 0.595
                z = beta * (2 * C - 1) + r.standard_normal(C.shape) + shift * sign[None, :] * (2 * y[:, None] - 1)
                l1, l0 = norm.pdf(z - beta), norm.pdf(z + beta); Q = prev * l1 / (prev * l1 + (1 - prev) * l0)
                for q in te:
                    gal = tr[g[tr] != g[q]]; top = J[q, gal].max(); blk = gal[np.isclose(J[q, gal], top)]
                    rel = (y[blk] == y[q]).astype(int)
                    if rel.min() == rel.max(): continue
                    s = np.minimum(Q[q], Q[blk]).sum(1) / np.maximum(Q[q], Q[blk]).sum(1)
                    per_q.append(roc_auc_score(rel, s)); grp.append(t + g[q])
            est, lo, hi = cr.patient_bootstrap(per_q, grp, B=500, seed=rep); aucs.append(est); hits += int(lo > 0.5 and est >= 0.55)
        res.append({"pooled": "mass+calc", "severity_shift": shift, "reps": a.power_reps, "mean_within_tie_auc": round(float(np.mean(aucs)), 4),
                    "share_passing_H1_rule": round(hits / a.power_reps, 3), "eligible_test_queries": len(per_q)})
    P = pd.DataFrame(res); P.to_csv(out / "h1_power_pooled_semisynthetic.csv", index=False); print(P.to_string(index=False))


if a.only_pooled_power:
    pooled_power(); sys.exit(0)

# --- manifest from the CSVs and crop/mask series layout
man, lay = [], []
for (t, s), d in rows.items():
    for col in ("crop_series_uid", "mask_series_uid"):
        man += [{"task": t, "split": s, "role_claimed_by_csv": col.split("_")[0], "series_uid": u} for u in d[col]]
    lay.append({"task": t, "split": s, "csv_rows": len(d), "same_series_for_crop_and_mask": int((d.crop_series_uid == d.mask_series_uid).sum()),
                "distinct_series": int(pd.unique(pd.concat([d.crop_series_uid, d.mask_series_uid])).size),
                "rows_missing_uid": int(d.crop_series_uid.isna().sum() + d.mask_series_uid.isna().sum())})
pd.DataFrame(man).drop_duplicates().to_csv(out / "series_manifest_from_csv.csv", index=False)
pd.DataFrame(lay).to_csv(out / "crop_mask_series_layout.csv", index=False)
print(pd.DataFrame(lay).to_string(index=False))

# --- pilot patients and concept counts
d = rows[("mass", "train")]; L = cr.lesion_table(d, "mass")
pp = cr.pilot_patients(L, cfg["pilot"]["n_patients"], 20261213)
pd.DataFrame({"patient_id": pp}).to_csv(out / "pilot_patients.csv", index=False)
Lp = L[L.patient_id.isin(pp)].reset_index(drop=True); dp = d[d.patient_id.isin(pp)].reset_index(drop=True)
voc = cr.vocabulary(d, "mass")
Yl, Ml = cr.lesion_label_matrix(Lp, "mass", voc); Yv, Mv = cr.view_label_matrix(dp, "mass", voc)
cc = pd.DataFrame({"concept": voc, "lesion_positives": Yl.sum(0).astype(int), "lesions_recorded": Ml.sum(0).astype(int),
                   "lesions_missing_field": (1 - Ml).sum(0).astype(int), "view_positives": Yv.sum(0).astype(int),
                   "views_recorded": Mv.sum(0).astype(int)})
cc["reportable_(>=20_pos)"] = cc.lesion_positives >= cfg["concept_model"]["min_positive_lesions_for_reporting"]
cc.to_csv(out / "pilot_concept_counts.csv", index=False)
summ = {"pilot_patients": len(pp), "pilot_lesions": len(Lp), "pilot_views": len(dp), "pilot_malignant_lesions": int(Lp.y.sum()),
        "pilot_two_view_lesions": int((Lp.n_views == 2).sum()), "pilot_bwc_lesions": int(Lp.bwc.sum()),
        "concepts": len(voc), "reportable_concepts": int(cc["reportable_(>=20_pos)"].sum())}
json.dump(summ, open(out / "pilot_summary.json", "w"), indent=1); print(summ); print(cc.to_string(index=False))

# --- eligible queries: test queries against the training gallery (and pilot CV queries)
elig = []
for t in ("mass", "calc"):
    Ltr = cr.lesion_table(rows[(t, "train")], t); Lte = cr.lesion_table(rows[(t, "test")], t)
    Lall = pd.concat([Ltr.assign(part="train"), Lte.assign(part="test")], ignore_index=True)
    J = cr.primary_key(Lall, t, "observed_fields"); y = Lall.y.values; g = Lall.patient_id.values
    tr = np.where(Lall.part == "train")[0]
    for name, qs in (("test", np.where(Lall.part == "test")[0]),):
        for stratum, keep in (("all", np.ones(len(Lall), bool)), ("non_bwc", Lall.bwc.values == 0)):
            n_elig, sizes = 0, []
            for q in qs:
                if not keep[q]: continue
                gal = tr[(g[tr] != g[q]) & keep[tr]]; top = J[q, gal].max(); blk = gal[np.isclose(J[q, gal], top)]
                if 0 < (y[blk] == y[q]).sum() < len(blk): n_elig += 1; sizes.append(len(blk))
            elig.append({"task": t, "queries": name, "stratum": stratum, "n_queries": int(keep[qs].sum()), "eligible": n_elig,
                         "median_top_block": float(np.median(sizes)) if sizes else np.nan})
E = pd.DataFrame(elig); E.to_csv(out / "eligible_queries.csv", index=False); print(E.to_string(index=False))

# --- exploratory band variant on the training lesions: violations are bounded by w
band = []
for t in ("mass", "calc"):
    Ltr = cr.lesion_table(rows[(t, "train")], t).reset_index(drop=True)
    J = cr.primary_key(Ltr, t, "observed_fields"); g = Ltr.patient_id.values; h = cr.tie_hash(Ltr.lesion_id.values)
    w = 0.25; incomplete = (Ltr[[f + "_recorded" for f in cr.FIELDS[t]]].sum(1) < len(cr.FIELDS[t])) | \
        (Ltr[[f + "_disagree" for f in cr.FIELDS[t]]].sum(1) > 0) | (Ltr.n_views < 2)
    rng = np.random.default_rng(0); worst, nrev, npairs = 0.0, 0, 0
    for q in range(len(Ltr)):
        gal = cr.gallery_index(g, q); S = -J[q, gal] + 1e-3 * rng.random(len(gal))   # adversarial secondary key
        o = cr.rank(J[q, gal], S, h[gal], "band" if incomplete[q] else "tie_resolving", w=w)
        jj = J[q, gal][o]; dj = np.maximum.accumulate(jj[::-1])[::-1]  # any later item with higher J?
        viol = np.diff(jj); nrev += int((viol > 1e-12).sum()); npairs += len(jj) - 1
        # largest J gap by which an item is placed above a better one
        best_after = np.maximum.accumulate(jj[::-1])[::-1]
        worst = max(worst, float((best_after - jj).max()))
    band.append({"task": t, "share_queries_banded": round(float(incomplete.mean()), 3), "adjacent_pairs": npairs,
                 "adjacent_reversals_adversarial": nrev, "worst_J_gap_overtaken": round(worst, 4), "band_width_w": w})
B = pd.DataFrame(band); B.to_csv(out / "band_mode_check.csv", index=False); print(B.to_string(index=False))

# --- power for H1 (semi-synthetic soft concepts on the real test queries vs training gallery)
pw = []
for t in ("mass", "calc"):
    Ltr = cr.lesion_table(rows[(t, "train")], t); Lte = cr.lesion_table(rows[(t, "test")], t)
    Lall = pd.concat([Ltr.assign(part="train"), Lte.assign(part="test")], ignore_index=True)
    voc = cr.vocabulary(rows[(t, "train")], t); C, Mm = cr.lesion_label_matrix(Lall, t, voc)
    J = cr.primary_key(Lall, t, "observed_fields"); y = Lall.y.values.astype(float); g = Lall.patient_id.values
    tr = np.where(Lall.part == "train")[0]; te = np.where(Lall.part == "test")[0]
    a_ = (C * y[:, None]).sum(0) + .5; b_ = (C * (1 - y)[:, None]).sum(0) + .5; c_ = ((1 - C) * y[:, None]).sum(0) + .5; d_ = ((1 - C) * (1 - y)[:, None]).sum(0) + .5
    sign = np.sign(np.log(a_ * d_ / (b_ * c_))); prev = C.mean(0).clip(1e-3, 1 - 1e-3); beta = 0.595
    for shift in (0.0, 0.15, 0.25):
        hits, aucs = 0, []
        for rep in range(a.power_reps):
            r = np.random.default_rng(1000 + rep)
            z = beta * (2 * C - 1) + r.standard_normal(C.shape) + shift * sign[None, :] * (2 * y[:, None] - 1)
            l1, l0 = norm.pdf(z - beta), norm.pdf(z + beta); Q = prev * l1 / (prev * l1 + (1 - prev) * l0)
            per_q, grp = [], []
            from sklearn.metrics import roc_auc_score
            for q in te:
                gal = tr[g[tr] != g[q]]; top = J[q, gal].max(); blk = gal[np.isclose(J[q, gal], top)]
                rel = (y[blk] == y[q]).astype(int)
                if rel.min() == rel.max(): continue
                s = np.minimum(Q[q], Q[blk]).sum(1) / np.maximum(Q[q], Q[blk]).sum(1)
                per_q.append(roc_auc_score(rel, s)); grp.append(g[q])
            est, lo, hi = cr.patient_bootstrap(per_q, grp, B=500, seed=rep)
            aucs.append(est); hits += int(lo > 0.5 and est >= 0.55)
        pw.append({"task": t, "severity_shift": shift, "reps": a.power_reps, "mean_within_tie_auc": round(float(np.mean(aucs)), 4),
                   "share_passing_H1_rule": round(hits / a.power_reps, 3), "eligible_test_queries": len(per_q)})
P = pd.DataFrame(pw); P.to_csv(out / "h1_power_semisynthetic.csv", index=False); print(P.to_string(index=False))
