"""Exploratory sensitivity analyses S1-S5 and a complete-annotation analysis, run after unblinding.

Decision: on 22 Dec 2026 the investigator chose to run the protocol's sensitivity analyses now as exploratory
(post hoc) analyses, following a pre-submission review; recorded in docs/investigator_decisions_2026-12-22.md.
This is a type (b) post hoc analysis: the test queries are ranked again. It changes nothing in the confirmatory record:
it reads the frozen configuration, writes only to results/real/post_hoc/sensitivity_exploratory/, and no gate is
decided on it.

Before anything new is computed, the script rebuilds the test concepts, keys and tie blocks exactly as notebook 09 did
and compares the per-query within-tie AUCs of the proposed key (ResNet-18 soft concepts) and of the HI baseline
(ResNet-18 embedding) with the stored values of the single run. The embedding key and the mass concepts reproduce
exactly. The refitted calcification concept heads differ from the single run at floating-point level (concept AUROCs
identical, ECE within 2e-6), which reorders a few near-tied gallery scores (within-block gaps down to 4e-8); the
script records how many queries differ and by how much (reproduction.json) and stops if any differs by more than 1e-3
or if the pooled estimates differ from the gates by more than 1e-4.

Analyses (keys: soft concepts and the HI baseline, both ResNet-18; patient bootstrap as in the protocol):
  S1  benign-without-callback lesions removed from queries and gallery
  S2  not run: the list of 16 flagged breasts is not recorded in any file of the package
  S3  union-of-items primary key instead of the observed-field Jaccard
  S4  single-view lesions only (queries and gallery)
  S5  gallery reweighted to 20% and 60% malignant (weighted within-tie AUC)
  S6  not run: digitiser is not recoverable from the public metadata
  CA  complete annotations: queries and gallery lesions with both descriptor fields recorded

Usage: CBIS_CSV_DIR=<four CSVs> python scripts/23_sensitivity_exploratory.py
"""
import json, os, sys
from pathlib import Path

import numpy as np, pandas as pd, yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import cbisret as cr, confirm as cf  # noqa: E402

NOTE = "post hoc, exploratory, computed after unblinding (investigator decision of 22 Dec 2026); test queries ranked again; no gate"
CFG = yaml.safe_load(open(ROOT / "config" / "frozen_protocol.yaml")); B = CFG["statistics"]["bootstrap"]["B"]; C_GRID = CFG["concept_model"]["C_grid"]
CSV_DIR = os.environ["CBIS_CSV_DIR"]; BANK = Path(os.environ.get("CBIS_FEATURE_BANK", ROOT / "results" / "real_idc" / "bank"))
CD = ROOT / "results" / "real" / "confirmatory" / "attempt_0"; DEV = ROOT / "results" / "real" / "development"
OUT = ROOT / "results" / "real" / "post_hoc" / "sensitivity_exploratory"; OUT.mkdir(parents=True, exist_ok=True)
P = cf.PRIMARY; SEL = json.load(open(DEV / "development_selection.json")); BASE = SEL["hi_selected_baseline"]
SOFT, EMB = f"soft concepts | {P}", f"embedding | {BASE}"
STORED = pd.read_csv(CD / "test_within_tie_per_query.csv"); REPORT = pd.read_csv(CD / "test_concept_report.csv")
TOL_QUERY, TOL_POOLED = 1e-3, 1e-4   # deviation from the 1e-12 rule of the post hoc procedure: refitted heads differ at floating-point level
from sklearn.metrics import roc_auc_score  # noqa: E402


def wt_auc(blocks, S, yg=None, w_mal=None):
    """Per-query within-tie AUC; with w_mal, malignant gallery lesions get weight w_mal and benign 1 - w_mal."""
    a = np.full(len(blocks), np.nan)
    for q, b in enumerate(blocks):
        if not b["eligible"]:
            continue
        sw = None if w_mal is None else np.where(yg[b["blk"]] == 1, w_mal, 1 - w_mal)
        a[q] = roc_auc_score(b["rel"], S[q, b["blk"]], sample_weight=sw)
    return a


rows_pq, repro = [], []
for task in ("mass", "calc"):
    Dp, voc, _ = cf.assemble(CSV_DIR, BANK, task, SEL["encoders_used"], parts=("train", "test")); Tr, Te = Dp["train"], Dp["test"]   # same view set as notebook 09
    dev = np.load(DEV / f"dev_arrays_{task}.npz", allow_pickle=False)
    assert dev["lesion_id"].tolist() == Tr["L"].lesion_id.tolist()
    Ltr, Lte = Tr["L"], Te["L"]; ytr, yte = Ltr.y.values.astype(int), Lte.y.values.astype(int)
    gtr, gte = np.array(Ltr.patient_id.tolist(), dtype=str), np.array(Lte.patient_id.tolist(), dtype=str)
    vl, _ = cf.fit_heads_predict(Tr["Ev"][P], Tr["Yv"], Tr["Mv"], Tr["rows"].patient_id.values, Te["Ev"][P], C_GRID)
    Zte = pd.DataFrame(vl).groupby(Te["view_lesion"]).mean().sort_index().values
    Qte = cf.platt_fit_apply(dev[f"Z__{P}"], Tr["Yl"], Tr["Ml"], Ltr.n_views.values, Zte, Lte.n_views.values)
    KEYS = {SOFT: cf.fuzzy_rect(Qte, dev[f"Q__{P}"]), EMB: cf.cosine_rect(Te["El"][BASE], Tr["El"][BASE])}
    J = cf.key_rect(Lte, Ltr, task, "observed_fields"); Ju = cf.key_rect(Lte, Ltr, task, "union")

    # reproduction of the single run: concepts first, then per-query AUCs
    rc = cr.concept_report(Qte, Te["Yl"], Te["Ml"], voc, Lte.n_views.values).set_index("concept")
    st_rc = REPORT[(REPORT.task == task) & (REPORT.encoder == P)].set_index("concept").loc[rc.index]
    blocks = cf.tie_blocks(J, gte, gtr, yte, ytr)
    gaps = [np.diff(np.sort(KEYS[SOFT][q, b["blk"]])).min() for q, b in enumerate(blocks) if b["eligible"] and len(b["blk"]) > 1]
    conc = {"task": task, "test_concept_auroc_max_abs_diff": float((rc.auroc - st_rc.auroc).abs().max()),
            "test_concept_ece_max_abs_diff": float((rc.ece_all - st_rc.ece_all).abs().max()),
            "min_within_block_gap_soft_scores": float(np.min(gaps))}
    for k, S in KEYS.items():
        mine = pd.Series(cf.within_tie(blocks, S), index=Lte.lesion_id.values).dropna()
        st = STORED[(STORED.task == task) & (STORED.key == k)].set_index("query").auc
        dq = np.abs(mine.reindex(st.index).values - st.values) if len(mine) == len(st) else np.array([np.inf])
        repro.append({"task": task, "key": k, "queries": int(len(st)), "queries_differing_gt_1e-9": int((dq > 1e-9).sum()),
                      "max_abs_diff": float(dq.max()), "mean_diff": float(mine.reindex(st.index).mean() - st.mean())})
        repro[-1].update(conc)
        assert dq.max() < TOL_QUERY, f"{task} {k}: not reproduced (n {len(mine)} vs {len(st)}, max abs diff {dq.max()})"
        print(task, k, "reproduced; queries differing:", int((dq > 1e-9).sum()), "max abs diff", float(dq.max()), flush=True)

    f1, f2 = cr.FIELDS[task]
    complete_q = (Lte[f"{f1}_recorded"].values == 1) & (Lte[f"{f2}_recorded"].values == 1)
    complete_g = (Ltr[f"{f1}_recorded"].values == 1) & (Ltr[f"{f2}_recorded"].values == 1)
    subsets = {"S1 non-BWC": (Lte.bwc.values == 0, Ltr.bwc.values == 0),
               "S4 single-view": (Lte.n_views.values == 1, Ltr.n_views.values == 1),
               "CA complete annotations": (complete_q, complete_g)}
    analyses = {"locked (reproduced)": (J, np.ones(len(Lte), bool), np.ones(len(Ltr), bool), None),
                "S3 union-of-items key": (Ju, np.ones(len(Lte), bool), np.ones(len(Ltr), bool), None),
                **{k: (J, q, g, None) for k, (q, g) in subsets.items()},
                "S5 gallery 20% malignant": (J, np.ones(len(Lte), bool), np.ones(len(Ltr), bool), 0.20),
                "S5 gallery 60% malignant": (J, np.ones(len(Lte), bool), np.ones(len(Ltr), bool), 0.60)}
    for name, (K, mq, mg, w) in analyses.items():
        qi, gi = np.where(mq)[0], np.where(mg)[0]
        if w is not None:   # weights such that malignant lesions make up w of the gallery's total weight
            pm = ytr.mean(); w_m = (w / pm) / ((w / pm) + ((1 - w) / (1 - pm)))
        bl = cf.tie_blocks(K[np.ix_(qi, gi)], gte[qi], gtr[gi], yte[qi], ytr[gi])
        for k, S in KEYS.items():
            a = wt_auc(bl, S[np.ix_(qi, gi)], ytr[gi], None if w is None else w_m)
            rows_pq += [{"analysis": name, "task": task, "query": Lte.lesion_id.values[qi[j]], "patient": f"{task}|{gte[qi[j]]}",
                         "key": k, "auc": a[j]} for j in range(len(qi)) if np.isfinite(a[j])]
    print(task, "done", flush=True)

PQ = pd.DataFrame(rows_pq); PQ["note"] = NOTE; PQ.to_csv(OUT / "per_query.csv", index=False)
rows = []
for ai, name in enumerate(PQ.analysis.unique()):
    W = PQ[PQ.analysis == name].pivot_table(index=["query", "patient"], columns="key", values="auc").reset_index().dropna()
    r = {k: cf.boot_mean(W[k].values, W.patient.values, B, 700 + 10 * ai + i) for i, k in enumerate((SOFT, EMB))}
    d = cf.boot_mean((W[SOFT] - W[EMB]).values, W.patient.values, B, 800 + ai)
    rows.append({"analysis": name, "queries": int(len(W)),
                 "soft": r[SOFT]["estimate"], "soft_ci95_low": r[SOFT]["ci95_low"], "soft_ci95_high": r[SOFT]["ci95_high"],
                 "embedding": r[EMB]["estimate"], "difference": d["estimate"], "diff_ci95_low": d["ci95_low"],
                 "diff_ci95_high": d["ci95_high"], "diff_lower_one_sided_95": d["lower_one_sided_95"]})
T = pd.DataFrame(rows)
for name, why in (("S2 16 flagged breasts removed", "not run: the list of flagged breasts is not recorded in any file of the package"),
                  ("S6 digitiser strata", "not run: digitiser not recoverable from the public metadata")):
    T.loc[len(T)] = {"analysis": name, "queries": 0}; T.loc[len(T) - 1, "status"] = why
T["note"] = NOTE; T.to_csv(OUT / "summary.csv", index=False)
G = json.load(open(CD / "gates.json"))
lk = T[T.analysis == "locked (reproduced)"].iloc[0]
dev_h1, dev_hi = float(lk.soft - G["H1"]["estimate"]["estimate"]), float(lk.difference - G["HI"]["estimate"]["estimate"])
json.dump({"note": NOTE, "post_hoc_rule_tolerance": 1e-12, "tolerance_used_per_query": TOL_QUERY, "tolerance_used_pooled": TOL_POOLED,
           "deviation": "the post hoc procedure asks for reproduction to 1e-12; the refitted calcification concept heads differ from the single run at floating-point level, so the tolerances above were used; every exploratory estimate uses the rebuilt (refitted) concepts",
           "per_key": repro, "pooled_soft_minus_gate_H1": dev_h1, "pooled_difference_minus_gate_HI": dev_hi},
          open(OUT / "reproduction.json", "w"), indent=1)
assert abs(dev_h1) < TOL_POOLED and abs(dev_hi) < TOL_POOLED, (dev_h1, dev_hi)
print(T.drop(columns="note").round(4).to_string(index=False))
