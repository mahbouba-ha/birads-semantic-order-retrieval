"""Descriptive query strata of the single confirmatory run, computed from its stored per-query output only.

Reads results/<run>/confirmatory/attempt_0/test_within_tie_per_query.csv (written by notebook 09 during the one locked
evaluation) and the test case-description CSVs (for each query lesion's view count and benign-without-callback flag).
No test embedding is read, no ranking is recomputed and no gate is touched: the per-query within-tie AUCs are those of
the single run, averaged within query strata with a patient bootstrap (B and seeds from the frozen protocol).

Protocol strata (strata.bwc, strata.view_count) are query attributes, so they can be read off stored output. The
sensitivity analyses S1-S6 change the gallery or the key and would need the test queries ranked again; they are not run.

Usage: python scripts/21_strata_from_stored_outputs.py --run real
"""
import argparse, json, os, sys
from pathlib import Path

import numpy as np, pandas as pd, yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import cbisret as cr, confirm as cf  # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument("--run", default="real"); ap.add_argument("--attempt", default="attempt_0")
a = ap.parse_args()
CFG = yaml.safe_load(open(ROOT / "config" / "frozen_protocol.yaml")); B = CFG["statistics"]["bootstrap"]["B"]
CSV_DIR = os.environ.get("CBIS_CSV_DIR", "/home/claude/kdd/data")
CD = ROOT / "results" / a.run / "confirmatory" / a.attempt
PQ = pd.read_csv(CD / "test_within_tie_per_query.csv")

attr = []
for task in ("mass", "calc"):
    L = cr.lesion_table(cr.load_rows(CSV_DIR, task, "test"), task)
    attr.append(L[["lesion_id", "bwc"]].rename(columns={"lesion_id": "query"}))
attr = pd.concat(attr, ignore_index=True)
PQ = PQ.merge(attr, on="query", how="left", validate="many_to_one")
assert PQ.bwc.notna().all(), "a query lesion is missing from the test CSVs"

KEYS = ["soft concepts | resnet18", "embedding | resnet18"]   # the proposed key and the HI baseline selected in development
strata = {"all queries": lambda d: d.index == d.index,
          "one-view queries": lambda d: d.n_views == 1, "two-view queries": lambda d: d.n_views == 2,
          "non-BWC queries": lambda d: d.bwc == 0, "BWC queries": lambda d: d.bwc == 1}
rows = []
for si, (sname, sel) in enumerate(strata.items()):
    for task in ("pooled", "mass", "calc"):
        D = PQ if task == "pooled" else PQ[PQ.task == task]
        D = D[sel(D)]
        if D.empty:
            continue
        W = D.pivot_table(index=["query", "patient"], columns="key", values="auc").reset_index()
        for ki, k in enumerate(KEYS):
            r = cf.boot_mean(W[k].values, W.patient.values, B, 300 + 10 * si + ki)
            rows.append({"stratum": sname, "task": task, "key": k, "queries": int(np.isfinite(W[k].values).sum()),
                         "within_tie_auc": r["estimate"], "ci95_low": r["ci95_low"], "ci95_high": r["ci95_high"]})
        d = cf.boot_mean((W[KEYS[0]] - W[KEYS[1]]).values, W.patient.values, B, 400 + si)
        rows.append({"stratum": sname, "task": task, "key": "difference (soft minus embedding)", "queries": int(d["n"]),
                     "within_tie_auc": d["estimate"], "ci95_low": d["ci95_low"], "ci95_high": d["ci95_high"]})
T = pd.DataFrame(rows)
T["note"] = "descriptive; computed after unblinding from the stored per-query output of the single run; no gate"
T.to_csv(CD / "strata_descriptive.csv", index=False)
chk = T[(T.stratum == "all queries") & (T.task == "pooled") & (T.key == KEYS[0])].within_tie_auc.iloc[0]
G = json.load(open(CD / "gates.json"))
print("pooled soft-concept AUC from per-query file:", round(chk, 6), "| gates.json H1:", round(G["H1"]["estimate"]["estimate"], 6))
assert abs(chk - G["H1"]["estimate"]["estimate"]) < 1e-9, "per-query file does not reproduce the H1 estimate"
print(T[T.task == "pooled"].drop(columns="note").round(4).to_string(index=False))
