"""The released result files agree with each other (no new evaluation is run)."""
import json

import numpy as np
import pandas as pd


def test_h1_is_the_mean_of_the_stored_per_query_aucs(attempt):
    g = json.load(open(attempt / "gates.json"))
    pq = pd.read_csv(attempt / "test_within_tie_per_query.csv")
    soft = pq[pq.key == "soft concepts | resnet18"]
    assert len(soft) == g["H1"]["estimate"]["n"]
    assert np.isclose(soft.auc.mean(), g["H1"]["estimate"]["estimate"], atol=1e-12)


def test_hi_compares_with_the_baseline_selected_in_development(root, attempt):
    sel = json.load(open(root / "results" / "real" / "development" / "development_selection.json"))
    g = json.load(open(attempt / "gates.json"))
    assert g["HI"]["baseline"] == sel["hi_selected_baseline"]


def test_gate_decisions_follow_the_frozen_rules(attempt):
    g = json.load(open(attempt / "gates.json"))
    e1 = g["H1"]["estimate"]
    assert g["H1"]["rejected"] == (not (e1["lower_one_sided_95"] > 0.5 and e1["estimate"] >= 0.55))
    assert g["HI"]["rejected"] == (g["HI"]["estimate"]["lower_one_sided_95"] < -0.02)
    assert g["HF"]["rejected"] == (g["HF"]["median_oof_auroc_pooled"] < 0.70)
    assert g["method_claim"]["all_tested_gates_pass"] == (not any(g[k]["rejected"] for k in ("HF", "HL", "HI", "H3")))
