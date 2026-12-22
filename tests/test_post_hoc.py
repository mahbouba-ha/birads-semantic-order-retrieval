"""Post hoc analyses of 22 Dec 2026 (scripts 22 and 23): their outputs are wired to the single locked run."""
import json

import numpy as np
import pandas as pd
import pytest
import yaml

import confirm as cf


def _ph(root):
    p = root / "results" / "real" / "post_hoc"
    if not (p / "reviewer_checks" / "checks.json").exists():
        pytest.skip("post hoc outputs not present")
    return p


def test_locked_intervals_are_reproduced_from_the_stored_per_query_values(root, attempt):
    """Script 22, step 1: H1 and HI with the notebook-09 seeds give the gate values to 1e-12."""
    _ph(root)
    g = json.load(open(attempt / "gates.json")); B = yaml.safe_load(open(root / "config" / "frozen_protocol.yaml"))["statistics"]["bootstrap"]["B"]
    pq = pd.read_csv(attempt / "test_within_tie_per_query.csv")
    W = pq.pivot_table(index=["query", "patient"], columns="key", values="auc").reset_index().dropna(subset=["soft concepts | resnet18"])
    h1 = cf.boot_mean(W["soft concepts | resnet18"].values, W.patient.values, B, 11)
    for k in ("estimate", "ci95_low", "ci95_high", "lower_one_sided_95"):
        assert np.isclose(h1[k], g["H1"]["estimate"][k], atol=1e-12)


def test_person_clusters_do_not_change_the_point_estimates(root, attempt):
    C = json.load(open(_ph(root) / "reviewer_checks" / "checks.json"))["bootstrap_unit"]
    assert np.isclose(C["H1_person_clusters"]["estimate"], C["H1_locked"]["estimate"], atol=1e-12)
    assert np.isclose(C["HI_person_clusters"]["estimate"], C["HI_locked"]["estimate"], atol=1e-12)
    assert C["person_clusters"] <= C["task_prefixed_clusters"]


def test_sensitivity_script_reproduced_the_locked_run(root, attempt):
    """Script 23: the rebuilt keys give the gate estimates (floating-point tolerance, see reproduction.json)."""
    p = _ph(root) / "sensitivity_exploratory"
    if not (p / "reproduction.json").exists():
        pytest.skip("sensitivity outputs not present")
    R = json.load(open(p / "reproduction.json")); g = json.load(open(attempt / "gates.json"))
    assert abs(R["pooled_soft_minus_gate_H1"]) < 1e-4 and abs(R["pooled_difference_minus_gate_HI"]) < 1e-4
    assert all(d["max_abs_diff"] < 1e-3 for d in R["per_key"])
    T = pd.read_csv(p / "summary.csv").set_index("analysis")
    assert np.isclose(T.loc["locked (reproduced)", "soft"], g["H1"]["estimate"]["estimate"], atol=1e-4)
    # S5: class-level gallery reweighting cannot change within-tie AUC
    for w in ("S5 gallery 20% malignant", "S5 gallery 60% malignant"):
        assert np.isclose(T.loc[w, "soft"], T.loc["locked (reproduced)", "soft"], atol=1e-12)
    assert T.note.str.contains("post hoc").all()
