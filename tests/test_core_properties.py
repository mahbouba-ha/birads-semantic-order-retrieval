"""Properties the method's claims rest on, checked on the locked implementation with small synthetic inputs.

These are software tests: their numbers are not results.
"""
import json

import numpy as np
import pytest

import cbisret as cr
import confirm as cf


def random_case(seed, n=60, levels=4):
    r = np.random.default_rng(seed)
    J = np.round(r.integers(0, levels, n) / (levels - 1), 6)     # few distinct descriptor-similarity levels -> many ties
    S = r.random(n); h = r.random(n)
    return J, S, h


@pytest.mark.parametrize("seed", range(25))
def test_lexicographic_ranking_never_reverses_the_descriptor_order(seed):
    J, S, h = random_case(seed)
    order = cf.ranked(J, S, h)
    assert cr.reversals(J[order]) == 0
    assert (np.diff(J[order]) <= 1e-12).all()


@pytest.mark.parametrize("seed", range(10))
def test_retrieval_and_evaluation_rankers_agree(seed):
    J, S, h = random_case(seed, n=200)
    assert cr.rank(J, S, h, mode="tie_resolving").tolist() == cf.ranked(J, S, h).tolist()


def test_secondary_key_only_reorders_inside_ties():
    J, S, h = random_case(3)
    a, b = cf.ranked(J, S, h), cf.ranked(J, -S, h)
    assert np.array_equal(J[a], J[b])          # same sequence of descriptor levels, whatever the secondary key


def test_constant_secondary_key_scores_one_half_inside_ties():
    J = np.array([[1.0, 1.0, 1.0, 0.5, 1.0, 1.0]]); yg = np.array([1, 0, 1, 1, 0, 0]); yq = np.array([1])
    blocks = cf.tie_blocks(J, np.array(["q"]), np.array(list("abcdef")), yq, yg)
    assert blocks[0]["eligible"]
    assert cf.within_tie(blocks, np.zeros((1, 6)))[0] == pytest.approx(0.5)
    assert cf.within_tie(blocks, yg[None, :].astype(float))[0] == pytest.approx(1.0)


def test_fuzzy_similarity_is_a_similarity():
    Q = np.random.default_rng(0).random((30, 8))
    S = cr.sim_fuzzy_minmax(Q)
    assert np.allclose(S, S.T) and np.allclose(np.diag(S), 1) and (S >= 0).all() and (S <= 1 + 1e-12).all()


def test_holm_matches_hand_computation():
    adj, rej = cf.holm([0.01, 0.04, 0.03])
    assert np.allclose(adj, [0.03, 0.06, 0.06]) and rej.tolist() == [True, False, False]


def test_patient_bootstrap_resamples_whole_patients():
    g = np.array(["a", "a", "b", "c", "c", "c"])
    for idx in cf.boot_indices(g, 50, seed=1):
        for p in "abc":
            k = (g[idx] == p).sum()
            assert k % (g == p).sum() == 0            # a patient's lesions enter together, never one by one


def test_bootstrap_matches_golden_values(root):
    """Any faster re-implementation must reproduce these numbers exactly (tests/golden/boot_mean.json)."""
    gold = json.load(open(root / "tests" / "golden" / "boot_mean.json"))
    r = np.random.default_rng(gold["data_seed"])
    v = r.random(gold["n"]); g = r.integers(0, gold["patients"], gold["n"])
    out = cf.strip(cf.boot_mean(v, g, B=gold["B"], seed=gold["boot_seed"]))
    for k in ("estimate", "lower_one_sided_95", "upper_one_sided_95", "ci95_low", "ci95_high"):
        assert out[k] == gold["values"][k], k
