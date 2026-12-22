"""Kill-test 1 (ties) and kill-test 2 (does retrieval collapse to risk matching?).

Unit: lesion (union of views). Gallery: training lesions. Queries: test lesions
(patient-disjoint by construction). Inputs: morphology only (configuration F1).
Relevance: same pathology (malignant vs non-malignant).
"""
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from common import load_lesions, vocabulary, item_matrix, profile, patient_bootstrap_indices, RESULTS

SEEDS = range(10)
KS = (1, 5, 10)


def ranks_from_scores(S, rng):
    """Order gallery by descending score, random tie-breaking."""
    noise = rng.random(S.shape)
    return np.lexsort((noise, -S), axis=-1)  # last key primary


def retrieval_metrics(S, yq, yg, seeds=SEEDS):
    """Return per-query P@k and AP averaged over tie-breaking seeds."""
    n_q = S.shape[0]
    res = {f'P@{k}': np.zeros(n_q) for k in KS}
    res['AP'] = np.zeros(n_q)
    for s in seeds:
        rng = np.random.default_rng(s)
        for i in range(n_q):
            order = np.lexsort((rng.random(S.shape[1]), -S[i]))
            rel = (yg[order] == yq[i]).astype(float)
            for k in KS:
                res[f'P@{k}'][i] += rel[:k].mean()
            hits = np.cumsum(rel)
            res['AP'][i] += (hits[rel == 1] / (np.where(rel == 1)[0] + 1)).mean() if rel.sum() else 0
    for k in res:
        res[k] /= len(seeds)
    return res


def jaccard(A, B, w=None):
    A = A.astype(float); B = B.astype(float)
    if w is None:
        w = np.ones(A.shape[1])
    inter = (A * w) @ B.T
    sa = (A * w).sum(1)[:, None]; sb = (B * w).sum(1)[None, :]
    union = sa + sb - inter
    with np.errstate(invalid='ignore', divide='ignore'):
        J = np.where(union > 0, inter / union, 1.0)
    return J


def run(task):
    tr, te = load_lesions(task, 'union')
    vocab = vocabulary(tr, task)
    Xtr = item_matrix(tr, task, vocab).values
    Xte = item_matrix(te, task, vocab).values
    ytr, yte = tr['y'].values, te['y'].values

    # ---------- kill-test 1: ties ----------
    ptr, pte = profile(tr, task), profile(te, task)
    counts = ptr.value_counts()
    exact = pte.map(counts).fillna(0).astype(int).values
    ties = dict(task=task, gallery=len(tr), queries=len(te),
                distinct_profiles_gallery=int(ptr.nunique()),
                distinct_profiles_queries=int(pte.nunique()),
                queries_profile_unseen=int((exact == 0).sum()),
                median_exact_matches=float(np.median(exact)),
                share_ge5=round(float((exact >= 5).mean()), 4),
                share_ge10=round(float((exact >= 10).mean()), 4),
                share_ge50=round(float((exact >= 50).mean()), 4))
    top_profiles = counts.head(8).to_dict()

    # ---------- similarity functions ----------
    S = {}
    rng0 = np.random.default_rng(0)
    S['B0 random'] = rng0.random((len(te), len(tr)))
    a, b = pte.to_numpy(dtype=object), ptr.to_numpy(dtype=object)
    S['B1 exact match'] = (a[:, None] == b[None, :]).astype(float)
    S['B2 Hamming'] = -(np.abs(Xte[:, None, :].astype(int) - Xtr[None, :, :].astype(int)).sum(-1)).astype(float)
    S['B3 Jaccard'] = jaccard(Xte, Xtr)
    df = Xtr.mean(0)
    idf = np.log(1 / np.clip(df, 1e-6, None))
    S['B4 IDF-weighted Jaccard'] = jaccard(Xte, Xtr, idf)
    # supervised weights: |coefficient| of L2 logistic regression on training lesions
    lr = LogisticRegression(C=1.0, max_iter=2000).fit(Xtr, ytr)
    S['B5 LR-weighted Jaccard'] = jaccard(Xte, Xtr, np.abs(lr.coef_[0]) + 1e-6)
    ptr_hat = lr.predict_proba(Xtr)[:, 1]
    pte_hat = lr.predict_proba(Xte)[:, 1]
    S['B6 risk-score similarity'] = -np.abs(pte_hat[:, None] - ptr_hat[None, :])
    # label-aware ranking: candidates whose stored pathology equals the query's
    # predicted label first, morphology ignored (demonstrates the collapse)
    pred = (pte_hat >= 0.5).astype(int)
    S['B6b predicted-label ranking'] = (ytr[None, :] == pred[:, None]).astype(float)

    rows, per_query = [], {}
    for name, M in S.items():
        r = retrieval_metrics(M, yte, ytr)
        per_query[name] = r
        rows.append(dict(task=task, method=name, **{k: round(float(v.mean()), 4) for k, v in r.items()}))
    res = pd.DataFrame(rows)

    # paired patient-bootstrap CI of mAP differences vs B3 Jaccard
    base = per_query['B3 Jaccard']['AP']
    diffs = []
    for name in S:
        d = per_query[name]['AP'] - base
        boots = [d[idx].mean() for idx in patient_bootstrap_indices(te['patient_id'].values, 2000, seed=1)]
        lo, hi = np.percentile(boots, [2.5, 97.5])
        diffs.append(dict(task=task, method=name, dmAP_vs_Jaccard=round(float(d.mean()), 4),
                          ci_lo=round(float(lo), 4), ci_hi=round(float(hi), 4)))
    return ties, top_profiles, res, pd.DataFrame(diffs), float(yte.mean())


if __name__ == '__main__':
    os.makedirs(RESULTS, exist_ok=True)
    allties, allres, alldiff, extra = [], [], [], {}
    for task in ('mass', 'calc'):
        ties, top, res, diffs, prev = run(task)
        allties.append(ties); allres.append(res); alldiff.append(diffs)
        extra[task] = {'top_gallery_profiles': top, 'test_prevalence': prev}
        print(ties); print(top); print(res.to_string(index=False)); print(diffs.to_string(index=False))
    pd.DataFrame(allties).to_csv(os.path.join(RESULTS, 'K1_ties.csv'), index=False)
    pd.concat(allres).to_csv(os.path.join(RESULTS, 'K2_retrieval.csv'), index=False)
    pd.concat(alldiff).to_csv(os.path.join(RESULTS, 'K2_retrieval_diffs.csv'), index=False)
    json.dump(extra, open(os.path.join(RESULTS, 'K_extra.json'), 'w'), indent=1)
