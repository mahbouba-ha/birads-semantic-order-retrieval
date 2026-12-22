"""E2: lesion-level morphology patterns with Firth-type estimates, patient
bootstrap, BH-FDR on training, and frozen replication on test patients."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pandas as pd
from itertools import product
from scipy.stats import norm
from common import load_lesions, FIELDS, RESULTS, patient_bootstrap_indices

B = 2000
MIN_SUPPORT = 10  # lesions in training


def counts(mask, y):
    a = int((mask & (y == 1)).sum()); b = int((mask & (y == 0)).sum())
    c = int((~mask & (y == 1)).sum()); d = int((~mask & (y == 0)).sum())
    return a, b, c, d


def firth_logor(a, b, c, d):
    # For one binary covariate, Firth's penalised estimate equals the
    # Haldane-Anscombe corrected log odds ratio.
    return np.log((a + .5) * (d + .5) / ((b + .5) * (c + .5)))


def stats(mask, y):
    a, b, c, d = counts(mask, y)
    n = a + b; N = a + b + c + d
    p = (a + c) / N
    conf = a / n if n else np.nan
    rd = conf - (c / (c + d) if c + d else np.nan)
    return dict(n=n, mal=a, conf=conf, lift=conf / p, rd=rd, logor=firth_logor(a, b, c, d), prev=p)


def boot(mask, y, pats, seed):
    est = []
    for idx in patient_bootstrap_indices(pats, B, seed):
        a, b, c, d = counts(mask[idx], y[idx])
        est.append(firth_logor(a, b, c, d))
    return np.array(est)


def has(df, f, it):
    return df[f + '_items'].apply(lambda s: it in s).values


def run(task, exclude_bwc=False):
    tr, te = load_lesions(task, 'union')
    if exclude_bwc:
        tr, te = tr[tr.bwc == 0].reset_index(drop=True), te[te.bwc == 0].reset_index(drop=True)
    ytr, yte = tr['y'].values, te['y'].values
    f1, f2 = FIELDS[task]
    items = {f: sorted({it for s in tr[f + '_items'] for it in s}) for f in (f1, f2)}
    cands = [((f, it),) for f in (f1, f2) for it in items[f]]
    cands += [((f1, a), (f2, b)) for a, b in product(items[f1], items[f2])]
    rows = []
    for k, cand in enumerate(cands):
        m_tr = np.logical_and.reduce([has(tr, f, it) for f, it in cand])
        if m_tr.sum() < MIN_SUPPORT:
            continue
        m_te = np.logical_and.reduce([has(te, f, it) for f, it in cand])
        s_tr, s_te = stats(m_tr, ytr), stats(m_te, yte)
        bt = boot(m_tr, ytr, tr['patient_id'].values, seed=k)
        se = bt.std(ddof=1)
        pval = 2 * norm.sf(abs(s_tr['logor']) / se) if se > 0 else np.nan
        bte = boot(m_te, yte, te['patient_id'].values, seed=10_000 + k) if m_te.sum() else np.array([np.nan])
        if m_te.sum() == 0:  # pattern absent from test: no estimate
            s_te = dict(n=0, mal=0, conf=np.nan, lift=np.nan, rd=np.nan, logor=np.nan, prev=np.nan)
        rows.append(dict(
            task=task, pattern=' & '.join(f"{f.split('_')[-1]}={it}" for f, it in cand), order=len(cand),
            train_n=s_tr['n'], train_mal=s_tr['mal'], train_conf=s_tr['conf'], train_lift=s_tr['lift'],
            train_rd=s_tr['rd'], train_or=np.exp(s_tr['logor']),
            train_or_lo=np.exp(np.percentile(bt, 2.5)), train_or_hi=np.exp(np.percentile(bt, 97.5)),
            p=pval, test_n=s_te['n'], test_mal=s_te['mal'], test_conf=s_te['conf'], test_lift=s_te['lift'],
            test_rd=s_te['rd'], test_or=np.exp(s_te['logor']),
            test_or_lo=np.exp(np.nanpercentile(bte, 2.5)), test_or_hi=np.exp(np.nanpercentile(bte, 97.5))))
    R = pd.DataFrame(rows)
    # Benjamini-Hochberg over all retained candidates of this task
    m = len(R); order = np.argsort(R['p'].values)
    q = np.empty(m); prev = 1.0
    for rank, i in reversed(list(enumerate(order, start=1))):
        prev = min(prev, R['p'].values[i] * m / rank); q[i] = prev
    R['q'] = q
    R['significant_train'] = R['q'] < 0.05
    same_dir = np.sign(np.log(R['test_or'])) == np.sign(np.log(R['train_or']))
    excl = ((R['test_or_lo'] > 1) | (R['test_or_hi'] < 1))
    R['replicated_test'] = R['significant_train'] & same_dir & excl
    return R.sort_values(['order', 'q']), float(ytr.mean()), float(yte.mean())


if __name__ == '__main__':
    out = []
    for task in ('mass', 'calc'):
        R, ptr, pte = run(task)
        out.append(R)
        print(f'== {task}: prevalence train {ptr:.4f} test {pte:.4f}; candidates {len(R)}, '
              f'significant {int(R.significant_train.sum())}, replicated {int(R.replicated_test.sum())}')
        cols = ['pattern', 'train_n', 'train_mal', 'train_conf', 'train_lift', 'train_or', 'train_or_lo', 'train_or_hi',
                'q', 'test_n', 'test_mal', 'test_conf', 'test_lift', 'test_or', 'test_or_lo', 'test_or_hi', 'replicated_test']
        print(R[cols].round(3).to_string(index=False))
        Rb, _, _ = run(task, exclude_bwc=True)
        print(f'   sensitivity without BENIGN_WITHOUT_CALLBACK: significant {int(Rb.significant_train.sum())}, '
              f'replicated {int(Rb.replicated_test.sum())} of {len(Rb)}')
        Rb.to_csv(os.path.join(RESULTS, f'T3_patterns_{task}_noBWC.csv'), index=False)
    pd.concat(out).to_csv(os.path.join(RESULTS, 'T3_patterns.csv'), index=False)
