"""E3-E5: lesion-level classifiers under feature configurations F1-F4,
assessment ablation, missingness matrix, interaction test.

All tuning uses StratifiedGroupKFold (patients) inside the training lesions;
the test lesions are scored once.
"""
import os, sys, warnings
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import StratifiedGroupKFold, GridSearchCV
from sklearn.metrics import roc_auc_score, average_precision_score, accuracy_score, balanced_accuracy_score
from common import load_lesions, vocabulary, item_matrix, FIELDS, RESULTS, patient_bootstrap_indices

warnings.filterwarnings('ignore')
B = 2000


def onehot(series, prefix, levels):
    return pd.DataFrame({f'{prefix}={l}': (series == l).astype(int).values for l in levels})


def features(tr, te, task, config, missing_ind=False, missing_only=False):
    vocab = vocabulary(tr, task)
    parts_tr, parts_te = [], []
    if missing_only:
        cols = [f + '_missing' for f in FIELDS[task]]
        return tr[cols].reset_index(drop=True), te[cols].reset_index(drop=True)
    if config in ('F1', 'F2', 'F4'):
        parts_tr.append(item_matrix(tr, task, vocab, add_missing=missing_ind).reset_index(drop=True))
        parts_te.append(item_matrix(te, task, vocab, add_missing=missing_ind).reset_index(drop=True))
    if config in ('F2', 'F4'):
        for c in ('breast_density', 'subtlety'):
            lv = sorted(tr[c].unique())
            parts_tr.append(onehot(tr[c], c, lv)); parts_te.append(onehot(te[c], c, lv))
    if config in ('F3', 'F4'):
        lv = sorted(tr['assessment'].unique())
        parts_tr.append(onehot(tr['assessment'], 'assessment', lv)); parts_te.append(onehot(te['assessment'], 'assessment', lv))
    return pd.concat(parts_tr, axis=1), pd.concat(parts_te, axis=1)


def fit_predict(model, Xtr, ytr, gtr, Xte):
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=0)
    if model == 'LR':
        est, grid = LogisticRegression(max_iter=5000), {'C': [0.01, 0.1, 1, 10]}
    elif model == 'Tree':
        est, grid = DecisionTreeClassifier(random_state=0), {'max_depth': [2, 3, 4, 6], 'min_samples_leaf': [5, 20]}
    elif model == 'GBM':
        est, grid = HistGradientBoostingClassifier(random_state=0), {'max_depth': [2, 3], 'learning_rate': [0.05, 0.1], 'max_iter': [100, 200]}
    elif model == 'Majority':
        return np.full(len(Xte), ytr.mean())
    gs = GridSearchCV(est, grid, cv=cv, scoring='roc_auc')
    gs.fit(Xtr, ytr, groups=gtr)
    return gs.best_estimator_.predict_proba(Xte)[:, 1]


def auc_ci(y, p, pats):
    pts = []
    for idx in patient_bootstrap_indices(pats, B, seed=7):
        if len(np.unique(y[idx])) == 2:
            pts.append(roc_auc_score(y[idx], p[idx]))
    return np.percentile(pts, [2.5, 97.5])


def paired_delta(y, p1, p2, pats):
    d0 = roc_auc_score(y, p2) - roc_auc_score(y, p1)
    pts = []
    for idx in patient_bootstrap_indices(pats, B, seed=11):
        if len(np.unique(y[idx])) == 2:
            pts.append(roc_auc_score(y[idx], p2[idx]) - roc_auc_score(y[idx], p1[idx]))
    lo, hi = np.percentile(pts, [2.5, 97.5])
    return d0, lo, hi


def evaluate(y, p, pats):
    lo, hi = auc_ci(y, p, pats) if len(np.unique(p)) > 1 else (np.nan, np.nan)
    yhat = (p >= 0.5).astype(int)
    return dict(AUROC=roc_auc_score(y, p) if len(np.unique(p)) > 1 else 0.5, ci_lo=lo, ci_hi=hi,
                PR_AUC=average_precision_score(y, p), acc=accuracy_score(y, yhat),
                bal_acc=balanced_accuracy_score(y, yhat))


def main():
    rows, deltas, miss_rows = [], [], []
    for task in ('mass', 'calc'):
        tr, te = load_lesions(task, 'union')
        ytr, yte = tr['y'].values, te['y'].values
        gtr, gte = tr['patient_id'].values, te['patient_id'].values
        preds = {}
        for config in ('F1', 'F2', 'F3', 'F4'):
            Xtr, Xte = features(tr, te, task, config)
            for model in ('Majority', 'LR', 'Tree', 'GBM'):
                if model == 'Majority' and config != 'F1':
                    continue
                p = fit_predict(model, Xtr.values, ytr, gtr, Xte.values)
                preds[(config, model)] = p
                rows.append(dict(task=task, config=config, model=model, **evaluate(yte, p, gte)))
        for model in ('LR', 'Tree', 'GBM'):
            for a, b in (('F1', 'F4'), ('F3', 'F4'), ('F3', 'F1'), ('F1', 'F2')):
                d, lo, hi = paired_delta(yte, preds[(a, model)], preds[(b, model)], gte)
                deltas.append(dict(task=task, model=model, comparison=f'{b} minus {a}', dAUROC=d, ci_lo=lo, ci_hi=hi))

        # ---------- missingness matrix (LR, configuration F1) ----------
        comp_tr = (tr[[f + '_missing' for f in FIELDS[task]]].sum(1) == 0).values
        comp_te = (te[[f + '_missing' for f in FIELDS[task]]].sum(1) == 0).values
        Xtr, Xte = features(tr, te, task, 'F1')
        XtrI, XteI = features(tr, te, task, 'F1', missing_ind=True)
        XtrM, XteM = features(tr, te, task, 'F1', missing_only=True)
        p_all = fit_predict('LR', Xtr.values, ytr, gtr, Xte.values)
        p_ind = fit_predict('LR', XtrI.values, ytr, gtr, XteI.values)
        p_mis = fit_predict('LR', XtrM.values, ytr, gtr, XteM.values)
        p_cc = fit_predict('LR', Xtr.values[comp_tr], ytr[comp_tr], gtr[comp_tr], Xte.values[comp_te])
        settings = [
            ('all', 'all', 'items, missing = no item', p_all, np.ones(len(te), bool)),
            ('all', 'all', 'items + missing indicators', p_ind, np.ones(len(te), bool)),
            ('all', 'all', 'missing indicators only', p_mis, np.ones(len(te), bool)),
            ('all', 'complete', 'items, missing = no item', p_all[comp_te], comp_te),
            ('all', 'complete', 'items + missing indicators', p_ind[comp_te], comp_te),
            ('complete', 'complete', 'items', p_cc, comp_te),
            ('all', 'incomplete only', 'items, missing = no item', p_all[~comp_te], ~comp_te),
        ]
        for trp, tep, rep, p, m in settings:
            yy, gg = yte[m], gte[m]
            r = evaluate(yy, p, gg) if len(np.unique(yy)) == 2 else {}
            miss_rows.append(dict(task=task, train=trp, test=tep, representation=rep, n_test=int(m.sum()),
                                  malignant_pct=round(100 * yy.mean(), 1), **r))
        # artificial masking of the second field in 25 % of complete test lesions
        f2 = FIELDS[task][1]
        vocab = vocabulary(tr, task)
        aucs = []
        for s in range(20):
            rng = np.random.default_rng(s)
            te_m = te.copy()
            idx = np.where(comp_te)[0]
            pick = rng.choice(idx, size=int(0.25 * len(idx)), replace=False)
            te_m.loc[te_m.index[pick], f2 + '_items'] = pd.Series([[] for _ in pick], index=te_m.index[pick])
            te_m.loc[te_m.index[pick], f2 + '_missing'] = 1
            _, Xm = features(tr, te_m, task, 'F1')
            lr = LogisticRegression(max_iter=5000, C=1).fit(Xtr.values, ytr)
            aucs.append(roc_auc_score(yte, lr.predict_proba(Xm.values)[:, 1]))
        lr = LogisticRegression(max_iter=5000, C=1).fit(Xtr.values, ytr)
        miss_rows.append(dict(task=task, train='all', test='all, 25 % of complete lesions masked (20 draws)',
                              representation='items, missing = no item', n_test=len(te),
                              AUROC=float(np.mean(aucs)), ci_lo=float(np.min(aucs)), ci_hi=float(np.max(aucs)),
                              note=f'unmasked AUROC with C=1: {roc_auc_score(yte, lr.predict_proba(Xte.values)[:, 1]):.4f}; range shown is min-max over draws'))
        # missingness by outcome
        for f in FIELDS[task]:
            for nm, D in (('train', tr), ('test', te)):
                t = D.groupby(f + '_missing')['y'].agg(['size', 'mean'])
                print(task, nm, f, 'missing vs malignancy:', t.round(3).to_dict())

    R = pd.DataFrame(rows); D = pd.DataFrame(deltas); M = pd.DataFrame(miss_rows)
    R.to_csv(os.path.join(RESULTS, 'T4_classifiers.csv'), index=False)
    D.to_csv(os.path.join(RESULTS, 'T4_auroc_deltas.csv'), index=False)
    M.to_csv(os.path.join(RESULTS, 'T5_missingness.csv'), index=False)
    pd.set_option('display.width', 250)
    print(R.round(3).to_string(index=False)); print(D.round(3).to_string(index=False)); print(M.round(3).to_string(index=False))


if __name__ == '__main__':
    main()
