"""E0/E1: data audit, reproduction of row-level numbers, lesion reconstruction."""
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pandas as pd
from common import (load_rows, add_items, to_lesions, FIELDS, RESULTS, LESION_KEY)

os.makedirs(RESULTS, exist_ok=True)
out = {}

# ---------- 1. row-level characterisation and patient overlap ----------
tab = []
pats = {}
for task in ('mass', 'calc'):
    for split in ('train', 'test'):
        d = load_rows(task, split)
        pats[(task, split)] = set(d['patient_id'])
        tab.append(dict(task=task, split=split, rows=len(d), patients=d['patient_id'].nunique(),
                        malignant=int(d['y'].sum()), nonmalignant=int((1 - d['y']).sum()),
                        bwc=int(d['bwc'].sum()), malignant_pct=round(100 * d['y'].mean(), 2)))
t1 = pd.DataFrame(tab)
t1.to_csv(os.path.join(RESULTS, 'T1a_rows.csv'), index=False)
print(t1.to_string(index=False))

ov = {
    'mass_train_vs_mass_test': len(pats[('mass', 'train')] & pats[('mass', 'test')]),
    'calc_train_vs_calc_test': len(pats[('calc', 'train')] & pats[('calc', 'test')]),
    'combined_train_vs_combined_test': len((pats[('mass', 'train')] | pats[('calc', 'train')]) &
                                           (pats[('mass', 'test')] | pats[('calc', 'test')])),
    'mass_train_vs_calc_test': len(pats[('mass', 'train')] & pats[('calc', 'test')]),
    'calc_train_vs_mass_test': len(pats[('calc', 'train')] & pats[('mass', 'test')]),
    'mass_any_vs_calc_any': len((pats[('mass', 'train')] | pats[('mass', 'test')]) &
                                (pats[('calc', 'train')] | pats[('calc', 'test')])),
}
print('patient overlap', ov)
out['patient_overlap'] = ov

# ---------- 2. reproduce row-level pattern counts (multi-hot) ----------
def has(d, f, it):
    return d[f + '_items'].apply(lambda s: it in s)

patterns = {
    'mass': [('Spiculated', [('mass_margins', 'SPICULATED')]),
             ('Irregular', [('mass_shape', 'IRREGULAR')]),
             ('Irregular + spiculated', [('mass_shape', 'IRREGULAR'), ('mass_margins', 'SPICULATED')]),
             ('Ill-defined', [('mass_margins', 'ILL_DEFINED')]),
             ('Circumscribed', [('mass_margins', 'CIRCUMSCRIBED')]),
             ('Oval', [('mass_shape', 'OVAL')]),
             ('Obscured', [('mass_margins', 'OBSCURED')])],
    'calc': [('Fine linear branching', [('calc_type', 'FINE_LINEAR_BRANCHING')]),
             ('Linear distribution', [('calc_distribution', 'LINEAR')]),
             ('Pleomorphic', [('calc_type', 'PLEOMORPHIC')]),
             ('Clustered', [('calc_distribution', 'CLUSTERED')]),
             ('Pleomorphic + clustered', [('calc_type', 'PLEOMORPHIC'), ('calc_distribution', 'CLUSTERED')]),
             ('Lucent center', [('calc_type', 'LUCENT_CENTER')]),
             ('Vascular', [('calc_type', 'VASCULAR')])],
}
rep = []
for task in ('mass', 'calc'):
    tr = add_items(load_rows(task, 'train'), task)
    te = add_items(load_rows(task, 'test'), task)
    for name, conds in patterns[task]:
        m_tr = np.logical_and.reduce([has(tr, f, it) for f, it in conds])
        m_te = np.logical_and.reduce([has(te, f, it) for f, it in conds])
        rep.append(dict(task=task, pattern=name,
                        train_mal=int(tr.loc[m_tr, 'y'].sum()), train_n=int(m_tr.sum()),
                        test_mal=int(te.loc[m_te, 'y'].sum()), test_n=int(m_te.sum())))
rep = pd.DataFrame(rep)
rep.to_csv(os.path.join(RESULTS, 'T_reproduction_rows.csv'), index=False)
print(rep.to_string(index=False))

# ---------- 3. lesion reconstruction diagnostics ----------
recon = []
for task in ('mass', 'calc'):
    for split in ('train', 'test'):
        d = load_rows(task, split)
        L = to_lesions(d, task, 'union')
        dup_view = d.groupby(LESION_KEY + ['image_view']).size()
        recon.append(dict(
            task=task, split=split, rows=len(d), lesions=len(L), patients=L['patient_id'].nunique(),
            lesions_1_view=int((L['n_views'] == 1).sum()), lesions_2_views=int((L['n_views'] == 2).sum()),
            lesions_3plus_rows=int((L['n_views'] >= 3).sum()),
            same_view_repeated=int((dup_view > 1).sum()),
            pathology_conflict=int(L['y_conflict'].sum()),
            assessment_conflict=int(L['assessment_conflict'].sum()),
            disagree_field1=int(L[FIELDS[task][0] + '_disagree'].sum()),
            disagree_field2=int(L[FIELDS[task][1] + '_disagree'].sum()),
            malignant=int(L['y'].sum()), malignant_pct=round(100 * L['y'].mean(), 2),
            bwc=int(L['bwc'].sum()),
            missing_field1=int(L[FIELDS[task][0] + '_missing'].sum()),
            missing_field2=int(L[FIELDS[task][1] + '_missing'].sum())))
recon = pd.DataFrame(recon)
recon.to_csv(os.path.join(RESULTS, 'T1b_lesions.csv'), index=False)
print(recon.T.to_string())

# view composition
for task in ('mass', 'calc'):
    L = to_lesions(load_rows(task, 'train'), task, 'union')
    print(task, 'train views', L['views'].value_counts().to_dict())

json.dump(out, open(os.path.join(RESULTS, 'audit.json'), 'w'), indent=1)
