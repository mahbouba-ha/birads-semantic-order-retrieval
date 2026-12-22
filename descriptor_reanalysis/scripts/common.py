"""Shared loading and encoding for the CBIS-DDSM descriptor analyses.

Every analysis script imports from here so that all numbers share one
definition of rows, lesions, outcome and descriptor items.
"""
import os
import numpy as np
import pandas as pd

DATA = os.environ.get('CBIS_DATA', os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data'))
RESULTS = os.environ.get('CBIS_RESULTS', os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results'))
os.makedirs(RESULTS, exist_ok=True)

FILES = {
    ('mass', 'train'): 'mass_case_description_train_set.csv',
    ('mass', 'test'): 'mass_case_description_test_set.csv',
    ('calc', 'train'): 'calc_case_description_train_set.csv',
    ('calc', 'test'): 'calc_case_description_test_set.csv',
}
# primary morphological fields per task
FIELDS = {'mass': ['mass_shape', 'mass_margins'],
          'calc': ['calc_type', 'calc_distribution']}
# spelling variants in the source files that denote the same descriptor
SYNONYMS = {'LUCENT_CENTERED': 'LUCENT_CENTER'}


def load_rows(task, split):
    d = pd.read_csv(os.path.join(DATA, FILES[(task, split)]))
    d.columns = [c.strip().lower().replace(' ', '_') for c in d.columns]
    d = d.rename(columns={'left_or_right_breast': 'side'})
    d['task'], d['split'] = task, split
    d['y'] = (d['pathology'] == 'MALIGNANT').astype(int)
    d['bwc'] = (d['pathology'] == 'BENIGN_WITHOUT_CALLBACK').astype(int)
    return d


def items_of(value):
    """Split a compound descriptor into its components (multi-label)."""
    if pd.isna(value):
        return []
    out = []
    for part in str(value).split('-'):
        part = SYNONYMS.get(part.strip(), part.strip())
        if part and part not in out:
            out.append(part)
    return out


def add_items(d, task):
    for f in FIELDS[task]:
        d[f + '_items'] = d[f].apply(items_of)
        d[f + '_missing'] = d[f].isna().astype(int)
    return d


LESION_KEY = ['patient_id', 'side', 'abnormality_id']


def to_lesions(d, task, policy='union'):
    """Collapse image-view rows to one row per lesion.

    policy: 'union' (item present in any view), 'consensus' (present in all
    views of the lesion), 'cc' or 'mlo' (single view only; lesions lacking
    that view are dropped).
    """
    d = add_items(d.copy(), task)
    if policy in ('cc', 'mlo'):
        d = d[d['image_view'].str.lower() == policy]
    rows = []
    for key, g in d.groupby(LESION_KEY, sort=True):
        r = dict(zip(LESION_KEY, key))
        r['n_views'] = len(g)
        r['views'] = '+'.join(sorted(g['image_view']))
        r['y'] = int(g['y'].max())
        r['y_conflict'] = int(g['y'].nunique() > 1)
        r['pathology'] = '|'.join(sorted(set(g['pathology'])))
        r['bwc'] = int(g['bwc'].max())
        r['assessment'] = int(g['assessment'].max())
        r['assessment_conflict'] = int(g['assessment'].nunique() > 1)
        dens_col = 'breast_density'
        r['breast_density'] = int(g[dens_col].max())
        r['subtlety'] = int(g['subtlety'].max())
        for f in FIELDS[task]:
            sets = [set(x) for x in g[f + '_items']]
            nonempty = [s for s in sets if s]
            if policy == 'consensus':
                its = set.intersection(*nonempty) if nonempty else set()
            else:
                its = set.union(*sets) if sets else set()
            r[f + '_items'] = sorted(its)
            r[f + '_missing'] = int(len(its) == 0)
            r[f + '_disagree'] = int(len({frozenset(s) for s in sets}) > 1)
        rows.append(r)
    out = pd.DataFrame(rows)
    out['task'] = task
    return out


def harmonise_density(d):
    if 'breast_density' not in d.columns and 'breast_density' not in d:
        pass
    return d


def load_all_rows(task):
    tr = load_rows(task, 'train')
    te = load_rows(task, 'test')
    for d in (tr, te):
        if 'breast_density' not in d.columns:
            d.rename(columns={'breast_density': 'breast_density'}, inplace=True)
    return tr, te


def load_lesions(task, policy='union'):
    tr, te = load_all_rows(task)
    return to_lesions(tr, task, policy), to_lesions(te, task, policy)


def vocabulary(df, task, min_count=1):
    vocab = []
    for f in FIELDS[task]:
        counts = {}
        for its in df[f + '_items']:
            for it in its:
                counts[(f, it)] = counts.get((f, it), 0) + 1
        vocab += sorted(k for k, v in counts.items() if v >= min_count)
    return vocab


def item_matrix(df, task, vocab, add_missing=False):
    """Binary matrix of descriptor items (columns 'field=ITEM')."""
    X = np.zeros((len(df), len(vocab)), dtype=np.int8)
    idx = {k: j for j, k in enumerate(vocab)}
    for i, row in enumerate(df.itertuples(index=False)):
        rd = row._asdict()
        for f in FIELDS[task]:
            for it in rd[f + '_items']:
                j = idx.get((f, it))
                if j is not None:
                    X[i, j] = 1
    cols = [f'{f}={it}' for f, it in vocab]
    M = pd.DataFrame(X, columns=cols, index=df.index)
    if add_missing:
        for f in FIELDS[task]:
            M[f + '=MISSING'] = df[f + '_missing'].values
    return M


def profile(df, task):
    """Exact descriptor profile string per lesion (used for tie analysis)."""
    parts = []
    for f in FIELDS[task]:
        parts.append(df[f + '_items'].apply(lambda s: '+'.join(s) if s else 'NA'))
    return parts[0] + ' | ' + parts[1]


def patient_bootstrap_indices(patients, B, seed=0):
    """Yield index arrays resampling patients with replacement."""
    rng = np.random.default_rng(seed)
    pats = np.asarray(patients)
    uniq = np.unique(pats)
    groups = {p: np.where(pats == p)[0] for p in uniq}
    for _ in range(B):
        draw = rng.choice(uniq, size=len(uniq), replace=True)
        yield np.concatenate([groups[p] for p in draw])
