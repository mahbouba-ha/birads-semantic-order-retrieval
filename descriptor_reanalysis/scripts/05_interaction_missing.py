"""Interaction test (irregular x spiculated), redundancy delta, and what
calcification lesions with an unrecorded distribution look like."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
import statsmodels.api as sm
from common import load_lesions, RESULTS, patient_bootstrap_indices

tr, te = load_lesions('mass', 'union')
out = []
for nm, D in (('train', tr), ('test', te)):
    irr = D['mass_shape_items'].apply(lambda s: 'IRREGULAR' in s).astype(int).values
    spi = D['mass_margins_items'].apply(lambda s: 'SPICULATED' in s).astype(int).values
    y = D['y'].values
    X = sm.add_constant(np.column_stack([irr, spi, irr * spi]).astype(float))
    fit = sm.Logit(y, X).fit(disp=0, cov_type='cluster', cov_kwds={'groups': pd.factorize(D['patient_id'])[0]})
    b, se = fit.params[3], fit.bse[3]
    # redundancy: P(Y|irr&spi) - max(P(Y|irr), P(Y|spi))
    def delta(idx):
        yy, ii, ss = y[idx], irr[idx], spi[idx]
        return yy[(ii == 1) & (ss == 1)].mean() - max(yy[ii == 1].mean(), yy[ss == 1].mean())
    d0 = delta(np.arange(len(y)))
    bs = [delta(i) for i in patient_bootstrap_indices(D['patient_id'].values, 2000, seed=3)]
    out.append(dict(split=nm, n=len(y), interaction_logOR=b, interaction_se=se, interaction_p=fit.pvalues[3],
                    delta_pp=100 * d0, delta_lo=100 * np.percentile(bs, 2.5), delta_hi=100 * np.percentile(bs, 97.5)))
R = pd.DataFrame(out); print(R.round(4).to_string(index=False))
R.to_csv(os.path.join(RESULTS, 'T6_interaction_mass.csv'), index=False)

ctr, cte = load_lesions('calc', 'union')
for nm, D in (('train', ctr), ('test', cte)):
    miss = D['calc_distribution_missing'] == 1
    types = D.loc[miss, 'calc_type_items'].apply(lambda s: '+'.join(s) if s else 'NA').value_counts().head(8)
    print(f'calc {nm}: distribution missing in {miss.sum()} lesions; malignant {D.loc[miss, "y"].sum()}; '
          f'BWC {D.loc[miss, "bwc"].sum()}; vs recorded malignant {D.loc[~miss, "y"].mean():.3f}')
    print('   most common types when distribution missing:', types.to_dict())
