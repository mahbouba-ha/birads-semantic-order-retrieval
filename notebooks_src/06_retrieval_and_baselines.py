# %% [markdown]
# # 06 Retrieval and baselines
# Every secondary key competes under the same primary key (observed-field radiologist Jaccard). Modes:
# tie-resolving (primary), unrestricted semantic-visual fusion (alpha = 0.5, mandatory competitor),
# secondary-only, and the exploratory band variant. Gallery = lesions of other patients.
# %%
exec(open("_setup.py").read())
rows = pd.read_pickle(CACHE / "rows.pkl"); L = pd.read_pickle(CACHE / "lesions.pkl"); lab = np.load(CACHE / "labels.npz")
lc = np.load(CACHE / "lesion_concepts.npz"); Q = lc["Q"]; voc = list(lab["vocab"]); Yl, Ml = lab["Yl"], lab["Ml"]
E_v = np.load(CACHE / "view_embeddings.npy"); pl_v = np.load(CACHE / "view_pathology_logit_oof.npy")
lid = L.lesion_id.values; g = L.patient_id.values; y = L.y.values; n = len(L)
E = pd.DataFrame(E_v).assign(l=rows.lesion_id.values).groupby("l").mean().reindex(lid).values
pl = pd.Series(pl_v).groupby(rows.lesion_id.values).mean().reindex(lid).values
J = cr.primary_key(L, TASK, "observed_fields"); h = cr.tie_hash(lid)
incomplete = (L[[f"{F1}_recorded", f"{F2}_recorded"]].sum(axis=1) < 2).values | (L[[f"{F1}_disagree", f"{F2}_disagree"]].sum(axis=1) > 0).values | (L.n_views.values < 2)
f1_c = [i for i, c in enumerate(voc) if c.startswith(f"{F1}=")]; f2_c = [i for i, c in enumerate(voc) if c.startswith(f"{F2}=")]
rng = np.random.default_rng(20261213)
KEYS = {"random": rng.random((n, n)),
        "reader subtlety+density (non-image)": -(np.abs(L.subtlety.values[:, None] - L.subtlety.values[None, :]) + np.abs(L.breast_density.values[:, None] - L.breast_density.values[None, :])),
        "pathology classifier": cr.sim_risk(1 / (1 + np.exp(-pl))),
        "ImageNet embedding (cosine)": cr.sim_cosine(E),
        "hard predicted concepts": cr.sim_hard_jaccard(Q),
        "soft concepts (fuzzy min/max)": cr.sim_fuzzy_minmax(Q)}
# arm A: log-ratio metric learning on the frozen lesion embeddings (radiologist J of training folds only; out-of-fold)
def field_J(items, recorded):
    S = [frozenset(x) for x in items]; r = np.asarray(recorded, bool); m = len(S); Jf = np.zeros((m, m))
    for i in range(m):
        for j in range(m):
            if r[i] and r[j] and (S[i] | S[j]):
                Jf[i, j] = len(S[i] & S[j]) / len(S[i] | S[j])
    return Jf
LR = "log-ratio metric learning (frozen features)"
KEYS[LR] = cr.sim_neg_euclid(cr.logratio_metric_oof(E, J, g))
J_f1, J_f2 = field_J(L[f"{F1}_items"], L[f"{F1}_recorded"]), field_J(L[f"{F2}_items"], L[f"{F2}_recorded"])
NOT_RUN = {"radiomics": "needs the ROI mask at crop resolution and pyradiomics; not in this version",
           "Mammo-CLIP embedding": "weights and licence not checked; needs its own preprocessing, so pixels must be streamed again"}
# cross-fitted keys: concepts of one field only (independent per-concept heads => the other field's labels never used)
# "f1->f2": a key built from field-1 concepts only, scored on field-2 labels (and the reverse)
XF = {"soft concepts (fuzzy min/max)": {"f1->f2": cr.sim_fuzzy_minmax(Q[:, f1_c]), "f2->f1": cr.sim_fuzzy_minmax(Q[:, f2_c])},
      "hard predicted concepts": {"f1->f2": cr.sim_hard_jaccard(Q[:, f1_c]), "f2->f1": cr.sim_hard_jaccard(Q[:, f2_c])},
      LR: {"f1->f2": cr.sim_neg_euclid(cr.logratio_metric_oof(E, J_f1, g)), "f2->f1": cr.sim_neg_euclid(cr.logratio_metric_oof(E, J_f2, g))}}
fs = {F1: [frozenset(s) for s in L[f"{F1}_items"]], F2: [frozenset(s) for s in L[f"{F2}_items"]]}
recs, perq, pqm = [], [], []
MODES = {"tie_resolving": ("tie_resolving", None), "fusion a=0.25": ("fusion", 0.25), "fusion a=0.5": ("fusion", 0.5),
         "fusion a=0.75": ("fusion", 0.75), "secondary_only": ("secondary_only", None), "band w=0.25": ("band", None)}
for name, S in KEYS.items():
    # cross-fitted concordance: secondary-only ranking with one field's concepts, scored on the other field (mode-independent)
    Sm = XF.get(name, {}).get("f1->f2", S); Ss = XF.get(name, {}).get("f2->f1", S); conc_m, conc_s = [], []
    for q in range(n):
        gal = cr.gallery_index(g, q)
        conc_m.append(cr.concordance_at_k(gal[cr.rank(J[q, gal] * 0, Sm[q, gal], h[gal], "secondary_only")], fs[F2], q))
        conc_s.append(cr.concordance_at_k(gal[cr.rank(J[q, gal] * 0, Ss[q, gal], h[gal], "secondary_only")], fs[F1], q))
    wt = cr.within_tie_auc(J, S, y, g)
    for label, (mode, a) in MODES.items():
        rev = 0
        for q in range(n):
            gal = cr.gallery_index(g, q); m_q = ("band" if incomplete[q] else "tie_resolving") if mode == "band" else mode
            o = cr.rank(J[q, gal], S[q, gal], h[gal], m_q, alpha=(a if a is not None else 0.5))
            rev += cr.reversals(J[q, gal][o]); og = gal[o]
            rel = (y[og] == y[q]).astype(int); prec = np.cumsum(rel) / np.arange(1, len(rel) + 1)
            pqm.append({"secondary_key": name, "mode": label, "query": q, "patient": g[q], "mean_J@10": float(J[q, og[:10]].mean()),
                        "pathology_P@10": float(rel[:10].mean()), "pathology_AP": float((prec * rel).sum() / max(rel.sum(), 1))})
        d = pd.DataFrame([r for r in pqm if r["secondary_key"] == name and r["mode"] == label])
        recs.append({"secondary_key": name, "mode": label, "reversals_vs_primary": rev,
                     "within_tie_auc_mean": (wt.auc.mean() if len(wt) else np.nan) if mode == "tie_resolving" else np.nan,
                     "eligible_queries": len(wt), "mean_J@10": d["mean_J@10"].mean(), "pathology_P@10": d["pathology_P@10"].mean(),
                     "pathology_mAP_hash_ties": d["pathology_AP"].mean(),
                     f"crossfit_{F2}_conc@10": np.nanmean(conc_m), f"crossfit_{F1}_conc@10": np.nanmean(conc_s)})
    if len(wt):
        perq.append(wt.assign(secondary_key=name, patient=g[wt["query"].values]))
PQM = pd.DataFrame(pqm); PQM["banner"] = BANNER; PQM.to_csv(OUT / "06_per_query_by_mode.csv", index=False)
R = pd.DataFrame(recs); R["banner"] = BANNER; R.to_csv(OUT / "06_retrieval_table.csv", index=False)
pd.concat(perq).to_csv(OUT / "06_within_tie_per_query.csv", index=False)
ts = cr.tie_stats(J, g, 10); ts.to_csv(OUT / "06_tie_stats.csv", index=False)
json.dump({"not_run_in_pilot": NOT_RUN, "boundary_tie_share_top10": float(ts.boundary_tie.mean()),
           "mean_slots_by_secondary_top10": float(ts.slots_by_secondary.mean()), "banner": BANNER}, open(OUT / "06_summary.json", "w"), indent=1)
# cross-view same-lesion retrieval (view level): CC queries vs MLO gallery
vn = rows.view.values; vl = rows.lesion_id.values; vp = rows.patient_id.values
oof = np.load(CACHE / "view_concept_logits_oof.npy"); Pv = 1 / (1 + np.exp(-oof)); pv = 1 / (1 + np.exp(-pl_v))
cc, ml = np.where(vn == "CC")[0], np.where(vn == "MLO")[0]; cv = []
for name, Sv in (("ImageNet embedding (cosine)", cr.sim_cosine(E_v)), ("soft concepts (fuzzy min/max)", cr.sim_fuzzy_minmax(Pv)),
                 ("hard predicted concepts", cr.sim_hard_jaccard(Pv)), ("pathology classifier", cr.sim_risk(pv)), ("random", rng.random((len(vn), len(vn))))):
    res = cr.cross_view_recall(Sv[np.ix_(cc, ml)], vl, vp, vn, K=10)
    cv.append({"representation": name, "queries": len(res), "recall@10": res["hit@K"].mean(), "mrr": res.rr.mean()})
CV = pd.DataFrame(cv); CV["banner"] = BANNER; CV.to_csv(OUT / "06_cross_view_recall.csv", index=False)
print(R.round(3).to_string(index=False)); print(CV.round(3).to_string(index=False))
