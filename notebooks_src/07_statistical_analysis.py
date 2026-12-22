# %% [markdown]
# # 07 Statistical analysis (pilot diagnostics; no gate is evaluated on the pilot)
# Patient-bootstrap intervals for within-tie AUC and paired differences; concept-leakage profile (CTL, soft-over-hard,
# residual information, directional inconsistency, concept intervention); the pilot stop rule; and, if it fires,
# the failure-mechanism analysis. Concept likelihood is not morphological severity, and no semantic validity is
# claimed without independent annotation or reader judgement.
# %%
exec(open("_setup.py").read())
L = pd.read_pickle(CACHE / "lesions.pkl"); lab = np.load(CACHE / "labels.npz"); lc = np.load(CACHE / "lesion_concepts.npz")
rows = pd.read_pickle(CACHE / "rows.pkl"); Q = lc["Q"]; Yl, Ml = lab["Yl"], lab["Ml"]; voc = list(lab["vocab"])
g = L.patient_id.values; y = L.y.values.astype(float); B = CFG["statistics"]["bootstrap"]["B"]
pq = pd.read_csv(OUT / "06_within_tie_per_query.csv")
ci = []
for k, d in pq.groupby("secondary_key"):
    est, lo, hi = cr.patient_bootstrap(d.auc.values, d.patient.values, B, 1); ci.append({"secondary_key": k, "within_tie_auc": est, "lo": lo, "hi": hi, "queries": len(d)})
CI = pd.DataFrame(ci); CI["banner"] = BANNER; CI.to_csv(OUT / "07_within_tie_auc_ci.csv", index=False)
wide = pq.pivot_table(index=["query", "patient"], columns="secondary_key", values="auc").reset_index()
soft = "soft concepts (fuzzy min/max)"; diffs = []
for ref in ["random", "ImageNet embedding (cosine)", "pathology classifier", "hard predicted concepts", "log-ratio metric learning (frozen features)"]:
    if ref in wide and soft in wide:
        dd = (wide[soft] - wide[ref]).values; est, lo, hi = cr.patient_bootstrap(dd, wide.patient.values, B, 2)
        diffs.append({"comparison": f"{soft} minus {ref}", "diff": est, "lo": lo, "hi": hi})
# order guarantee vs utility: tie-resolving minus unrestricted fusion (alpha = 0.5), same secondary key, per query
pm = pd.read_csv(OUT / "06_per_query_by_mode.csv")
for key in [soft, "ImageNet embedding (cosine)"]:
    a = pm[(pm.secondary_key == key) & (pm["mode"] == "tie_resolving")].set_index("query")
    b = pm[(pm.secondary_key == key) & (pm["mode"] == "fusion a=0.5")].set_index("query").reindex(a.index)
    for m in ["mean_J@10", "pathology_P@10", "pathology_AP"]:
        est, lo, hi = cr.patient_bootstrap((a[m] - b[m]).values, a.patient.values, B, 4)
        diffs.append({"comparison": f"{key}: tie-resolving minus fusion a=0.5, {m}", "diff": est, "lo": lo, "hi": hi})
D = pd.DataFrame(diffs); D["banner"] = BANNER; D.to_csv(OUT / "07_paired_differences.csv", index=False)
# %% leakage profile of the soft concepts (radiologist labels as C_rad; lesions with all fields recorded)
E = pd.DataFrame(np.load(CACHE / "view_embeddings.npy")).assign(l=rows.lesion_id.values).groupby("l").mean().reindex(L.lesion_id.values).values
prof = np.array(["|".join(map(str, r.astype(int))) for r in Yl])
leak = cr.leakage_report(Yl, Q, E, y, g, prof, B=B, seed=3); leak["banner"] = BANNER
# concept intervention: query concepts replaced by the radiologist's labels -> within-tie AUC change
J = cr.primary_key(L, TASK, "observed_fields"); Qint = Q.copy(); Sfull = cr.sim_fuzzy_minmax(Q)
S_int = Sfull.copy()
for q in range(len(L)):
    mn = np.minimum(Yl[q], Q).sum(1); mx = np.maximum(Yl[q], Q).sum(1); S_int[q] = np.where(mx > 0, mn / np.maximum(mx, 1e-12), 1.0)
w0 = cr.within_tie_auc(J, Sfull, y.astype(int), g); w1 = cr.within_tie_auc(J, S_int, y.astype(int), g)
leak["within_tie_auc_soft"] = float(w0.auc.mean()) if len(w0) else None
leak["within_tie_auc_after_query_intervention"] = float(w1.auc.mean()) if len(w1) else None
json.dump({k: (bool(v) if isinstance(v, (np.bool_,)) else v) for k, v in leak.items()}, open(OUT / "07_leakage_profile.json", "w"), indent=1, default=float)
# %% pilot stop rule and failure-mechanism analysis
rep = pd.read_csv(OUT / "05_concept_report.csv"); rep_ok = rep[rep.positives >= CFG["concept_model"]["min_positive_lesions_for_reporting"]]
med = float(rep_ok.auroc.median()); stop = med < 0.60
fm = {"median_concept_auroc": med, "stop_rule_fired": stop, "applies": "protocol pilot stop rule" if COHORT == "pilot" else "development summary only (the stop rule is defined on the pilot)", "banner": BANNER}
if stop or SYNTHETIC:
    from scipy.stats import spearmanr
    from sklearn.linear_model import LogisticRegression; from sklearn.model_selection import GroupKFold; from sklearn.preprocessing import StandardScaler
    from sklearn.metrics import roc_auc_score
    p = np.zeros(len(y))
    for tr, te in GroupKFold(5).split(E, y, g):
        sc = StandardScaler().fit(E[tr]); p[te] = LogisticRegression(C=0.1, max_iter=5000).fit(sc.transform(E[tr]), y[tr]).predict_proba(sc.transform(E[te]))[:, 1]
    fm.update({"auroc_vs_positives_spearman": float(spearmanr(rep_ok.positives, rep_ok.auroc).statistic) if len(rep_ok) > 2 else None,
               "embedding_pathology_oof_auroc": float(roc_auc_score(y, p)),
               "embedding_within_tie_auc": float(CI.set_index("secondary_key").loc["ImageNet embedding (cosine)", "within_tie_auc"]) if "ImageNet embedding (cosine)" in set(CI.secondary_key) else None,
               "interpretation": "low concept AUROC with low embedding pathology AUROC => encoder/crop carries little information (encoder or preprocessing); "
                                 "low concept AUROC with high embedding AUROC => head/label-noise problem; low AUROC concentrated in rare concepts => sample size"})
json.dump(fm, open(OUT / "07_pilot_stop_rule.json", "w"), indent=1, default=float)
print(CI.round(3).to_string(index=False)); print(D.round(3).to_string(index=False)); print(json.dumps(leak, indent=1, default=float)); print(fm)
