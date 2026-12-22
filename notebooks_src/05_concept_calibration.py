# %% [markdown]
# # 05 Concept calibration and view fusion
# Primary: mean of view logits, then Platt scaling per concept fitted separately for 1-view and 2-view lesions
# (cross-fitted by patient). Ablations: noisy-OR and max of view probabilities. Calibration is reported per view count.
# q is the estimated probability that the radiologist would record the concept. It is NOT a severity score.
# %%
exec(open("_setup.py").read())
rows = pd.read_pickle(CACHE / "rows.pkl"); L = pd.read_pickle(CACHE / "lesions.pkl"); lab = np.load(CACHE / "labels.npz")
oof = np.load(CACHE / "view_concept_logits_oof.npy"); voc = list(lab["vocab"]); Yl, Ml = lab["Yl"], lab["Ml"]
lid = L.lesion_id.values; nv = L.n_views.values; g = L.patient_id.values
Z = cr.fuse_views(oof, rows.lesion_id.values, lid, "mean_logit")
Q = cr.platt_by_view_count(Z, Yl, Ml, nv, g)
P_nor = cr.fuse_views(oof, rows.lesion_id.values, lid, "noisy_or"); P_max = cr.fuse_views(oof, rows.lesion_id.values, lid, "max")
np.savez(CACHE / "lesion_concepts.npz", Q=Q, Z=Z, P_noisy_or=P_nor, P_max=P_max)
rep = cr.concept_report(Q, Yl, Ml, voc, nv); rep["banner"] = BANNER; rep.to_csv(OUT / "05_concept_report.csv", index=False)
rows_cal = []
for name, P in (("mean_logit + Platt by view count", Q), ("noisy-OR (uncalibrated)", P_nor), ("max (uncalibrated)", P_max)):
    for k in (1, 2):
        s = (nv == k)[:, None] & (Ml == 1)
        rows_cal.append({"fusion": name, "views": k, "ece_pooled": cr.ece(P[s], Yl[s]), "mean_pred_minus_rate": float(P[s].mean() - Yl[s].mean())})
cal = pd.DataFrame(rows_cal); cal["banner"] = BANNER; cal.to_csv(OUT / "05_fusion_calibration.csv", index=False)
rep_ok = rep[rep.positives >= CFG["concept_model"]["min_positive_lesions_for_reporting"]]
summ = {"median_auroc_reportable": float(rep_ok.auroc.median()), "n_reportable": int(len(rep_ok)),
        "min_auroc_reportable": float(rep_ok.auroc.min()), "banner": BANNER}
json.dump(summ, open(OUT / "05_summary.json", "w"), indent=1)
print(rep.round(3).to_string(index=False)); print(cal.round(4).to_string(index=False)); print(summ)
