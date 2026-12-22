# %% [markdown]
# # 03 Lesion-level dataset
# View-level labels and field masks (missing field = no training signal), lesion-level union labels, view counts,
# concept-wise sample counts. Only views with a mapped crop enter the image dataset.
# %%
exec(open("_setup.py").read())
rows = select_rows()
crops = np.load(CACHE / "crops_224.npz", allow_pickle=True)
rows = rows[rows.view_id.isin(set(crops["view_id"]))].set_index("view_id").loc[crops["view_id"]].reset_index()
L = cr.lesion_table(rows, TASK).reset_index(drop=True)
voc = cr.vocabulary(cr.load_rows(CSV_DIR, TASK, "train"), TASK)   # vocabulary from the training partition
Yv, Mv = cr.view_label_matrix(rows, TASK, voc); Yl, Ml = cr.lesion_label_matrix(L, TASK, voc)
rows.to_pickle(CACHE / "rows.pkl"); L.to_pickle(CACHE / "lesions.pkl")
np.savez(CACHE / "labels.npz", Yv=Yv, Mv=Mv, Yl=Yl, Ml=Ml, vocab=np.array(voc))
counts = pd.DataFrame({"concept": voc, "lesion_positives": Yl.sum(0).astype(int), "lesions_recorded": Ml.sum(0).astype(int),
                       "lesions_missing_field": (1 - Ml).sum(0).astype(int), "view_positives": Yv.sum(0).astype(int),
                       "views_recorded": Mv.sum(0).astype(int)})
counts["reportable"] = counts.lesion_positives >= CFG["concept_model"]["min_positive_lesions_for_reporting"]
counts.to_csv(OUT / "03_concept_counts.csv", index=False)
info = {"task": TASK, "cohort": COHORT, "lesions": len(L), "views": len(rows), "patients": int(L.patient_id.nunique()), "malignant": int(L.y.sum()),
        "two_view_lesions": int((L.n_views == 2).sum()), "bwc": int(L.bwc.sum()), "banner": BANNER}
json.dump(info, open(OUT / "03_summary.json", "w"), indent=1); print(info); print(counts.to_string(index=False))
