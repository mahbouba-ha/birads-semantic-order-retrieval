# %% [markdown]
# # 02 DICOM preprocessing
# Index every downloaded DICOM file, identify crop vs ROI mask from pixel content (metadata only corroborates,
# file names never decide), map each CSV row to exactly one crop and one mask, and write preprocessed 224x224 crops.
# %%
exec(open("_setup.py").read())
(CACHE / "view_embeddings_bank.npy").unlink(missing_ok=True)   # this route computes embeddings in 04
rows = select_rows()
idx = cr.index_downloads(DICOM_DIR); idx.to_csv(OUT / "02_image_index.csv", index=False)
print(idx.label.value_counts().to_string()); print("metadata conflicts with pixel content:", int(idx.meta_conflict.sum()))
# %%
mp = cr.map_rows_to_images(rows, idx); mp.to_csv(OUT / "02_row_to_image_map.csv", index=False)
summary = {"csv_rows": len(rows), "mapped_ok": int((mp.status == "ok").sum()), "unmapped": mp.loc[mp.status != "ok", "status"].value_counts().to_dict(),
           "patient_id_tag_mismatch": int((~mp.patient_id_matches_folder).sum()),
           "csv_named_crop_is_not_crop_by_content": int((mp.csv_named_crop_is_not_crop_by_content == True).sum()), "csv_named_file_not_present": int(mp.csv_named_crop_is_not_crop_by_content.isna().sum()),
           "images_unknown_class": int((idx.label == "unknown").sum()), "banner": BANNER}
truth = Path(DICOM_DIR).parent / "fixture_truth.csv"
if SYNTHETIC and truth.exists():   # software test only: check the identifier against the fixture's known roles
    t = pd.read_csv(truth); t["file"] = t.file.astype(str)
    j = t.merge(idx[["file", "label"]], on="file"); summary["fixture_identification_accuracy"] = float((j.role_truth == j.label).mean())
json.dump(summary, open(OUT / "02_summary.json", "w"), indent=1); print(json.dumps(summary, indent=1))
# %%
ok = mp[mp.status == "ok"]; imgs = []
for f in ok.crop_file:
    arr, _ = cr.read_dicom(f); imgs.append(cr.preprocess_crop(arr).astype(np.float16))
np.savez_compressed(CACHE / "crops_224.npz", view_id=ok.view_id.values, images=np.stack(imgs))
print("preprocessed crops:", len(imgs))
