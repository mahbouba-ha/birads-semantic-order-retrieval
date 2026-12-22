# %% [markdown]
# # 02b Images from the feature bank (no DICOM on disk)
# Replaces notebook 02 when CBIS_FEATURE_BANK points to a bank written by scripts/11_extract_features.py.
# Reads the bank's per-view status and integrity records, its frozen-encoder embeddings and, if stored, its
# preprocessed 224 x 224 crops. Embeddings are used as they are: notebook 04 does not recompute them.
# %%
exec(open("_setup.py").read())
BANK = Path(os.environ["CBIS_FEATURE_BANK"]); man = json.load(open(BANK / "manifest.json"))
rows = select_rows()   # pilot: the 452 mass-training views of the 240 pilot patients only (stage-1 calcification views are not part of it)
if COHORT == "pilot":   # engineering integrity samples (stage 1's calcification views) can never enter the scientific pilot
    assert len(rows) == CFG["pilot"]["n_views"] and set(rows.task) == {"mass"} and set(rows.split) == {"train"}, (len(rows), set(rows.task))
V = pd.read_parquet(BANK / "views.parquet"); I = pd.read_parquet(BANK / "instances.parquet")
V = V[V.view_id.isin(set(rows.view_id))]; I = I[I.view_id.isin(set(V.view_id))]
ENC = os.environ.get("CBIS_ENCODER", "resnet18")   # resnet18 = the protocol's primary encoder; others are exploratory
vids = np.load(BANK / "view_ids.npy"); E_all = np.load(BANK / f"embeddings__{ENC}.npy")
pos = {v: i for i, v in enumerate(vids)}; ok = [v for v in rows.view_id if v in pos and (V.loc[V.view_id == v, "status"] == "ok").any()]
E = E_all[[pos[v] for v in ok]]
crops = np.load(BANK / "crops224_f16.npy", mmap_mode="r")[[pos[v] for v in ok]] if (BANK / "crops224_f16.npy").exists() else np.zeros((len(ok), 1, 1), np.float16)
np.savez_compressed(CACHE / "crops_224.npz", view_id=np.array(ok), images=np.asarray(crops))
np.save(CACHE / "view_embeddings_bank.npy", E)
assert np.isfinite(E).all(), f"{ENC}: some pilot views have no embedding; run scripts/12_add_encoder.py first"
json.dump({"source": "feature bank", "bank": str(BANK), "bank_created_utc": man["created_utc"], "encoder_name": ENC,
           "encoder": man["config"]["encoders"].get(ENC, man.get("added_encoders", {}).get(ENC)),
           "embeddings_sha256": man["files"][f"embeddings__{ENC}.npy"]["sha256"]}, open(CACHE / "bank_encoder.json", "w"), indent=1)
# %%
V.to_csv(OUT / "02_row_to_image_map.csv", index=False); I.to_csv(OUT / "02_image_index.csv", index=False)
summary = {"csv_rows": len(rows), "views_in_bank": int(len(V)), "mapped_ok": len(ok),
           "status_counts": V.status.str.replace(r"^retry: .*", "retry", regex=True).value_counts().to_dict(),
           "objects_by_pixel_label": I.label.value_counts().to_dict(), "objects_md5_checked": int(I.md5_checked_against_store.sum()),
           "objects_series_study_patient_ok": int((I.chk_series_uid & I.chk_study_uid & I.chk_patient_side_view_abn).sum()), "objects": int(len(I)),
           "metadata_contradicts_pixels": int(I.meta_conflict.sum()), "sop_instance_uids_unique": bool(I.SOPInstanceUID.is_unique),
           "encoder": ENC, "banner": BANNER}
truth = Path(DICOM_DIR).parent / "fixture_truth.csv" if DICOM_DIR else None
if SYNTHETIC and truth is not None and truth.exists():   # software test only
    t = pd.read_csv(truth); t["fname"] = t.file.map(lambda f: Path(f).name); t["series"] = t.file.map(lambda f: Path(f).parent.name)
    I2 = I.assign(fname=I.object_key.map(lambda k: k.split("/")[-1]), series=I.SeriesInstanceUID)
    j = t.merge(I2[["series", "fname", "label"]], on=["series", "fname"]); summary["fixture_identification_accuracy"] = float((j.role_truth == j.label).mean()); summary["fixture_objects_compared"] = int(len(j))
json.dump(summary, open(OUT / "02_summary.json", "w"), indent=1, default=str); print(json.dumps(summary, indent=1, default=str))
