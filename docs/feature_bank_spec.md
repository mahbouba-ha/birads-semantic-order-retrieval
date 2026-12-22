# Feature bank specification (schema 1.0)

Written by `scripts/11_extract_features.py` (class `FeatureBank` in `src/featurebank.py`). One bank per subset,
for example `MyDrive/cbis_ddsm_idc/bank_pilot/`. No raw DICOM is stored. Every array row is aligned with
`view_ids.npy`.

## Files after consolidation

| File | Content | Type, shape |
| --- | --- | --- |
| `view_ids.npy` | view identifiers of the views whose crop and mask were both identified (`status == "ok"`), in array order | str, n |
| `embeddings.npy` | frozen-encoder embeddings of the preprocessed crops | float32, n x 512 |
| `crops224_f16.npy` | preprocessed crops after percentile windowing [0.5, 99.5], padding to square and bilinear resize to 224, before ImageNet normalisation (optional, `--store-crops 1`) | float16, n x 224 x 224 |
| `labels_mass.npz`, `labels_calc.npz` | `vocab` (concept names from the training partition), `Y` (view-level multi-hot descriptor labels), `M` (missingness mask: 1 if the concept's field was recorded for that view), `view_id` | float32 arrays (0/1) |
| `views.parquet` | one line per view attempted; see below | table |
| `instances.parquet` | one line per DICOM object read; see below | table |
| `manifest.json` | schema version, creation time, view counts, status counts, configuration (encoder, weights, preprocessing, identification rule, source, torch version, protocol version, subset) and SHA-256 and size of every file | JSON |
| `resource_log.csv` | one line per shard: elapsed time, views done, bytes and requests, retries, current and peak resident memory, current and peak cache size, time by stage | table |
| `extraction_runs.jsonl` | one line per extraction run (a resumed run adds a line) | JSON lines |
| `extraction_report.json` | this run, totals over all runs, integrity summary, bank size | JSON |
| `shards/part-NNNNN.*` | the incremental checkpoints (`arrays.npz`, `instances.parquet`, then `views.parquet` as the commit marker) | kept for audit |

## `views.parquet`

| Column(s) | Meaning |
| --- | --- |
| `view_id`, `lesion_id`, `patient_id`, `task`, `partition`, `side`, `view`, `abnormality_id` | identifiers from the CSV (the patient unit is the CSV `patient_id`) |
| `pathology` | CSV pathology (malignant, benign, benign without callback); never a model input |
| `status` | `ok`, a terminal identification result (`crops=a,masks=b`), or `retry: <error>` (network or MD5; tried again on resume) |
| `cand_series_uids`, `cand_crdc_series_uuids`, `crop_study_uid` | the DICOM series and IDC object prefixes read |
| `crop_sop_uid`, `mask_sop_uid` | SOPInstanceUID of the object identified as crop and as mask |
| `crop_rows`, `crop_cols`, `mask_rows`, `mask_cols`, `mask_area_px`, `mask_bbox_r0/r1/c0/c1` | geometry, from pixels |
| `chk_crop_smaller_than_mask`, `crop_over_bbox_rows/cols` | consistency of crop size with the mask's lesion box |
| `chk_all_objects`, `chk_md5_all` | every object passed the UID and identity checks; every object's MD5 matched the store's |
| `n_objects`, `list_s`, `fetch_s`, `decode_s` | objects read and time spent per stage |

## `instances.parquet`

`view_id`, `object_key`, `bytes`, `md5`, `md5_checked_against_store`, the DICOM attributes SOPInstanceUID,
SeriesInstanceUID, StudyInstanceUID, PatientID, SeriesDescription, ImageType, Rows, Columns, BitsStored,
PhotometricInterpretation, DerivationDescription, ImageLaterality, Laterality, ViewPosition. Then the pixel evidence `label`
(crop, mask or unknown), `n_unique`, `binary`, `frac_nonzero`, `rows`, `cols`, `meta_says` and `meta_conflict`,
and the checks `chk_series_uid`, `chk_study_uid` and `chk_patient_side_view_abn`.

## What the bank does and does not allow

- **Allows:** any analysis that uses the frozen ResNet-18 embedding or the 224-pixel preprocessed crop. This covers
  every gate and control of the protocol except radiomics and Mammo-CLIP. It also allows re-embedding the stored
  crops with another encoder that accepts this preprocessing, and the layer-4 fine-tuning ablation at 224 pixels.
- **Does not allow:** anything needing original resolution, another windowing, the full mammogram, or the mask at
  crop resolution (the crop's position in the full image is not recorded in CBIS-DDSM). These are covered by
  streaming the objects again, which costs network transfer but no storage.
