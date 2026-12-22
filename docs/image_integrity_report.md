# Image integrity report

There are two levels of checks, and they are not equally complete yet.

## Level 1: metadata, every CSV row (done; real IDC index, release v25)

Source: `results/idc_mapping/idc_mapping_report.json`, `idc_row_map.csv`, `idc_ambiguities.csv`.

| Check | Rows passing | Of |
| --- | --- | --- |
| crop and mask series of the row exist in IDC's CBIS-DDSM collection | 3,568 | 3,568 |
| StudyInstanceUID in the CSV path = IDC StudyInstanceUID, for both series | 3,568 | 3,568 |
| IDC PatientID gives the same patient, breast side, view and abnormality number as the CSV | 3,568 | 3,568 |
| IDC PatientID gives the same partition (Mass/Calc, Training/Test) | 3,411 | 3,411 where present |
| both candidate series carry the same PatientID | 3,568 | 3,568 |
| exactly two DICOM objects among the candidate series | 3,568 | 3,568 |
| no series is shared with another row | 3,568 | 3,568 |

Ambiguities, all handled by design:

- **157 calcification-test rows** have an IDC PatientID like `P_00038_LEFT_CC_1.dcm`, with no partition prefix
  and a `.dcm` suffix. The patient, side, view and abnormality still match. The partition comes from the CSV, and
  the patient unit is the CSV `patient_id` as the protocol says.
- **3,464 rows** keep crop and mask in one series under one SeriesDescription, so metadata cannot say which object
  is which. Of the 104 rows with separate series, 1 has an IDC label that contradicts the CSV's role.
  Identification is therefore done from pixel content.

## Level 2: pixels and bytes, per object (code ready and tested; real run pending in Colab)

Each object is read into memory, and the loader then checks:

- its MD5 against the store's (GCS `md5Hash` or S3 ETag);
- that SeriesInstanceUID, StudyInstanceUID, patient, side, view and abnormality match the expected values;
- that SOPInstanceUIDs are unique;
- that each view yields exactly one crop and one mask by pixel content (mask: at most two values, one of them 0,
  under half the pixels on; crop: more than 16 values);
- that the crop is smaller than the mask in both dimensions;
- the ratio of crop size to the mask's lesion box;
- how often metadata contradicts the pixel decision.

The results go to `extraction_report.json` (summary), `views.parquet` and `instances.parquet` in the bank.

**Software test (synthetic objects, local stand-in for IDC; not a result about CBIS-DDSM).** File names and some
series descriptions in the fixture were deliberately misleading. Outputs are in `results/smoke_test_idc_route/`.

| Check | Outcome |
| --- | --- |
| views with exactly one crop and one mask | 452 of 452 |
| objects identified correctly by pixel content, against the fixture's known roles | 904 of 904 |
| objects whose metadata contradicted the pixels (planted) | 403, all overruled by pixel content |
| MD5 checked against the store / matching | 904 / 904 |
| series, study and patient-side-view-abnormality checks | 904 of 904 |
| SOPInstanceUIDs unique | yes |
| injected server errors (HTTP 503 on every 37th object) recovered by retry | 25 retries over the two runs, 0 views lost |
| extraction stopped after 200 views and resumed | 452 views at the end, no duplicates |
| disk cache bound (20 MB limit) | peak 20.0 MB |

## Staged software test (package 1.2.0; synthetic objects, local stand-in for IDC; not results)

Outputs are in `results/smoke_test_staged/`. The fixture included 52 MONOCHROME1 crops, a full mammogram for every
view with the crop embedded at a known place, misleading descriptions and injected server errors.

| Check | Outcome |
| --- | --- |
| Stage refuses to start while the previous gate has not passed | yes (stage 2 refused before the stage-1 review) |
| Gates 0, 1 (after review), 2 and 3 (after the methodology) | all passed; gate 1 failed until the visual review was confirmed; gate 3 failed until the stop rule was read |
| Views identified / objects with MD5 and UID checks passing | 462 of 462 / 924 of 924 |
| MONOCHROME1 objects inverted before identification | 52, all identified correctly; the gallery shows them the right way round |
| CC crops located in their full mammogram at the mask's box | 10 of 10 (8 in the stage-1 pass, 2 read in stage 0 and checked by the crop-only pass); refined correlation 1.0. Before refinement, the correlation on the 4x-downsampled grid was as low as 0.62 for the dotted calcification crops, which is why refinement at full resolution was added |
| Deliberate interruption in stage 2 | stopped after 40 views; resumed with no duplicate and all 100 views done |
| Crop-only re-streaming for Mammo-CLIP from the manifest | 462 views, 0 manifest mismatches; 39.3 MB downloaded against 277.6 MB for a full pass (86% less on these synthetic objects, whose masks are far smaller than real ones) |

## What to look at after the real pilot run

In `bank/extraction_report.json`, under `integrity` (and `stage_gates.json` for each stage's verdict):

- `views_ok` should be 452. Every other status is listed in `status_counts`; `retry` statuses are tried again on the next run.
- `objects_by_pixel_label` should show 452 crops and 452 masks, and no `unknown`.
- `objects_md5_checked_against_store` and the three `..._ok` counts should all be 904.
- `views_crop_smaller_than_mask` should be 452.
- `crop_over_mask_bbox_*_median` should be at least 1. A value below 1 would mean crops cut inside the lesion box.

Any shortfall is a finding to report before the methodology runs, not a number to tune.
