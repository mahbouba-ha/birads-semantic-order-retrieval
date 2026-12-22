# Staged execution, gates and the verified crop/mask manifest (package 1.3.0)

Nothing here changes the frozen protocol (1.1.0). The stages decide **when** images are streamed, and the gates are
engineering checks. The only scientific criterion used, at gate 3, is the protocol's own pilot stop rule.

**452 or 462?** The protocol's scientific pilot is the 452 mass-training views of 240 patients. Stage 3 streams 462
views because the bank also holds the 10 calcification-training views of stage 1. Those are engineering integrity
samples (they test calcification crops, masks and preprocessing early). They never enter the pilot cohort: notebook
02b keeps only the 452 pilot views and asserts the count, and `stages.view_roles()` labels each view's role.
The MD5 gate requires that no object failed its MD5 check; it reports the share of objects for which the store gave
an MD5 (S3 multipart ETags give none).

## Stages

Views come from `src/stages.py` (seed 20261214). Stages are nested, so no view is streamed twice. Transfer figures are
IDC's own series sizes (`results/idc_mapping/stage_plan.csv`), not measurements.

| Stage | Views (cumulative) | Selection | New download | Cumulative |
| --- | --- | --- | --- | --- |
| 0 connectivity | 4 | one malignant pilot mass lesion and one benign training calcification lesion, both views | 85.1 MB | 85.1 MB |
| 1 image integrity | 20 | 10 two-view training lesions: mass (pilot patients) and calcification, each with 2 benign, 1 benign without callback and 2 malignant; plus the full mammogram of each CC view | 295.4 MB + 287.7 MB of full mammograms | 668.2 MB |
| 2 technical pilot | 100 | stage 1 + 80 more pilot mass views | 1,389.0 MB | 2,057.2 MB |
| 3 scientific pilot | 462 | all 452 pilot views + the 10 stage-1 calcification views | 6,186.2 MB | 8,243.4 MB |
| 4 full extraction | 3,568 | every CSV row, test partitions included | 52,925.0 MB | 61,168.4 MB |

Stages 0 to 3 use training-partition views only. Stage 4 streams the test partitions, but nothing is computed on
them beyond integrity until the confirmatory step.

## Gates (written to `<bank>/stage_gates.json`)

Every stage checks the following:

- every view of the stage was attempted, and none waits for a retry;
- each view has exactly one crop and one mask by pixel content. From stage 2, at most 2% of views may fail this, and
  those that fail are listed;
- every object's MD5 matches the store's;
- SeriesInstanceUID, StudyInstanceUID and the patient, side, view and abnormality encoded in the DICOM PatientID
  match the CSV;
- SOPInstanceUIDs are unique, and no object has an unknown pixel class;
- every crop is smaller than its mask;
- every encoder's embeddings exist, are finite, and vary across views.

On top of these, each stage adds its own checks:

| Stage | Additional checks |
| --- | --- |
| 1 | the crop of every CC view is located in its full mammogram (normalised cross-correlation ≥ 0.8 after refinement at full resolution; match centre inside the ROI mask's box grown by half a crop; not mirrored), and **your visual review of the gallery** (`VISUAL_REVIEW_CONFIRMED = True`) |
| 2 | a deliberate interruption half way, then a resume from disk: no duplicate views, all views completed. The resource log is present |
| 3 | the protocol's pilot stop rule did not fire (median concept AUROC ≥ 0.60, primary encoder, from `07_pilot_stop_rule.json`) |

A stage refuses to start until the previous gate has passed. `OVERRIDE_REASON` lets you start it anyway, and the
override and its reason are logged in `stage_gates.json`.

## Verified crop/mask manifest

`<bank>/verified_pairs.parquet` is written at the first pass that identifies a view's crop and mask by pixel content.
It records the object keys, MD5s, byte sizes and SOPInstanceUIDs of both objects, the mask's size and lesion box, and
the time of verification. The first verification of a view is never overwritten.

Later passes that need the raw crop again (Mammo-CLIP, another resolution or windowing) use `scripts/12_add_encoder.py`.
It fetches only the verified crop object, and requires the object's MD5 and SOPInstanceUID to equal the manifest's. It
reports the bytes actually downloaded beside the bytes a full pass would have needed.

What this saves can be estimated from the IDC index. In the 104 rows where crop and mask sit in separate single-object
series, the smaller object has a median of 0.31 MB and the larger a median of 13.1 MB, so the larger object is 97% of
a row's bytes. The saving is measured, not assumed, on the first crop-only pass.

The first pass must still read both objects, because the frozen protocol decides crop and mask from pixel content.
Encoders that use the protocol's 224-pixel input (ResNet-18, ResNet-50, DINOv2) can be added from the bank's stored
crops with no download at all.

## What to do at each stage

1. **Stage 0.** Read the gate. If the IDC read or decoding fails, nothing else is worth running.
2. **Stage 1.** Open the gallery (4 pages of 5 views). For each view, check four things:
   - the crop and the mask show the same lesion;
   - the orange mask box sits on the lesion in the full mammogram, and the cyan box (where the crop was found) overlaps it;
   - nothing looks inverted;
   - the 224 model input still shows the lesion, and for calcifications, the calcifications.

   Read the preprocessing audit table under the gallery. If all is right, set `VISUAL_REVIEW_CONFIRMED = True` and run
   the gate cell.
3. **Stage 2.** Read the resource figures and the projection for stages 3 and 4. The projection is measured seconds per
   view times views.
4. **Stage 3.** Run the methodology. The gate reads the primary encoder's stop rule. If the rule fires, the protocol
   says to stop and analyse the failure mechanism (notebook 07) before any full-scale run. Results from ResNet-50 and
   DINOv2 are exploratory and enter no gate.
5. **Stage 4.** Only after gate 3.
