# Quick start: stage 0 on Google Colab, with almost no local storage

Nothing is downloaded to your own computer. Google Colab reads the DICOM objects from NCI Imaging Data Commons (IDC)
into its memory and keeps only a small feature bank on your Google Drive.

## What you need

- A Google account with Google Drive. Space used on Drive: under 10 MB after stage 0, about 1 GB for the whole bank
  after stage 4 (measured in the software test: about 0.26 MB per view with three encoders and the stored 224 x 224
  crops). Raw DICOM data are never stored, by default not even in the runtime (`CACHE_MAX_MB = 0`).
- The four CBIS-DDSM description CSVs, with these exact names:
  `mass_case_description_train_set.csv`, `mass_case_description_test_set.csv`,
  `calc_case_description_train_set.csv`, `calc_case_description_test_set.csv`.
- The notebook `colab/CBIS_DDSM_IDC_staged.ipynb` from the package.

## Stage 0, step by step

1. In Google Drive, create `MyDrive/cbis_ddsm_idc/csv/` and put the four CSVs in it.
2. Open https://colab.research.google.com, then **File > Upload notebook**, and choose `CBIS_DDSM_IDC_staged.ipynb`.
3. **Runtime > Change runtime type**: a CPU runtime is enough for stage 0.
4. In the settings cell, leave these values:
   `STAGE = 0`, `ENCODERS = ["resnet18"]` (the stage-0 default), `BACKEND = "auto"`, `USE_MAMMOCLIP = False`,
   `CACHE_MAX_MB = 0`.
5. **Runtime > Run all**. Allow access to Google Drive when Colab asks.
6. What should happen:
   - the setup cell installs only what Colab lacks (normally `idc-index==0.13.7`, `pydicom`, `jupytext`) and prints the
     package versions;
   - section A maps the 3,568 CSV rows to IDC series (from the idc-index package, no images) and prints the stage plan;
   - section B reads one real DICOM object from IDC and prints `"ok": true` and the backend used;
   - section D streams 4 views (about 85 MB through memory) and embeds them with ResNet-18;
   - section E shows the four real crops, masks and model inputs;
   - section G prints the stage-0 gate (`"passed": true`, or the checks that failed);
   - the "Evidence pack" cell writes `evidence_stage0.zip` to your Drive.

If section B fails, set `BACKEND = "s3"` and run all again. If that also fails, stop and send the files below.

## What to send back after stage 0

One file: `MyDrive/cbis_ddsm_idc/evidence_stage0.zip`, written by the "Evidence pack" cell. It holds:

- `images/`: for each of the 4 real views, the ROI crop, the ROI mask and the 224 x 224 model input (PNG)
- `gallery_page1.png`: the same, side by side, with identifiers, pathology and BI-RADS descriptors
- `resnet18_features.csv`: the 4 real ResNet-18 feature vectors (512 values each)
- `stage_gates.json`, `extraction_report.json`, `preprocessing_audit.csv`, `resource_log.csv`, `manifest.json`
- `environment_stage0.json`, `feasibility_auto.json`, `idc_mapping_report.json`
- `EVIDENCE_LEVEL.txt`: "REAL-IMAGE TECHNICAL VALIDATION (no effectiveness claim)"

If the notebook stops before that cell, send the text printed by the cell that stopped (or a screenshot), and
`feasibility_*.json` if it exists.

## What stage 0 shows, and what it does not

Stage 0 is **real-image technical validation**. It shows whether IDC can be read from Colab, whether the DICOM objects
decode, whether crop and mask are told apart by pixel content, and whether the identifiers match the CSVs. It says
nothing about retrieval quality. Scientific results start with the pilot at stage 3 (training data only). The test
partition is evaluated once, in section J after stage 4, and only when you set `CONFIRM_UNBLIND = True`.

## Later stages

- `STAGE = 1`: look at the gallery that section E prints, then set `VISUAL_REVIEW_CONFIRMED = True` and run section G again.
- `STAGE = 2`, then `STAGE = 3`. From stage 1 on, the default encoders are ResNet-18, ResNet-50 and DINOv2 (the HI
  baselines of protocol 1.1.0). An encoder can also be added later from the stored crops, without downloading again
  (section I).
- `STAGE = 4` (52.9 GB streamed through memory; section H projects its duration from your own stage-2 and stage-3
  measurements), then section J: `RUN_DEVELOPMENT = True` first. Read
  `results/full_idc/development/development_selection.json`. Only then decide on `CONFIRM_UNBLIND = True`.

Each stage is resumable: if Colab disconnects, run all again with the same settings and it continues where it stopped.
