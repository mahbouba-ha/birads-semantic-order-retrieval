# Semantic-order-preserving concept retrieval on CBIS-DDSM: executable pipeline (package 1.4.1, protocol 1.1.2)

**No local copy of CBIS-DDSM is needed.** Route B streams the ROI-mask and cropped-image DICOM objects from NCI Imaging
Data Commons into memory and keeps only a compact feature bank, in five gated stages (4, 20, 100, 462 and 3,568 views).
Start with `docs/QUICKSTART_colab.md` and `colab/CBIS_DDSM_IDC_staged.ipynb` (Google Colab; your four CSVs on Google
Drive). Route A, downloading from TCIA, is still supported.

Evidence levels are kept apart in every output banner: synthetic software validation (`smoke_test*` runs), real-image
technical validation (extraction stages 0 to 3), experimental effectiveness (pilot, development, and the single
confirmatory evaluation on the held-out test partition), and independent clinical validation (reader study and
external cohort, not part of this package).

This package implements the frozen protocol in `config/frozen_protocol.yaml`. Every number in `results/` comes from
code in this package. Runs whose name starts with `smoke_test` use synthetic DICOM images to test the software; their
numbers are not results about CBIS-DDSM.

## What is here

| Path | Purpose |
| --- | --- |
| `config/frozen_protocol.yaml` | All thresholds, endpoints, tie handling, exclusions, gallery, aggregation, missingness, strata, pilot design |
| `src/cbisret.py` | The only library module: descriptors, DICOM identification, encoders, concept heads, calibration, retrieval, metrics |
| `scripts/00_protocol_descriptor_checks.py` | Descriptor-only checks run before any image: download list, pilot selection, eligible queries, band variant, H1 power |
| `scripts/01_download_and_verify.py` | TCIA manifest, download (ROI-and-cropped series only), integrity checks (counts, MD5, SHA-256, DICOM tags) |
| `scripts/10_idc_map.py` | Maps every CSV row to its IDC objects and checks identifiers (idc-index only, no images) |
| `src/idcload.py` | In-memory DICOM loading from IDC (GCS or S3, anonymous HTTPS), MD5 checks, bounded disk cache (off by default) |
| `src/featurebank.py`, `scripts/11_extract_features.py` | Staged, resumable, storage-bounded extraction into one bank: gates, multi-encoder single pass, preprocessing audit, resource measurement, verified crop/mask manifest |
| `src/stages.py` | Stage view selection (nested, training-only before stage 4), exact transfer sizes, gate checks and overrides |
| `src/encoders.py` | ResNet-18 (primary), ResNet-50, DINOv2 ViT-S/14, Mammo-CLIP B5 (strict-load check), with licence and provenance |
| `src/audit.py` | Photometric handling, preprocessing audit, crop-in-full-mammogram localisation, inspection gallery |
| `docs/statistical_limitations.md` | H1 power and HL precision: what the simulations show, and a recommendation (no threshold changed) |
| `src/confirm.py`, `scripts/run_confirmatory.py` | Development selection, code lock and the single confirmatory evaluation (`docs/confirmatory_evaluation.md`) |
| `notebooks_src/08_development_selection.py` | Training partition only: HF, the strongest visual baseline for HI (chosen here), power before unblinding |
| `notebooks_src/09_confirmatory_evaluation.py` | Test queries against the training gallery, once: five gates, Holm-corrected secondary family, same-backbone and baseline comparisons |
| `config/confirmatory_lock.json` | SHA-256 of every file the confirmatory evaluation depends on; notebook 09 refuses to run on any difference |
| `scripts/make_synthetic_bank.py` | Software tests only: synthetic embeddings for all 3,568 views (planted signal, or noise) |
| `scripts/12_add_encoder.py` | Adds an encoder later: from stored 224 crops (no download) or by crop-only re-streaming from the manifest |
| `scripts/13_gallery.py` | Draws the stage-1 inspection gallery from saved thumbnails |
| `notebooks_src/02b_feature_bank.py` | Replaces notebook 02 on route B: reads the bank instead of DICOM files |
| `colab/CBIS_DDSM_IDC_staged.ipynb` | Self-contained Colab notebook: settings for stage and encoders, mapping, reachability test, stage run, gallery, gate, audit and resources, methodology |
| `scripts/build_colab_notebook.py` | Rebuilds the Colab notebook from the package files |
| `scripts/make_synthetic_fixture.py`, `scripts/mock_idc_server.py` | Software tests only: synthetic DICOM series, and a local stand-in for IDC's storage API |
| `scripts/run_pipeline.py` | Builds `notebooks/*.ipynb` from `notebooks_src/` and executes 02 to 07 in order |
| `notebooks/02_dicom_preprocessing.ipynb` | Index DICOMs, identify crop vs mask by pixel content, map CSV rows, preprocess crops |
| `notebooks/03_lesion_dataset.ipynb` | View- and lesion-level labels, field masks, concept counts |
| `notebooks/04_concept_training.ipynb` | Frozen ResNet-18 embeddings, masked per-concept heads (OOF), pathology-classifier baseline |
| `notebooks/05_concept_calibration.ipynb` | Mean-logit fusion + Platt by view count; noisy-OR and max ablations; calibration by view count |
| `notebooks/06_retrieval_and_baselines.ipynb` | All secondary keys under one primary key; tie-resolving, unrestricted fusion, secondary-only and band modes |
| `notebooks/07_statistical_analysis.ipynb` | Patient-bootstrap intervals, paired differences, leakage profile, concept intervention, pilot stop rule |
| `results/protocol_descriptor_only/` | Outputs of script 00 (real descriptor data) |
| `results/smoke_test_synthetic/` | Outputs of the software test (synthetic images; `cache/` left out of the archive) |
| `docs/competitor_comparison.md` | Similarity, reranking, constraint, objective and evaluation of the competing concept-retrieval work |
| `CHANGELOG.md` | Every protocol change, with date and reason |

## Requirements

Python 3.10 or later; `pip install torch torchvision pydicom tcia_utils scikit-learn statsmodels scipy pandas pyyaml pillow nbformat nbclient jupytext ipykernel`.
A GPU is not needed for the pilot (frozen encoder). The ImageNet weights are downloaded by torchvision on first use.

## Execution, route B (IDC streaming, in stages; recommended)

1. Put the four CSVs in `MyDrive/cbis_ddsm_idc/csv/`.
2. Open `colab/CBIS_DDSM_IDC_staged.ipynb` in Google Colab, set `STAGE = 0`, and run all cells. Read the gate.
3. Set `STAGE = 1` and run again. Look at the gallery, and if crops, masks and model inputs are right, set
   `VISUAL_REVIEW_CONFIRMED = True` and run the gate cell.
4. `STAGE = 2`, then `STAGE = 3` (the methodology runs on the 452-view pilot, and gate 3 reads the protocol's pilot
   stop rule), then `STAGE = 4` only after gate 3 has passed.
5. Section J: `RUN_DEVELOPMENT = True` (training partition only), read `development_selection.json`, and only then
   `CONFIRM_UNBLIND = True` for the single confirmatory evaluation.
6. Everything lands in `MyDrive/cbis_ddsm_idc/`: `bank/` (feature bank, `verified_pairs.parquet`, `stage_gates.json`,
   `extraction_report.json`, `preprocessing_audit.csv`, `inspection/` gallery), `idc_mapping/`, `results/`.

The same from a shell, on a machine that reaches storage.googleapis.com:

```bash
python scripts/10_idc_map.py --csv-dir data/csv --out results/idc_mapping
python scripts/11_extract_features.py --bank bank --csv-dir data/csv --stage 0 --encoders resnet18,resnet50,dinov2_vits14
python scripts/11_extract_features.py --bank bank --csv-dir data/csv --stage 1 --encoders resnet18,resnet50,dinov2_vits14
python scripts/13_gallery.py --bank bank          # look, then:
python scripts/11_extract_features.py --bank bank --csv-dir data/csv --stage 1 --gate-only --visual-review-confirmed
python scripts/11_extract_features.py --bank bank --csv-dir data/csv --stage 2 --encoders resnet18,resnet50,dinov2_vits14
python scripts/11_extract_features.py --bank bank --csv-dir data/csv --stage 3 --encoders resnet18,resnet50,dinov2_vits14
python scripts/run_pipeline.py --run pilot_idc__resnet18 --csv-dir data/csv --feature-bank bank --encoder resnet18
python scripts/11_extract_features.py --bank bank --csv-dir data/csv --stage 3 --gate-only --stop-rule-json results/pilot_idc__resnet18/07_pilot_stop_rule.json
python scripts/11_extract_features.py --bank bank --csv-dir data/csv --stage 4 --encoders resnet18,resnet50,dinov2_vits14
python scripts/run_pipeline.py --run dev_calc --csv-dir data/csv --feature-bank bank --task calc --cohort train   # optional development diagnostics
python scripts/run_confirmatory.py develop  --run full_idc --csv-dir data/csv --feature-bank bank
python scripts/run_confirmatory.py evaluate --run full_idc --csv-dir data/csv --feature-bank bank                # once
```

See `docs/staged_execution.md`, `docs/encoders_and_preprocessing_audit.md`, `docs/remote_access_feasibility.md`,
`docs/feature_bank_spec.md`, `docs/image_integrity_report.md` and `docs/execution_plan_idc.md`.

## Execution, route A (TCIA download)

```bash
# 0. put the four CBIS-DDSM CSVs in data/csv/
python scripts/00_protocol_descriptor_checks.py --csv-dir data/csv

# 1. on a machine that can reach services.cancerimagingarchive.net
python scripts/01_download_and_verify.py manifest --csv-dir data/csv --out data/tcia --subset all     # sizes only, no images
python scripts/01_download_and_verify.py download --csv-dir data/csv --out data/tcia --subset pilot   # pilot series first
python scripts/01_download_and_verify.py verify   --csv-dir data/csv --out data/tcia

# 2. pilot (training data only; mass training; 240 patients)
python scripts/run_pipeline.py --run pilot --csv-dir data/csv --dicom-dir data/tcia/dicom --weights IMAGENET1K_V1

# software test without TCIA access
python scripts/make_synthetic_fixture.py --csv-dir data/csv --out /tmp/fixture --pilot-list results/protocol_descriptor_only/pilot_patients.csv
python scripts/run_pipeline.py --run smoke_test_synthetic --csv-dir data/csv --dicom-dir /tmp/fixture/dicom --weights none
```

Directory layout after a download:

```text
data/
  csv/                         four CBIS-DDSM description CSVs
  tcia/
    manifest.csv               series named by the CSVs + TCIA metadata and sizes
    expected_storage.json      total and per-subset gigabytes (read this before downloading everything)
    dicom/<SeriesInstanceUID>/ one folder per series, as written by tcia_utils.downloadSeries
    integrity_report.csv       per-series counts, MD5, tag checks
    checksums.csv              SHA-256 of every file
```

## Rules the code enforces

- Crop vs ROI mask is decided from pixel content (a mask has at most two values, one of them 0). DICOM text only
  corroborates; file names never decide. In the CSVs, crop and mask share a series for most rows but not all
  (`results/protocol_descriptor_only/crop_mask_series_layout.csv`), so both series named by a row are searched.
- The gallery always excludes the query's own patient. The patient unit is the CSV `patient_id`, never the DICOM PatientID.
- A missing field gives no training signal and never counts as agreement in the primary key.
- Pathology and BI-RADS assessment are never model inputs; the pathology classifier exists only as a baseline.
- Unrestricted fusion scales each query's secondary scores to [0, 1] over its gallery before mixing them with J.
- No gate is evaluated on the pilot. The official test partition is used once, after the configuration is frozen.

## Guarantee versus utility

The tie-resolving sort cannot rank a lesion with lower J above one with higher J. That is a property of the sort, and
`06_retrieval_table.csv` shows it as zero reversals in every run. It is not evidence that the method is useful.
Utility is tested on the same queries against unrestricted fusion (alpha 0.25, 0.5, 0.75), the secondary key alone, and
the band variant. Each mode reports mean J@10, pathology P@10 and AP (`06_per_query_by_mode.csv`), and
`07_paired_differences.csv` gives patient-bootstrap intervals for tie-resolving minus fusion at alpha 0.5.

## What the software test checked (synthetic images; these numbers are not results)

| Check | Expected | Observed (`results/smoke_test_synthetic/`) |
| --- | --- | --- |
| Crop vs mask identified by pixel content; filenames and series descriptions in the fixture are shuffled or misleading | all correct | accuracy 1.0 over 904 files (`02_summary.json`) |
| Concepts recoverable when the images are drawn from them (positive control) | well above 0.5 | median AUROC 0.876 over 10 reportable concepts (`05_summary.json`) |
| Calibration after mean-logit fusion and Platt scaling by view count | ECE about 0.02, below noisy-OR | 0.019 / 0.022 (1 / 2 views) vs noisy-OR 0.053 / 0.122 (`05_fusion_calibration.csv`) |
| Within-tie AUC when images carry no pathology beyond descriptors (negative control) | about 0.5 | soft concepts 0.510 (0.476 to 0.544); random 0.491 (`07_within_tie_auc_ci.csv`) |
| Order preservation | 0 reversals in tie-resolving mode; more than 0 under fusion | 0 for every key; 1,630 to 19,432 under fusion (`06_retrieval_table.csv`) |
| Leakage detector on images with no leakage | CTL not detected | not detected; CTL -0.032 nats (-0.070 to 0.004) (`07_leakage_profile.json`) |
| Pilot stop rule | runs, and does not fire | median concept AUROC 0.876, rule not fired (`07_pilot_stop_rule.json`) |

Two rows in these tables use no image at all and are therefore real descriptor-only numbers on the 271 pilot lesions:
the random secondary key (tie-resolving: mean J@10 0.891, pathology P@10 0.702; random order without J: P@10 0.503),
and the reader subtlety+density key (within-tie AUC 0.454, 0.413 to 0.492).

## H1 power (descriptor-only simulation)

`results/protocol_descriptor_only/h1_power_semisynthetic.csv` and `h1_power_pooled_semisynthetic.csv` simulate
concept probabilities on the real test queries and ties. The pooled gate (338 queries) passed in 62.5% of
simulations at a true within-tie AUC of about 0.554, and in all of them at about 0.579. A negative H1 therefore does
not exclude a true effect between 0.50 and about 0.57.

## Status (package 1.4.0, 15 December 2026)

- Real images: all 3,568 CBIS-DDSM views streamed from the NCI Imaging Data Commons; stage gates 0-4 passed
  (`results/real_idc/bank/stage_gates.json`).
- Development (training partition, out-of-fold): `results/real/development/`.
- Confirmatory evaluation: run once, attempt 0, 15 Dec 2026 (`results/real/confirmatory/attempt_0/REPORT.md`,
  `UNBLINDING_RECORD.json`). Not every gate passed (H1 and HI), so the paper is an Applications paper with
  negative and inconclusive results. Do not run notebook 09 again: a second attempt is refused without a recorded
  reason and would be reported.
- Not run: the protocol's sensitivity analyses S1-S5 (they need a second test evaluation), digitiser strata (S6,
  not recoverable), the reader study (H7), an external cohort (H8) and the Mammo-CLIP baseline (no checkpoint).
- Manuscript and supplementary material: not in this repository (removed on 25 Dec 2026; the article is under
  review). The repository holds the code, the frozen protocol and code lock, and the result files that the article's
  tables and figures are built from.

## Defensibility guard (package 1.4.1)

The guard layer in `.claude/` (with `CLAUDE.md`) is loaded by the coding assistant when the project folder is opened; the same checks run in CI:

| Piece | What it does |
| --- | --- |
| `.claude/settings.json` deny rules + `hooks/protocol_guard.py` (PreToolUse) | blocks edits to locked files, `config/`, `results/real/`, the feature bank and the generated manuscript (when present), and any second confirmatory run or re-lock |
| `hooks/defensibility_gate.py` (Stop) | a turn cannot end while the lock is broken, a second evaluation is recorded, ruff finds a bug, a test fails or, when a built manuscript is present, its number-provenance check fails (the manuscript and that check are not in this repository); about 3 s, instant when nothing changed |
| `agents/methods-auditor.md` | read-only referee: test-set use, traceability, gate reporting, post-hoc labelling, synthetic vs real, language |
| `agents/performance-profiler.md` | profiles and proposes speedups with an equivalence test; locked code only as a proposal |
| `skills/submission-check` | the authors' pre-submission check; needs the manuscript sources, which are not in this repository |
| `skills/post-hoc-analysis` (`/post-hoc-analysis <what>`) | the only allowed route for an analysis added after unblinding |

Set up once: `python -m venv .venv && .venv/bin/pip install -r requirements-ci.txt` (plus the pipeline's own
packages to run it), `export CBIS_CSV_DIR=<folder with the four CBIS-DDSM CSVs>`, then `git init` and commit.
The hooks call `python3`; on Windows, change it to `python` in `.claude/settings.json`.
