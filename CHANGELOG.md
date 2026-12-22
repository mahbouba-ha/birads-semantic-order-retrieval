# Changelog

All dates are 2026. Entries for package 1.3.0 and earlier were made before any CBIS-DDSM image was read; 1.3.1 says what had been read.

## Package 1.4.4 (22 December): language edit and PAA guideline compliance, accepted by the authors

No change to the protocol, the locked code, any result file or any number in the text.

- Language polish of the introduction, related work, research gap and method; AI-use statement covers language editing.
- Author contributions (author's answer, 22 December): T.K. conceptualisation and the original internship code; M.H.
  methodology, formal analysis, the current pipeline, writing.
- Removable Related-work paragraph on domain-specific foundation models (Mammo-CLIP, BiomedCLIP, a MICCAI 2025 bias
  study), with the protocol's Mammo-CLIP condition and BiomedCLIP exclusion. Limitations now state that two protocol
  secondary keys (Mammo-CLIP embedding, radiomics) were not computed, and why.
- Conclusion: CT (LIDC-IDRI) named as an untested future application. Data availability cites the CBIS-DDSM data set DOI.
- Figures (`scripts/20_result_figures.py`): Helvetica-type lettering at about 8 pt at printed width, no figure title,
  panel letters, the proposed key drawn as a red square. TikZ overview in 9 pt sans serif.
- `manuscript/build_submission_extras.py`: separate title page with the Declarations, Fig1-Fig4 as EPS/TIFF.

## Package 1.4.3 (22 December): revision after a pre-submission review; post hoc analyses

No change to the protocol, the locked code (lock `28d138c2…`), the confirmatory record (`results/real/confirmatory/`,
one attempt) or any gate decision. New results are written only to `results/real/post_hoc/` and are labelled post hoc.

- **Type (a), stored outputs only** (`scripts/22_reviewer_checks_from_stored_outputs.py`; inputs: the per-query file,
  `gates.json`, the development arrays and the CSVs): reproduces H1 and HI to 1e-12; intervals with one bootstrap
  cluster per person (3 persons have both lesion types); why the key and backbone tables print slightly different
  intervals (independent bootstrap seeds); tie-block composition; queries by annotation completeness; development
  AUROC of the calibrated probabilities. Outputs: `results/real/post_hoc/reviewer_checks/`.
- **Type (b), test queries ranked again** (`scripts/23_sensitivity_exploratory.py`; inputs: the feature bank, the
  CSVs, the development arrays and the frozen configuration). Decided by the investigator on 22 December ("Oui, en
  exploratoire"; `docs/investigator_decisions_2026-12-22.md`): S1, S3, S4, S5 and a complete-annotation analysis,
  exploratory, no gate. S2 (list of flagged breasts not in the package) and S6 (digitiser not public) not run. The
  script rebuilds the locked keys first. The embedding key and the mass concepts reproduce exactly; the refitted
  calcification heads differ at floating-point level (11 of 157 calcification queries change, at most 1.3e-4; pooled
  1.1e-6). This deviates from the 1e-12 rule of the post hoc procedure; the tolerances used (1e-3 per query, 1e-4
  pooled) and the differences are recorded in `reproduction.json` and stated in the manuscript.
- **Tests**: `tests/test_post_hoc.py` checks both reproduction steps and the invariance of S5.
- **Authors and declarations** (from M.H., 22 December, replacing the provisional sole-author statement of 1.4.2):
  Mahbouba Hattab (ISITCOM, Université de Sousse; corresponding), Tasnim Kheder (ESPRIT, Tunis), Ahmed Maalel (ISSAT
  Sousse, Université de Sousse); no funding; CRediT statement in `CONTRIB_TEXT`. Co-author emails are not printed.
- **Manuscript** (generated text only): positioned as a methodological study with a negative result; within-tie AUC
  described as the pathology information added at equal descriptor similarity; H3 does not use the primary key;
  pre-registration chronology (internal lock, test descriptors used for design, superseded ResNet-18-only development
  run); gallery (out-of-fold) versus query (refitted) heads; calibration pooled and per concept; HO by construction;
  null hypotheses of the secondary family; "non-inferiority not established"; leakage non-detection is not proof;
  H1 interval below 0.55; the 748 mass training lesions of Lee et al. reproduced without breast side; extraction
  exceptions; post hoc subsection and Online Resource 1 Section S11; bibliography fix (ECCV address).

## Package 1.4.2 (22 December): manuscript retargeted to Pattern Analysis and Applications

No change to the protocol, the locked code (lock `28d138c2…`), any result file or any number in the manuscript.

- Target journal changed from JDSA to *Pattern Analysis and Applications* (Springer). Manuscript text: "data-science
  problem" becomes "pattern-retrieval problem"; the declarations heading is "Statements and Declarations"; a short
  "Use of generative AI" subsection in the protocol section, as the journal asks for LLM use to be documented in the
  methods; the supplement is cited as "Online Resource 1".
- Declarations (provisional, from the author on 22 December): sole author, no specific funding. They are set in
  `CODE_REPOSITORY`, `FUNDING_TEXT` and `CONTRIB_TEXT` at the top of `build_manuscript.py`.
- Code availability now gives the public repository https://github.com/mahbouba-ha/birads-semantic-order-retrieval.
- Supplement: titled "Online Resource 1" with journal, affiliation and corresponding author, as the journal requires;
  S1 says "reported as an application study (the protocol's Application Paper route)"; the list of synthetic test
  folders no longer comes out empty when rebuilt from the release.
- Rebuilt with the four CBIS-DDSM CSVs matching the recorded SHA-256 hashes; tests, provenance check and the Stop
  gate pass.

## Package 1.4.1 (21 December): automations that keep the work defensible

No change to the protocol, the locked code (lock `28d138c2…`), any result or the manuscript text (main.tex and
supplementary.tex rebuild byte-identical).

- **Guard layer** (`.claude/`, `CLAUDE.md`): a PreToolUse guard and deny rules that block edits to the locked
  files, the protocol, `results/real/`, the feature bank and the generated manuscript, and any second confirmatory run
  or re-lock; a Stop hook (`defensibility_gate.py`) that will not let a turn end while the lock is broken, the record
  shows a second evaluation, ruff finds a bug, a test fails or the manuscript's numbers cannot be traced; subagents
  `methods-auditor` (read-only reviewer) and `performance-profiler` (speedups proven bit-identical); skills
  `submission-check` and `post-hoc-analysis`.
- **Manuscript provenance check** (`scripts/check_manuscript_provenance.py`, with `manuscript/fingerprint.py`):
  no result number typed by hand, main.tex current with its inputs, headline gates consistent with `gates.json` and
  present in the abstract, no synthetic source, every source inside the package. The build now records an input
  fingerprint, and raw CBIS-DDSM inputs are recorded as `CBIS-DDSM:<file>` rather than a machine path.
- **Descriptor reanalysis moved into the package** (`descriptor_reanalysis/`): the scripts 01-05 and the result
  tables behind Tables 1 and 2 were outside the release; the build now reads them from the package.
- **Tests** (`tests/`, 72 fast tests, about 2 s): lock, single unblinding, guard behaviour, provenance checks,
  ranking properties (no reversal of the descriptor order), patient bootstrap, Holm, golden bootstrap values, and
  the agreement of the released result files with the gate decisions.
- **Python 3.11 compatibility**: `build_supplement.py` used backslashes inside f-string expressions (Python >= 3.12
  only); found by the new ruff check and fixed. `pyproject.toml` holds the ruff (bugs only) and pytest settings;
  `requirements-ci.txt` and `.github/workflows/defensibility.yml` run the same checks on every push.

## Package 1.4.0, protocol 1.1.2 (15 December): final evaluation and submission build

No change to the protocol, the locked code (lock `28d138c2…`) or any threshold.

- **Investigator decisions of 15 December** recorded before unblinding (`docs/investigator_decisions_2026-12-15.md`):
  A5 approved; R1 (H1 as an estimate) and R2 (leakage on development as a diagnostic only); stage-1 gallery
  conditionally approved, with the 104 crop/mask different-study rows flagged (`results/real_idc/mask_frame_flags.csv`).
- **Baselines.** ResNet-50 (IMAGENET1K_V2) and DINOv2 ViT-S/14 embedded from the supplied weights (SHA-256 verified,
  strict loads); DINOv2 is loaded with `from_pretrained` because the installed transformers renamed its keys.
- **Development** re-run with three encoders; HI baseline selected on development: ResNet-18 embedding.
- **Pre-unblinding checks** (`scripts/19_pre_unblinding_checks.py`) passed; the **confirmatory evaluation ran once**
  (attempt 0, 15 Dec 09:56 UTC). Not every gate passed: H1 0.520 [0.504, 0.537] below 0.55; HI −0.010, one-sided
  lower bound −0.027 below the −0.02 margin. Route by the frozen criteria: Applications paper.
- **Descriptive query strata** (`scripts/21_strata_from_stored_outputs.py`) from the stored per-query output of the
  single run; it reproduces the H1 estimate exactly. The protocol's sensitivity analyses S1–S6 were not implemented
  in the locked code and are reported as deviations (S1–S5 would need a second test evaluation).
- **Manuscript** completed from the result files (`manuscript/build_manuscript.py`), result figures
  (`scripts/20_result_figures.py`), and the supplementary material (`manuscript/build_supplement.py`).

## Package 1.3.2, protocol 1.1.2 (14 December)

Made after the real mass pilot (452 training views; stop rule not fired, median out-of-fold concept AUROC 0.605),
before the development analysis and before any test-partition image. Thresholds, gates and keys unchanged.

- **A5, calibration maps (defect found on the real pilot).** Gallery concepts came from cross-fitted Platt maps (one
  per fold) while test queries used one map fitted on all training out-of-fold logits. Pooled across folds, maps
  with weak slopes return about their training fold's prevalence: on the pilot this reversed 4 of the 10 reportable
  mass concepts (e.g. ILL_DEFINED 0.541 on the out-of-fold logits, 0.390 after cross-fitted calibration) and put
  gallery and queries on different scales. Now one map per concept and view count calibrates both
  (`confirm.development_concepts`); HF's per-concept AUROC is computed on the out-of-fold fused logits; development
  calibration error is still reported from the cross-fitted maps. The pilot's median was 0.605 under both.
  The confirmatory lock was rewritten.
- **Notebook 09, first complete software run (synthetic bank).** It stopped in the secondary-hypothesis table:
  pandas 3 refuses `None` in a boolean column (H7 and H8 have no decision). The column is now of object type.
  Found by the end-to-end software test, before any real test image was read; the lock was rewritten.
- **Crop/mask study swap (real stage 4).** For one row (P_00474 LEFT calcification MLO) the CSV gives the crop path
  the ROI mask's study and vice versa; pixel identification tells the two objects apart correctly. An object's study is
  now checked against both study folders of its CSV row, and such swaps are listed in the gate record
  (`csv_crop_mask_study_swaps`). Stage 4 then passed: 3,568 of 3,568 views, 7,136 objects.
- **Feature-bank path.** `run_pipeline.py` resolves `--feature-bank` to an absolute path (the notebooks run from
  `notebooks/`, so a relative path failed).
- **Colab notebook.** Extracts `resnet18_448` beside `resnet18`, and runs the resolution decisions after stages 3 and 4.

## Package 1.3.1, protocol 1.1.1 (14 December)

Made after the 24 real engineering views of extraction stages 0-1 had been read, before any 448- or 672-pixel audit
value, any label-bearing analysis and any test-partition image. No threshold, margin, exclusion, missingness rule or
statistical procedure changed. The confirmatory lock was rewritten after these changes (the protocol file is locked).

### Protocol amendment 1.1.1

- **A4, input resolution** (investigator's instruction of 14 December: investigate 224 and 448 pixels, 672 only if
  both fail; training images only). Label-free rule: per lesion type, the smallest size whose median bright-spot
  retention over training views is at least 0.5 (views with fewer than 3 native spots left out). Mass is decided on the
  452 pilot views after stage 3, calcification on all calcification training views after stage 4.
  `scripts/14_resolution_decision.py` writes `resolution_decision.json`; consolidation then takes that type's rows of
  `embeddings__resnet18.npy` from `resnet18_448` and keeps the 224 version as `embeddings__resnet18_224.npy`.

### Code (defects found on real images at stage 1)

- **Crop location (`audit.locate_crop`).** OpenCV's `TM_CCOEFF_NORMED` returns 1.0 on windows without contrast (the
  black background), so the full-resolution refinement could lock onto background. Flat windows are now excluded.
  On the real stage-1 views every CC crop is found at correlation 1.0.
- **Study-UID check (`idcload.load_view`).** The CSV gives crop and ROI mask their own study folders; for 104 of the
  3,568 rows they differ. Each object is now checked against the study of the role its pixels show
  (`mask_study_uid` added to `idc_row_map.csv`; no other column changed).
- **Lesion-correspondence gate.** A crop found exactly in its full image whose CSV mask box lies elsewhere passes only
  when crop and mask are in different studies (the mask then belongs to another image frame); it is listed in
  `correspondence_exceptions.json`. Real stage 1: one such view (P_01048 RIGHT CC).
- **448-pixel inputs.** Encoder `resnet18_448` (same weights), 448 crops stored memory-mapped (`crops448_f16.npy`),
  audit at 448 and 672 for every view.

## Package 1.3.0, protocol 1.1.0 (14 December)

Made before any real image of either partition was loaded. No threshold, margin, patient exclusion, missingness
rule or statistical procedure changed. The full text of the amendment is in `config/frozen_protocol.yaml`
(`amendment_1_1_0`, and the `G_HI_incremental_utility` and `encoder.roles` entries).

### Protocol amendment 1.1.0

- **A1, HI baselines.** HI now compares ResNet-18 soft concepts with the strongest eligible visual baseline:
  ResNet-18, ResNet-50 (ImageNet), DINOv2 ViT-S/14 and, when its checkpoint passes the strict loader, Mammo-CLIP B5.
  The baseline is chosen on development data (pooled within-tie AUC, patient-grouped 5-fold CV on the training
  partition), never on test results. The margin stays -0.02. Same-backbone comparisons (soft concepts on X minus the
  embedding of X) are reported for every encoder, to separate representation-level gains from backbone capacity.
  Reason: a comparison with ResNet-18 alone could hide that a stronger generic backbone does as well.
- **A2, test partition wording.** The official test split is described as an existing held-out partition whose
  descriptors were analysed during design (descriptor checks, eligible queries, power); its images had not been
  loaded. It is not a previously untouched confirmatory dataset.
- **A3, pilot cohort.** The scientific pilot is the 452 mass-training views of 240 patients. Extraction stage 3
  streams 462 views: those 452 plus the 10 calcification-training views of stage 1, which are engineering integrity
  samples. Notebook 02b filters to the 452 and asserts it; `stages.view_roles()` labels every view's role.
- **Operational definitions D1-D10** (`amendment_1_1_0.operational_definitions`): how the confirmatory code reads
  rules the protocol had not fully specified. Two need the investigator's decision before unblinding:
  D8 (under H1's rule, power at a true AUC of exactly 0.55 cannot exceed about 0.5, so the pre-registered power check
  will classify H1 as an estimate unless the power criterion is amended) and D2 (one-sided bounds at the 5th
  percentile, where the package-1.0 power tables used the 2.5th).

### Code

- **Calcification support in notebooks 02b-07.** `CBIS_TASK` (mass or calc) and `CBIS_COHORT` (pilot, or train for
  development on the full training partition); `run_pipeline.py --task --cohort`. Field names come from the protocol.
  The pilot cohort is mass-only by assertion. Banners name the evidence level, task and cohort.
- **Notebook 08 (development selection)** and **notebook 09 (confirmatory evaluation)**, with `src/confirm.py` and
  `scripts/run_confirmatory.py`. Notebook 09 runs only if the code matches `config/confirmatory_lock.json` byte for
  byte, writes an unblinding record before reading any test embedding, and refuses a second run without a recorded
  reason. See `docs/confirmatory_evaluation.md`.
- **IDC bucket name corrected.** Package 1.2.0 read Google Cloud from `public-datasets-idc`. IDC replaced that
  bucket with `idc-open-data` from release v20 and announced its decommissioning for the end of Q3 2025, so stage 0
  on the default backend would have failed at the reachability test. The Google Cloud bucket is now `idc-open-data`,
  and the default backend `auto` falls back to the AWS copy if a Google Cloud listing fails (tested on the mock
  server with a refused listing).
- **MD5 gate.** The stage gate no longer requires an MD5 from the store for every object (S3 multipart ETags carry
  none). It requires that no object failed its MD5 check, and it reports MD5 coverage.
- **Colab notebook.** Installs only the modules the runtime lacks (pins `idc-index==0.13.7`, IDC data release v25,
  falling back to the latest with a note), records package versions on Drive, defaults to ResNet-18 only at stage 0,
  prints the role of every stage-3 view, records the backend actually used, and adds section J (development, then
  the single confirmatory evaluation, results on Drive).
- Verified identifiers: all 6,775 CBIS-DDSM series in IDC v25 are in `idc-open-data`, MONOCHROME2, Implicit VR Little
  Endian (uncompressed: pydicom decodes them without extra codecs), licence CC BY 3.0; torchvision weight enums
  `ResNet18_Weights.IMAGENET1K_V1` and `ResNet50_Weights.IMAGENET1K_V2`; Hugging Face `facebook/dinov2-small`
  (Apache-2.0); Mammo-CLIP checkpoint `Pre-trained-checkpoints/b5-model-best-epoch-7.tar` in `shawn24/Mammo-CLIP`.
- New: `docs/QUICKSTART_colab.md`, `docs/confirmatory_evaluation.md`, `docs/statistical_limitations.md`,
  `scripts/make_synthetic_bank.py` (software tests only).
- **Bank consolidation memory (defect fixed).** Consolidation indexed each compressed shard once per view, which kept
  a full 16-view shard alive per view. The 3,568-view software test ran out of memory at this step (about 5.6 GB when
  stopped). Each shard is now decompressed once; the same consolidation then peaked at 1.9 GB and passed gate 4.
- **pandas 3 string arrays (defect fixed).** Notebook 08 saved identifier columns as object arrays, which notebook 09
  could not load. They are now saved as plain numpy strings.
- **Evidence pack (Colab, stages 0 and 1).** One folder and one zip on Drive, holding:
  - per view, the ROI crop, the ROI mask and the 224 x 224 model input as PNG files;
  - the ResNet-18 feature vectors (CSV);
  - the gate, integrity report, preprocessing audit, resources, environment, mapping report and reachability record.
- **Confirmatory code lock:** `7f4199044b16f1b06b59b03199bd93f393a1a7b0ce60eb5d39fa31cbb8784810`
  (`config/confirmatory_lock.json`).
- H1 power and HL precision: documented in `docs/statistical_limitations.md`, with a recommendation. No threshold changed.

### Software validation status (synthetic images; nothing here is a result about CBIS-DDSM)

| Component | Status |
| --- | --- |
| Colab notebook, stage 0 against the local mock: Google listing refused, then fallback to AWS; gate 0; evidence pack | passed |
| Stage 4, all 3,568 views: extraction, resume, consolidation, gate 4 | passed after the memory fix |
| Notebooks 02b-07, calcifications on the full training partition; mass pilot with the 452-view assertion; calcification pilot refused | passed |
| Notebook 08 (development selection, power), 3,568-view bank with three encoders | passed (21 min on 2 CPU cores) |
| Notebook 09 refusals: development ran with other code; second run without a reason; a locked file changed | passed |
| Notebook 09 full evaluation | **not yet completed**: it stopped at loading the development arrays (pandas 3 defect, now fixed). One more software run is needed before stage 4; it does not affect stages 0-3. |

## Package 1.2.0, protocol 1.0.2 unchanged (14 December)

Engineering only; no threshold, endpoint, rejection rule or analysis of the protocol changed.

- **Staged extraction.** Five nested stages (4, 20, 100, 462 and 3,568 views). Each is gated (`stage_gates.json`), and a
  stage refuses to start until the previous gate passes, unless a logged override gives a reason. Stage 1 adds a
  lesion-correspondence check (each CC crop located in its full mammogram) and your visual review. Stage 2 adds a
  deliberate interruption and resume. Stage 3 uses the protocol's pilot stop rule.
- **Verified crop/mask manifest** (`verified_pairs.parquet`) and crop-only re-streaming for later passes
  (`scripts/12_add_encoder.py`).
- **Several encoders in one streaming pass.** ResNet-50 and DINOv2 ViT-S/14 are exploratory and enter no gate.
  Mammo-CLIP B5, the protocol's ablation encoder, is optional, with a strict-load check and its checkpoint hash
  recorded. Licences and provenance are in `docs/encoders_and_preprocessing_audit.md`.
- **Photometric safeguard.** MONOCHROME1 objects are inverted, and a modality LUT applied, before identification and
  preprocessing. IDC lists all CBIS-DDSM series as MONOCHROME2, so on these data it changes nothing; it guards against a
  silent inversion.
- **Preprocessing audit and inspection gallery**, and per-view latency and GPU memory per encoder.
- Feature bank schema 1.1: `embeddings__<encoder>.npy` replaces `embeddings.npy`. Notebook 02b reads the encoder named
  by `--encoder` (default resnet18, the protocol's primary).
- The Colab notebook is now `colab/CBIS_DDSM_IDC_staged.ipynb`; the single-pass notebook is retired.

## Package 1.1.0, protocol 1.0.2 (14 December)

- Protocol 1.0.2: the log-ratio arm (arm A, already listed as a secondary key) now has fixed settings in
  `retrieval.arm_A_logratio`; none had been set before. The image source may be IDC streaming or a TCIA download;
  both give the same DICOM series (3,568 of 3,568 rows map to identical SeriesInstanceUIDs). No threshold, endpoint
  or rejection rule changed.
- New code, no protocol change:
  - `scripts/10_idc_map.py` maps the CSVs to IDC;
  - `src/idcload.py` is the in-memory loader with a bounded cache;
  - `src/featurebank.py` and `scripts/11_extract_features.py` do resumable extraction;
  - `notebooks_src/02b_feature_bank.py` runs the methodology from the bank;
  - `scripts/build_colab_notebook.py` builds `colab/CBIS_DDSM_IDC_feature_bank.ipynb`;
  - `scripts/mock_idc_server.py` is for software tests only.
- On the feature-bank route, notebook 04 uses the embeddings computed at extraction from the float32 preprocessed
  crop. The DICOM route embeds float16 crops, so the two routes can differ in the fourth decimal of an AUROC.
- Competitor comparison updated after reading Saad 2026 in full.

## 1.0.1 (13 December)

- H1 (within-tie AUC gate) is evaluated on mass and calcification test queries pooled (338 eligible queries),
  with per-task estimates reported as secondary results. Reason: the descriptor-only power simulation
  (`results/protocol_descriptor_only/h1_power_semisynthetic.csv` and `h1_power_pooled_semisynthetic.csv`) showed the per-task gate
  reaching high power only at a true within-tie AUC of about 0.57 to 0.59; pooling raises power at the same effect size.
  Thresholds, rejection rules and all other endpoints are unchanged.
- Unrestricted fusion scales the secondary score to [0, 1] over each query's gallery before mixing it with J
  (the radiologist key is already in [0, 1]); without this, alpha meant different things for different keys
  (cosine similarities near 1, negative distances for the reader and pathology keys). All three alphas named in the
  protocol (0.25, 0.5, 0.75) are now run, and every mode reports mean J@10, pathology P@10 and AP, so the order
  guarantee and the utility of each mode are measured on the same queries.
- Fixed in code (no protocol change): noisy-OR view fusion (an ablation) failed on pandas 2.x; the check of the
  CSV-named crop file now reports "file not present" instead of a false disagreement when TCIA file names differ
  from the CSV names (they do: downloads are named `1-1.dcm`, `1-2.dcm`).

## 1.0.0 (13 December)

- First frozen protocol: data and exclusion rules, image pipeline, encoder, concept model, fusion, retrieval modes,
  five method gates with thresholds and rejection rules, secondary hypotheses, statistics, strata, pilot and stop rule.
