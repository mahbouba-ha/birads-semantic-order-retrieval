# Development selection and the confirmatory evaluation (protocol 1.1.0)

Two notebooks, run by `scripts/run_confirmatory.py`, after stage 4 of the extraction has passed its gate.

| Step | Notebook | Reads | Writes | Evidence level |
| --- | --- | --- | --- | --- |
| develop | `08_development_selection` | training-partition embeddings; test **descriptors** and extraction status only | `development/development_selection.json`, development arrays, per-query tables, power tables | experimental effectiveness, development (no gate except HF, which the protocol defines out-of-fold) |
| evaluate | `09_confirmatory_evaluation` | everything, test embeddings included | `confirmatory/UNBLINDING_RECORD.json`, `confirmatory/attempt_<k>/` | experimental effectiveness, confirmatory, on a held-out partition of a public dataset |

Neither is independent clinical validation: the reader study (H7) and the external cohort (H8) are not part of this package.

## What the development step decides before unblinding

1. **Eligible visual baselines** (amendment A1): ResNet-18, ResNet-50, DINOv2 ViT-S/14, and Mammo-CLIP B5 if its
   embeddings cover every view and its checkpoint passed the strict loader. On real data an encoder with random
   weights is not eligible.
2. **HI's baseline**: the eligible embedding (cosine on lesion-mean embeddings) with the highest pooled
   development within-tie AUC, mass and calcification pooled, each eligible query weighted equally; ties go to the
   earlier encoder in the order above. Test results never enter this choice.
3. **HF**: median out-of-fold AUROC of the ResNet-18 concepts with at least 20 positive lesions, both tasks pooled.
   Concepts below 0.60 are listed and kept out of every reported explanation.
4. **Power** (section-6 procedure, as the statistical plan requires): semi-synthetic concepts on the actual test
   queries and training gallery, from descriptors only. H1 power at a true within-tie AUC of 0.55 decides whether H1
   is a test or an estimate. HL power is estimated at the shift that matches the development within-tie AUC.

## The guard in front of the test partition

Notebook 09 refuses to run when:

- any of `src/cbisret.py`, `src/confirm.py`, `config/frozen_protocol.yaml`, the two notebooks or
  `scripts/run_confirmatory.py` differs from `config/confirmatory_lock.json` (SHA-256 per file);
- the development step ran with other code, or a development array changed after it was written;
- the feature bank's manifest changed after development;
- the test partition was already evaluated, unless `--rerun-reason` is given. The reason is recorded, and every
  attempt keeps its own folder and is listed in `UNBLINDING_RECORD.json`.

The unblinding record is written **before** any test embedding is read. On Colab it lives on Google Drive, so it
survives the end of a session.

To change anything the lock covers: document a protocol amendment in `CHANGELOG.md`, run
`python scripts/run_confirmatory.py lock --write`, record the printed hash in the changelog, then run `develop` again.
This is possible only before the first unblinding: after it, a change is a new analysis and must be reported as such.

## What the confirmatory evaluation reports

- **Gates** (`gates.json`, `REPORT.md`): H1 (pooled within-tie AUC), HI (ResNet-18 soft concepts minus the selected
  baseline), HF (from development), HL (per task, where CTL is detected), H3 (cross-fitted concordance, soft concepts
  minus the pathology classifier). Decisions follow each gate's `reject_if` rule with one-sided 95% bounds (5th or
  95th percentile of the patient bootstrap, B = 2000, task-prefixed patients). Target values outside `reject_if` are
  reported as met or not met.
- **Secondary family** (`secondary_holm.csv`): HC, HO, HMV, HMA, H2, H7, H8, Holm-corrected with m = 7; H7 and H8
  enter with p = 1 because they are not run.
- **Comparisons** (`comparison_backbones.csv`, `comparison_all_keys.csv`): same-backbone differences
  (soft concepts on X minus the embedding of X, for every encoder X), and ResNet-18 soft concepts minus every eligible
  baseline. Only the difference against the development-selected baseline is the HI gate.
- Arm A (log-ratio metric learning) over the five seeds, with its between-seed SD.

## Operational definitions to confirm before unblinding

`config/frozen_protocol.yaml`, `amendment_1_1_0.operational_definitions`, lists ten readings (D1 to D10) of rules
that the protocol did not fully specify. Read them before setting `CONFIRM_UNBLIND = True`. Two need a decision:

- **D8, H1 power.** Under H1's rule (lower bound above 0.50 **and** point estimate at least 0.55), power at a true
  AUC of exactly 0.55 cannot exceed about one half, so the pre-registered power check classifies H1 as an estimate.
  The pre-unblinding recommendation (a working note, not in this repository) was to keep the rule and thresholds and
  fix how H1's interval is read (R1). It also documented that HL for calcifications on the test partition rejects even without leakage, and
  recommended an amendment for the investigator's decision before stage 4 (R2); both are decisions 2 and 3 of
  `docs/investigator_decisions_2026-12-15.md`.
- **D2, one-sided bounds.** "One-sided at alpha 0.05" is read as the 5th percentile. The descriptor-only power
  tables of package 1.0 used the 2.5th percentile, which is stricter.

## Software validation

`scripts/make_synthetic_bank.py` writes banks of synthetic embeddings for all 3,568 views: one with a planted concept
and severity signal, one of pure noise. Both steps, the lock and the refusals were run on them (see `CHANGELOG.md`).
These runs test the code; their numbers say nothing about CBIS-DDSM.
