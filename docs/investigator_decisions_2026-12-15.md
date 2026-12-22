# Investigator decisions of 15 December 2026 (before unblinding)

Recorded on the investigator's instruction ("Final development approval and JDSA execution authorization"), after
the full real-image extraction and the development analysis, before any test-partition embedding was read. None of
these decisions changes a threshold, a margin, a key, an encoder of the method or a statistical procedure of the
frozen protocol (1.1.2); the locked confirmatory code is unchanged by them.

| # | Decision | How it is implemented |
| --- | --- | --- |
| 1 | Amendment A5 approved, with development-only calibration fitting and independent calibration assessment | Platt maps are fitted on development (training) out-of-fold logits only; development calibration error is reported from cross-fitted maps (out of sample); test calibration (HC) is assessed on test queries that never entered any map |
| 2 | R1: H1 is an effect estimate with its confidence interval and limitations; an inconclusive result is never a passed gate | H1 is reported with its pooled within-tie AUC, 95% interval and one-sided bound; its status is "estimation"; the method claim requires every gate to pass, and H1 counts as passed only if its rule is met |
| 3 | R2 only as a development diagnostic; independent leakage evaluation preserved | HL remains evaluated on the test partition as frozen; CTL and DIS are also computed on development out-of-fold predictions and reported as a diagnostic (`results/real/development/dev_leakage_diagnostic.json`) |
| 4 | Stage-1 gallery conditionally approved; mismatched-frame masks flagged and excluded from mask-dependent analyses unless correspondence is verified | `results/real_idc/mask_frame_flags.csv` lists every row whose CSV places crop and ROI mask in different studies or swaps them (104 rows: 92 mass training, 11 mass test, 1 calcification training; one of them, P_00474 LEFT calcification MLO, swaps the two folders). No confirmatory analysis uses mask pixels or geometry; the flags exclude these rows from any mask-dependent descriptive analysis |
| 5 | 224-pixel preprocessing retained under A4; limitations of the bright-structure count ratio reported | Manuscript: results and limitations |
| 6 | All 23 reportable concepts kept in HF; the four below 0.60 reported transparently | HF = median over 23 concepts; the four are listed in the manuscript and excluded only from explanations |
| 7 | ResNet-50 and DINOv2 features from the supplied weights and the verified crop manifest | `scripts/12_add_encoder.py` on the stored 224-pixel crops of the verified manifest; checkpoint SHA-256 recorded in the bank manifest |
| 8 | Development-only baseline selection | Notebook 08 rerun with all eligible encoders |
| 9 | Non-inferiority by the predefined paired confidence interval | HI decision from the one-sided lower bound of the paired patient-bootstrap difference (margin -0.02), as locked |
| 10 | Final lock, hashes, cohort and engineering checks | `results/real/pre_unblinding_checks.json` |
| 11 | Locked final evaluation exactly once | `scripts/run_confirmatory.py evaluate --run real`; the unblinding record lists every attempt |
| 13 | Paper route by the frozen criteria | Regular Paper only if every gate passes; otherwise Application Paper with failed and inconclusive gates reported |

Supplied weights (verified before use):
- `resnet50-11ad3fa6.pth`: SHA-256 `11ad3fa62ca79e40addfd354a8ec4b7c75143b3038b8d2a807fbc68deab379ca` (prefix matches
  torchvision's published file name for ResNet50_Weights.IMAGENET1K_V2); strict load of every tensor.
- `model.safetensors` (facebook/dinov2-small): SHA-256 `ae1e99fcefd534ed978cdeb8326f08030c96e28b7a81ffcbc98a857c84d14be1`;
  no `config.json` was supplied, so the published ViT-S/14 configuration (hidden size 384, 12 layers, 6 heads, patch 14,
  layer-norm epsilon 1e-6, layer scale) was written locally; every tensor of the file loaded strictly into it.
