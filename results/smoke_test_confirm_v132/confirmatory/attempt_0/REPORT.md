# Confirmatory evaluation, attempt 0

**SYNTHETIC SOFTWARE VALIDATION - NOT A RESULT**

Protocol 1.1.2; code lock `28d138c2f130ee5e1b013f5e49243d164abc49a93de7bab62967cb17c2a424fe`; HI baseline selected in development: `resnet50`; H1 status: estimation.

| Gate | Estimate | One-sided 95% bound | Rejected |
| --- | --- | --- | --- |
| H1 within-tie AUC (pooled) | 0.6580 | lower 0.6379 | False (estimation) |
| HI soft(ResNet-18) - resnet50 | -0.2565 | lower -0.2757 | True |
| HF median OOF AUROC (development) | 0.9543 | point rule | False |
| HL (per task, if CTL detected) | mass: DIS 0.135, CTL detected; calc: DIS 0.447, CTL detected | upper 0.35 | True |
| H3 concordance, soft - pathology | 0.0335 | lower 0.0179 | False |

All tested gates pass: **False** (tested: HF, HL, HI, H3; H1 reported as estimation (pre-registered: power < 0.8 at AUC 0.55)).

Secondary hypotheses (Holm, m = 7): see secondary_holm.csv. Same-backbone and baseline comparisons: comparison_backbones.csv.

Scope: a retrieval-method result on the official held-out partition of CBIS-DDSM, whose descriptors were analysed during design. It is not independent clinical validation: no reader study (H7) and no external cohort (H8) were run.