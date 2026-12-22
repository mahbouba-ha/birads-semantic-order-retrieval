# Confirmatory evaluation, attempt 0

**EXPERIMENTAL EFFECTIVENESS - CONFIRMATORY (held-out official test partition of a public dataset; NOT independent clinical validation)**

Protocol 1.1.2; code lock `28d138c2f130ee5e1b013f5e49243d164abc49a93de7bab62967cb17c2a424fe`; HI baseline selected in development: `resnet18`; H1 status: estimation.

| Gate | Estimate | One-sided 95% bound | Rejected |
| --- | --- | --- | --- |
| H1 within-tie AUC (pooled) | 0.5202 | lower 0.5061 | True (estimation) |
| HI soft(ResNet-18) - resnet18 | -0.0101 | lower -0.0268 | True |
| HF median OOF AUROC (development) | 0.7281 | point rule | False |
| HL (per task, if CTL detected) | mass: DIS 0.391, CTL not detected; calc: DIS 0.271, CTL not detected | upper 0.35 | False |
| H3 concordance, soft - pathology | 0.0323 | lower 0.0189 | False |

All tested gates pass: **False** (tested: HF, HL, HI, H3; H1 reported as estimation (pre-registered: power < 0.8 at AUC 0.55)).

Secondary hypotheses (Holm, m = 7): see secondary_holm.csv. Same-backbone and baseline comparisons: comparison_backbones.csv.

Scope: a retrieval-method result on the official held-out partition of CBIS-DDSM, whose descriptors were analysed during design. It is not independent clinical validation: no reader study (H7) and no external cohort (H8) were run.