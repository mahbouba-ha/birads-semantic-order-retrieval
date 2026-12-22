# H1 power and HL precision: documented limitations and a recommendation (14 December 2026)

No threshold, margin or decision rule is changed by this document. It records two limitations found before any real
image was loaded, and recommends how to handle them. The investigator decides. Any change is recorded as a protocol
amendment before stage 4, which is before any test-partition image is read.

**Evidence level of every number below: statistical simulation.** The numbers combine real descriptors and pathology
labels with simulated concept probabilities. No image, embedding or result of the method enters them.

## 1. H1: power at the minimum effect is limited by the form of the rule

The H1 rule rejects if the point estimate of the pooled within-tie AUC is below 0.55, or if its one-sided 95% lower
bound is at or below 0.50. Suppose the true AUC is exactly 0.55. The point estimate then falls below 0.55 about half
the time, whatever the sample size. So power at 0.55 cannot exceed about 0.5. This follows from the rule itself, not
from the data.

The section-6 procedure is the protocol's own power method. It was run on the 338 eligible test queries and the
training gallery, using descriptors only, with 20 replicates per shift:

| Mean simulated within-tie AUC | Share of replicates passing H1 |
| --- | --- |
| 0.532 | 0.10 |
| 0.553 | 0.65 |
| 0.578 | 1.00 |

Interpolated at 0.55, power is about 0.57. With 20 replicates this estimate is imprecise, but it agrees with the
argument above. The protocol already states that if H1 power at 0.55 is below 0.8, H1 is reported as an estimate.
Applying that rule unchanged makes H1 an estimation target.

## 2. HL: the calcification test-partition decision is driven by imprecision

DIS is a ratio of absolute logistic coefficients. They come from a model with one term per concept plus one dummy per
radiologist profile, fitted on lesions with both descriptor fields recorded. Its precision depends on the events per
model parameter (EPV):

| Task | Partition | Lesions | Malignant | Parameters | EPV |
| --- | --- | --- | --- | --- | --- |
| mass | test | 212 | 85 | 76 | 1.1 |
| mass | training | 759 | 371 | 119 | 3.1 |
| calcification | test | 153 | 76 | 43 | 1.8 |
| calcification | training | 641 | 303 | 79 | 3.8 |

All four values are far below the 10 events per variable that [Peduzzi et al. 1996](https://doi.org/10.1016/s0895-4356%2896%2900236-3)
associated with unbiased, stable logistic coefficients. The EPV rule is only a rough guide
([van Smeden et al. 2016](https://doi.org/10.1186/s12874-016-0267-3)). For that reason the decision below rests mainly on a
direct simulation under no leakage.

In that simulation, each simulated concept moves with pathology only in the direction of its radiologist association.
The correct DIS is therefore 0. Each setting used 6 to 8 replicates with a bootstrap of 200.

| Setting | Mean DIS | Mean one-sided upper bound | Share rejected by HL (upper bound > 0.35) |
| --- | --- | --- | --- |
| mass, test | 0.00-0.02 | 0.18-0.25 | 0% |
| calcification, test, all 18 concepts | 0.00-0.01 | 0.59-0.61 | 100% |
| calcification, test, 12 concepts with at least 20 positives | 0.00 | 0.43 | 100% |
| calcification, training, all concepts | 0.00 | 0.21 | 0% |
| calcification, training, 12 concepts | 0.00 | 0.18 | 0% |

The point estimate is right, but on the 153 calcification test lesions the interval is so wide that HL rejects even
when there is no leakage. A calcification HL rejection on the test partition would carry no information about leakage.
As the rule stands, the method claim would very likely fail on HL whatever the method does.

## 3. Recommendation

The aim is to make each result interpretable without moving any threshold, and without choosing anything from
image-based results. Thresholds stay as they are: AUC 0.55 and 0.50, margin -0.02, DIS 0.25 and 0.35.

**R1. H1 (no amendment needed).** Apply the protocol's existing rule: H1 is reported as an estimate with its interval,
not as a pass or fail gate. Fix now how the interval will be read, using only the existing thresholds. This
distinguishes absence of evidence from evidence of absence ([Altman and Bland 1995](https://doi.org/10.1136/bmj.311.7003.485)).
It follows the logic of testing against a smallest effect of interest ([Lakens 2017](https://doi.org/10.1177/1948550617697177)).

| Category | Condition (one-sided 95% bounds) |
| --- | --- |
| Supported | lower bound > 0.50 and point estimate >= 0.55 (the original rule) |
| Above chance, below the minimum effect of interest | lower bound > 0.50 and point estimate < 0.55 |
| Inconclusive | lower bound <= 0.50 and upper bound >= 0.55 |
| No effect of the minimum size | upper bound < 0.55 |

The paper's main effectiveness statement is then the H1 estimate, its interval and its category. The confirmatory
tests are the remaining gates.

**R2. HL (amendment 1.2.0, the investigator's decision before stage 4).** Recommended: compute the HL decision, with
the same thresholds, on development out-of-fold predictions of the training partition, per task, as the protocol
already does for HF. Report the test-partition DIS per task as a secondary estimate with its interval, marked
"imprecise" when the interval extends beyond 0.35.

- Justification: HL is a property of the trained concept model, as HF is. The training partition has three to four
  times the EPV. In the no-leakage simulation the training-partition rule never rejected, and the test-partition rule
  for calcifications always rejected.
- The same rule is used for both tasks, so no task-specific choice is made.
- What it costs: development DIS is not held-out evidence, and the paper must say so.

The alternative is to keep HL on the test partition and accept that a calcification rejection cannot be interpreted.

**R3. General rule for underpowered or inconclusive hypotheses.**

- A hypothesis whose pre-unblinding precision is insufficient is reported as an estimate with its interval, and
  classified as in R1.
- It is never described as supported or refuted, and no analysis is added or chosen after unblinding.
- The robustness analyses S1-S6 stay as pre-registered.
- Two-sided 95% intervals are reported beside the one-sided bounds used for decisions.

**What these recommendations do not use.** The test descriptors enter only through counts (lesions, events, profiles)
and through the protocol's own pre-registered power procedure. No threshold was compared across candidate values to
find one that passes.
