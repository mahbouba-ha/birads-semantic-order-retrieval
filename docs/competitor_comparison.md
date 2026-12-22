# Competing concept-based retrieval work: what each one ranks by, and what it is evaluated against

Updated 14 December 2026. Saad 2026 has now been read in full, through the Undermind connector's full-text reader.
The figures below are as that reader reported them from the paper, so check any number against the PDF before quoting it.
Jouirou 2024 and Bunnell 2024 are still from their abstracts only.

| Work | Similarity function | Reranking | Constraint on semantic order | Training objective | Evaluation (relevance defined by) | Read |
| --- | --- | --- | --- | --- | --- | --- |
| Saad 2026 (CE-HyperKG-Ret), IEEE Access, doi:10.1109/access.2026.3743341 | S_v: cosine of MedImageInsight embeddings (512 x 512 input). S_p: similarity of predicted CUI probabilities, thresholded at 0.30 and capped at the top 10. S_h: cosine of predicted CUI vectors expanded through a training-image hypergraph (1,916 CUIs; one hyperedge per training image) | visual top-200 reranked by S = α_q S_v + β_q S_p + γ_q S_h. The weights come in three fixed regimes chosen by the query's maximum CUI probability: (0.70, 0.20, 0.10) below 0.40, (0.50, 0.30, 0.20) from 0.40 to 0.70, and (0.30, 0.35, 0.35) above | none: visual similarity always keeps a weight of 0.30 to 0.70, so it can override concept agreement. No tie rule | supervised contrastive retrieval loss (positive = the two images share at least one training CUI); multi-label BCE on CUIs; hypergraph cosine loss; counterfactual margin loss (m = 0.20) | ROCOv2 official splits (60,163 / 9,945 / 9,972 images; patient-level separation not stated), leave-one-out inside the held-out split. Relevant = at least one shared ground-truth caption CUI, which is the same criterion as the training positives. Held-out CUIs are used only after ranking. CUI@5 0.9926 vs 0.8598 for fine-tuned MedImageInsight; external ROCO 0.9650 (14.2% overlap with the ROCOv2 test set) and MedICaT 0.8900. Two reviewers rated 75 pairs on a Likert scale, with no agreement statistic | in full |
| Kurtz 2014, Medical Image Analysis, doi:10.1016/j.media.2014.06.009 | image dissimilarity combined with an ontology (RadLex) dissimilarity between term sets whose likelihoods are predicted from image texture | none: one combined dissimilarity ranks the database | none | per-term prediction from texture features | 72 liver CT lesions; NDCG against a radiologist's 3-level similarity rating | in full |
| Wei, Kurtz, Cloppet 2025, arXiv preprint, doi:10.48550/arXiv.2506.13509 | not a retrieval method: a relevance measure, nn-IoU = (\|A∩B\| + λ\|rel(A,B)\|) / \|A∪B\| over caption CUI sets, counting knowledge-graph neighbours (n = 1, λ = 0.5) as partial matches | none | not applicable; ties not discussed | none | validated against modality and organ labels on ROCOv2; no human judgement | in full |
| Jouirou 2024, J. Supercomputing, doi:10.1007/s11227-024-06090-0 | learned distance selected per BI-RADS assessment class | two levels: assessment class first, then image distance | hard by construction (class first), but the class is the BI-RADS assessment, which encodes suspicion of malignancy | distance learning | mammogram retrieval precision by class | abstract only (paywalled) |
| Bunnell 2024, MICCAI, doi:10.1007/978-3-031-72384-1_61 | none (classification) | none | none | BI-RADS concept bottleneck for breast ultrasound detection and cancer classification | classification metrics | abstract only |
| Zhou 2026, arXiv:2607.15615 (preprint) | region–text alignment with shape and margin templates on CBIS-DDSM | none | none | alignment loss plus classification | classification on CBIS-DDSM; split not stated | in full |
| This protocol (v1.0.1) | primary J: mean field-wise Jaccard over the descriptor fields recorded for both lesions (radiologist labels). Secondary S: fuzzy min/max Jaccard of calibrated, view-fused concept probabilities | lexicographic: J first, S only inside J ties, then a seeded hash. Unrestricted fusion α·J + (1−α)·S (α = 0.25, 0.5, 0.75) is run as the mandatory competitor | exact: J(a) > J(b) implies that a ranks above b, for any S | masked per-concept logistic heads on a frozen encoder; no pathology head. Arm A: log-ratio metric learning on frozen features | within-tie AUC (pathology concordance inside ties); cross-fitted concept concordance (one field's concepts scored against the other field's labels); cross-view recall; mean J@10, P@10 and AP; leakage (CTL, soft-over-hard, residual information, DIS, intervention) | – |

## What the full reading of Saad 2026 changes

1. **The order constraint is new relative to Saad 2026.** Its fused score can and does let visual similarity
   override concept agreement, and it has no tie rule.
2. **Saad 2026's relevance is not independent of what it learns.** Its retrieval loss treats image pairs that share
   at least one CUI as positives, and its evaluation counts a result as relevant when it shares at least one CUI.
   Held-out labels are kept out of the ranking, but the criterion is the same. In this protocol, relevance comes from
   pathology concordance (never a model input) and from cross-fitted descriptor fields.
3. **The settings differ, and this must be said in the paper.** Saad 2026 is image-only at query time. This protocol
   uses the reader's descriptors of the query as the primary key: it assumes a reader in the loop, which is a
   narrower use case. All secondary keys compared here share that primary key, so the internal comparison is fair.
   A comparison with Saad 2026's numbers would not be.
4. **The claim to make:** an exact semantic-order guarantee, image evidence confined to ties, and relevance and
   leakage measured independently of the learned concepts. Concept prediction, soft probabilities, hypergraph or
   fusion reranking, and soft Jaccard are all prior work.
