# Investigator decisions, 25 December 2026 (after unblinding)

The confirmatory record of 15 December (attempt 0) is unchanged. No test query is ranked again.

1. **Real-data illustration figures in the article (type (a) post hoc, descriptive).** Asked whether the method figure
   with real values should replace the schematic Fig. 1 and the retrieval figure with real crops should become Fig. 2
   (former Figs 2-4 renumbered 3-5), the corresponding author answered on 25 Dec 2026: "it s up to u to decide the better
   for this paper". On that delegation the placement above was adopted. Status of the figures:
   - computed after unblinding, from development data stored before unblinding (training partition, out-of-fold
     logits); no test data, no gate, no change to any confirmatory number;
   - the query is chosen by the stated rule of `scripts/24_figure_method_example.py` (tie block of 10-30 lesions, AUC
     closest to the median); the rule was written when the development AUCs were already published;
   - the captions report the unfavourable facts of this query read from the result files: the same share of
     same-pathology lesions in both orders, the lesion ranked first by S having the other pathology, and the
     whole-block within-tie AUC of S below that of the shown fixed order;
   - outputs only under `results/real/post_hoc/figure_method_example/` (scripts 24-26).
   The co-authors' approval of the final version is still required before submission.
