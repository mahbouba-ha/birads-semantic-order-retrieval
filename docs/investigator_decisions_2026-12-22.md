# Investigator decisions, 22 December 2026 (after unblinding)

Recorded before the analyses below were run. The confirmatory record of 15 December (attempt 0) is unchanged.

1. **Target journal**: Pattern Analysis and Applications (Springer). Declarations (settled later on 22 Dec): authors Mahbouba Hattab, Tasnim Kheder, Ahmed Maalel; no funding; not submitted elsewhere. Contributions as stated by M.H.: T.K. conception and code; M.H. methodology, writing and all parts; A.M. verification and approval.
2. **Exploratory sensitivity analyses (type (b) post hoc).** Following a pre-submission review, the investigator chose
   on 22 Dec 2026 ("Oui, en exploratoire") to run the protocol's sensitivity analyses S1-S5 now, together with a
   complete-annotation analysis, as exploratory analyses that rank the test queries again. Their status:
   - computed after unblinding, with the frozen configuration (no key, threshold, encoder or model change);
   - written only to `results/real/post_hoc/sensitivity_exploratory/` by `scripts/23_sensitivity_exploratory.py`;
   - no gate is decided on them, and the confirmatory conclusions do not depend on them;
   - S2 cannot be run (the list of 16 flagged breasts is not recorded in the package); S6 cannot be run (digitiser not
     recoverable).
3. **Descriptive checks (type (a))** from stored outputs only, by `scripts/22_reviewer_checks_from_stored_outputs.py`:
   bootstrap with one cluster per person, bootstrap-seed differences between tables, strata by annotation completeness,
   tie-block composition, and development AUROC of calibrated concepts.

Added after the run of script 23: the reproduction step met the 1e-12 rule for mass and for the embedding key, but the
refitted calcification concept heads differ from the single run at floating-point level (11 of 157 calcification
queries change, at most 1.3e-4; pooled 1.1e-6). The analyses were kept with tolerances of 1e-3 per query and 1e-4
pooled; this deviation is recorded in `results/real/post_hoc/sensitivity_exploratory/reproduction.json` and reported
in the manuscript.
