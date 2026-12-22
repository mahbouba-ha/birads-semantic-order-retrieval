---
name: submission-check
description: Rebuild the manuscript and supplementary material from the result files and run every pre-submission check (code lock, single evaluation, number provenance, tests, pending marks, overfull lines, abstract length, synthetic banners, optionally DOIs). Use before sending the paper, the cover letter or any revised version, and whenever the user asks whether the manuscript is ready.
---

# Submission check

Run, from the project root, with `CBIS_CSV_DIR` set to the folder holding the four CBIS-DDSM case-description CSVs:

```bash
python .claude/skills/submission-check/scripts/submission_check.py          # add --dois to resolve every DOI on Crossref
```

It rebuilds `manuscript/submission/main.pdf` and `supplementary.pdf`, then writes `manuscript/submission/submission_check.md`
and exits 1 if any check fails.

How to act on the result:

1. A FAIL on the code lock or the single-evaluation check stops everything: tell the user, change nothing, and do not
   re-lock or re-run the evaluation. Restore an accidental change with git.
2. A provenance failure (A to E) is fixed at its source: generate the number from a result file in
   `manuscript/build_manuscript.py`, or remove it from `manuscript/src/main_template.tex`. Add an entry to
   `manuscript/provenance_allowlist.tsv` only for a number that is not a result (a licence version, a page size), with
   the reason; never allow-list a result.
3. Pending marks that only the author can resolve (co-authors, funding, repository DOI) are listed, not invented. Use
   the author's contact details as recorded for submissions.
4. Report the table to the user as it is, failed rows first. Do not describe a FAIL as a pass, and do not hand over a
   PDF built from a failing run without saying so.
5. Then ask the `methods-auditor` subagent for an independent review of the rebuilt manuscript.
