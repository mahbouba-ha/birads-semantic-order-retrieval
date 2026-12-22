# CBIS-DDSM semantic-order-preserving retrieval (Pattern Analysis and Applications submission, protocol 1.1.2)

The test partition was evaluated once on 15 Dec 2026. The protocol, the locked code and every result under
`results/real/` are frozen; hooks in `.claude/` block changes to them and stop a turn that leaves the work
non-defensible. Treat a hook's message as an instruction to stop and ask, never as an obstacle to work around.

# Commands
- Project Python: `.venv/bin/python` (or set `CBIS_PYTHON`). Raw CSVs: `export CBIS_CSV_DIR=<folder with the four case-description CSVs>`
- Fast checks (the Stop hook runs these): `ruff check .` and `python -m pytest`
- Manuscript: `python manuscript/build_manuscript.py && python manuscript/build_supplement.py`
- Provenance: `python scripts/check_manuscript_provenance.py`
- Full pre-submission check: skill `submission-check`
- Release: `python scripts/16_make_release_zip.py --version X.Y.Z --out ../deliverables`

# Rules
- Numbers reach the paper only through the build scripts from result files. Never type one into the template, a
  caption or the cover letter.
- Anything computed after unblinding follows the `post-hoc-analysis` skill.
- Outputs of `results/smoke_test_*` are synthetic software tests: never cite them as results.
- Before handing over results or text, ask the `methods-auditor` subagent for a review.

# Gotchas
- pandas 3 refuses NaN in a bool column: use object dtype.
- transformers renamed DINOv2's weight keys: load with `from_pretrained(..., output_loading_info=True)` and check that
  nothing is missing; never a strict `load_state_dict`.
- Notebooks run from `notebooks/`: pass absolute paths (feature bank).
- Keep code valid on Python 3.11 (no backslashes inside f-string expressions); ruff checks it.
