"""Fingerprint of everything the manuscript build reads.

build_manuscript.py stores it in submission/provenance.json; scripts/check_manuscript_provenance.py recomputes it, so a
main.tex that no longer matches its template, its builder, its figures or the result files is reported as stale.
Standard library only.
"""
import hashlib
from pathlib import Path

INPUT_GLOBS = [
    "manuscript/src/*", "manuscript/build_manuscript.py", "manuscript/fingerprint.py", "manuscript/figures/*",
    "config/frozen_protocol.yaml",
    "results/real/confirmatory/**/*", "results/real/development/*",
    "results/real_idc/bank/*.json", "results/real_idc/mask_frame_flags.csv",
    "results/real_pilot_mass/*", "results/protocol_descriptor_only/*", "descriptor_reanalysis/results/*",
]
SKIP_SUFFIX = {".npy", ".npz", ".parquet", ".ipynb", ".pyc"}   # arrays are hashed in development_selection.json; notebooks hold timestamps
MAX_BYTES = 20_000_000


def input_files(root):
    root = Path(root)
    found = {p for g in INPUT_GLOBS for p in root.glob(g)}
    return sorted(p for p in found if p.is_file() and p.suffix not in SKIP_SUFFIX and p.stat().st_size < MAX_BYTES)


def fingerprint(root):
    """(sha256 over the relative path and content hash of every input file, number of files)."""
    root = Path(root); h = hashlib.sha256(); files = input_files(root)
    for p in files:
        h.update(p.relative_to(root).as_posix().encode()); h.update(b"\0"); h.update(hashlib.sha256(p.read_bytes()).digest())
    return h.hexdigest(), len(files)
