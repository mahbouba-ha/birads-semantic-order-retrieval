"""Write the release zip of the package: code, protocol, docs, Colab notebook, manuscript and the light real-data results.

  python scripts/16_make_release_zip.py --version 1.3.2 --out ../deliverables

Left out: the feature bank's shards and stored crops (regenerable from IDC with the manifest), inspection arrays,
pilot caches, and every synthetic software-test folder except the end-to-end confirmatory test report.
"""
import argparse, hashlib, json, zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SKIP_DIRS = {"shards", "cache", "__pycache__", ".ipynb_checkpoints", "extra", ".pytest_cache", ".ruff_cache", ".git", ".venv"}
SKIP_NAMES = {".gate_state.json", "settings.local.json", "CLAUDE.local.md"}
SKIP_SUFFIX = {".pyc"}
BANK_SKIP = {"crops224_f16.npy", "crops448_f16.npy"}


def keep(p: Path):
    rel = p.relative_to(ROOT)
    if any(part in SKIP_DIRS for part in rel.parts) or p.suffix in SKIP_SUFFIX or p.name in SKIP_NAMES:
        return False
    if rel.parts[0] == "results":
        top = rel.parts[1] if len(rel.parts) > 1 else ""
        if top.startswith("smoke_test") and not (top == "smoke_test_confirm_v132" and p.name in ("REPORT.md", "gates.json", "development_selection.json")):
            return False
        if top == "real_idc_stage0" and "bank" in rel.parts:
            return False
        if p.name in BANK_SKIP or (p.suffix == ".npz" and "inspection" in rel.parts):
            return False
    if rel.parts[0] == "manuscript" and rel.parts[1:2] == ("submission",) and p.suffix in (".aux", ".log", ".blg", ".out", ".bbl"):
        return False
    return p.is_file()


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--version", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args(); out = Path(a.out).resolve(); out.mkdir(parents=True, exist_ok=True)
    z = out / f"cbis_retrieval_pipeline_v{a.version}.zip"; files = sorted(p for p in ROOT.rglob("*") if keep(p))
    with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as f:
        for p in files:
            f.write(p, Path("cbis_retrieval_pipeline") / p.relative_to(ROOT))
    h = hashlib.sha256(z.read_bytes()).hexdigest()
    print(json.dumps({"zip": str(z), "files": len(files), "MB": round(z.stat().st_size / 2**20, 1), "sha256": h}, indent=1))


if __name__ == "__main__":
    main()
