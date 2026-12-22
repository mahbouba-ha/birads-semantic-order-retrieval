"""Build the notebooks from notebooks_src/ (percent format) and execute 02 -> 07 in order.

  python scripts/run_pipeline.py --run pilot --csv-dir data/csv --dicom-dir data/tcia/dicom --weights IMAGENET1K_V1
  python scripts/run_pipeline.py --run smoke_test_synthetic --csv-dir data/csv --dicom-dir <fixture>/dicom --weights none
  python scripts/run_pipeline.py --run pilot --csv-dir data/csv --feature-bank <bank folder>      (no DICOM on disk)

Executed notebooks are written to results/<run>/executed_notebooks/. A run whose name starts with 'smoke_test'
is a software test on synthetic images; its numbers are not results.
"""
import argparse, os, sys, time
from pathlib import Path
import jupytext, nbformat
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]
ORDER = ["02_dicom_preprocessing", "02b_feature_bank", "03_lesion_dataset", "04_concept_training", "05_concept_calibration",
         "06_retrieval_and_baselines", "07_statistical_analysis"]


def build():
    setup = (ROOT / "notebooks_src" / "_setup.py").read_text().split("# %%\n", 1)[1]
    (ROOT / "notebooks").mkdir(exist_ok=True)
    for name in ORDER:
        if not (ROOT / "notebooks_src" / f"{name}.py").exists():   # e.g. the Colab package carries only the feature-bank route
            continue
        src = (ROOT / "notebooks_src" / f"{name}.py").read_text().replace('exec(open("_setup.py").read())', setup.strip())
        nb = jupytext.reads(src, fmt="py:percent"); nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
        nbformat.write(nb, ROOT / "notebooks" / f"{name}.ipynb")


def run(a):
    os.environ.update({"CBIS_ROOT": str(ROOT), "CBIS_CSV_DIR": a.csv_dir, "CBIS_DICOM_DIR": a.dicom_dir or "", "CBIS_RUN": a.run, "CBIS_WEIGHTS": a.weights,
                       "CBIS_TASK": a.task, "CBIS_COHORT": a.cohort})
    if a.feature_bank:
        os.environ["CBIS_FEATURE_BANK"] = str(Path(a.feature_bank).resolve()); os.environ["CBIS_ENCODER"] = a.encoder
    skip = "02_dicom_preprocessing" if a.feature_bank else "02b_feature_bank"
    out = ROOT / "results" / a.run / "executed_notebooks"; out.mkdir(parents=True, exist_ok=True)
    for name in [n for n in ORDER[ORDER.index(a.start):] if n != skip]:
        nb = nbformat.read(ROOT / "notebooks" / f"{name}.ipynb", as_version=4); t0 = time.time()
        NotebookClient(nb, timeout=7200, kernel_name="python3", resources={"metadata": {"path": str(ROOT / "notebooks")}}).execute()
        nbformat.write(nb, out / f"{name}.ipynb"); print(f"{name}: ok in {time.time() - t0:.1f} s", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--run", required=True); ap.add_argument("--csv-dir", required=True)
    ap.add_argument("--dicom-dir", default=None, help="downloaded DICOM folder (route A)")
    ap.add_argument("--feature-bank", default=None, help="feature bank folder from scripts/11_extract_features.py (route B, no DICOM on disk)")
    ap.add_argument("--weights", default="IMAGENET1K_V1")
    ap.add_argument("--task", default="mass", choices=["mass", "calc"]); ap.add_argument("--cohort", default="pilot", choices=["pilot", "train"],
                    help="pilot = the protocol's 452-view mass pilot; train = development on the full training partition of --task")
    ap.add_argument("--encoder", default="resnet18", help="feature-bank route: which bank embeddings to use (resnet18 = protocol primary; others exploratory)")
    ap.add_argument("--start", default=ORDER[0], choices=ORDER)
    a = ap.parse_args()
    if not (a.dicom_dir or a.feature_bank):
        ap.error("give --dicom-dir (downloaded DICOM) or --feature-bank (streamed from IDC)")
    build(); run(a)
