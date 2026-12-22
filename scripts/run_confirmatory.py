"""Development selection (notebook 08), the code lock, and the single confirmatory evaluation (notebook 09).

  python scripts/run_confirmatory.py develop  --run full_idc --csv-dir <csv> --feature-bank <bank>
  python scripts/run_confirmatory.py evaluate --run full_idc --csv-dir <csv> --feature-bank <bank>     (once)
  python scripts/run_confirmatory.py lock --verify
  python scripts/run_confirmatory.py lock --write          (only after a documented protocol amendment; record the printed hash in CHANGELOG.md)

'develop' needs the full training partition in the bank (stage 4). 'evaluate' refuses to run if any locked file differs from
config/confirmatory_lock.json, if 'develop' ran with other code, or if the test partition was already evaluated (a re-run
needs --rerun-reason, which is recorded). A run name that starts with smoke_test marks a synthetic software test.
"""
import argparse, json, os, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import confirm as cf  # noqa: E402

NB = {"develop": "08_development_selection", "evaluate": "09_confirmatory_evaluation"}


def execute(name, out_dir):
    import jupytext, nbformat
    from nbclient import NotebookClient
    from nbclient.exceptions import CellExecutionError
    nb = jupytext.reads((ROOT / "notebooks_src" / f"{name}.py").read_text(), fmt="py:percent")
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    out_dir.mkdir(parents=True, exist_ok=True); t0 = time.time()
    try:
        NotebookClient(nb, timeout=4 * 3600, kernel_name="python3", resources={"metadata": {"path": str(ROOT)}}).execute()
    except CellExecutionError as e:
        nbformat.write(nb, out_dir / f"{name}__FAILED_{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}.ipynb")
        errs = [f"{o.get('ename')}: {o.get('evalue')}" for c in nb.cells if c.cell_type == "code" for o in c.get("outputs", []) if o.get("output_type") == "error"]
        print("STOPPED:", errs[-1] if errs else str(e)[-3000:]); sys.exit(2)
    nbformat.write(nb, out_dir / f"{name}__{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}.ipynb")
    for c in nb.cells:
        if c.cell_type == "code":
            for o in c.get("outputs", []):
                if o.get("name") == "stdout":
                    print(o["text"][-4000:], end="")
    print(f"\n{name}: ok in {time.time() - t0:.0f} s")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("step", choices=["develop", "evaluate", "lock"])
    ap.add_argument("--run"); ap.add_argument("--csv-dir"); ap.add_argument("--feature-bank")
    ap.add_argument("--rerun-reason", default=None); ap.add_argument("--power-reps", type=int, default=None)
    ap.add_argument("--write", action="store_true"); ap.add_argument("--verify", action="store_true")
    ap.add_argument("--results-dir", default=None, help="where results/<run>/ goes (default: the package's results/); on Colab, a Drive folder so the unblinding record persists")
    a = ap.parse_args(); lock_path = ROOT / "config" / "confirmatory_lock.json"
    if a.step == "lock":
        if a.write:
            fh, combined = cf.lock_digest(ROOT)
            json.dump({"locked_on": time.strftime("%Y-%m-%d", time.gmtime()), "protocol_version": __import__("yaml").safe_load(open(ROOT / "config/frozen_protocol.yaml"))["protocol_version"],
                       "files": fh, "lock_sha256": combined}, open(lock_path, "w"), indent=1)
            print("lock written:", combined)
        ok, bad, combined, _ = cf.verify_lock(ROOT, lock_path)
        print("lock", "VERIFIED" if ok else f"MISMATCH in {bad}", combined); sys.exit(0 if ok else 1)
    for k in ("run", "csv_dir", "feature_bank"):
        if not getattr(a, k):
            ap.error(f"--{k.replace('_', '-')} is required")
    os.environ.update({"CBIS_ROOT": str(ROOT), "CBIS_RUN": a.run, "CBIS_CSV_DIR": str(Path(a.csv_dir).resolve()), "CBIS_FEATURE_BANK": str(Path(a.feature_bank).resolve())})
    res = Path(a.results_dir).resolve() if a.results_dir else ROOT / "results"; os.environ["CBIS_RESULTS_DIR"] = str(res)
    if a.rerun_reason:
        os.environ["CBIS_RERUN_REASON"] = a.rerun_reason
    if a.power_reps:
        os.environ["CBIS_POWER_REPS"] = str(a.power_reps)
    sub = "development" if a.step == "develop" else "confirmatory"
    execute(NB[a.step], res / a.run / sub / "executed_notebooks")


if __name__ == "__main__":
    main()
