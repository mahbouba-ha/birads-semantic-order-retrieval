"""Development-only leakage diagnostic (investigator decision R2, 15 Dec 2026): CTL and DIS on the training partition.

  python scripts/18_dev_leakage_diagnostic.py --bank results/real_idc/bank --csv-dir CSV --run real

Uses the same functions as the locked confirmatory gate (confirm.hl_task) on the development out-of-fold concepts of
the primary encoder and the training lesions with both descriptor fields recorded. It is a diagnostic only: the HL gate
stays on the test partition (notebook 09). Writes results/<run>/development/dev_leakage_diagnostic.json.
"""
import argparse, json, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import cbisret as cr  # noqa: E402
import confirm as cf  # noqa: E402


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--bank", required=True); ap.add_argument("--csv-dir", required=True); ap.add_argument("--run", default="real")
    ap.add_argument("--B", type=int, default=2000)
    a = ap.parse_args(); dev = ROOT / "results" / a.run / "development"; out = {"evidence": "DEVELOPMENT DIAGNOSTIC (training partition, out-of-fold; not a gate)", "tasks": {}}
    for task in ("mass", "calc"):
        Dp, voc, _ = cf.assemble(a.csv_dir, a.bank, task, [cf.PRIMARY], parts=("train",)); D = Dp["train"]; L = D["L"]
        arr = np.load(dev / f"dev_arrays_{task}.npz", allow_pickle=False)
        assert list(arr["lesion_id"]) == L.lesion_id.tolist(), "development arrays and lesion table differ"
        comp = (L[[f"{f}_recorded" for f in cr.FIELDS[task]]].sum(axis=1) == 2).values
        y = L.y.values.astype(float); g = np.array(L.patient_id.tolist(), dtype=str)
        res = cf.hl_task(D["Yl"][comp], arr[f"Q__{cf.PRIMARY}"][comp], y[comp], g[comp], B=a.B, seed=7)
        res["lesions"] = int(comp.sum()); res["malignant"] = int(y[comp].sum())
        out["tasks"][task] = res
        print(task, json.dumps(res, default=float)[:600])
    json.dump(out, open(dev / "dev_leakage_diagnostic.json", "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
