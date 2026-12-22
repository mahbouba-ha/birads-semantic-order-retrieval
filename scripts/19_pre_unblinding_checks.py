"""Checks run immediately before the single confirmatory evaluation (investigator decision 10, 15 Dec 2026).

  python scripts/19_pre_unblinding_checks.py --bank results/real_idc/bank --csv-dir CSV --run real

Reads no test embedding: only file hashes, the lock, the bank's records, the CSV descriptors and the development
record. Writes results/<run>/pre_unblinding_checks.json and exits non-zero if any check fails.
"""
import argparse, json, sys, time
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import cbisret as cr  # noqa: E402
import confirm as cf  # noqa: E402


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--bank", required=True); ap.add_argument("--csv-dir", required=True); ap.add_argument("--run", default="real")
    a = ap.parse_args(); bank = Path(a.bank); run = ROOT / "results" / a.run; dev = run / "development"
    ok, bad, code_lock, lock = cf.verify_lock(ROOT, ROOT / "config" / "confirmatory_lock.json")
    sel = json.load(open(dev / "development_selection.json")); man = json.load(open(bank / "manifest.json"))
    G = json.load(open(bank / "stage_gates.json")); V = pd.read_parquet(bank / "views.parquet"); I = pd.read_parquet(bank / "instances.parquet")
    vids = np.load(bank / "view_ids.npy").astype(str)
    c = {}
    c["lock_verified"] = bool(ok); c["lock_mismatches"] = bad; c["code_lock_sha256"] = code_lock
    c["development_used_locked_code"] = sel["code_lock_sha256"] == code_lock
    c["development_arrays_unchanged"] = all(cf.sha256_file(dev / f) == h for f, h in sel["dev_arrays_sha256"].items())
    c["bank_unchanged_since_development"] = cf.sha256_file(bank / "manifest.json") == sel["bank_manifest_sha256"]
    c["bank_files_match_manifest"] = all(cf.sha256_file(bank / f) == d["sha256"] for f, d in man["files"].items() if (bank / f).exists())
    c["all_stage_gates_passed"] = all(G[str(s)]["passed"] for s in range(5))
    c["views_ok"] = int((V.status == "ok").sum()); c["views_total_csv"] = 3568
    c["objects_md5_checked"] = int(I.md5_checked_against_store.sum()); c["objects"] = len(I)
    encs = sel["encoders_used"]; c["encoders_used_in_development"] = encs
    for e in encs:
        E = np.load(bank / f"embeddings__{e}.npy", mmap_mode="r"); c[f"embeddings_finite__{e}"] = bool(np.isfinite(E).all()); c[f"embeddings_rows__{e}"] = int(E.shape[0])
    for task in ("mass", "calc"):
        tr = cr.load_rows(a.csv_dir, task, "train"); te = cr.load_rows(a.csv_dir, task, "test")
        c[f"{task}_test_views_with_image"] = f"{int(te.view_id.isin(set(V.view_id[V.status == 'ok'])).sum())}/{len(te)}"
        c[f"{task}_patients_in_both_partitions"] = len(set(tr.patient_id) & set(te.patient_id))
        c[f"{task}_lesions_in_both_partitions"] = len(set(tr.lesion_id) & set(te.lesion_id))
    rec = run / "confirmatory" / "UNBLINDING_RECORD.json"; c["not_yet_unblinded"] = not rec.exists()
    c["hi_selected_baseline"] = sel["hi_selected_baseline"]; c["h1_status"] = sel["power"]["h1_status"]
    must = ["lock_verified", "development_used_locked_code", "development_arrays_unchanged", "bank_unchanged_since_development",
            "bank_files_match_manifest", "all_stage_gates_passed", "not_yet_unblinded"] + [k for k in c if k.startswith("embeddings_finite__")]
    c["passed"] = all(bool(c[k]) for k in must) and c["views_ok"] == 3568 and c["mass_lesions_in_both_partitions"] == 0 and c["calc_lesions_in_both_partitions"] == 0
    c["utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    run.mkdir(parents=True, exist_ok=True); json.dump(c, open(run / "pre_unblinding_checks.json", "w"), indent=1, default=str)
    print(json.dumps(c, indent=1, default=str))
    sys.exit(0 if c["passed"] else 1)


if __name__ == "__main__":
    main()
