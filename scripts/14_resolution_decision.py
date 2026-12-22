"""Protocol 1.1.1, amendment A4: choose the ResNet-18 input size of one task from training views, without labels.

  python scripts/14_resolution_decision.py --bank BANK --task mass --cohort pilot      (after extraction stage 3)
  python scripts/14_resolution_decision.py --bank BANK --task calc --cohort train      (after extraction stage 4)

Reads only the label-free audit columns of views.parquet (bright-spot retention at 224, 448, 672). Rule (fixed in
config/frozen_protocol.yaml before any 448 or 672 value was computed): 224 if the median retention at 224 is >= 0.5;
else 448 if >= 0.5 at 448; else 672 if >= 0.5 at 672; else 448, reported as a limitation. Views with fewer than 3 bright
spots at native resolution are left out of the medians. Writes resolution_decision.json and re-consolidation applies it
(featurebank.apply_resolution_decision). A task already decided is never decided again.
"""
import argparse, json, sys, time
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import featurebank as fb  # noqa: E402

THRESH, MIN_NATIVE = 0.5, 3


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--bank", required=True); ap.add_argument("--task", required=True, choices=["mass", "calc"])
    ap.add_argument("--cohort", required=True, choices=["pilot", "train"]); ap.add_argument("--map", default=str(ROOT / "results" / "idc_mapping" / "idc_row_map.csv"))
    a = ap.parse_args(); bank = Path(a.bank); out = bank / "resolution_decision.json"
    dec = json.load(open(out)) if out.exists() else {"rule": "protocol 1.1.1 A4", "threshold": THRESH, "min_native_spots": MIN_NATIVE, "tasks": {}}
    if a.task in dec["tasks"]:
        print(f"{a.task} already decided: {dec['tasks'][a.task]['chosen_size']} px (not decided again)"); return
    V = pd.read_parquet(bank / "views.parquet"); V = V[(V.status == "ok") & (V.task == a.task) & (V.partition == "train")]
    if a.cohort == "pilot":
        rm = pd.read_csv(a.map); V = V[V.view_id.isin(set(rm.view_id[rm.in_pilot]))]
    need = ["audit_bright_spots_native", "audit_bright_spot_retention", "audit448_bright_spot_retention", "audit672_bright_spot_retention"]
    miss = [c for c in need if c not in V]
    if miss:
        raise SystemExit(f"views.parquet lacks {miss}: extract with package 1.3.1 or later")
    U = V[V.audit_bright_spots_native >= MIN_NATIVE]
    med = {s: float(np.median(U[c].astype(float))) for s, c in ((224, need[1]), (448, need[2]), (672, need[3]))} if len(U) else {}
    q = {s: [float(x) for x in np.percentile(U[c].astype(float), [25, 75])] for s, c in ((224, need[1]), (448, need[2]), (672, need[3]))} if len(U) else {}
    if not med:
        raise SystemExit("no view with enough native bright spots")
    if med[224] >= THRESH:
        size, why = 224, "median retention at 224 >= 0.5"
    elif med[448] >= THRESH:
        size, why = 448, "median retention at 224 < 0.5 and at 448 >= 0.5"
    elif med[672] >= THRESH:
        size, why = 672, "median retention < 0.5 at 224 and 448, >= 0.5 at 672"
    else:
        size, why = 448, "median retention < 0.5 at every size; 448 kept and reported as a limitation"
    dec["tasks"][a.task] = {"chosen_size": size, "reason": why, "cohort": a.cohort, "views": int(len(V)), "views_with_enough_native_spots": int(len(U)),
                            "median_retention": med, "iqr_retention": q,
                            "median_downscale_factor": {224: float(V.audit_downscale_factor.median()), 448: float(V.audit448_downscale_factor.median())},
                            "decided_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    json.dump(dec, open(out, "w"), indent=1)
    print(json.dumps(dec["tasks"][a.task], indent=1))
    if size == 672:
        print("672 chosen: make resnet18_672 embeddings for this task before development (not automatic)")
    applied = fb.apply_resolution_decision(bank) if size in (224, 448) else None
    man_p = bank / "manifest.json"
    if man_p.exists():
        man = json.load(open(man_p)); man["resolution_decision"] = applied
        for f in ("embeddings__resnet18.npy", "embeddings__resnet18_224.npy", "resolution_decision.json"):
            if (bank / f).exists():
                man["files"][f] = {"bytes": (bank / f).stat().st_size, "sha256": fb.sha256_file(bank / f)}
        json.dump(man, open(man_p, "w"), indent=1, default=str)
    print("applied:", applied)


if __name__ == "__main__":
    main()
