"""Chain extraction stages 2-4 on REAL CBIS-DDSM images (IDC), the mass resolution decision and the protocol pilot.

  python scripts/run_real_stages_2_to_4.py --bank results/real_idc/bank --csv-dir CSV [--override-reason TEXT]

Order: stage 2 (technical pilot) -> stage 3 (462 views) -> mass resolution decision on the 452 pilot views
(protocol 1.1.1, A4) -> pilot notebooks 02b-07 (mass, pilot cohort) -> stage-3 gate with the pilot stop rule ->
stage 4 (all 3,568 views; refused by the stage gates if the pilot stop rule fired) -> calcification resolution
decision on calcification training views. Every step's output goes to results/real_idc/*.log. Nothing here touches
the test partition's labels: stage 4 extracts test images but no analysis reads them.
"""
import argparse, json, subprocess, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def run(cmd, log, env=None):
    t = time.time(); logp = ROOT / "results" / "real_idc" / log
    with open(logp, "a") as f:
        f.write(f"\n=== {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} {' '.join(cmd)}\n"); f.flush()
        r = subprocess.run(cmd, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT, env=env)
    print(f"{log}: exit {r.returncode} after {time.time() - t:.0f} s", flush=True)
    return r.returncode


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--bank", required=True); ap.add_argument("--csv-dir", required=True)
    ap.add_argument("--override-reason", default=None); ap.add_argument("--from-step", default="stage2")
    a = ap.parse_args(); py = sys.executable; bank = str(Path(a.bank).resolve())   # notebooks run from notebooks/: absolute path
    ext = [py, "scripts/11_extract_features.py", "--bank", bank, "--csv-dir", a.csv_dir, "--encoders", "resnet18,resnet18_448", "--backend", "gcs"]
    steps = ["stage2", "stage3", "mass_resolution", "pilot", "gate3", "stage4", "calc_resolution"]
    for s in steps[steps.index(a.from_step):]:
        if s == "stage2":
            rc = run(ext + ["--stage", "2"] + (["--override-reason", a.override_reason] if a.override_reason else []), "stage2_run.log")
        elif s == "stage3":
            rc = run(ext + ["--stage", "3"], "stage3_run.log")
        elif s == "mass_resolution":
            rc = run([py, "scripts/14_resolution_decision.py", "--bank", bank, "--task", "mass", "--cohort", "pilot"], "resolution_decision.log")
        elif s == "pilot":
            rc = run([py, "scripts/run_pipeline.py", "--run", "real_pilot_mass", "--csv-dir", a.csv_dir, "--feature-bank", bank,
                      "--task", "mass", "--cohort", "pilot", "--start", "02b_feature_bank"], "pilot_run.log")
        elif s == "gate3":
            rc = run(ext + ["--stage", "3", "--gate-only", "--stop-rule-json", str(ROOT / "results" / "real_pilot_mass" / "07_pilot_stop_rule.json")], "stage3_run.log")
            g = json.load(open(Path(bank) / "stage_gates.json")).get("3", {})
            print("stage 3 gate:", g.get("passed"), g.get("failed"), flush=True)
        elif s == "stage4":
            rc = run(ext + ["--stage", "4", "--batch", "32"], "stage4_run.log")
        elif s == "calc_resolution":
            rc = run([py, "scripts/14_resolution_decision.py", "--bank", bank, "--task", "calc", "--cohort", "train"], "resolution_decision.log")
        if rc != 0:
            print(f"stopped at {s}", flush=True); return


if __name__ == "__main__":
    main()
