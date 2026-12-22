# %% [markdown]
# Shared setup: paths come from environment variables so the same notebook runs on the pilot, the full data
# or the synthetic software-test fixture. RUN names the results subfolder.
# %%
import os, sys, json, yaml
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(os.environ.get("CBIS_ROOT", Path.cwd().parent)).resolve()
sys.path.insert(0, str(ROOT / "src")); import cbisret as cr
CFG = yaml.safe_load(open(ROOT / "config" / "frozen_protocol.yaml"))
CSV_DIR = os.environ["CBIS_CSV_DIR"]; DICOM_DIR = os.environ.get("CBIS_DICOM_DIR", "")
RUN = os.environ.get("CBIS_RUN", "pilot"); OUT = ROOT / "results" / RUN; OUT.mkdir(parents=True, exist_ok=True)
CACHE = OUT / "cache"; CACHE.mkdir(exist_ok=True)
SYNTHETIC = RUN.startswith("smoke_test")
TASK = os.environ.get("CBIS_TASK", "mass"); COHORT = os.environ.get("CBIS_COHORT", "pilot")   # pilot (mass training, 240 patients) | train (development)
assert TASK in ("mass", "calc") and COHORT in ("pilot", "train"), (TASK, COHORT)
assert not (COHORT == "pilot" and TASK != "mass"), "the protocol's scientific pilot is the 452 mass-training views of 240 patients"
F1, F2 = cr.FIELDS[TASK]
EVIDENCE = ("SYNTHETIC SOFTWARE VALIDATION - NOT A RESULT" if SYNTHETIC else
            "REAL IMAGES - TECHNICAL/PILOT VALIDATION (training data; no gate)" if COHORT == "pilot" else
            "REAL IMAGES - DEVELOPMENT (training partition, cross-validated; no gate)")
BANNER = f"{EVIDENCE} | task {TASK} | cohort {COHORT}"
def select_rows():
    rows = cr.load_rows(CSV_DIR, TASK, "train")
    if COHORT == "pilot":
        pilot = set(pd.read_csv(ROOT / "results/protocol_descriptor_only/pilot_patients.csv").patient_id)
        rows = rows[rows.patient_id.isin(pilot)]
    return rows.reset_index(drop=True)
print(BANNER, "|", OUT)
