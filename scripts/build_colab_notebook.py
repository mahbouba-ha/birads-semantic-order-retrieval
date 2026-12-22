"""Build the self-contained, staged Google Colab notebook colab/CBIS_DDSM_IDC_staged.ipynb from this package's code.

  python scripts/build_colab_notebook.py

Every source file the workflow needs is written into the notebook as a %%writefile cell, so the notebook runs with
nothing but the four CBIS-DDSM description CSVs on Google Drive. Rebuild it after changing any file listed in FILES.
"""
from pathlib import Path

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

ROOT = Path(__file__).resolve().parents[1]
FILES = ["src/cbisret.py", "src/idcload.py", "src/featurebank.py", "src/encoders.py", "src/audit.py", "src/stages.py",
         "config/frozen_protocol.yaml", "scripts/10_idc_map.py", "scripts/11_extract_features.py", "scripts/12_add_encoder.py",
         "scripts/13_gallery.py", "scripts/run_pipeline.py", "scripts/run_confirmatory.py", "src/confirm.py", "config/confirmatory_lock.json",
         "notebooks_src/08_development_selection.py", "notebooks_src/09_confirmatory_evaluation.py",
         "notebooks_src/_setup.py", "notebooks_src/02b_feature_bank.py", "notebooks_src/03_lesion_dataset.py",
         "notebooks_src/04_concept_training.py", "notebooks_src/05_concept_calibration.py",
         "notebooks_src/06_retrieval_and_baselines.py", "notebooks_src/07_statistical_analysis.py",
         "results/protocol_descriptor_only/pilot_patients.csv"]

INTRO = """# CBIS-DDSM from NCI Imaging Data Commons, in stages, without downloading the collection

Objects are streamed from IDC into memory and only a compact feature bank is kept on your Google Drive. The work runs
in **stages**. Each stage is resumable, and a stage starts only after the previous stage's gate has passed.

| Stage | Views | New download (IDC sizes) | What it establishes |
| --- | --- | --- | --- |
| 0 connectivity | 4 (1 malignant mass + 1 benign calcification, both views) | 85 MB | IDC is readable from this runtime; DICOM decodes; crop and mask found by pixel content |
| 1 image integrity | 20 (10 two-view training lesions: mass and calcification; benign, benign without callback, malignant) | 583 MB, including 288 MB of full mammograms for the correspondence check | your visual review of crops, masks and model inputs; each lesion's CC crop located in its full mammogram at the mask's box |
| 2 technical pilot | 100 | 1,389 MB | embeddings for every encoder; deliberate interruption and resume; resource figures |
| 3 scientific pilot | 462 streamed: the 452 pilot views + the 10 calcification views of stage 1 | 6,186 MB | the frozen methodology on the 452-view pilot cohort only (the 10 calcification views are engineering integrity samples and never enter it), and the protocol's pilot stop rule |
| 4 full extraction | 3,568 | 52,925 MB | everything, test partitions included; then section J: development selection, and the single confirmatory evaluation only when you allow it |

**Before you start:** put the four CSVs in `MyDrive/cbis_ddsm_idc/csv/`. A CPU runtime is enough up to stage 3 with
the default encoders. A T4 GPU shortens the embedding step and is useful if you add Mammo-CLIP.

**How to use:** set `STAGE` in the settings cell, then run all cells. Run stage 0, read its gate, then set `STAGE = 1`, and so on.
After stage 1, look at the gallery. If crops, masks and model inputs look right, set `VISUAL_REVIEW_CONFIRMED = True`
and run the gate cell again.

Protocol: `config/frozen_protocol.yaml` (version 1.1.0). The scientific thresholds are not touched by anything here.
ResNet-18 (ImageNet) is the primary controlled backbone. ResNet-50 (ImageNet) and DINOv2 ViT-S/14 are mandatory visual
baselines for HI; Mammo-CLIP B5 is a domain-specific baseline, off by default. HI's baseline is chosen on development
data in section J, never on test results.

Evidence levels, kept apart in every output: synthetic software validation (the package's own tests), real-image
technical validation (stages 0 to 3 here), experimental effectiveness (pilot, development, and the single confirmatory
evaluation), independent clinical validation (reader study, external cohort: not part of this notebook)."""


def main():
    cells = [new_markdown_cell(INTRO)]
    cells.append(new_code_cell('''# ---- settings ----
STAGE = 0                                  # 0, 1, 2, 3, 4: run one stage at a time
ENCODERS = ["resnet18", "resnet18_448"] if STAGE == 0 else ["resnet18", "resnet18_448", "resnet50", "dinov2_vits14"]   # resnet18_448: protocol 1.1.1 A4 (input resolution)
USE_MAMMOCLIP = False                      # True: download the Mammo-CLIP B5 checkpoint (1.65 GB, CC BY 4.0) to this runtime and add it
VISUAL_REVIEW_CONFIRMED = False            # stage 1 only: set True after you have looked at the gallery
OVERRIDE_REASON = None                     # a written reason to start a stage whose predecessor failed its gate (logged)
DRIVE_ROOT = "/content/drive/MyDrive/cbis_ddsm_idc"
BACKEND = "auto"                           # auto: Google Cloud bucket idc-open-data, falling back to the AWS copy if listing fails; or "gcs" / "s3"
CACHE_MAX_MB = 0                           # 0 = no disk cache: every DICOM object is decoded from memory and discarded
RUN_EXPLORATORY_ENCODERS_AT_STAGE3 = True  # also run the pilot methodology on the baseline encoders (labelled: no gate on the pilot)
RUN_DEVELOPMENT = False                    # stage 4 only, after its gate passed: section J, development selection (training partition only)
CONFIRM_UNBLIND = False                    # section J: the ONE confirmatory evaluation on the test partition. Set True only after you have
                                           # read development_selection.json and accepted protocol 1.1.0 (amendment_1_1_0) as it stands
RERUN_REASON = None                        # a written reason, only if the confirmatory evaluation must be run again (recorded)
# ---- software-test hooks: leave these alone ----
import os, sys
TEST_BASE_URL = os.environ.get("CBIS_TEST_BASE_URL"); TEST = bool(os.environ.get("CBIS_TEST_ROOT"))
WEIGHTS = "pretrained"
if TEST:
    DRIVE_ROOT = os.environ["CBIS_TEST_ROOT"]; WEIGHTS = "none"; STAGE = int(os.environ.get("CBIS_TEST_STAGE", STAGE))
    VISUAL_REVIEW_CONFIRMED = os.environ.get("CBIS_TEST_VISUAL_OK") == "1"; USE_MAMMOCLIP = os.environ.get("CBIS_TEST_MAMMOCLIP") == "1"
    ENCODERS = os.environ.get("CBIS_TEST_ENCODERS", ",".join(ENCODERS)).split(",")
    RUN_DEVELOPMENT = os.environ.get("CBIS_TEST_DEVELOP") == "1"; CONFIRM_UNBLIND = os.environ.get("CBIS_TEST_UNBLIND") == "1"
    BACKEND = os.environ.get("CBIS_TEST_BACKEND", BACKEND)
IN_COLAB = "google.colab" in sys.modules
print("Colab:", IN_COLAB, "| stage:", STAGE, "| encoders:", ENCODERS, "| Mammo-CLIP:", USE_MAMMOCLIP, "| test endpoint:", TEST_BASE_URL)'''))
    cells.append(new_code_cell('''import subprocess, json
import importlib.util, importlib.metadata as md
# install only what this runtime lacks (Colab already has torch, torchvision, numpy, pandas, scipy, scikit-learn, matplotlib,
# pyarrow, OpenCV, psutil, PyYAML, transformers and huggingface_hub; reinstalling them can break its builds)
REQ = {"idc_index": "idc-index==0.13.7", "pydicom": "pydicom", "jupytext": "jupytext", "nbclient": "nbclient", "pyarrow": "pyarrow", "psutil": "psutil",
       "yaml": "pyyaml", "cv2": "opencv-python-headless", "scipy": "scipy", "sklearn": "scikit-learn", "matplotlib": "matplotlib", "torch": "torch", "torchvision": "torchvision"}
if "dinov2_vits14" in ENCODERS: REQ["transformers"] = "transformers"
if USE_MAMMOCLIP: REQ.update({"timm": "timm", "huggingface_hub": "huggingface_hub"})
need = [pip for mod, pip in REQ.items() if importlib.util.find_spec(mod) is None]
if need:
    r = subprocess.run([sys.executable, "-m", "pip", "install", "-q"] + need, capture_output=True, text=True)
    if r.returncode and "idc-index==0.13.7" in need:   # the pinned version (IDC data release v25, used for the verified mapping) is not installable here
        print("idc-index 0.13.7 could not be installed; installing the latest (the mapping step records its version and data release)")
        r = subprocess.run([sys.executable, "-m", "pip", "install", "-q"] + [p if p != "idc-index==0.13.7" else "idc-index" for p in need], capture_output=True, text=True)
    print(r.stdout[-800:], r.stderr[-1500:]); assert r.returncode == 0, "pip install failed"
ENV = {"python": sys.version.split()[0], "installed_now": need}
for dist in ("idc-index", "idc-index-data", "pydicom", "torch", "torchvision", "numpy", "pandas", "scikit-learn", "pyarrow", "transformers", "timm"):
    try: ENV[dist] = md.version(dist)
    except md.PackageNotFoundError: ENV[dist] = None
print(json.dumps(ENV, indent=1))
if IN_COLAB:
    from google.colab import drive
    drive.mount("/content/drive")
from pathlib import Path
DRIVE = Path(DRIVE_ROOT); CSV = DRIVE / "csv"; BANK = DRIVE / "bank"; MAPDIR = DRIVE / "idc_mapping"
if TEST and os.environ.get("CBIS_TEST_BANK"): BANK = Path(os.environ["CBIS_TEST_BANK"])   # software test of section J only
for d in (DRIVE, CSV, BANK, MAPDIR):
    d.mkdir(parents=True, exist_ok=True)
need = ["mass_case_description_train_set.csv", "mass_case_description_test_set.csv", "calc_case_description_train_set.csv", "calc_case_description_test_set.csv"]
missing = [f for f in need if not (CSV / f).exists()]
assert not missing, f"Put these files in {CSV}: {missing}"
PKG_PARENT = Path("/content") if IN_COLAB else DRIVE / "code"; PKG = PKG_PARENT / "cbis_pipeline"
for sub in ("src", "config", "scripts", "notebooks_src", "results/protocol_descriptor_only"):
    (PKG / sub).mkdir(parents=True, exist_ok=True)
os.chdir(PKG_PARENT); print("code goes to", PKG, "| bank:", BANK)
json.dump(ENV, open(DRIVE / f"environment_stage{STAGE}.json", "w"), indent=1)'''))
    cells.append(new_markdown_cell("## Package code\nThe same files as in `cbis_retrieval_pipeline_v1.3.2.zip`, written to the runtime (not to Drive), so each session uses exactly this version. The confirmatory code is checked byte for byte against `config/confirmatory_lock.json` before it may run."))
    for f in FILES:
        cells.append(new_code_cell(f"%%writefile cbis_pipeline/{f}\n" + (ROOT / f).read_text()))
    cells.append(new_markdown_cell("## A. Mapping and stage plan (index only, no images; runs once)"))
    cells.append(new_code_cell('''if not (MAPDIR / "idc_row_map.csv").exists():
    r = subprocess.run([sys.executable, str(PKG / "scripts/10_idc_map.py"), "--csv-dir", str(CSV), "--out", str(MAPDIR)], capture_output=True, text=True)
    print(r.stdout[-1500:], r.stderr[-1500:]); assert r.returncode == 0
sys.path.insert(0, str(PKG / "src")); import importlib, pandas as pd, stages as st, idcload as il
from idc_index import IDCClient
c = IDCClient(); cb = c.index[c.index.collection_id == "cbis_ddsm"]; sizes = dict(zip(cb.SeriesInstanceUID, cb.series_size_MB))
rm = pd.read_csv(MAPDIR / "idc_row_map.csv"); pp = set(pd.read_csv(PKG / "results/protocol_descriptor_only/pilot_patients.csv").patient_id)
plan, prev = [], set()
for s_ in range(5):
    v = st.select_views(rm, s_, pp); e = st.transfer_estimate(rm, set(v) - prev, sizes, full=(s_ == 1)); prev |= set(v)
    plan.append({"stage": s_, "name": st.STAGES[s_], "views": len(v), "new_MB (IDC sizes)": e["total_MB"]})
roles = st.view_roles(rm, pp); s3v = set(st.select_views(rm, 3, pp))
print("stage-3 views by role:", roles[roles.view_id.isin(s3v)].role.value_counts().to_dict())
gates = st.load_gates(BANK)
for p_ in plan:
    g = gates.get(str(p_["stage"])); p_["gate"] = "not run" if not g else ("PASSED" if g["passed"] else "failed: " + ", ".join(g["failed"]))
print(pd.DataFrame(plan).to_string(index=False))'''))
    cells.append(new_markdown_cell("## B. Is IDC reachable from here? (a real read of one object; stops if not)"))
    cells.append(new_code_cell('''import time
s = cb[(cb.SeriesDescription == "cropped images") & (cb.instanceCount == 1)].sort_values("series_size_MB").iloc[0]
if TEST_BASE_URL:   # software test: a series the local mock serves
    s = cb[cb.SeriesInstanceUID == rm[rm.view_id.isin(st.select_views(rm, 0, pp))].crop_series_uid.iloc[0]].iloc[0]
remote = il.IDCRemote(BACKEND, base_url=TEST_BASE_URL); t = time.time(); feas = {"backend": BACKEND, "series": s.SeriesInstanceUID, "idc_data_release": c.get_idc_version()}
try:
    items = remote.list_series(s.aws_bucket, s.crdc_series_uuid); data, md5 = remote.fetch(s.aws_bucket, items[0]["key"], items[0]["md5"])
    arr, meta = il.decode(data)
    feas.update({"ok": True, "objects_listed": len(items), "bytes": len(data), "md5_matches_store": bool(items[0]["md5"]) and md5 == items[0]["md5"],
                 "shape": list(arr.shape), "dtype": str(arr.dtype), "photometric": meta["PhotometricInterpretation"],
                 "SeriesInstanceUID_matches": meta["SeriesInstanceUID"] == s.SeriesInstanceUID, "seconds": round(time.time() - t, 2),
                 "backend_used": remote.backend, "backend_fallback": remote.stats.fallback, "transfer_syntax": meta.get("TransferSyntaxUID")})
except Exception as e:
    feas.update({"ok": False, "error": f"{type(e).__name__}: {e}"})
json.dump(feas, open(DRIVE / f"feasibility_{BACKEND}.json", "w"), indent=1); print(json.dumps(feas, indent=1))
assert feas["ok"], "IDC could not be read from this runtime: set BACKEND = 's3' and run again, or send feasibility_*.json"'''))
    cells.append(new_markdown_cell("## C. Optional: Mammo-CLIP checkpoint (licence CC BY 4.0 on the model card; pretrained on UPMC and VinDr-Mammo, not on CBIS-DDSM)"))
    cells.append(new_code_cell('''MAMMOCLIP_CKPT = None
if USE_MAMMOCLIP and not TEST:
    from huggingface_hub import hf_hub_download
    MAMMOCLIP_CKPT = hf_hub_download("shawn24/Mammo-CLIP", "Pre-trained-checkpoints/b5-model-best-epoch-7.tar", local_dir="/content/mammoclip")
    print("checkpoint at", MAMMOCLIP_CKPT, "(its SHA-256 is recorded in the bank manifest; the loader refuses a checkpoint that does not fully match the backbone)")
encs = ENCODERS + (["mammoclip_b5"] if USE_MAMMOCLIP else [])'''))
    cells.append(new_markdown_cell(f"## D. Run the selected stage (resumable: run this cell again after any interruption)"))
    cells.append(new_code_cell('''cmd = [sys.executable, "-u", str(PKG / "scripts/11_extract_features.py"), "--bank", str(BANK), "--csv-dir", str(CSV), "--map", str(MAPDIR / "idc_row_map.csv"),
       "--stage", str(STAGE), "--encoders", ",".join(encs), "--weights", WEIGHTS, "--backend", BACKEND, "--cache-dir", "/tmp/idc_cache",
       "--cache-max-mb", str(CACHE_MAX_MB)] + (["--mammoclip-ckpt", MAMMOCLIP_CKPT] if MAMMOCLIP_CKPT else []) \\
      + (["--base-url", TEST_BASE_URL] if TEST_BASE_URL else []) + (["--override-reason", OVERRIDE_REASON] if OVERRIDE_REASON else [])
p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
for line in p.stdout:
    print(line, end="")
rc = p.wait(); print("exit code", rc)'''))
    cells.append(new_markdown_cell("## E. Stages 0 and 1: look at the real images before anything else\nEach row: the cropped ROI, the ROI mask in its full-image frame with its box, the 224 x 224 model input, and for CC views the full mammogram with the mask box (orange) and where the crop was found (cyan). Check: crop and mask show the same lesion; the mask box falls on the lesion; nothing is inverted; the model input still shows the lesion (and, for calcifications, the calcifications)."))
    cells.append(new_code_cell('''if STAGE in (0, 1):
    r = subprocess.run([sys.executable, str(PKG / "scripts/13_gallery.py"), "--bank", str(BANK)], capture_output=True, text=True); print(r.stderr[-800:])
    from IPython.display import Image, display
    for f in sorted((BANK / "inspection").glob("gallery_page*.png")):
        display(Image(filename=str(f)))
    a = pd.read_csv(BANK / "preprocessing_audit.csv")
    cols = ["view_id", "pathology", "audit_photometric", "audit_rows", "audit_cols", "audit_downscale_factor", "audit_pad_fraction_224",
            "audit_frac_clipped_high", "audit_bright_spot_retention", "audit_inverted_monochrome1"]
    print(a[[c for c in cols if c in a]].to_string(index=False))'''))
    cells.append(new_markdown_cell("## F. Stage 3: the frozen methodology on the pilot (primary encoder first; then exploratory encoders)"))
    cells.append(new_code_cell('''if STAGE == 3:
    import shutil
    # protocol 1.1.1 A4: the mass input resolution is decided on the 452 pilot views (label-free) before the pilot analysis
    r = subprocess.run([sys.executable, str(PKG / "scripts/14_resolution_decision.py"), "--bank", str(BANK), "--task", "mass", "--cohort", "pilot",
                        "--map", str(MAPDIR / "idc_row_map.csv")], capture_output=True, text=True); print(r.stdout[-1500:], r.stderr[-800:])
    for enc in ["resnet18"] + ([e for e in encs if e != "resnet18"] if RUN_EXPLORATORY_ENCODERS_AT_STAGE3 else []):
        run_name = ("smoke_test_colab__" if TEST else "pilot_idc__") + enc
        r = subprocess.run([sys.executable, str(PKG / "scripts/run_pipeline.py"), "--run", run_name, "--csv-dir", str(CSV), "--feature-bank", str(BANK),
                            "--encoder", enc, "--weights", WEIGHTS], capture_output=True, text=True)
        print(enc, "(PRIMARY)" if enc == "resnet18" else "(exploratory, no gate)", r.stdout[-600:], r.stderr[-1500:] if r.returncode else ""); assert r.returncode == 0
        dst = DRIVE / "results" / ("pilot_idc__" + enc); shutil.rmtree(dst, ignore_errors=True)
        shutil.copytree(PKG / "results" / run_name, dst, ignore=shutil.ignore_patterns("cache"))
        print(json.load(open(dst / "07_pilot_stop_rule.json")))
    print("The stage-3 gate below reads the primary encoder's stop rule.")'''))
    cells.append(new_markdown_cell("## F2. Stage 4: calcification input resolution (protocol 1.1.1 A4, training views, label-free)"))
    cells.append(new_code_cell('''if STAGE == 4:
    r = subprocess.run([sys.executable, str(PKG / "scripts/14_resolution_decision.py"), "--bank", str(BANK), "--task", "calc", "--cohort", "train",
                        "--map", str(MAPDIR / "idc_row_map.csv")], capture_output=True, text=True); print(r.stdout[-1500:], r.stderr[-800:])'''))
    cells.append(new_markdown_cell("## G. Gate of the selected stage (run this cell again after the stage-1 review)"))
    cells.append(new_code_cell('''stop_rule = DRIVE / "results" / "pilot_idc__resnet18" / "07_pilot_stop_rule.json"
g = [sys.executable, str(PKG / "scripts/11_extract_features.py"), "--bank", str(BANK), "--csv-dir", str(CSV), "--map", str(MAPDIR / "idc_row_map.csv"),
     "--stage", str(STAGE), "--encoders", ",".join(encs), "--gate-only"] + (["--visual-review-confirmed"] if VISUAL_REVIEW_CONFIRMED else []) \\
    + (["--stop-rule-json", str(stop_rule)] if STAGE == 3 else [])
r = subprocess.run(g, capture_output=True, text=True); print(r.stdout[-1500:], r.stderr[-800:])'''))
    cells.append(new_markdown_cell("## H. Integrity, preprocessing audit, resources, and the cost of the next stages (measured)"))
    cells.append(new_code_cell('''rep = json.load(open(BANK / "extraction_report.json")); cum = rep["cumulative_over_runs"]
print("INTEGRITY", json.dumps(rep["integrity"], indent=1)); print("PREPROCESSING AUDIT", json.dumps(rep["preprocessing_audit"], indent=1))
print("RESOURCES", json.dumps({**cum, "bank": rep["bank"], "this_run_latency_p50_p95_s": (rep["this_run"]["view_latency_s_p50"], rep["this_run"]["view_latency_s_p95"]),
                               "this_run_gpu_peak_mb": rep["this_run"]["gpu_peak_mb"]}, indent=1, default=str))
spv = cum["seconds_per_view"]; mbv = rep["bank"]["MB_on_disk"] / max(rep["bank"]["views_ok"], 1)
done = set(json.load(open(BANK / "manifest.json")).get("files", {}) and pd.read_parquet(BANK / "views.parquet").view_id)
proj = []
for s_ in range(STAGE + 1, 5):
    v = set(st.select_views(rm, s_, pp)) - done; e = st.transfer_estimate(rm, v, sizes)
    proj.append({"stage": s_, "new_views": len(v), "MB_to_stream (IDC sizes)": e["roi_and_crop_MB"], "projected_hours": round(len(v) * spv / 3600, 2) if spv else None,
                 "projected_bank_MB_added": round(len(v) * mbv, 1)})
P_ = pd.DataFrame(proj); P_.to_csv(DRIVE / f"projection_after_stage{STAGE}.csv", index=False); print(P_.to_string(index=False))
print("projection = measured seconds per view (all runs so far) x views; it assumes the same runtime, encoders and network")'''))
    cells.append(new_markdown_cell("""## Evidence pack (stages 0 and 1)
One folder and one zip file on your Drive with everything that shows what happened to the real images: for each view
the ROI crop, the ROI mask and the 224 x 224 model input as PNG files, the ResNet-18 feature vectors (CSV), the
integrity report, the gate, the preprocessing audit, the measured resources and the software versions. These are
real-image technical validation: they show the images were read and processed correctly, not that the method works."""))
    cells.append(new_code_cell('''if STAGE in (0, 1):
    import shutil, zipfile
    import numpy as np, pandas as pd
    from PIL import Image as PILImage
    EV = DRIVE / f"evidence_stage{STAGE}"; shutil.rmtree(EV, ignore_errors=True); (EV / "images").mkdir(parents=True)
    level = "SYNTHETIC SOFTWARE VALIDATION - NOT A RESULT" if TEST else "REAL-IMAGE TECHNICAL VALIDATION (no effectiveness claim)"
    (EV / "EVIDENCE_LEVEL.txt").write_text(level + "\\n")
    def png(a, f):
        a = np.asarray(a, np.float32); lo, hi = np.nanmin(a), np.nanmax(a)
        PILImage.fromarray(((a - lo) / (hi - lo + 1e-9) * 255).astype(np.uint8)).save(f)
    for f in sorted((BANK / "inspection").glob("*.npz")):
        z = np.load(f, allow_pickle=False); stem = f.stem
        png(z["crop_thumb"], EV / "images" / f"{stem}__roi_crop.png"); png(z["mask_thumb"], EV / "images" / f"{stem}__roi_mask.png")
        png(z["input224"], EV / "images" / f"{stem}__model_input_224.png")
    for f in sorted((BANK / "inspection").glob("gallery_page*.png")):
        shutil.copy(f, EV / f.name)
    vids = np.load(BANK / "view_ids.npy"); E18 = np.load(BANK / "embeddings__resnet18.npy")
    pd.DataFrame(E18, index=pd.Index(vids, name="view_id"), columns=[f"f{i}" for i in range(E18.shape[1])]).to_csv(EV / "resnet18_features.csv")
    for src_ in [BANK / "stage_gates.json", BANK / "extraction_report.json", BANK / "preprocessing_audit.csv", BANK / "manifest.json",
                 BANK / "resource_log.csv", MAPDIR / "idc_mapping_report.json", DRIVE / f"environment_stage{STAGE}.json"] + sorted(DRIVE.glob("feasibility_*.json")):
        if src_.exists():
            shutil.copy(src_, EV / src_.name)
    zp = DRIVE / f"evidence_stage{STAGE}.zip"
    with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as zf:
        for f in sorted(EV.rglob("*")):
            if f.is_file():
                zf.write(f, f.relative_to(EV.parent))
    print(level); print("views:", list(vids)); print("feature vectors:", E18.shape, "| finite:", bool(np.isfinite(E18).all()))
    print("evidence pack:", zp, round(zp.stat().st_size / 1e6, 2), "MB")'''))
    cells.append(new_markdown_cell("## I. Later: add an encoder without a new full pass\n`protocol224` encoders are computed from the stored 224 crops (no download). Mammo-CLIP re-streams only the verified crop object of each view (`verified_pairs.parquet`); the report compares the bytes downloaded with what a full pass would have needed."))
    cells.append(new_code_cell('''ADD_ENCODER = None   # e.g. "mammoclip_b5" (set USE_MAMMOCLIP = True and run section C first) or "resnet50"
if ADD_ENCODER:
    cmd = [sys.executable, str(PKG / "scripts/12_add_encoder.py"), "--bank", str(BANK), "--csv-dir", str(CSV), "--map", str(MAPDIR / "idc_row_map.csv"),
           "--encoder", ADD_ENCODER, "--weights", WEIGHTS, "--backend", BACKEND] + (["--mammoclip-ckpt", MAMMOCLIP_CKPT] if MAMMOCLIP_CKPT else []) \\
          + (["--base-url", TEST_BASE_URL] if TEST_BASE_URL else [])
    r = subprocess.run(cmd, capture_output=True, text=True); print(r.stdout[-2500:], r.stderr[-1500:])'''))
    cells.append(new_markdown_cell("""## J. Stage 4 only: development selection, then the single confirmatory evaluation

**Development** (`RUN_DEVELOPMENT = True`) uses the training partition only: concept fidelity (HF), the strongest visual
baseline for HI (chosen here, on development data), and power before unblinding (from test *descriptors* only; no
test image or embedding is read). Read `results/<run>/development/development_selection.json` afterwards.

**Confirmatory evaluation** (`CONFIRM_UNBLIND = True`) runs once. Before reading any test embedding it checks that the
code matches `config/confirmatory_lock.json` byte for byte and that the development record is unchanged, then writes
`UNBLINDING_RECORD.json` on your Drive. A second run is refused unless `RERUN_REASON` is set; every attempt is kept
and listed. Its output is experimental effectiveness on a held-out partition, not clinical validation."""))
    cells.append(new_code_cell('''RES_DIR = DRIVE / "results"; RUN_NAME = ("smoke_test_colab_confirm" if TEST else "full_idc")
v = subprocess.run([sys.executable, str(PKG / "scripts/run_confirmatory.py"), "lock", "--verify"], capture_output=True, text=True); print(v.stdout, v.stderr[-500:])
base = [sys.executable, "-u", str(PKG / "scripts/run_confirmatory.py")]; common = ["--run", RUN_NAME, "--csv-dir", str(CSV), "--feature-bank", str(BANK), "--results-dir", str(RES_DIR)]
if STAGE == 4 and RUN_DEVELOPMENT:
    g4 = st.load_gates(BANK).get("4")
    assert TEST or (g4 and g4["passed"]), "stage 4's gate has not passed"
    r = subprocess.run(base + ["develop"] + common + (["--power-reps", "10"] if TEST else []), capture_output=True, text=True); print(r.stdout[-6000:], r.stderr[-2000:]); assert r.returncode == 0
    sel = json.load(open(RES_DIR / RUN_NAME / "development" / "development_selection.json"))
    print("HI baseline (development):", sel["hi_selected_baseline"], "| HF:", sel["HF"]["median_oof_auroc_pooled"], "| H1 status:", sel["power"]["h1_status"])
if STAGE == 4 and CONFIRM_UNBLIND:
    r = subprocess.run(base + ["evaluate"] + common + (["--rerun-reason", RERUN_REASON] if RERUN_REASON else []), capture_output=True, text=True)
    print(r.stdout[-8000:], r.stderr[-2000:])'''))
    nb = new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
                                             "colab": {"provenance": [], "toc_visible": True}, "language_info": {"name": "python"}})
    (ROOT / "colab").mkdir(exist_ok=True); out = ROOT / "colab" / "CBIS_DDSM_IDC_staged.ipynb"; nbformat.write(nb, out)
    old = ROOT / "colab" / "CBIS_DDSM_IDC_feature_bank.ipynb"
    if old.exists():
        old.unlink()   # superseded by the staged notebook
    print("wrote", out, f"({out.stat().st_size / 1024:.0f} kB, {len(cells)} cells)")


if __name__ == "__main__":
    main()
