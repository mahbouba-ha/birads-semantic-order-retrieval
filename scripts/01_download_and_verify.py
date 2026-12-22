"""Download the CBIS-DDSM ROI-and-cropped-image series named in the four CSVs, then verify them.

Runs on a machine that can reach services.cancerimagingarchive.net (TCIA's public NBIA API; no account needed
for this public collection). Uses tcia_utils (TCIA's own Python client, `pip install tcia_utils`).

Steps
  1. manifest : list every series UID the CSVs reference (crop and mask paths) and join TCIA's series metadata
                (getSeries) and sizes (getSeriesSize). Writes manifest.csv and expected_storage.json. No images.
  2. download : downloadSeries(..., hash="y") into <out>/dicom/<SeriesInstanceUID>/ ; resumable (existing series skipped).
  3. verify   : per series, file count == TCIA ImageCount; MD5 against TCIA's md5 list when the zip provided one;
                SHA-256 of every file into checksums.csv; DICOM SeriesInstanceUID == folder name; PatientID == CSV folder.

Examples
  python scripts/01_download_and_verify.py manifest --csv-dir data/csv --out data/tcia
  python scripts/01_download_and_verify.py download --csv-dir data/csv --out data/tcia --subset pilot
  python scripts/01_download_and_verify.py download --csv-dir data/csv --out data/tcia --subset all
  python scripts/01_download_and_verify.py verify   --csv-dir data/csv --out data/tcia
"""
import argparse, hashlib, json, sys, time
from pathlib import Path
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import cbisret as cr

ROOT = Path(__file__).resolve().parents[1]


def csv_series(csv_dir, subset):
    frames = []
    for t in ("mass", "calc"):
        for s in ("train", "test"):
            d = cr.load_rows(csv_dir, t, s)
            if subset == "pilot":
                if (t, s) != ("mass", "train"):
                    continue
                pp = pd.read_csv(ROOT / "results" / "protocol_descriptor_only" / "pilot_patients.csv").patient_id
                d = d[d.patient_id.isin(pp)]
            for role in ("crop", "mask"):
                frames.append(pd.DataFrame({"task": t, "split": s, "role_claimed_by_csv": role,
                                            "series_uid": d[f"{role}_series_uid"], "csv_patient_folder": d["dicom_patient_folder"]}))
    m = pd.concat(frames).dropna(subset=["series_uid"]).drop_duplicates(["series_uid", "role_claimed_by_csv"])
    return m


def cmd_manifest(a):
    from tcia_utils import nbia
    m = csv_series(a.csv_dir, a.subset)
    meta = nbia.getSeries(collection="CBIS-DDSM", format="df")
    meta = meta.rename(columns={"SeriesInstanceUID": "series_uid"})
    keep = [c for c in ["series_uid", "PatientID", "SeriesDescription", "ImageCount", "FileSize", "Modality"] if c in meta.columns]
    m = m.merge(meta[keep], on="series_uid", how="left")
    uniq = m.drop_duplicates("series_uid")
    if "FileSize" not in m.columns or m["FileSize"].isna().any():
        sizes = []
        for u in uniq.series_uid:
            r = nbia.getSeriesSize(u, format="df"); time.sleep(0.05)
            sizes.append({"series_uid": u, "bytes": float(r["TotalSizeInBytes"].iloc[0]) if r is not None and len(r) else None})
        m = m.merge(pd.DataFrame(sizes), on="series_uid", how="left")
    else:
        m["bytes"] = m["FileSize"]
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    m.to_csv(out / "manifest.csv", index=False)
    u = m.drop_duplicates("series_uid")
    rep = {"series": int(len(u)), "series_not_found_in_tcia": int(u["ImageCount"].isna().sum()) if "ImageCount" in u else None,
           "images": float(u["ImageCount"].sum()) if "ImageCount" in u else None,
           "bytes": float(u["bytes"].sum()), "gigabytes": round(float(u["bytes"].sum()) / 1e9, 2),
           "by_subset_gb": u.groupby(["task", "split"])["bytes"].sum().div(1e9).round(2).to_dict().__repr__()}
    json.dump(rep, open(out / "expected_storage.json", "w"), indent=1)
    print(json.dumps(rep, indent=1))


def cmd_download(a):
    from tcia_utils import nbia
    out = Path(a.out); man = out / "manifest.csv"
    if not man.exists():
        cmd_manifest(a)
    m = pd.read_csv(man); uids = m.drop_duplicates("series_uid").series_uid.tolist()
    if a.subset == "pilot":
        allowed = set(csv_series(a.csv_dir, "pilot").series_uid); uids = [u for u in uids if u in allowed]
    print(f"{len(uids)} series to fetch into {out/'dicom'} (existing folders are skipped)")
    for i in range(0, len(uids), a.batch):
        nbia.downloadSeries(uids[i:i + a.batch], input_type="list", path=str(out / "dicom"), hash="y")


def _md5(p):
    h = hashlib.md5(); h.update(Path(p).read_bytes()); return h.hexdigest()


def cmd_verify(a):
    out = Path(a.out); m = pd.read_csv(out / "manifest.csv").drop_duplicates("series_uid")
    rows, sums = [], []
    for _, r in m.iterrows():
        f = out / "dicom" / r.series_uid
        if not f.exists():
            rows.append({"series_uid": r.series_uid, "status": "missing"}); continue
        files = sorted(f.glob("*.dcm"))
        md5_ok = None
        md5file = next(iter(f.glob("*md5*.csv")), None)
        if md5file is not None:
            ref = pd.read_csv(md5file); col_f = [c for c in ref.columns if "file" in c.lower() or "name" in c.lower()]
            col_h = [c for c in ref.columns if "md5" in c.lower() or "hash" in c.lower()]
            if col_f and col_h:
                refmap = dict(zip(ref[col_f[0]].astype(str).map(lambda s: Path(s).name), ref[col_h[0]].astype(str)))
                md5_ok = all(refmap.get(p.name, _md5(p)) == _md5(p) for p in files)
        uid_ok, pid_ok = True, True
        for p in files:
            _, meta = cr.read_dicom(p, pixels=False)
            uid_ok &= meta["SeriesInstanceUID"] == r.series_uid
            pid_ok &= str(meta["PatientID"]).strip() == str(r.get("csv_patient_folder", meta["PatientID"])).strip()
            sums.append({"series_uid": r.series_uid, "file": p.name, "sha256": hashlib.sha256(p.read_bytes()).hexdigest()})
        exp = r.get("ImageCount")
        rows.append({"series_uid": r.series_uid, "files": len(files), "expected": exp,
                     "count_ok": (pd.isna(exp) or len(files) == int(exp)), "md5_ok": md5_ok,
                     "series_uid_tag_ok": uid_ok, "patient_id_tag_ok": pid_ok,
                     "status": "ok" if (uid_ok and pid_ok and (pd.isna(exp) or len(files) == int(exp)) and md5_ok is not False) else "check"})
    V = pd.DataFrame(rows); V.to_csv(out / "integrity_report.csv", index=False); pd.DataFrame(sums).to_csv(out / "checksums.csv", index=False)
    print(V["status"].value_counts().to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("step", choices=["manifest", "download", "verify"])
    ap.add_argument("--csv-dir", required=True); ap.add_argument("--out", default="data/tcia")
    ap.add_argument("--subset", choices=["pilot", "all"], default="pilot"); ap.add_argument("--batch", type=int, default=50)
    a = ap.parse_args()
    {"manifest": cmd_manifest, "download": cmd_download, "verify": cmd_verify}[a.step](a)
