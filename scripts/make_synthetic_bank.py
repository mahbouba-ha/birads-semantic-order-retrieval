"""SOFTWARE TEST ONLY: a consolidated feature bank with synthetic embeddings for all 3,568 views, so that notebooks 08 and
09 (development selection, lock, confirmatory evaluation) can be exercised end to end without real images.

  python scripts/make_synthetic_bank.py --csv-dir <csv> --out <bank> --mode signal     (planted concept + severity signal)
  python scripts/make_synthetic_bank.py --csv-dir <csv> --out <bank> --mode null       (pure noise: H1 should not pass)

'signal': each view's embedding is a random projection of its radiologist concept labels plus a pathology-aligned
shift along each concept's direction (the section-6 severity construction) plus lesion- and view-level noise.
Encoders differ only in dimension and noise level. Nothing produced from this bank is a result about CBIS-DDSM.
"""
import argparse, hashlib, json, sys, time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "src"))
import cbisret as cr  # noqa: E402

ENC = {"resnet18": (512, 1.0), "resnet50": (2048, 0.8), "dinov2_vits14": (384, 1.3)}


def sha(p):
    h = hashlib.sha256(); h.update(Path(p).read_bytes()); return h.hexdigest()


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--csv-dir", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--mode", choices=["signal", "null"], default="signal"); ap.add_argument("--shift", type=float, default=0.6)
    ap.add_argument("--encoders", default="resnet18,resnet50,dinov2_vits14"); ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True); rng = np.random.default_rng(a.seed)
    encs = a.encoders.split(","); vids, lat = [], []
    for task in ("mass", "calc"):
        tr = cr.load_rows(a.csv_dir, task, "train"); voc = cr.vocabulary(tr, task)
        for part in ("train", "test"):
            r = cr.load_rows(a.csv_dir, task, part); Y, _ = cr.view_label_matrix(r, task, voc)
            if part == "train":
                y = tr.y.values.astype(float)[:, None]; Yt, _ = cr.view_label_matrix(tr, task, voc)
                sign = np.sign((Yt * y).mean(0) - Yt.mean(0) * y.mean() + 1e-9)
            yy = r.y.values.astype(float)[:, None]
            ln = rng.standard_normal((r.lesion_id.nunique(), Y.shape[1])); lidx = pd.factorize(r.lesion_id)[0]
            u = (2 * Y - 1) + 0.7 * ln[lidx] + (a.shift * sign[None, :] * (2 * yy - 1) if a.mode == "signal" else 0)
            if a.mode == "null":
                u = rng.standard_normal(u.shape)
            pad = np.zeros((len(r), 64)); k0 = 0 if task == "mass" else 32; pad[:, k0:k0 + u.shape[1]] = u
            vids += list(r.view_id); lat.append(pad)
    Lat = np.vstack(lat); files = {}
    for e in encs:
        d, s = ENC[e]; W = np.random.default_rng(int(hashlib.md5(e.encode()).hexdigest()[:8], 16)).standard_normal((Lat.shape[1], d)) / 8.0
        Emb = (Lat @ W + s * rng.standard_normal((len(Lat), d))).astype(np.float32)
        if a.mode == "null":
            Emb = rng.standard_normal((len(Lat), d)).astype(np.float32)
        np.save(out / f"embeddings__{e}.npy", Emb)
    np.save(out / "view_ids.npy", np.array(vids, dtype=str))
    pd.DataFrame({"view_id": vids, "status": "ok"}).to_parquet(out / "views.parquet", index=False)
    for f in sorted(out.glob("*")):
        if f.name != "manifest.json":
            files[f.name] = {"sha256": sha(f), "bytes": f.stat().st_size}
    man = {"schema_version": "1.1", "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "synthetic_software_test": True,
           "synthetic_mode": a.mode, "views_total": len(vids), "views_ok": len(vids), "encoders": encs,
           "config": {"encoders": {e: {"dim": ENC[e][0], "source": "SYNTHETIC (software test)", "pretrained": False} for e in encs}},
           "added_encoders": {}, "files": files}
    json.dump(man, open(out / "manifest.json", "w"), indent=1); print("synthetic bank:", out, len(vids), "views,", encs, a.mode)


if __name__ == "__main__":
    main()
