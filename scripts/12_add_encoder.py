"""Add an encoder's embeddings to an existing bank without repeating the full streaming pass.

  python scripts/12_add_encoder.py --bank BANK --csv-dir CSV --encoder resnet50            # from stored 224 crops: no download
  python scripts/12_add_encoder.py --bank BANK --csv-dir CSV --encoder mammoclip_b5 --mammoclip-ckpt b5-model-best-epoch-7.tar
                                                                                          # crop-only streaming from the verified manifest

Encoders of the 'protocol224' family (ResNet-18, ResNet-50, DINOv2) are computed from crops224_f16.npy: no network.
Encoders that need the raw crop (Mammo-CLIP) re-stream ONLY the verified crop object of each view, located through
verified_pairs.parquet; its MD5 and SOPInstanceUID must equal the manifest's. The bytes actually downloaded are compared
with what a full pass (crop + mask) would have needed, and both are written to add_encoder_<name>.json.
"""
import argparse, json, sys, time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
import cbisret as cr  # noqa: E402
import encoders as enc_mod  # noqa: E402
import featurebank as fb  # noqa: E402
import idcload as il  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bank", required=True); ap.add_argument("--csv-dir", required=True); ap.add_argument("--encoder", required=True, choices=list(enc_mod.REGISTRY))
    ap.add_argument("--map", default=str(ROOT / "results" / "idc_mapping" / "idc_row_map.csv"))
    ap.add_argument("--weights", default="pretrained"); ap.add_argument("--mammoclip-ckpt", default=None)
    ap.add_argument("--backend", default="auto", choices=["auto", "gcs", "s3"]); ap.add_argument("--base-url", default=None)
    ap.add_argument("--batch", type=int, default=32); ap.add_argument("--device", default="auto")
    a = ap.parse_args()
    import torch
    dev = ("cuda" if torch.cuda.is_available() else "cpu") if a.device == "auto" else a.device
    bank = fb.FeatureBank(a.bank); root = Path(a.bank); vids = list(np.load(root / "view_ids.npy"))
    have = set()
    for f in (root / "extra").glob(f"{a.encoder}-*.npz"):
        have |= set(np.load(f)["view_id"])
    if (root / f"embeddings__{a.encoder}.npy").exists():
        E0 = np.load(root / f"embeddings__{a.encoder}.npy"); have |= {v for v, row in zip(vids, E0) if np.isfinite(row).all()}
    todo = [v for v in vids if v not in have]
    torch.manual_seed(0); es = enc_mod.EncoderSet([a.encoder], device=dev, weights=a.weights, mammoclip_ckpt=a.mammoclip_ckpt)
    fam = enc_mod.REGISTRY[a.encoder]["family"]; t0 = time.time(); stats = il.NetStats(); full_pass_bytes = 0; mismatches = []
    print(f"{a.encoder} ({fam}): {len(todo)} of {len(vids)} views to embed | device {dev}", flush=True)
    if fam == "protocol224":
        Z = np.load(root / "crops224_f16.npy", mmap_mode="r"); pos = {v: i for i, v in enumerate(vids)}
        for b0 in range(0, len(todo), 256):
            part = todo[b0:b0 + 256]; E = es.embed_batch(np.asarray(Z[[pos[v] for v in part]], np.float32))[a.encoder]
            bank.write_extra(a.encoder, part, E, {**es.prov[a.encoder], "source_pixels": "stored crops224_f16 (float16)"})
    else:
        pairs = pd.read_parquet(root / "verified_pairs.parquet").set_index("view_id"); rm = pd.read_csv(a.map).set_index("view_id")
        remote = il.IDCRemote(a.backend, base_url=a.base_url, stats=stats)
        for b0 in range(0, len(todo), a.batch):
            part, raws, rows_ = [], [], []
            for v in todo[b0:b0 + a.batch]:
                rec = rm.loc[v].to_dict(); rec["view_id"] = v; mrow = pairs.loc[v]
                r = il.load_view(rec, remote, cr.classify_image, need_mask=False, manifest_row=mrow)
                full_pass_bytes += int(mrow["crop_bytes"]) + int(mrow["mask_bytes"])
                if r["status"] != "ok":
                    mismatches.append(v); continue
                part.append(v); raws.append(r["crop"]); rows_.append(int(mrow["mask_rows"]))
            if part:
                E = es.embed_batch(None, raws, rows_)[a.encoder]
                bank.write_extra(a.encoder, part, E, {**es.prov[a.encoder], "source_pixels": "crop-only re-streaming from verified_pairs.parquet"})
            print(f"  {min(b0 + a.batch, len(todo))}/{len(todo)} | {stats.bytes / 2**20:,.1f} MB downloaded", flush=True)
    man = json.load(open(root / "manifest.json"))
    man2 = bank.consolidate(man["config"])
    rep = {"encoder": a.encoder, "family": fam, "views_embedded": len(todo) - len(mismatches), "manifest_mismatches": mismatches,
           "seconds": round(time.time() - t0, 1), "gpu_peak_mb": es.gpu_peak_mb[a.encoder], "provenance": es.prov[a.encoder],
           "MB_downloaded": round(stats.bytes / 2**20, 2), "MB_a_full_pass_would_download": round(full_pass_bytes / 2**20, 2) if fam != "protocol224" else 0.0,
           "network_saving_vs_full_pass": round(1 - stats.bytes / full_pass_bytes, 4) if full_pass_bytes else None,
           "views_missing_embedding_after": man2["views_missing_embedding"].get(a.encoder)}
    json.dump(rep, open(root / f"add_encoder_{a.encoder}.json", "w"), indent=1, default=str); print(json.dumps(rep, indent=1, default=str))


if __name__ == "__main__":
    main()
