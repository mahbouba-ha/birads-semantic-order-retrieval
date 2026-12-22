"""Compact, resumable feature bank for CBIS-DDSM views (no raw DICOM kept).

Layout of a bank directory (e.g. MyDrive/cbis_ddsm_idc/bank/):
  shards/part-NNNNN.arrays.npz        view_id, emb__<encoder> (float32), crops (float16, n x 224 x 224; optional)
  shards/part-NNNNN.instances.parquet one line per DICOM object read: UIDs, bytes, MD5, pixel evidence, checks
  shards/part-NNNNN.views.parquet     one line per view attempted: status, identifiers, geometry, audit, timings
                                      (written last: a shard counts only when this file exists)
  extra/<encoder>-NNNNN.npz           embeddings added later (scripts/12_add_encoder.py)
  inspection/<view>.npz               stage-1 thumbnails for the gallery (small, uint8)
After consolidate():
  view_ids.npy, embeddings__<encoder>.npy, crops224_f16.npy, labels_<task>.npz, views.parquet, instances.parquet,
  verified_pairs.parquet (the permanent crop/mask manifest), manifest.json
A view whose status is 'ok' or a terminal identification result is not tried again on resume; 'retry: ...' views are.
"""
import hashlib, json, os, platform, time
from pathlib import Path

import numpy as np
import pandas as pd

SCHEMA_VERSION = "1.1"
PAIR_COLS = ["view_id", "crop_key", "crop_md5", "crop_bytes", "crop_sop_uid", "crop_rows", "crop_cols", "mask_key", "mask_md5", "mask_bytes",
             "mask_sop_uid", "mask_rows", "mask_cols", "mask_area_px", "mask_bbox_r0", "mask_bbox_r1", "mask_bbox_c0", "mask_bbox_c1"]


def _atomic(path, writer):
    tmp = Path(str(path) + ".tmp"); writer(tmp); os.replace(tmp, path)


def _savez(path, arrays):
    with open(path, "wb") as f:
        np.savez(f, **arrays)


def sha256_file(p, chunk=1 << 20):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


class FeatureBank:
    def __init__(self, root):
        self.root = Path(root); self.shards = self.root / "shards"; self.extra = self.root / "extra"; self.insp = self.root / "inspection"
        for d in (self.shards, self.extra, self.insp):
            d.mkdir(parents=True, exist_ok=True)

    def committed(self):
        return sorted(self.shards.glob("part-*.views.parquet"))

    def done_view_ids(self):
        done = set()
        for p in self.committed():
            v = pd.read_parquet(p, columns=["view_id", "status"])
            done |= set(v.loc[~v.status.str.startswith("retry"), "view_id"])
        return done

    def next_index(self):
        c = self.committed()
        return 0 if not c else int(c[-1].name.split("-")[1].split(".")[0]) + 1

    def write_shard(self, views, instances, view_ids_ok, embs, crops=None, crops448=None):
        n = self.next_index(); stem = self.shards / f"part-{n:05d}"
        arrays = {"view_id": np.asarray(view_ids_ok, dtype=str)}
        for e, E in embs.items():
            arrays[f"emb__{e}"] = np.asarray(E, np.float32)
        if crops is not None:
            arrays["crops"] = np.asarray(crops, np.float16)
        if crops448 is not None:
            arrays["crops448"] = np.asarray(crops448, np.float16)
        _atomic(Path(f"{stem}.arrays.npz"), lambda t: _savez(t, arrays))
        _atomic(Path(f"{stem}.instances.parquet"), lambda t: pd.DataFrame(instances).to_parquet(t, index=False))
        _atomic(Path(f"{stem}.views.parquet"), lambda t: pd.DataFrame(views).to_parquet(t, index=False))   # commit marker
        return n

    def write_extra(self, encoder, view_ids, E, info):
        k = len(list(self.extra.glob(f"{encoder}-*.npz")))
        _atomic(self.extra / f"{encoder}-{k:05d}.npz", lambda t: _savez(t, {"view_id": np.asarray(view_ids, dtype=str), "emb": np.asarray(E, np.float32),
                                                                             "info": np.array(json.dumps(info, default=str))}))

    def save_inspection(self, view_id, **arrays):
        safe = view_id.replace("|", "__")
        _atomic(self.insp / f"{safe}.npz", lambda t: _savez(t, arrays))

    def consolidate(self, config, label_fn=None):
        """Merge shards into one aligned bank. A view seen twice (retried) keeps its last record."""
        V = pd.concat([pd.read_parquet(p) for p in self.committed()], ignore_index=True).drop_duplicates("view_id", keep="last").reset_index(drop=True)
        I = pd.concat([pd.read_parquet(Path(str(p).replace(".views.", ".instances."))) for p in self.committed()], ignore_index=True)
        I = I[I.view_id.isin(set(V.view_id))].drop_duplicates(["view_id", "object_key"], keep="last")
        emb, crops = {}, {}
        ok_order = {v: i for i, v in enumerate(V.loc[V.status == "ok", "view_id"].tolist())}; Z448 = None
        # 448 crops (resolution investigation, protocol 1.1.1) go straight into a memory-mapped file: 0.4 MB a view
        # Each array of a shard is decompressed ONCE and each view's row is copied out. (Package 1.2.0 indexed the
        # NpzFile per view, which decompressed the whole shard again for every view and kept one full shard alive per
        # view: about 16x the bank in memory, which the 3,568-view software test ran out of.)
        for p in self.committed():
            a = np.load(str(p).replace(".views.parquet", ".arrays.npz"), allow_pickle=False); vids = a["view_id"]
            for key in a.files:
                if key.startswith("emb__"):
                    arr = a[key]; d = emb.setdefault(key[5:], {})
                    for i, v in enumerate(vids):
                        d[v] = arr[i].copy()
            if "crops" in a.files:
                arr = a["crops"]
                for i, v in enumerate(vids):
                    crops[v] = arr[i].copy()
            if "crops448" in a.files:
                arr = a["crops448"]
                if Z448 is None:
                    Z448 = np.lib.format.open_memmap(self.root / "crops448_f16.npy.tmp", mode="w+", dtype=np.float16, shape=(len(ok_order), 448, 448))
                for i, v in enumerate(vids):
                    if v in ok_order:
                        Z448[ok_order[v]] = arr[i]
                del arr
            del a
        extra_info = {}
        for f in sorted(self.extra.glob("*.npz")):
            a = np.load(f, allow_pickle=False); e = f.name.rsplit("-", 1)[0]; d = emb.setdefault(e, {}); arr = a["emb"]
            for i, v in enumerate(a["view_id"]):
                d[v] = arr[i].copy()
            extra_info[e] = json.loads(str(a["info"]))
        ok = V.loc[V.status == "ok", "view_id"].tolist()
        np.save(self.root / "view_ids.npy", np.array(ok, dtype=str))
        missing = {}
        for e, d in emb.items():
            dim = len(next(iter(d.values())))
            M = np.full((len(ok), dim), np.nan, np.float32)
            for i, v in enumerate(ok):
                if v in d:
                    M[i] = d[v]
            missing[e] = int(np.isnan(M[:, 0]).sum()); np.save(self.root / f"embeddings__{e}.npy", M)
        if crops:
            Z = np.zeros((len(ok), 224, 224), np.float16)
            for i, v in enumerate(ok):
                if v in crops:
                    Z[i] = crops[v]
            np.save(self.root / "crops224_f16.npy", Z)
        if Z448 is not None:
            Z448.flush(); del Z448; os.replace(self.root / "crops448_f16.npy.tmp", self.root / "crops448_f16.npy")
        V.to_parquet(self.root / "views.parquet", index=False); I.to_parquet(self.root / "instances.parquet", index=False)
        resolution = apply_resolution_decision(self.root, V, fresh=True)   # protocol 1.1.1, A4: re-applied after every consolidation
        crop_only = V["crop_only"].fillna(False).astype(bool) if "crop_only" in V else pd.Series(False, index=V.index)
        full = V[(V.status == "ok") & ~crop_only]
        pairs = full[[c for c in PAIR_COLS if c in full.columns]].copy(); pairs["verified_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        old = self.root / "verified_pairs.parquet"
        if old.exists():
            pairs = pd.concat([pd.read_parquet(old), pairs]).drop_duplicates("view_id", keep="first")   # the first verification is kept
        pairs.to_parquet(old, index=False)
        if label_fn is not None:
            for task, (voc, Y, M, vid) in label_fn(ok).items():
                np.savez(self.root / f"labels_{task}.npz", vocab=np.array(voc), Y=Y, M=M, view_id=np.array(vid, dtype=str))
        files = {f.name: {"bytes": f.stat().st_size, "sha256": sha256_file(f)} for f in sorted(self.root.glob("*")) if f.is_file()
                 and f.name not in ("manifest.json", "stage_gates.json") and not f.name.endswith(".jsonl")}
        man = {"schema_version": SCHEMA_VERSION, "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "views_total": int(len(V)),
               "views_ok": len(ok), "status_counts": V.status.str.replace(r"^retry: .*", "retry", regex=True).value_counts().to_dict(),
               "encoders": sorted(emb), "views_missing_embedding": missing, "verified_pairs": int(len(pairs)), "config": config,
               "added_encoders": extra_info, "resolution_decision": resolution, "files": files, "python": platform.python_version()}
        json.dump(man, open(self.root / "manifest.json", "w"), indent=1, default=str)
        return man


def apply_resolution_decision(root, V=None, fresh=False):
    """Protocol 1.1.1, amendment A4. resolution_decision.json (written by scripts/14_resolution_decision.py) holds, per task,
    the chosen ResNet-18 input size. For a task decided at 448, that task's rows of embeddings__resnet18.npy are taken from
    embeddings__resnet18_448.npy; the 224 version of the whole file is kept as embeddings__resnet18_224.npy. Returns what
    was applied (None if no decision file)."""
    root = Path(root); f = root / "resolution_decision.json"
    if not f.exists():
        return None
    dec = json.load(open(f)); vids = np.load(root / "view_ids.npy"); applied = {}
    base = root / "embeddings__resnet18_224.npy"
    if fresh or not base.exists():   # fresh: consolidation has just written the 224 embeddings
        E = np.load(root / "embeddings__resnet18.npy"); np.save(base, E)
    else:
        E = np.load(base)
    if V is None:
        V = pd.read_parquet(root / "views.parquet")
    task_of = dict(zip(V.view_id, V.task))
    for task, d in dec.get("tasks", {}).items():
        size = int(d["chosen_size"]); rows = np.array([task_of.get(v) == task for v in vids])
        if size == 224:
            applied[task] = {"size": 224, "rows": int(rows.sum())}; continue
        src = root / f"embeddings__resnet18_{size}.npy"
        if not src.exists():
            raise FileNotFoundError(f"{task}: decision {size} px but {src.name} is missing")
        E2 = np.load(src)
        if np.isnan(E2[rows]).any():
            raise ValueError(f"{task}: some {size}-pixel embeddings are missing")
        E[rows] = E2[rows]; applied[task] = {"size": size, "rows": int(rows.sum()), "source": src.name}
    np.save(root / "embeddings__resnet18.npy", E)
    return applied
