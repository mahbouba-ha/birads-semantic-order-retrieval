"""Staged, resumable, storage-bounded feature extraction from IDC into one compact feature bank.

  python scripts/11_extract_features.py --bank BANK --csv-dir CSV --stage 0 --encoders resnet18,resnet50,dinov2_vits14
  python scripts/11_extract_features.py --bank BANK --csv-dir CSV --stage 1 --gate-only --visual-review-confirmed

Stages (src/stages.py): 0 connectivity (4 views), 1 image integrity (20 views + their full mammograms, for the
lesion-correspondence check, CC views only), 2 technical pilot (100 views, with a deliberate interruption and resume),
3 scientific pilot (462 views: the 452 pilot views + the 10 calcification integrity samples of stage 1, which never
enter the pilot cohort), 4 full extraction (3,568 views). A stage starts only if the previous stage's gate
passed. Every selected encoder runs in the same pass, so no object is downloaded twice. Raw DICOM bytes are never
written to disk unless --cache-max-mb > 0, and then never beyond that bound.

For each view: list the candidate objects, read them into memory, convert to MONOCHROME2 if needed, identify crop and
mask by pixel content, check MD5 and identifiers, apply the frozen preprocessing, audit what it does, embed, and write a
shard every --batch views. Measured and written: bytes, requests, retries, transfer time, time by stage, per-view
latency, resident memory, GPU memory per encoder, cache size, bank size.
"""
import argparse, json, os, platform, resource, sys, time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import audit as au  # noqa: E402
import cbisret as cr  # noqa: E402
import encoders as enc_mod  # noqa: E402
import featurebank as fb  # noqa: E402
import idcload as il  # noqa: E402
import stages as st  # noqa: E402

DESCRIPTOR_KEYS = ("mass_shape", "mass_margins", "calc_type", "calc_distribution", "assessment", "breast_density", "subtlety")


def rss_mb():
    try:
        import psutil
        return psutil.Process().memory_info().rss / 2**20
    except Exception:
        return float("nan")


def peak_rss_mb():
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return r / 2**20 if sys.platform == "darwin" else r / 1024


def label_fn_factory(csv_dir):
    def label_fn(ok_view_ids):
        out = {}
        for task in ("mass", "calc"):
            rows = pd.concat([cr.load_rows(csv_dir, task, p) for p in ("train", "test")], ignore_index=True)
            rows = rows[rows.view_id.isin(set(ok_view_ids))]
            if not len(rows):
                continue
            voc = cr.vocabulary(cr.load_rows(csv_dir, task, "train"), task)     # vocabulary from the training partition only
            Y, M = cr.view_label_matrix(rows, task, voc); out[task] = (voc, Y, M, rows.view_id.tolist())
        return out
    return label_fn


def descriptor_text(row):
    return "\n".join(f"{k}: {row[k]}" for k in DESCRIPTOR_KEYS if k in row and pd.notna(row[k]))


def run_views(a, todo, rm_csv, stage, bank, remote, encset, cache, stats, stage_t, log_path, t_start, limit=None):
    n_new = 0; lat = []
    todo = todo.iloc[:limit] if limit else todo
    for b0 in range(0, len(todo), a.batch):
        views, insts, ok_ids, imgs, imgs448, raws, frows = [], [], [], [], [], [], []
        for _, rec in todo.iloc[b0:b0 + a.batch].iterrows():
            t0 = time.time()
            try:
                r = il.load_view(rec, remote, cr.classify_image, need_mask=True, fetch_full=(stage == 1 and bool(a.full_check) and rec.view == "CC"))
            except (il.RemoteError, il.IntegrityError) as e:
                views.append({"view_id": rec.view_id, "status": f"retry: {str(e)[:300]}"}); continue
            for k in ("list_s", "fetch_s", "decode_s"):
                stage_t[k] += r[k]
            insts += r.pop("instances"); crop = r.pop("crop"); mask = r.pop("mask"); full = r.pop("full")
            meta = r.pop("crop_meta", {}); notes = r.pop("photometric_notes", {})
            rec_out = {k: rec[k] for k in ("task", "partition", "patient_id", "lesion_id", "side", "view", "abnormality_id", "pathology",
                                            "cand_series_uids", "cand_crdc_series_uuids", "crop_study_uid")}
            if r["status"] == "ok":
                t = time.time(); pre = cr.preprocess_crop(crop); pre448 = cr.preprocess_crop(crop, size=448); stage_t["preprocess_s"] += time.time() - t
                t = time.time(); aud = au.crop_audit(crop, pre, meta)
                # resolution investigation (protocol 1.1.1, A4): the same label-free audit at 448 and 672; 672 inputs are
                # not kept and no 672 features are made unless the rule needs them
                for size, img in ((448, pre448), (672, cr.preprocess_crop(crop, size=672))):
                    a_s = au.crop_audit(crop, img, meta, size=size)
                    r.update({f"audit{size}_bright_spots": a_s["bright_spots_224"], f"audit{size}_bright_spot_retention": a_s["bright_spot_retention"],
                              f"audit{size}_downscale_factor": a_s["downscale_factor"]})
                stage_t["audit_s"] += time.time() - t
                aud.update({"inverted_monochrome1": bool(notes.get("inverted_monochrome1")), "modality_lut_applied": bool(notes.get("modality_lut_applied"))})
                r.update({f"audit_{k}": v for k, v in aud.items()})
                if stage in (0, 1):   # inspection images for the gallery (no extra download)
                    bbox = (r["mask_bbox_r0"], r["mask_bbox_r1"], r["mask_bbox_c0"], r["mask_bbox_c1"]); match = {}
                    if full is not None:
                        match = au.locate_crop(full, crop, bbox); r.update({f"corr_{k}": v for k, v in match.items()})
                    ct, _ = au.thumbnail(crop); mt, ms = au.thumbnail(mask.astype(np.float32), window=False)
                    extra = {}
                    if full is not None:
                        ft, fs = au.thumbnail(full, max_side=512); extra = {"full_thumb": ft, "full_scale": np.float32(fs)}
                    row = rm_csv.get(rec.view_id, {})
                    txt = (f"{rec.view_id}\npathology: {rec.pathology}\n{descriptor_text(row)}\ncrop {r['crop_rows']}x{r['crop_cols']}"
                           f", scaled x{1 / aud['downscale_factor']:.2f} to 224\nphotometric {aud['photometric']}")
                    bank.save_inspection(rec.view_id, crop_thumb=ct, mask_thumb=mt, mask_scale=np.float32(ms), input224=pre.astype(np.float16),
                                         bbox=np.array(bbox), text=np.array(txt), match=np.array(json.dumps(match)),
                                         crop_rows=np.int32(r["crop_rows"]), crop_cols=np.int32(r["crop_cols"]), **extra)
                imgs.append(pre); imgs448.append(pre448); raws.append(crop); frows.append(r["mask_rows"]); ok_ids.append(rec.view_id)
            r["view_load_s"] = round(time.time() - t0, 3)
            views.append({**rec_out, **r})
            del crop, mask, full
        t = time.time()
        if imgs:
            embs = encset.embed_batch(np.stack(imgs), raws, frows, imgs_by_size={448: np.stack(imgs448)} if 448 in encset.sizes() else None)
        else:
            embs = {e: np.zeros((0, enc_mod.REGISTRY[e]["dim"]), np.float32) for e in encset.names}
        dt = time.time() - t; stage_t["embed_s"] += dt
        for v in views:
            if v.get("status") == "ok":
                v["view_latency_s"] = round(v["view_load_s"] + dt / max(len(imgs), 1), 3); lat.append(v["view_latency_s"])
        t = time.time(); bank.write_shard(views, insts, ok_ids, embs, np.stack(imgs).astype(np.float16) if (imgs and a.store_crops) else None,
                                          np.stack(imgs448).astype(np.float16) if (imgs448 and a.store_crops and 448 in encset.sizes()) else None)
        stage_t["write_s"] += time.time() - t; n_new += len(views)
        line = {"stage": stage, "t_s": round(time.time() - t_start, 1), "views_done": n_new, "views_ok_in_shard": len(ok_ids), **stats.as_dict(),
                "rss_mb": round(rss_mb(), 1), "peak_rss_mb": round(peak_rss_mb(), 1), "cache_mb": round(cache.size() / 2**20, 2),
                "cache_peak_mb": round(cache.peak_bytes / 2**20, 2), **{k: round(v, 2) for k, v in stage_t.items()},
                **{f"gpu_peak_mb__{e}": encset.gpu_peak_mb[e] for e in encset.names}}
        pd.DataFrame([line]).to_csv(log_path, mode="a", header=not log_path.exists(), index=False)
        print(f"[stage {stage} {line['t_s']:>7}s] {n_new}/{len(todo)} views | {stats.bytes / 2**20:,.1f} MB in | rss {line['rss_mb']} MB | cache {line['cache_mb']} MB", flush=True)
        del imgs, imgs448, raws
    return n_new, lat


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bank", required=True); ap.add_argument("--csv-dir", required=True); ap.add_argument("--stage", type=int, required=True, choices=range(5))
    ap.add_argument("--map", default=str(ROOT / "results" / "idc_mapping" / "idc_row_map.csv"))
    ap.add_argument("--pilot-list", default=str(ROOT / "results" / "protocol_descriptor_only" / "pilot_patients.csv"))
    ap.add_argument("--encoders", default="resnet18"); ap.add_argument("--weights", default="pretrained", help="pretrained | none (software tests only)")
    ap.add_argument("--mammoclip-ckpt", default=None)
    ap.add_argument("--backend", default="auto", choices=["auto", "gcs", "s3"]); ap.add_argument("--base-url", default=None, help="software tests only")
    ap.add_argument("--cache-dir", default="/tmp/idc_cache"); ap.add_argument("--cache-max-mb", type=float, default=0.0)
    ap.add_argument("--batch", type=int, default=16); ap.add_argument("--store-crops", type=int, default=1)
    ap.add_argument("--full-check", type=int, default=1, help="stage 1: also stream the full mammogram of each lesion's CC view for the correspondence check")
    ap.add_argument("--device", default="auto"); ap.add_argument("--override-reason", default=None)
    ap.add_argument("--gate-only", action="store_true"); ap.add_argument("--visual-review-confirmed", action="store_true")
    ap.add_argument("--stop-rule-json", default=None, help="stage 3 gate: 07_pilot_stop_rule.json of the pilot run")
    a = ap.parse_args()
    import torch
    dev = ("cuda" if torch.cuda.is_available() else "cpu") if a.device == "auto" else a.device
    encs = [e.strip() for e in a.encoders.split(",") if e.strip()]
    if "resnet18" not in encs:
        encs = ["resnet18"] + encs   # the protocol's primary encoder is always extracted
    rm = pd.read_csv(a.map); pp = set(pd.read_csv(a.pilot_list).patient_id)
    vids = st.select_views(rm, a.stage, pp); Path(a.bank).mkdir(parents=True, exist_ok=True)
    bank = fb.FeatureBank(a.bank)
    if a.gate_only:
        gate(a, bank, vids, encs); return
    st.require_previous(a.bank, a.stage, a.override_reason)
    done = bank.done_view_ids(); todo = rm[rm.view_id.isin(set(vids)) & ~rm.view_id.isin(done)].reset_index(drop=True)
    print(f"stage {a.stage} ({st.STAGES[a.stage]}): {len(vids)} views, {len(set(vids) & done)} already in the bank, {len(todo)} to do | encoders {encs} | device {dev}", flush=True)
    csv_rows = pd.concat([cr.load_rows(a.csv_dir, t, p) for t in ("mass", "calc") for p in ("train", "test")], ignore_index=True)
    rm_csv = {r["view_id"]: r for r in csv_rows.to_dict("records") if r["view_id"] in set(vids)}
    cache = il.BoundedCache(a.cache_dir, int(a.cache_max_mb * 2**20)); stats = il.NetStats()
    remote = il.IDCRemote(a.backend, cache=cache, base_url=a.base_url, stats=stats)
    torch.manual_seed(0)
    encset = enc_mod.EncoderSet(encs, device=dev, weights=a.weights, mammoclip_ckpt=a.mammoclip_ckpt)
    config = {"protocol_version": None, "encoders": encset.prov, "preprocessing": {
        "photometric": "MONOCHROME1 inverted and modality LUT applied before anything else (all CBIS-DDSM series are MONOCHROME2 in IDC v25; this is a safeguard)",
        "intensity": "per-image percentile window [0.5, 99.5] -> [0, 1]", "geometry": "pad to square (zeros), resize 224 bilinear (448 for encoders of family protocol448)",
        "channels": "grey x3, ImageNet mean/std", "stored_crops": "float16 after windowing and resize, before normalisation" if a.store_crops else None},
        "identification": "pixel content (cbisret.classify_image); metadata recorded, never decisive",
        "source": {"archive": "NCI Imaging Data Commons", "collection": "cbis_ddsm", "backend": a.backend, "base_url": a.base_url or "public endpoint"},
        "torch": torch.__version__}
    try:
        import yaml
        config["protocol_version"] = yaml.safe_load(open(ROOT / "config" / "frozen_protocol.yaml"))["protocol_version"]
    except Exception:
        pass
    log_path = Path(a.bank) / "resource_log.csv"; t_start = time.time()
    stage_t = {"list_s": 0.0, "fetch_s": 0.0, "decode_s": 0.0, "preprocess_s": 0.0, "audit_s": 0.0, "embed_s": 0.0, "write_s": 0.0}
    if a.stage == 2 and len(todo) > 1:
        # deliberate interruption: process half, consolidate, then resume from what is on disk
        n1, lat1 = run_views(a, todo, rm_csv, a.stage, bank, remote, encset, cache, stats, stage_t, log_path, t_start, limit=len(todo) // 2)
        bank.consolidate(config, label_fn=label_fn_factory(a.csv_dir))
        todo2 = rm[rm.view_id.isin(set(vids)) & ~rm.view_id.isin(bank.done_view_ids())].reset_index(drop=True)
        n2, lat2 = run_views(a, todo2, rm_csv, a.stage, bank, remote, encset, cache, stats, stage_t, log_path, t_start)
        n_new, lat = n1 + n2, lat1 + lat2
        allv = pd.concat([pd.read_parquet(p, columns=["view_id", "status"]) for p in bank.committed()])
        json.dump({"interruption_resume_no_duplicate_ok_views": bool(allv[allv.status == "ok"].view_id.is_unique),
                   "interruption_resume_completed_all_views": len(set(vids) - bank.done_view_ids()) == 0,
                   "interruption_after_views": int(n1)}, open(Path(a.bank) / "stage2_extra_checks.json", "w"))
    else:
        n_new, lat = run_views(a, todo, rm_csv, a.stage, bank, remote, encset, cache, stats, stage_t, log_path, t_start)
    man = bank.consolidate(config, label_fn=label_fn_factory(a.csv_dir))
    if a.stage == 1 and a.full_check:
        correspondence_pass(a, bank, rm, vids, remote)
    report(a, bank, man, stats, stage_t, encset, cache, lat, n_new, t_start, dev)
    gate(a, bank, vids, encs)


def correspondence_pass(a, bank, rm, vids, remote):
    """Stage-1 CC views read earlier without their full mammogram (stage 0): re-stream only the verified crop
    (manifest) and the full image, locate the crop, and record the result in correspondence_extra.parquet."""
    V = pd.read_parquet(Path(a.bank) / "views.parquet"); pairs = pd.read_parquet(Path(a.bank) / "verified_pairs.parquet").set_index("view_id")
    have = set(V.loc[V.corr_corr.notna(), "view_id"]) if "corr_corr" in V else set()
    extra_p = Path(a.bank) / "correspondence_extra.parquet"
    if extra_p.exists():
        have |= set(pd.read_parquet(extra_p).view_id)
    todo = [v for v in vids if v.endswith("|CC") and v not in have and v in pairs.index]
    rows = []
    for v in todo:
        rec = rm.set_index("view_id").loc[v].to_dict(); rec["view_id"] = v; mrow = pairs.loc[v]
        r = il.load_view(rec, remote, cr.classify_image, need_mask=False, manifest_row=mrow); full, _ = il.fetch_full_image(rec, remote)
        if r["status"] != "ok" or full is None:
            rows.append({"view_id": v, "corr_located": False, "corr_note": "crop or full image not readable"}); continue
        bbox = (int(mrow.mask_bbox_r0), int(mrow.mask_bbox_r1), int(mrow.mask_bbox_c0), int(mrow.mask_bbox_c1))
        m = au.locate_crop(full, r["crop"], bbox); rows.append({"view_id": v, **{f"corr_{k}": val for k, val in m.items()}})
        f = Path(a.bank) / "inspection" / f"{v.replace('|', '__')}.npz"
        if f.exists():   # add the full image to the gallery record
            z = dict(np.load(f, allow_pickle=False)); ft, fs = au.thumbnail(full, max_side=512)
            z.update({"full_thumb": ft, "full_scale": np.float32(fs), "match": np.array(json.dumps(m))}); bank.save_inspection(v, **z)
    if rows:
        new = pd.DataFrame(rows)
        (pd.concat([pd.read_parquet(extra_p), new]) if extra_p.exists() else new).to_parquet(extra_p, index=False)
        print(f"correspondence check for {len(rows)} CC views read before stage 1", flush=True)


def report(a, bank, man, stats, stage_t, encset, cache, lat, n_new, t_start, dev):
    import torch
    wall = time.time() - t_start
    this = {"started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(t_start)), "stage": a.stage, "new_views": n_new, "wall_s": round(wall, 1),
            "device": dev, "gpu": torch.cuda.get_device_name(0) if dev == "cuda" else None, "cpu_count": os.cpu_count(), "batch": a.batch,
            "encoders": encset.names, "encoder_seconds": {k: round(v, 2) for k, v in encset.seconds.items()}, "gpu_peak_mb": encset.gpu_peak_mb,
            "python": platform.python_version(), **stats.as_dict(), **{k: round(v, 2) for k, v in stage_t.items()},
            "view_latency_s_p50": round(float(np.percentile(lat, 50)), 3) if lat else None, "view_latency_s_p95": round(float(np.percentile(lat, 95)), 3) if lat else None,
            "peak_rss_mb": round(peak_rss_mb(), 1), "cache_limit_mb": a.cache_max_mb, "cache_peak_mb": round(cache.peak_bytes / 2**20, 2)}
    runs_path = Path(a.bank) / "extraction_runs.jsonl"
    with open(runs_path, "a") as f:
        f.write(json.dumps(this, default=str) + "\n")
    runs = [json.loads(l) for l in open(runs_path) if l.strip()]
    tot = lambda k: sum(r.get(k, 0) or 0 for r in runs)
    views, wall_all, transfer = tot("new_views"), tot("wall_s"), tot("seconds_in_transfer")
    cum = {"runs": len(runs), "views_processed": views, "wall_s": round(wall_all, 1), "MB_downloaded": round(tot("bytes_downloaded") / 2**20, 1),
           "requests": tot("requests"), "retries": tot("retries"), "seconds_in_transfer": round(transfer, 1),
           "MB_per_s_transfer": round(tot("bytes_downloaded") / 2**20 / transfer, 2) if transfer > 0 else None,
           "seconds_per_view": round(wall_all / views, 4) if views else None, "MB_downloaded_per_view": round(tot("bytes_downloaded") / 2**20 / views, 3) if views else None,
           "peak_rss_mb": max(r.get("peak_rss_mb", 0) for r in runs), "cache_peak_mb": max(r.get("cache_peak_mb", 0) for r in runs),
           "gpu_peak_mb": {e: max([(r.get("gpu_peak_mb") or {}).get(e) or 0 for r in runs]) for e in encset.names}}
    V = pd.read_parquet(Path(a.bank) / "views.parquet"); I = pd.read_parquet(Path(a.bank) / "instances.parquet")
    audit_cols = [c for c in V.columns if c.startswith("audit_")]
    if audit_cols:
        V.loc[V.status == "ok", ["view_id", "task", "pathology"] + audit_cols].to_csv(Path(a.bank) / "preprocessing_audit.csv", index=False)
    rep = {"evidence_level": ("SYNTHETIC SOFTWARE VALIDATION - NOT A RESULT (local mock endpoint)" if a.base_url else
                              "REAL-IMAGE TECHNICAL VALIDATION (integrity, preprocessing, resources; no effectiveness claim)"),
           "this_run": this, "cumulative_over_runs": cum,
           "bank": {"views_total": man["views_total"], "views_ok": man["views_ok"], "status_counts": man["status_counts"], "encoders": man["encoders"],
                    "verified_pairs": man["verified_pairs"], "MB_on_disk": round(sum(v["bytes"] for v in man["files"].values()) / 2**20, 2),
                    "MB_shards": round(sum(p.stat().st_size for p in (Path(a.bank) / "shards").glob("*")) / 2**20, 2)},
           "integrity": integrity_summary(V, I), "preprocessing_audit": audit_summary(V)}
    json.dump(rep, open(Path(a.bank) / "extraction_report.json", "w"), indent=1, default=str)
    print(json.dumps({k: rep[k] for k in ("cumulative_over_runs", "bank", "integrity")}, indent=1, default=str))


def gate(a, bank, vids, encs):
    extra = {}
    p = Path(a.bank) / f"stage{a.stage}_extra_checks.json"
    if p.exists():
        extra.update({k: v for k, v in json.load(open(p)).items() if isinstance(v, bool)})
    V = pd.read_parquet(Path(a.bank) / "views.parquet"); V = V[V.view_id.isin(set(vids)) & (V.status == "ok")]
    if a.stage == 1:
        if a.full_check:
            cc = V[V.view == "CC"][["view_id"] + [c for c in V.columns if c.startswith("corr_")]]
            ep = Path(a.bank) / "correspondence_extra.parquet"
            if ep.exists():
                e = pd.read_parquet(ep).set_index("view_id")
                cc = cc.set_index("view_id"); cc.update(e); cc = cc.reset_index()
                if "corr_located" not in cc:
                    cc["corr_located"] = cc.view_id.map(e.corr_located)
            ok_cc = cc.corr_located.fillna(False).astype(bool) if "corr_located" in cc else pd.Series(False, index=cc.index)
            found = cc.corr_crop_found.fillna(False).astype(bool) if "corr_crop_found" in cc else ok_cc
            # A crop found exactly in its full mammogram whose CSV mask box lies elsewhere is a source-data property when the
            # CSV puts crop and ROI mask in different studies (104 of 3,568 rows): such masks belong to another image frame.
            # It passes only with that explanation; any other disagreement fails the gate.
            rmi = pd.read_csv(a.map).set_index("view_id")
            diff_study = cc.view_id.map(lambda v: bool("mask_study_uid" in rmi and str(rmi.loc[v, "mask_study_uid"]) != str(rmi.loc[v, "crop_study_uid"])))
            explained = found & ~ok_cc & diff_study
            extra["crop_found_in_full_image_every_cc_view"] = bool(len(cc) and found.all())
            extra["lesion_correspondence_every_cc_view"] = bool(len(cc) and (ok_cc | explained).all())
            json.dump({"mask_box_elsewhere_crop_and_mask_in_different_studies": cc.view_id[explained].tolist(),
                       "unexplained": cc.view_id[~(ok_cc | explained)].tolist()}, open(Path(a.bank) / "correspondence_exceptions.json", "w"), indent=1)
        extra["visual_review_confirmed_by_user"] = bool(a.visual_review_confirmed)
        extra["inspection_images_written"] = any((Path(a.bank) / "inspection").glob("*.npz"))
    if a.stage == 2:
        extra.setdefault("interruption_resume_no_duplicate_ok_views", False); extra["resource_log_present"] = (Path(a.bank) / "resource_log.csv").exists()
    if a.stage == 3:
        if a.stop_rule_json and Path(a.stop_rule_json).exists():
            extra["protocol_pilot_stop_rule_not_fired"] = not json.load(open(a.stop_rule_json)).get("stop_rule_fired", True)
        else:
            extra["protocol_pilot_stop_rule_not_fired"] = False   # the pilot methodology has not been run yet
    res = st.check_gate(a.bank, a.stage, vids, encs, extra, row_map=a.map)
    print(json.dumps({k: res[k] for k in ("stage", "name", "views", "views_ok", "passed", "failed")}, indent=1))
    return res


def integrity_summary(V, I):
    ok = V[V.status == "ok"]
    s = {"views": int(len(V)), "views_ok": int(len(ok)), "status_counts": V.status.str.replace(r"^retry: .*", "retry", regex=True).value_counts().to_dict(),
         "objects_read": int(len(I)), "objects_by_pixel_label": I.label.value_counts().to_dict(),
         "objects_md5_checked_against_store": int(I.md5_checked_against_store.sum()) if len(I) else 0,
         "objects_uid_identity_ok": int((I.chk_series_uid & I.chk_study_uid & I.chk_patient_side_view_abn).sum()) if len(I) else 0,
         "objects_metadata_contradicts_pixels": int(I.meta_conflict.fillna(False).astype(bool).sum()) if "meta_conflict" in I else 0,
         "objects_inverted_monochrome1": int(I.inverted_monochrome1.fillna(False).astype(bool).sum()) if "inverted_monochrome1" in I else 0,
         "photometric_values": I.PhotometricInterpretation.value_counts().to_dict() if len(I) else {},
         "sop_instance_uids_unique": bool(I.SOPInstanceUID.is_unique) if len(I) else None}
    if len(ok):
        s.update({"views_crop_smaller_than_mask": int(ok.chk_crop_smaller_than_mask.sum()),
                  "crop_over_mask_bbox_rows_median": float(ok.crop_over_bbox_rows.median()), "crop_over_mask_bbox_cols_median": float(ok.crop_over_bbox_cols.median())})
        if "corr_corr" in ok:
            c = ok.dropna(subset=["corr_corr"])
            s.update({"correspondence_views_checked": int(len(c)), "correspondence_located": int(c.corr_located.astype(bool).sum()) if len(c) else 0,
                      "correspondence_corr_min": float(c.corr_corr.min()) if len(c) else None,
                      "correspondence_flipped_better": int(c.corr_flipped_better.astype(bool).sum()) if len(c) else 0})
    return s


def audit_summary(V):
    ok = V[V.status == "ok"]
    if not len(ok) or "audit_downscale_factor" not in ok:
        return {}
    out = {}
    for t, d in ok.groupby("task"):
        r = d.audit_bright_spot_retention.dropna()
        out[t] = {"views": int(len(d)), "photometric": d.audit_photometric.value_counts().to_dict(), "bits_stored": d.audit_bits_stored.value_counts().to_dict(),
                  "crop_rows_median": float(d.audit_rows.median()), "crop_cols_median": float(d.audit_cols.median()),
                  "downscale_factor_median": float(d.audit_downscale_factor.median()), "downscale_factor_p90": float(d.audit_downscale_factor.quantile(.9)),
                  "pad_fraction_median": float(d.audit_pad_fraction_224.median()), "frac_at_max_median": float(d.audit_frac_at_max.median()),
                  "frac_clipped_high_median": float(d.audit_frac_clipped_high.median()),
                  "bright_spot_retention_median": float(r.median()) if len(r) else None,
                  "views_with_voi_window_tag": int(d.audit_has_voi_window.astype(bool).sum()), "views_inverted_monochrome1": int(d.audit_inverted_monochrome1.astype(bool).sum())}
    return out


if __name__ == "__main__":
    main()
