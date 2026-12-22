"""Storage-bounded loading of CBIS-DDSM DICOM objects from NCI Imaging Data Commons (IDC) public buckets.

Objects are read over anonymous HTTPS into memory and decoded with pydicom from a BytesIO; nothing is written to
disk unless a BoundedCache with max_bytes > 0 is given, and that cache never holds more than max_bytes.

Endpoints (no credentials):
  gcs  listing  https://storage.googleapis.com/storage/v1/b/<bucket>/o?prefix=<crdc_series_uuid>/
       object   https://storage.googleapis.com/<bucket>/<crdc_series_uuid>/<crdc_instance_uuid>.dcm
  s3   listing  https://<bucket>.s3.amazonaws.com/?list-type=2&prefix=<crdc_series_uuid>/
       object   https://<bucket>.s3.amazonaws.com/<crdc_series_uuid>/<crdc_instance_uuid>.dcm
idc-index names the AWS bucket. Since IDC release v20 the Google Cloud copy of idc-open-data has the same name
(idc-open-data); the former GCS bucket public-datasets-idc was announced for decommissioning at the end of Q3 2025
(learn.canceridc.dev, "Files and metadata"; discourse.canceridc.dev, "public-datasets-idc Google Storage bucket
decommissioning"). All 6,775 CBIS-DDSM series are in idc-open-data (idc-index 0.13.7, data release v25).
backend "auto": GCS first; if listing a series fails there (HTTP error or network), the S3 copy is used from then on,
and the switch is recorded in NetStats.fallback.
"""
import base64, hashlib, io, json, os, re, time, urllib.error, urllib.parse, urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

GCS_BUCKET = {"idc-open-data": "idc-open-data", "idc-open-data-two": "idc-open-idc1", "idc-open-data-cr": "idc-open-cr"}   # AWS name -> GCS name
PID = re.compile(r"^(?:(Mass|Calc)-(Training|Test)_)?(P_\d{5})_(LEFT|RIGHT)_(CC|MLO)_(\d+)(\.dcm)?$")


class RemoteError(RuntimeError):
    pass


class IntegrityError(RuntimeError):
    pass


class NetStats:
    def __init__(self):
        self.bytes = 0; self.requests = 0; self.seconds = 0.0; self.retries = 0; self.cache_hits = 0; self.cache_bytes_served = 0; self.fallback = None

    def as_dict(self):
        return {"bytes_downloaded": self.bytes, "requests": self.requests, "seconds_in_transfer": round(self.seconds, 2),
                "retries": self.retries, "cache_hits": self.cache_hits, "cache_bytes_served": self.cache_bytes_served, "backend_fallback": self.fallback}


class BoundedCache:
    """Least-recently-used byte cache on disk that never exceeds max_bytes. max_bytes <= 0 disables it (default)."""

    def __init__(self, root, max_bytes=0):
        self.root = Path(root); self.max_bytes = int(max_bytes); self.peak_bytes = 0
        if self.max_bytes > 0:
            self.root.mkdir(parents=True, exist_ok=True)

    def _path(self, key):
        return self.root / hashlib.sha256(key.encode()).hexdigest()

    def _files(self):
        return [f for f in self.root.glob("*") if f.is_file() and not f.name.endswith(".tmp")] if self.max_bytes > 0 else []

    def size(self):
        return sum(f.stat().st_size for f in self._files())

    def get(self, key):
        if self.max_bytes <= 0:
            return None
        p = self._path(key)
        if p.exists():
            os.utime(p)
            return p.read_bytes()
        return None

    def put(self, key, data):
        if self.max_bytes <= 0 or len(data) > self.max_bytes:
            return
        files = sorted(self._files(), key=lambda f: f.stat().st_mtime); total = sum(f.stat().st_size for f in files)
        while files and total + len(data) > self.max_bytes:   # evict before writing, so the bound always holds
            f = files.pop(0); total -= f.stat().st_size; f.unlink(missing_ok=True)
        p = self._path(key); tmp = p.with_name(p.name + ".tmp"); tmp.write_bytes(data); os.replace(tmp, p)
        self.peak_bytes = max(self.peak_bytes, total + len(data))


class IDCRemote:
    def __init__(self, backend="gcs", cache=None, timeout=120, retries=4, base_url=None, stats=None):
        if backend not in ("gcs", "s3", "auto"):
            raise ValueError(backend)
        self.auto = backend == "auto"; backend = "gcs" if self.auto else backend
        self.backend = backend; self.cache = cache or BoundedCache("/nonexistent", 0); self.timeout = timeout
        self.retries = retries; self.base_url = base_url.rstrip("/") if base_url else None; self.stats = stats or NetStats()
        local = bool(self.base_url) and urllib.parse.urlparse(self.base_url).hostname in ("127.0.0.1", "localhost")
        self.opener = urllib.request.build_opener(urllib.request.ProxyHandler({})) if local else urllib.request.build_opener()

    def _get(self, url):
        for attempt in range(self.retries + 1):
            t = time.time()
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "cbis-retrieval-pipeline/1.1"})
                with self.opener.open(req, timeout=self.timeout) as r:
                    data = r.read()
                self.stats.requests += 1; self.stats.bytes += len(data); self.stats.seconds += time.time() - t
                return data
            except urllib.error.HTTPError as e:
                body = e.read()[:300]
                if e.code in (408, 429, 500, 502, 503, 504) and attempt < self.retries:
                    self.stats.retries += 1; time.sleep(min(60, 2 ** attempt)); continue
                raise RemoteError(f"HTTP {e.code} for {url}: {body!r}") from None
            except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as e:
                if attempt < self.retries:
                    self.stats.retries += 1; time.sleep(min(60, 2 ** attempt)); continue
                raise RemoteError(f"{type(e).__name__} for {url}: {e}") from None

    def list_series(self, aws_bucket, crdc_series_uuid):
        """[{key, size, md5}] for every object of one series (md5 as hex; None when the store gives no MD5)."""
        try:
            return self._list_series(aws_bucket, crdc_series_uuid)
        except RemoteError as e:
            if not (self.auto and self.backend == "gcs"):
                raise
            self.backend = "s3"; self.stats.fallback = f"gcs listing failed ({str(e)[:200]}); using s3 from then on"
            return self._list_series(aws_bucket, crdc_series_uuid)

    def _list_series(self, aws_bucket, crdc_series_uuid):
        prefix = urllib.parse.quote(f"{crdc_series_uuid}/")
        if self.backend == "gcs":
            base = self.base_url or "https://storage.googleapis.com"; bucket = GCS_BUCKET.get(aws_bucket, aws_bucket)
            items, token = [], None
            while True:
                url = f"{base}/storage/v1/b/{bucket}/o?prefix={prefix}&fields=items(name,size,md5Hash),nextPageToken" + (f"&pageToken={token}" if token else "")
                j = json.loads(self._get(url))
                items += [{"key": it["name"], "size": int(it["size"]),
                           "md5": base64.b64decode(it["md5Hash"]).hex() if it.get("md5Hash") else None} for it in j.get("items", [])]
                token = j.get("nextPageToken")
                if not token:
                    return items
        base = self.base_url or f"https://{aws_bucket}.s3.amazonaws.com"
        root = ET.fromstring(self._get(f"{base}/?list-type=2&prefix={prefix}")); ns = {"s": root.tag.split("}")[0].strip("{")} if "}" in root.tag else {}
        q = (lambda t: f"s:{t}") if ns else (lambda t: t)
        out = []
        for c in root.findall(q("Contents"), ns):
            etag = c.find(q("ETag"), ns).text.strip('"')
            out.append({"key": c.find(q("Key"), ns).text, "size": int(c.find(q("Size"), ns).text), "md5": None if "-" in etag else etag})
        return out

    def object_url(self, aws_bucket, key):
        if self.backend == "gcs":
            return f"{self.base_url or 'https://storage.googleapis.com'}/{GCS_BUCKET.get(aws_bucket, aws_bucket)}/{key}"
        return f"{self.base_url or f'https://{aws_bucket}.s3.amazonaws.com'}/{key}"

    def fetch(self, aws_bucket, key, expect_md5=None):
        """Bytes of one object, from the bounded cache if present; MD5 checked when the store gives one."""
        ck = f"{aws_bucket}/{key}"; data = self.cache.get(ck)
        if data is not None:
            self.stats.cache_hits += 1; self.stats.cache_bytes_served += len(data)
        else:
            data = self._get(self.object_url(aws_bucket, key))
        md5 = hashlib.md5(data).hexdigest()
        if expect_md5 and md5 != expect_md5:
            raise IntegrityError(f"MD5 mismatch for {key}: got {md5}, store says {expect_md5}")
        self.cache.put(ck, data)
        return data, md5


def decode(data):
    import pydicom
    ds = pydicom.dcmread(io.BytesIO(data))
    meta = {k: str(getattr(ds, k, "")) for k in ["SOPInstanceUID", "SeriesInstanceUID", "StudyInstanceUID", "PatientID", "SeriesDescription",
                                                 "ImageType", "Rows", "Columns", "BitsStored", "PhotometricInterpretation", "DerivationDescription",
                                                 "ImageLaterality", "Laterality", "ViewPosition", "RescaleSlope", "RescaleIntercept", "WindowCenter"]}
    fm = getattr(ds, "file_meta", None); meta["TransferSyntaxUID"] = str(getattr(fm, "TransferSyntaxUID", "")) if fm is not None else ""
    return ds.pixel_array, meta


def _expected_study(rec, label):
    ms = rec.get("mask_study_uid") if hasattr(rec, "get") else None
    if label == "mask" and isinstance(ms, str) and ms:
        return ms
    return str(rec["crop_study_uid"])


def _study_ok(rec, study):
    """An object's study must be one of the two study folders the CSV gives its row (crop and ROI mask): the CSV can
    give a role the other object's study, and the role itself is read from pixels."""
    ms = rec.get("mask_study_uid") if hasattr(rec, "get") else None
    return study in {str(rec["crop_study_uid"]), str(ms) if isinstance(ms, str) and ms else str(rec["crop_study_uid"])}


def parse_patient_id(pid):
    m = PID.match(str(pid).strip())
    return dict(zip(["task", "part", "patient", "side", "view", "abn", "dcm_suffix"], m.groups())) if m else None


def load_view(rec, remote, classify, need_mask=True, manifest_row=None, fetch_full=False):
    """Read one CSV row's objects into memory and identify crop and mask by pixel content.

    rec          a row of results/idc_mapping/idc_row_map.csv
    classify     cbisret.classify_image
    manifest_row a row of the bank's verified_pairs.parquet. With need_mask=False and a manifest row, only the
                 verified crop object is fetched (its MD5 and SOPInstanceUID must match the manifest); the mask's
                 geometry is taken from the manifest. This is the crop-only path for later passes.
    fetch_full   also stream the full mammogram (stage 1 lesion-correspondence check only)
    Returns a dict: status, crop (MONOCHROME2 convention), crop_meta, mask geometry, per-object records, timings, and,
    when available, mask (bool) and full image arrays for the caller to audit and discard."""
    import audit
    inst, timing = [], {"list_s": 0.0, "fetch_s": 0.0, "decode_s": 0.0}
    out = {"view_id": rec["view_id"], "crop": None, "mask": None, "full": None, "instances": inst, "photometric_notes": {}}
    if manifest_row is not None and not need_mask:
        t = time.time(); data, md5 = remote.fetch(rec["aws_bucket"], manifest_row["crop_key"], manifest_row["crop_md5"]); timing["fetch_s"] += time.time() - t
        t = time.time(); arr, meta = decode(data); timing["decode_s"] += time.time() - t
        a, notes = audit.photometric_to_monochrome2(arr, meta)
        same = meta["SOPInstanceUID"] == manifest_row["crop_sop_uid"]
        inst.append({"view_id": rec["view_id"], "object_key": manifest_row["crop_key"], "bytes": len(data), "md5": md5, "md5_checked_against_store": True,
                     **meta, "label": "crop (manifest)", "chk_series_uid": True, "chk_study_uid": meta["StudyInstanceUID"] == str(rec["crop_study_uid"]),
                     "chk_patient_side_view_abn": same, "crop_only": True})
        out.update({"status": "ok" if same else "manifest_mismatch", "n_objects": 1, "crop": a, "crop_meta": meta, "photometric_notes": notes,
                    "crop_sop_uid": meta["SOPInstanceUID"], "crop_rows": a.shape[0], "crop_cols": a.shape[1],
                    **{k: manifest_row[k] for k in ("mask_sop_uid", "mask_rows", "mask_cols", "mask_area_px", "mask_bbox_r0", "mask_bbox_r1", "mask_bbox_c0", "mask_bbox_c1")},
                    "chk_all_objects": same, "chk_md5_all": True, "crop_only": True, **timing})
        return out
    series_uids = str(rec["cand_series_uids"]).split("|"); uuids = str(rec["cand_crdc_series_uuids"]).split("|"); arrays, metas = {}, {}
    for suid, uuid in zip(series_uids, uuids):
        t = time.time(); items = remote.list_series(rec["aws_bucket"], uuid); timing["list_s"] += time.time() - t
        for it in items:
            t = time.time(); data, md5 = remote.fetch(rec["aws_bucket"], it["key"], it["md5"]); timing["fetch_s"] += time.time() - t
            t = time.time(); arr, meta = decode(data); timing["decode_s"] += time.time() - t
            a, notes = audit.photometric_to_monochrome2(arr, meta)
            label, ev = classify(a, meta); p = parse_patient_id(meta["PatientID"]) or {}
            inst.append({"view_id": rec["view_id"], "object_key": it["key"], "bytes": len(data), "md5": md5,
                         "md5_checked_against_store": bool(it["md5"]), **meta, "label": label, **ev,
                         "inverted_monochrome1": bool(notes.get("inverted_monochrome1")), "modality_lut_applied": bool(notes.get("modality_lut_applied")),
                         "chk_series_uid": meta["SeriesInstanceUID"] == suid,
                         # the CSV gives crop and ROI mask their own study folders, which differ for some rows (e.g. P_01048 RIGHT):
                         # an object is checked against the study of the role its pixels show
                         "chk_study_uid": _study_ok(rec, meta["StudyInstanceUID"]),
                         "csv_role_study_swapped": meta["StudyInstanceUID"] != _expected_study(rec, label),
                         "chk_patient_side_view_abn": bool(p) and p["patient"] == rec["patient_id"] and p["side"] == rec["side"]
                         and p["view"] == rec["view"] and int(p["abn"]) == int(rec["abnormality_id"]), "crop_only": False})
            arrays[it["key"]] = a; metas[it["key"]] = (meta, notes)
            del data
    crops = [i for i in inst if i["label"] == "crop"]; masks = [i for i in inst if i["label"] == "mask"]
    out.update({"status": "ok" if (len(crops) == 1 and len(masks) == 1) else f"crops={len(crops)},masks={len(masks)}", "n_objects": len(inst), "crop_only": False})
    if len(crops) == 1:
        k = crops[0]["object_key"]; out["crop"] = arrays[k]; out["crop_meta"], out["photometric_notes"] = metas[k]
        out.update({"crop_key": k, "crop_md5": crops[0]["md5"], "crop_bytes": crops[0]["bytes"], "crop_sop_uid": crops[0]["SOPInstanceUID"],
                    "crop_rows": out["crop"].shape[0], "crop_cols": out["crop"].shape[1]})
    if len(masks) == 1:
        k = masks[0]["object_key"]; m = arrays[k] > 0; rr, cc = np.nonzero(m); out["mask"] = m
        out.update({"mask_key": k, "mask_md5": masks[0]["md5"], "mask_bytes": masks[0]["bytes"], "mask_sop_uid": masks[0]["SOPInstanceUID"],
                    "mask_rows": m.shape[0], "mask_cols": m.shape[1], "mask_area_px": int(m.sum()),
                    "mask_bbox_r0": int(rr.min()) if rr.size else -1, "mask_bbox_r1": int(rr.max()) if rr.size else -1,
                    "mask_bbox_c0": int(cc.min()) if cc.size else -1, "mask_bbox_c1": int(cc.max()) if cc.size else -1})
    if out["status"] == "ok":
        out["chk_crop_smaller_than_mask"] = bool(out["crop_rows"] <= out["mask_rows"] and out["crop_cols"] <= out["mask_cols"])
        out["crop_over_bbox_rows"] = round(out["crop_rows"] / max(1, out["mask_bbox_r1"] - out["mask_bbox_r0"] + 1), 3)
        out["crop_over_bbox_cols"] = round(out["crop_cols"] / max(1, out["mask_bbox_c1"] - out["mask_bbox_c0"] + 1), 3)
        if fetch_full and str(rec.get("full_series_crdc_uuid", "")) not in ("", "nan", "None"):
            t = time.time(); items = remote.list_series(rec["aws_bucket"], rec["full_series_crdc_uuid"]); timing["list_s"] += time.time() - t
            if len(items) == 1:
                t = time.time(); data, md5 = remote.fetch(rec["aws_bucket"], items[0]["key"], items[0]["md5"]); timing["fetch_s"] += time.time() - t
                arr, meta = decode(data); fa, _ = audit.photometric_to_monochrome2(arr, meta); out["full"] = fa
                out["full_bytes"] = len(data); out["full_shape_equals_mask"] = bool(fa.shape == (out["mask_rows"], out["mask_cols"]))
                del data
    out["chk_all_objects"] = all(i["chk_series_uid"] and i["chk_study_uid"] and i["chk_patient_side_view_abn"] for i in inst) and bool(inst)
    out["chk_md5_all"] = all(i["md5_checked_against_store"] for i in inst) and bool(inst)
    out.update(timing); arrays.clear()
    return out


def fetch_full_image(rec, remote):
    """The full mammogram of one CSV row (MONOCHROME2 convention), or None. Used only for the stage-1 correspondence check."""
    import audit
    u = str(rec.get("full_series_crdc_uuid", ""))
    if u in ("", "nan", "None"):
        return None, 0
    items = remote.list_series(rec["aws_bucket"], u)
    if len(items) != 1:
        return None, 0
    data, _ = remote.fetch(rec["aws_bucket"], items[0]["key"], items[0]["md5"]); arr, meta = decode(data); fa, _ = audit.photometric_to_monochrome2(arr, meta)
    return fa, len(data)
