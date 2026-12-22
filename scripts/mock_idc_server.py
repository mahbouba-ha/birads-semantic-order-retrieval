"""SOFTWARE TEST ONLY: a local stand-in for IDC's Google Cloud Storage endpoints, serving the synthetic fixture.

It answers the two requests src/idcload.py makes with backend 'gcs':
  GET /storage/v1/b/<bucket>/o?prefix=<crdc_series_uuid>/   -> JSON listing with name, size, md5Hash (base64)
  GET /<bucket>/<crdc_series_uuid>/<file>                    -> object bytes
Series folders of the fixture (named by SeriesInstanceUID) are exposed under the crdc_series_uuid that idc-index
gives for that SeriesInstanceUID. Optional faults: --fail-every N answers every Nth object request with HTTP 503;
--refuse-gcs-listing answers the GCS listing with HTTP 403 (tests the backend 'auto' fallback to S3).
S3 form (backend 's3' or the fallback): GET /?list-type=2&prefix=<uuid>/ -> ListObjectsV2 XML; GET /<uuid>/<file>.
--multipart-etags gives S3 ETags of the multipart form (no MD5), as large uploads have.

  python scripts/mock_idc_server.py --dicom <fixture>/dicom --map results/idc_mapping/idc_row_map.csv --port 8765
"""
import argparse, base64, hashlib, json, threading, urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pandas as pd


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--dicom", required=True); ap.add_argument("--map", required=True)
    ap.add_argument("--port", type=int, default=8765); ap.add_argument("--fail-every", type=int, default=0)
    ap.add_argument("--refuse-gcs-listing", action="store_true"); ap.add_argument("--multipart-etags", action="store_true")
    a = ap.parse_args(); root = Path(a.dicom)
    m = pd.read_csv(a.map); uuid_to_folder = {}
    for su, uu in zip(m.cand_series_uids, m.cand_crdc_series_uuids):
        for s, u in zip(str(su).split("|"), str(uu).split("|")):
            uuid_to_folder[u] = root / s
    for s, u in zip(m.full_series_uid, m.full_series_crdc_uuid):   # full mammograms (stage-1 correspondence check)
        if isinstance(u, str):
            uuid_to_folder[u] = root / s
    counter = {"objects": 0, "bytes": 0}; lock = threading.Lock()

    class H(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def _send(self, code, body, ctype="application/octet-stream"):
            self.send_response(code); self.send_header("Content-Type", ctype); self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)

        def do_GET(self):
            u = urllib.parse.urlparse(self.path); parts = u.path.strip("/").split("/")
            q = urllib.parse.parse_qs(u.query)
            if parts == [""] and q.get("list-type") == ["2"]:   # S3 ListObjectsV2
                uuid = q.get("prefix", [""])[0].strip("/"); folder = uuid_to_folder.get(uuid); xs = []
                if folder and folder.exists():
                    for f in sorted(folder.glob("*.dcm")):
                        b = f.read_bytes(); et = hashlib.md5(b).hexdigest() + ("-2" if a.multipart_etags else "")
                        xs.append(f"<Contents><Key>{uuid}/{f.name}</Key><Size>{len(b)}</Size><ETag>&quot;{et}&quot;</ETag></Contents>")
                body = ('<?xml version="1.0" encoding="UTF-8"?><ListBucketResult xmlns="http://s3.amazonaws.com/doc/2006-03-01/">'
                        + "".join(xs) + "</ListBucketResult>").encode()
                return self._send(200, body, "application/xml")
            if parts[:2] == ["storage", "v1"] and a.refuse_gcs_listing:
                return self._send(403, b"refused (test)")
            if parts[:2] == ["storage", "v1"] and len(parts) >= 5 and parts[4] == "o":
                prefix = urllib.parse.parse_qs(u.query).get("prefix", [""])[0]; uuid = prefix.strip("/")
                folder = uuid_to_folder.get(uuid); items = []
                if folder and folder.exists():
                    for f in sorted(folder.glob("*.dcm")):
                        b = f.read_bytes()
                        items.append({"name": f"{uuid}/{f.name}", "size": str(len(b)), "md5Hash": base64.b64encode(hashlib.md5(b).digest()).decode()})
                return self._send(200, json.dumps({"items": items}).encode(), "application/json")
            if len(parts) in (2, 3):
                with lock:
                    counter["objects"] += 1; n = counter["objects"]
                if a.fail_every and n % a.fail_every == 0:
                    return self._send(503, b"injected fault")
                folder = uuid_to_folder.get(parts[-2]); f = folder / parts[-1] if folder else None
                if f and f.exists():
                    b = f.read_bytes()
                    with lock:
                        counter["bytes"] += len(b)
                    return self._send(200, b)
            return self._send(404, b"not found")

    srv = ThreadingHTTPServer(("127.0.0.1", a.port), H)
    print(f"mock IDC (GCS API) on http://127.0.0.1:{a.port} serving {len(uuid_to_folder)} series", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
