"""Draw the stage-1 inspection gallery from the thumbnails saved in <bank>/inspection/ (no download).

  python scripts/13_gallery.py --bank BANK

Each row shows one view: the cropped ROI (raw, display window), the ROI mask in its full-image frame with its box,
the 224 x 224 model input before normalisation, and, when the full mammogram was read, the full image with the mask box
(orange) and where the crop was found in it (cyan, dashed), with the identifiers, pathology and BI-RADS descriptors.
Writes <bank>/inspection/gallery_pageN.png.
"""
import argparse, json, sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import audit as au  # noqa: E402


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--bank", required=True); ap.add_argument("--per-page", type=int, default=5)
    a = ap.parse_args(); d = Path(a.bank) / "inspection"; recs = []
    for f in sorted(d.glob("*.npz")):
        z = np.load(f, allow_pickle=False)
        r = {"crop_thumb": z["crop_thumb"], "mask_thumb": z["mask_thumb"], "mask_scale": float(z["mask_scale"]), "bbox": [int(x) for x in z["bbox"]],
             "input224": z["input224"].astype(np.float32), "text": str(z["text"]), "match": json.loads(str(z["match"])),
             "crop_rows": int(z["crop_rows"]), "crop_cols": int(z["crop_cols"])}
        if "full_thumb" in z.files:
            r["full_thumb"] = z["full_thumb"]; r["full_scale"] = float(z["full_scale"])
        recs.append(r)
    recs.sort(key=lambda r: ("calc" in r["text"].split("\n")[0], r["text"]))
    paths = au.draw_gallery(recs, str(d / "gallery"), per_page=a.per_page)
    print("\n".join(paths))


if __name__ == "__main__":
    main()
