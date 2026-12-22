"""Preprocessing audit, lesion correspondence and inspection images for real CBIS-DDSM objects.

None of this changes the frozen preprocessing. It measures what that preprocessing does to each view so that a problem
(inverted photometry, saturation, heavy padding, loss of microcalcifications at 224 pixels, a crop that does not
come from where the mask says) is seen before the expensive stages.
"""
import numpy as np


def photometric_to_monochrome2(arr, meta):
    """Return (array in MONOCHROME2 convention, notes). MONOCHROME1 is inverted; a modality LUT (rescale) is applied
    when present. The frozen percentile window is applied afterwards, unchanged."""
    a = arr.astype(np.float32); notes = {}
    slope, intercept = meta.get("RescaleSlope", ""), meta.get("RescaleIntercept", "")
    if slope not in ("", "None") or intercept not in ("", "None"):
        a = a * float(slope or 1) + float(intercept or 0); notes["modality_lut_applied"] = True
    if meta.get("PhotometricInterpretation", "").strip().upper() == "MONOCHROME1":
        a = a.max() + a.min() - a; notes["inverted_monochrome1"] = True
    return a, notes


def crop_audit(raw, pre224, meta, size=224, lo=0.5, hi=99.5):
    """Numbers describing one crop and what the frozen preprocessing does to it."""
    from scipy import ndimage as ndi
    a = raw.astype(np.float32); h, w = a.shape
    vmax = float(a.max()); bits = int(meta.get("BitsStored") or 0)
    p0, p1 = np.percentile(a, [lo, hi]); win = np.clip((a - p0) / max(p1 - p0, 1e-6), 0, 1)
    s = size / max(h, w)
    nh, nw = max(1, int(round(h * s))), max(1, int(round(w * s)))
    pad_frac = 1.0 - (nh * nw) / float(size * size)
    # microcalcification proxy: bright spots in a white top-hat, at native resolution and after the 224 resize
    def spots(img, k):
        th = ndi.white_tophat(img, size=(k, k)); t = th.mean() + 4 * th.std()
        lab, n = ndi.label(th > t); return n
    k_nat = 7; k_224 = max(3, int(round(k_nat * s)) | 1)
    r0 = (size - nh) // 2; c0 = (size - nw) // 2; region = pre224[r0:r0 + nh, c0:c0 + nw]
    n_nat = spots(win, k_nat); n_224 = spots(region, k_224) if region.size else 0
    return {"photometric": meta.get("PhotometricInterpretation", ""), "bits_stored": bits, "rows": h, "cols": w,
            "aspect_h_over_w": round(h / w, 3), "raw_min": float(a.min()), "raw_max": vmax, "n_unique": int(len(np.unique(a[::2, ::2]))),
            "frac_at_max": round(float((a == vmax).mean()), 5), "frac_zero": round(float((a == 0).mean()), 5),
            "window_p0_5": float(p0), "window_p99_5": float(p1), "frac_clipped_low": round(float((a < p0).mean()), 5),
            "frac_clipped_high": round(float((a > p1).mean()), 5), "downscale_factor": round(1 / s, 3), "pad_fraction_224": round(pad_frac, 4),
            "bright_spots_native": int(n_nat), "bright_spots_224": int(n_224),
            "bright_spot_retention": round(n_224 / n_nat, 3) if n_nat else None,
            "has_voi_window": meta.get("WindowCenter", "") not in ("", "None")}


def locate_crop(full, crop, mask_bbox, scale=0.25, margin=12):
    """Find the crop inside the full mammogram, then compare the match with the ROI mask's box.
    Coarse search: normalised cross-correlation on both images downsampled by `scale`, for the crop and for its
    left-right mirror. Refinement: the same correlation at full resolution in a window of +-`margin`/`scale` pixels
    around the coarse position, so an exact sub-image scores about 1.0 whatever the alignment of the coarse grid.
    'located' = refined correlation >= 0.8, match centre inside the mask box grown by half a crop, and not mirrored."""
    import cv2
    def prep(x, s):
        x = x.astype(np.float32)
        return x if s == 1 else cv2.resize(x, (max(8, int(x.shape[1] * s)), max(8, int(x.shape[0] * s))), interpolation=cv2.INTER_AREA)
    def flat_free(img, res, th, tw):
        # TM_CCOEFF_NORMED is undefined on windows without contrast (the zero background around the breast) and OpenCV
        # can report 1.0 there; those positions are excluded (real-image stage 1, package 1.3.1)
        mu = cv2.boxFilter(img, cv2.CV_32F, (tw, th), anchor=(0, 0), normalize=True, borderType=cv2.BORDER_CONSTANT)
        mu2 = cv2.boxFilter(img * img, cv2.CV_32F, (tw, th), anchor=(0, 0), normalize=True, borderType=cv2.BORDER_CONSTANT)
        var = (mu2 - mu * mu)[:res.shape[0], :res.shape[1]]
        res = np.where(np.isfinite(res) & (var > 1e-6 * max(float(img.var()), 1e-12)), res, -1.0).astype(np.float32)
        return res
    F = prep(full, scale); best = None
    for flip in (False, True):
        C = prep(crop[:, ::-1] if flip else crop, scale)
        if C.shape[0] >= F.shape[0] or C.shape[1] >= F.shape[1]:
            continue
        r = flat_free(F, cv2.matchTemplate(F, C, cv2.TM_CCOEFF_NORMED), C.shape[0], C.shape[1]); _, mx, _, loc = cv2.minMaxLoc(r)
        if best is None or mx > best[0]:
            best = (mx, loc, flip)
    if best is None:
        return {"corr": None, "located": False, "note": "crop larger than full image"}
    coarse, (x, y), flip = best
    tpl = (crop[:, ::-1] if flip else crop).astype(np.float32); h, w = tpl.shape; m = int(margin / scale)
    r0 = max(0, int(y / scale) - m); c0 = max(0, int(x / scale) - m)
    win = full[r0:min(full.shape[0], int(y / scale) + h + m), c0:min(full.shape[1], int(x / scale) + w + m)].astype(np.float32)
    if win.shape[0] >= h and win.shape[1] >= w:
        rr = flat_free(win, cv2.matchTemplate(win, tpl, cv2.TM_CCOEFF_NORMED), h, w); _, mx, _, (dx, dy) = cv2.minMaxLoc(rr); R0, C0 = r0 + dy, c0 + dx
    else:
        mx, R0, C0 = coarse, int(y / scale), int(x / scale)
    rc = R0 + h / 2; cc = C0 + w / 2
    br0, br1, bc0, bc1 = mask_bbox; gr, gc = h / 2, w / 2
    inside = (br0 - gr) <= rc <= (br1 + gr) and (bc0 - gc) <= cc <= (bc1 + gc)
    return {"corr": round(float(mx), 4), "corr_coarse": round(float(coarse), 4), "match_r0": int(R0), "match_c0": int(C0), "flipped_better": bool(flip),
            "match_centre_in_mask_box": bool(inside), "crop_found": bool(mx >= 0.8 and not flip), "located": bool(inside and mx >= 0.8 and not flip)}


def thumbnail(a, max_side=384, window=True):
    from PIL import Image
    a = a.astype(np.float32)
    if window:
        p0, p1 = np.percentile(a, [0.5, 99.5]); a = np.clip((a - p0) / max(p1 - p0, 1e-6), 0, 1)
    else:
        a = (a > 0).astype(np.float32)
    s = max_side / max(a.shape); im = Image.fromarray((a * 255).astype(np.uint8))
    if s < 1:
        im = im.resize((max(1, int(a.shape[1] * s)), max(1, int(a.shape[0] * s))), Image.BILINEAR)
    return np.asarray(im, dtype=np.uint8), min(1.0, s)


def draw_gallery(records, path, per_page=5):
    """records: dicts with crop_thumb, mask_thumb, mask_scale, bbox, input224, full_thumb/full_scale/match (optional),
    and text fields. Writes one PNG per page; returns the paths."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    paths = []
    for pg in range(0, len(records), per_page):
        recs = records[pg:pg + per_page]; ncol = 4
        fig, axes = plt.subplots(len(recs), ncol, figsize=(13, 3.2 * len(recs)), squeeze=False)
        for i, r in enumerate(recs):
            ax = axes[i]
            ax[0].imshow(r["crop_thumb"], cmap="gray", vmin=0, vmax=255); ax[0].set_title("cropped ROI (raw, display window)", fontsize=8)
            ax[1].imshow(r["mask_thumb"], cmap="gray", vmin=0, vmax=255); ax[1].set_title("ROI mask (full image frame)", fontsize=8)
            b = r.get("bbox"); s = r.get("mask_scale", 1)
            if b and b[0] >= 0:
                ax[1].add_patch(Rectangle((b[2] * s, b[0] * s), (b[3] - b[2] + 1) * s, (b[1] - b[0] + 1) * s, fill=False, ec="tab:orange", lw=1))
            ax[2].imshow(r["input224"], cmap="gray", vmin=0, vmax=1); ax[2].set_title("model input 224 x 224 (before normalisation)", fontsize=8)
            if r.get("full_thumb") is not None:
                fs = r["full_scale"]; ax[3].imshow(r["full_thumb"], cmap="gray", vmin=0, vmax=255)
                if b and b[0] >= 0:
                    ax[3].add_patch(Rectangle((b[2] * fs, b[0] * fs), (b[3] - b[2] + 1) * fs, (b[1] - b[0] + 1) * fs, fill=False, ec="tab:orange", lw=1))
                m = r.get("match") or {}
                if m.get("corr") is not None:
                    ax[3].add_patch(Rectangle((m["match_c0"] * fs, m["match_r0"] * fs), r["crop_cols"] * fs, r["crop_rows"] * fs, fill=False, ec="tab:cyan", lw=1, ls="--"))
                ax[3].set_title(f"full image: mask box (orange), crop found (cyan), r = {m.get('corr')}", fontsize=8)
            else:
                ax[3].axis("off")
            ax[3].text(1.02 if r.get("full_thumb") is not None else 0.0, 1.0, r["text"], transform=ax[3].transAxes, va="top", ha="left", fontsize=7, family="monospace")
            for a_ in ax:
                a_.set_xticks([]); a_.set_yticks([])
        fig.tight_layout(); p = f"{path}_page{pg // per_page + 1}.png"; fig.savefig(p, dpi=110); plt.close(fig); paths.append(p)
    return paths
