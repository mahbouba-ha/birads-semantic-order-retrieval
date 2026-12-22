"""SOFTWARE TEST ONLY. Writes synthetic DICOM series laid out like a tcia_utils download, for the real CSV rows of
the pilot patients, so the whole pipeline can be executed end to end without TCIA access.

Images are drawn from the radiologist DESCRIPTORS only (shape, margin); pathology is never used. This gives two
built-in controls for the software test:
  positive control: concept heads should recover shape/margin concepts well above chance;
  negative control: within-tie pathology AUC should stay near 0.5 (images hold no information beyond descriptors).
Crop and mask files are written in random order with uninformative names, and some files carry misleading
SeriesDescription text, so the crop/mask identifier must rely on pixel content.
No number produced from this fixture is a result about CBIS-DDSM.
"""
import argparse, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import cbisret as cr
import pydicom
from pydicom.dataset import Dataset, FileMetaDataset
from pydicom.uid import ExplicitVRLittleEndian, generate_uid
from scipy.ndimage import gaussian_filter


def write_dcm(path, arr, series_uid, patient_id, desc, study_uid=None, photometric="MONOCHROME2"):
    meta = FileMetaDataset(); meta.MediaStorageSOPClassUID = "1.2.840.10008.5.1.4.1.1.7"
    meta.MediaStorageSOPInstanceUID = generate_uid(); meta.TransferSyntaxUID = ExplicitVRLittleEndian
    ds = Dataset(); ds.file_meta = meta
    ds.SOPClassUID = meta.MediaStorageSOPClassUID; ds.SOPInstanceUID = meta.MediaStorageSOPInstanceUID
    ds.SeriesInstanceUID = series_uid; ds.StudyInstanceUID = study_uid or generate_uid(); ds.PatientID = patient_id
    ds.SeriesDescription = desc; ds.Modality = "MG"; ds.Rows, ds.Columns = arr.shape
    ds.SamplesPerPixel = 1; ds.PhotometricInterpretation = photometric; ds.PixelRepresentation = 0
    ds.BitsAllocated = 16 if arr.dtype == np.uint16 else 8; ds.BitsStored = ds.BitsAllocated; ds.HighBit = ds.BitsStored - 1
    ds.PixelData = arr.tobytes()
    ds.save_as(str(path), enforce_file_format=True)


def lesion_mask(h, w, shape_items, margin_items, rng):
    yy, xx = np.mgrid[0:h, 0:w]; cy, cx = h / 2, w / 2; r0 = min(h, w) * rng.uniform(0.22, 0.32)
    ang = np.arctan2(yy - cy, xx - cx); rad = np.hypot(yy - cy, xx - cx)
    if "OVAL" in shape_items: rad = np.hypot((yy - cy) * 1.5, xx - cx)
    rr = np.full_like(rad, r0)
    if "LOBULATED" in shape_items: rr = r0 * (1 + 0.18 * np.cos(4 * ang + rng.uniform(0, 6)))
    if "IRREGULAR" in shape_items:
        k = rng.integers(5, 9); rr = r0 * (1 + sum(rng.uniform(0.05, 0.15) * np.cos(j * ang + rng.uniform(0, 6)) for j in range(2, k)))
    if "MICROLOBULATED" in margin_items: rr = rr * (1 + 0.05 * np.cos(14 * ang))
    m = (rad <= rr).astype(float)
    if "ARCHITECTURAL_DISTORTION" in shape_items: m *= 0.3
    if "SPICULATED" in margin_items:
        for t in rng.uniform(0, 2 * np.pi, rng.integers(8, 14)):
            L = r0 * rng.uniform(0.6, 1.2); s = np.linspace(0.8 * r0, r0 + L, 80)
            yi = np.clip((cy + s * np.sin(t)).astype(int), 0, h - 1); xi = np.clip((cx + s * np.cos(t)).astype(int), 0, w - 1)
            m[yi, xi] = 1.0
    return m


def calc_crop(h, w, type_items, rng):
    """Calcification-like crop: a cluster of small bright dots (more and more varied for PLEOMORPHIC / FINE_LINEAR)."""
    m = np.zeros((h, w)); cy, cx = h / 2, w / 2; n = int(rng.integers(8, 16)) * (2 if any(t in type_items for t in ("PLEOMORPHIC", "FINE_LINEAR_BRANCHING")) else 1)
    for _ in range(n):
        y, x = int(np.clip(rng.normal(cy, h / 7), 2, h - 3)), int(np.clip(rng.normal(cx, w / 7), 2, w - 3)); r = int(rng.integers(1, 3))
        m[y - r:y + r + 1, x - r:x + r + 1] = 1.0
    region = gaussian_filter(m, 6) > 0.01
    return m, region.astype(float)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--csv-dir", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--pilot-list", required=True); ap.add_argument("--extra-views", default=None, help="CSV with a view_id column (e.g. stage-1 calcification views)")
    ap.add_argument("--seed", type=int, default=7); ap.add_argument("--mono1-every", type=int, default=9, help="write every Nth crop as MONOCHROME1")
    a = ap.parse_args(); rng = np.random.default_rng(a.seed)
    d = pd.concat([cr.load_rows(a.csv_dir, t, p_) for t in ("mass", "calc") for p_ in ("train", "test")], ignore_index=True)
    pp = set(pd.read_csv(a.pilot_list).patient_id); extra = set(pd.read_csv(a.extra_views).view_id) if a.extra_views else set()
    d = d[((d.task == "mass") & (d.split == "train") & d.patient_id.isin(pp)) | d.view_id.isin(extra)].reset_index(drop=True)
    d["full_series_uid"] = d.image_file_path.map(lambda p_: str(p_).strip().split("/")[2])
    out = Path(a.out) / "dicom"; out.mkdir(parents=True, exist_ok=True)
    H, W = 900, 600; canvases, occupied, log = {}, {}, []
    for i, r in d.iterrows():
        h, w = int(rng.integers(140, 280)), int(rng.integers(140, 280))
        base = gaussian_filter(rng.normal(0, 1, (h, w)), 3) * 600 + 9000
        if r["task"] == "mass":
            m = lesion_mask(h, w, r["mass_shape_items"], r["mass_margins_items"], rng)
            edge_sigma = 4.0 if "ILL_DEFINED" in r["mass_margins_items"] else (2.5 if "OBSCURED" in r["mass_margins_items"] else 0.6)
            crop = base + 3500 * gaussian_filter(m, edge_sigma)
            if "OBSCURED" in r["mass_margins_items"]: crop += gaussian_filter(rng.normal(0, 1, (h, w)), 6) * 2500
            mask_region = m > 0.5
        else:
            dots, region = calc_crop(h, w, r["calc_type_items"], rng); crop = base + 9000 * dots; mask_region = region > 0.5
        crop = np.clip(crop + rng.normal(0, 150, (h, w)), 0, 65535).astype(np.uint16)
        fu = r["full_series_uid"]
        if fu not in canvases:
            canvases[fu] = np.clip(gaussian_filter(rng.normal(0, 1, (H, W)), 8) * 800 + 7000, 0, 65535).astype(np.uint16); occupied[fu] = []
        for _ in range(200):   # place the crop where it does not overlap another crop of the same full image
            y0, x0 = int(rng.integers(0, H - h)), int(rng.integers(0, W - w))
            if all(y0 + h <= oy or oy + oh <= y0 or x0 + w <= ox or ox + ow <= x0 for oy, ox, oh, ow in occupied[fu]):
                break
        occupied[fu].append((y0, x0, h, w)); canvases[fu][y0:y0 + h, x0:x0 + w] = crop
        full_mask = np.zeros((H, W), np.uint8); full_mask[y0:y0 + h, x0:x0 + w] = mask_region.astype(np.uint8) * 255
        mono1 = a.mono1_every and i % a.mono1_every == 0
        crop_written = (int(crop.max()) + int(crop.min()) - crop.astype(np.int64)).astype(np.uint16) if mono1 else crop
        files = [("crop", crop_written, r["crop_series_uid"], "MONOCHROME1" if mono1 else "MONOCHROME2"), ("mask", full_mask, r["mask_series_uid"], "MONOCHROME2")]
        rng.shuffle(files); study = str(r["crop_path_csv"]).split("/")[1]
        for role, arr, uid, phot in files:
            folder = out / uid; folder.mkdir(exist_ok=True)
            n = len(list(folder.glob("*.dcm"))) + 1
            desc = {0: "", 1: "cropped images" if role == "crop" else "ROI mask images", 2: "ROI mask images" if role == "crop" else "cropped images"}[int(rng.integers(0, 3)) if i % 7 else 2]
            write_dcm(folder / f"1-{n}.dcm", arr, uid, r["dicom_patient_folder"], desc, study, phot)
            log.append({"view_id": r["view_id"], "role_truth": role, "file": str(folder / f"1-{n}.dcm"), "series_description_written": desc,
                        "photometric_written": phot, "crop_r0": y0, "crop_c0": x0})
    for fu, canvas in canvases.items():
        r = d[d.full_series_uid == fu].iloc[0]; folder = out / fu; folder.mkdir(exist_ok=True)
        write_dcm(folder / "1-1.dcm", canvas, fu, r["dicom_patient_folder"], "full mammogram images", str(r["crop_path_csv"]).split("/")[1])
    pd.DataFrame(log).to_csv(Path(a.out) / "fixture_truth.csv", index=False)
    print(f"synthetic fixture: {len(d)} CSV rows, {len(log)} ROI/crop DICOM files and {len(canvases)} full images under {out}")


if __name__ == "__main__":
    main()
