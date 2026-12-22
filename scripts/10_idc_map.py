"""Map every row of the four CBIS-DDSM description CSVs to its DICOM objects in NCI Imaging Data Commons (IDC).

Uses only the idc-index package (its index ships with the package, so no network is needed for this step).

  python scripts/10_idc_map.py --csv-dir data/csv --out results/idc_mapping

Writes
  idc_row_map.csv          one line per CSV row (view): identifiers, both candidate series with their IDC object
                           prefixes (crdc_series_uuid), instance counts and sizes, and every check below
  idc_ambiguities.csv      rows where IDC metadata and the CSV disagree or where a file's role cannot be read
                           from metadata or file names
  idc_mapping_report.json  completeness, ambiguity counts, and transfer sizes by subset (from IDC's own series sizes)

What is checked here (from the CSV paths and IDC metadata), per row:
  - crop and mask SeriesInstanceUIDs present in IDC's CBIS-DDSM collection
  - StudyInstanceUID in the CSV path equals IDC's StudyInstanceUID for both series
  - IDC PatientID encodes the same patient, breast side, view (CC/MLO) and abnormality number as the CSV row,
    and the same partition (Mass/Calc, Training/Test) where the PatientID carries that prefix
  - both candidate series carry the same PatientID; no series is shared between CSV rows
  - the candidate series hold exactly two DICOM instances (one crop, one mask expected)
Which instance is the crop and which the mask is NOT decided here: IDC SeriesDescription and CSV file names are
recorded only to show how often they would mislead. The decision is made from pixel content when each object is read
(src/idcload.py), where SOPInstanceUID is also recorded.
"""
import argparse, json, re, sys
from collections import Counter
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import cbisret as cr  # noqa: E402

PID = re.compile(r"^(?:(Mass|Calc)-(Training|Test)_)?(P_\d{5})_(LEFT|RIGHT)_(CC|MLO)_(\d+)(\.dcm)?$")


def comp(p, i):
    parts = str(p).strip().split("/")
    return parts[i] if len(parts) > i else None


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--csv-dir", required=True); ap.add_argument("--out", default=str(ROOT / "results" / "idc_mapping"))
    ap.add_argument("--pilot-list", default=str(ROOT / "results" / "protocol_descriptor_only" / "pilot_patients.csv"))
    a = ap.parse_args(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    from idc_index import IDCClient
    import importlib.metadata as md
    c = IDCClient(); cb = c.index[c.index.collection_id == "cbis_ddsm"].copy(); idx = cb.set_index("SeriesInstanceUID")

    R = pd.concat([cr.load_rows(a.csv_dir, t, p).assign(task=t, partition=p) for t in ("mass", "calc") for p in ("train", "test")], ignore_index=True)
    for k in ("crop", "mask"):
        R[f"{k}_study_uid"] = R[f"{k}_path_csv"].map(lambda p: comp(p, 1))
        R[f"{k}_file_name_csv"] = R[f"{k}_path_csv"].map(lambda p: comp(p, 3))
    R["full_series_uid"] = R["image_file_path"].map(lambda p: comp(p, 2))
    R["shared_series"] = R.crop_series_uid == R.mask_series_uid
    R["cand_series"] = [sorted({x, y}) for x, y in zip(R.crop_series_uid, R.mask_series_uid)]
    found = R.cand_series.map(lambda t: all(u in idx.index for u in t))
    R["all_series_in_idc"] = found
    get = lambda u, col: idx.at[u, col] if u in idx.index else None
    R["cand_crdc_series_uuids"] = R.cand_series.map(lambda t: "|".join(str(get(u, "crdc_series_uuid")) for u in t))
    R["cand_series_uids"] = R.cand_series.map("|".join)
    R["aws_bucket"] = R.crop_series_uid.map(lambda u: get(u, "aws_bucket"))
    R["cand_instances"] = R.cand_series.map(lambda t: int(sum(get(u, "instanceCount") or 0 for u in t)))
    R["cand_MB"] = R.cand_series.map(lambda t: float(sum(get(u, "series_size_MB") or 0 for u in t)))
    R["full_series_crdc_uuid"] = R.full_series_uid.map(lambda u: get(u, "crdc_series_uuid"))
    R["full_series_MB"] = R.full_series_uid.map(lambda u: get(u, "series_size_MB"))
    R["idc_desc_of_csv_crop_series"] = R.crop_series_uid.map(lambda u: get(u, "SeriesDescription"))
    R["idc_desc_of_csv_mask_series"] = R.mask_series_uid.map(lambda u: get(u, "SeriesDescription"))
    R["idc_patient_id"] = R.crop_series_uid.map(lambda u: get(u, "PatientID"))
    R["idc_patient_id_mask_series"] = R.mask_series_uid.map(lambda u: get(u, "PatientID"))
    G = pd.DataFrame([PID.match(str(p)).groups() if PID.match(str(p)) else (None,) * 7 for p in R.idc_patient_id],
                     columns=["i_task", "i_part", "i_patient", "i_side", "i_view", "i_abn", "i_dcm_suffix"])
    R = pd.concat([R, G], axis=1)
    R["chk_study"] = (R.crop_study_uid == R.crop_series_uid.map(lambda u: get(u, "StudyInstanceUID"))) & \
                     (R.mask_study_uid == R.mask_series_uid.map(lambda u: get(u, "StudyInstanceUID")))
    R["chk_patient"] = R.i_patient == R.patient_id
    R["chk_side"] = R.i_side == R.side
    R["chk_view"] = R.i_view == R.view
    R["chk_abnormality"] = pd.to_numeric(R.i_abn, errors="coerce") == pd.to_numeric(R.abnormality_id, errors="coerce")
    R["partition_in_idc_patient_id"] = R.i_task.notna()
    R["chk_partition"] = np.where(R.i_task.notna(), (R.i_task.str.lower() == R.task) & (R.i_part.map({"Training": "train", "Test": "test"}) == R.partition), np.nan)
    R["chk_same_patient_both_series"] = R.idc_patient_id == R.idc_patient_id_mask_series
    R["chk_two_instances"] = R.cand_instances == 2
    cnt = Counter(u for t in R.cand_series for u in t)
    R["chk_series_unique_to_row"] = R.cand_series.map(lambda t: all(cnt[u] == 1 for u in t))
    # how often would metadata or names mislead? (recorded, never used to decide)
    R["idc_label_contradicts_csv_role"] = (~R.shared_series) & ((R.idc_desc_of_csv_crop_series != "cropped images") | (R.idc_desc_of_csv_mask_series != "ROI mask images"))
    R["role_unreadable_from_metadata"] = R.shared_series   # one SeriesDescription for two objects of different kinds
    pilot = set(pd.read_csv(a.pilot_list).patient_id) if Path(a.pilot_list).exists() else set()
    R["in_pilot"] = (R.task == "mass") & (R.partition == "train") & R.patient_id.isin(pilot)

    checks = [c_ for c_ in R.columns if c_.startswith("chk_")]
    hard = [c_ for c_ in checks if c_ != "chk_partition"]
    R["all_checks_pass"] = R[hard].all(axis=1) & R.all_series_in_idc & ((R.chk_partition == 1) | R.chk_partition.isna())
    keep = ["view_id", "lesion_id", "task", "partition", "patient_id", "side", "view", "abnormality_id", "pathology",
            "crop_series_uid", "mask_series_uid", "shared_series", "crop_study_uid", "mask_study_uid", "crop_file_name_csv", "mask_file_name_csv",
            "cand_series_uids", "cand_crdc_series_uuids", "aws_bucket", "cand_instances", "cand_MB",
            "full_series_uid", "full_series_crdc_uuid", "full_series_MB", "idc_patient_id", "idc_desc_of_csv_crop_series",
            "idc_desc_of_csv_mask_series", "all_series_in_idc", *checks, "partition_in_idc_patient_id",
            "idc_label_contradicts_csv_role", "role_unreadable_from_metadata", "in_pilot", "all_checks_pass"]
    R[keep].to_csv(out / "idc_row_map.csv", index=False)
    amb = R[(~R.all_checks_pass) | R.idc_label_contradicts_csv_role | (~R.partition_in_idc_patient_id)]
    amb[["view_id", "task", "partition", "idc_patient_id", "shared_series", "idc_desc_of_csv_crop_series", "idc_desc_of_csv_mask_series",
         "all_checks_pass", "idc_label_contradicts_csv_role", "partition_in_idc_patient_id"]].to_csv(out / "idc_ambiguities.csv", index=False)

    def size(d):
        s = sorted(set(u for t in d.cand_series for u in t))
        return {"views": int(len(d)), "series": len(s), "instances": int(idx.loc[s, "instanceCount"].sum()), "MB": round(float(idx.loc[s, "series_size_MB"].sum()), 1)}
    sizes = {"all_rows": size(R), "pilot": size(R[R.in_pilot])}
    for (t, p), d in R.groupby(["task", "partition"]):
        sizes[f"{t}_{p}"] = size(d)
    fm = R.drop_duplicates("full_series_uid")
    rep = {
        "idc_index_version": md.version("idc-index"), "idc_index_data_version": md.version("idc-index-data"), "idc_data_release": c.get_idc_version(),
        "collection": {"series": int(len(cb)), "instances": int(cb.instanceCount.sum()), "MB": round(float(cb.series_size_MB.sum()), 1),
                       "series_by_description": cb.SeriesDescription.value_counts().to_dict(), "licence": sorted(cb.license_short_name.unique().tolist()),
                       "source_doi": sorted(cb.source_DOI.unique().tolist()), "transfer_syntaxes": cb.transfer_syntax_name.value_counts().to_dict()},
        "csv_rows": int(len(R)),
        "completeness": {"rows_all_series_in_idc": int(R.all_series_in_idc.sum()), **{c_: int((R[c_] == 1).sum()) for c_ in checks},
                         "rows_where_partition_checkable": int(R.partition_in_idc_patient_id.sum()), "rows_all_checks_pass": int(R.all_checks_pass.sum())},
        "ambiguities": {"rows_crop_and_mask_in_one_series_(role unreadable from metadata)": int(R.shared_series.sum()),
                        "rows_separate_series_whose_IDC_label_contradicts_the_CSV_role": int(R.idc_label_contradicts_csv_role.sum()),
                        "rows_whose_IDC_PatientID_lacks_partition_prefix": int((~R.partition_in_idc_patient_id).sum()),
                        "of_which_PatientID_ends_in_.dcm": int(R.i_dcm_suffix.notna().sum()),
                        "rows_not_two_instances": int((~R.chk_two_instances).sum()), "series_shared_between_rows": int(sum(1 for v in cnt.values() if v > 1))},
        "transfer_sizes_from_idc_index": sizes,
        "full_mammograms_for_these_rows": {"series": int(fm.full_series_uid.nunique()), "MB": round(float(fm.full_series_MB.sum()), 1),
                                           "note": "not part of the primary analysis; needed only for fixed-context sensitivity analyses or radiomics on the full image"},
        "not_checked_here": "SOPInstanceUID, pixel content and MD5: checked when each object is read (src/idcload.py)",
    }
    json.dump(rep, open(out / "idc_mapping_report.json", "w"), indent=1, default=str)
    print(json.dumps(rep, indent=1, default=str))


if __name__ == "__main__":
    main()
