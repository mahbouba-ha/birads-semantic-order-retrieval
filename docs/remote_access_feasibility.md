# Remote image access: feasibility report (14 December 2026)

## Question

Can the CBIS-DDSM ROI-mask and cropped images be read remotely, one object at a time, without storing the
163.5 GB collection anywhere?

## What was tested, and where

All tests ran from the Claude cloud workspace on 14 December 2026. The raw log is `results/idc_access/feasibility_probe_log.json`.

| Test | Endpoint | Result |
| --- | --- | --- |
| IDC metadata index, offline | `idc-index` 0.13.7 with `idc-index-data` 25.1.1 (IDC data release v25), installed from PyPI | **works**: 6,775 CBIS-DDSM series, 10,239 instances, 163,513 MB |
| Instance listing through idc-index (`s5cmd ls` on AWS) | `s3://idc-open-data/<series>/` | refused: HTTP 403 from this workspace's proxy |
| AWS S3 listing, virtual-host and regional endpoints | `idc-open-data.s3.amazonaws.com`, `idc-open-data.s3.us-east-1.amazonaws.com` | refused: "request blocked: no rule allows host" |
| Google Cloud Storage listing, JSON and XML APIs | `storage.googleapis.com` (bucket `public-datasets-idc`, tested then; see the correction below) | refused: "request blocked: no rule allows host" |
| IDC REST API v2 | `api.imaging.datacommons.cancer.gov` | refused by the proxy (no rule or network setting allows this host) |
| IDC DICOMweb proxy | `proxy.imaging.datacommons.cancer.gov` | refused by the proxy |
| TCIA NBIA REST API (fallback) | `services.cancerimagingarchive.net` | refused by the proxy |

**Conclusion for this workspace.** The mapping can be done here. No image can be read here: every IDC and TCIA
storage endpoint is blocked by the workspace's network allowlist, not by IDC. There are two ways around this:

1. **Google Colab (recommended; nothing to change in your account).** Colab runtimes reach Google Cloud Storage
   and AWS S3 directly. `colab/CBIS_DDSM_IDC_staged.ipynb` performs the whole workflow there. Its first code
   step after setup is a real read of one IDC object, and it stops if that fails.
2. **Allowing the hosts for this workspace.** You can add `storage.googleapis.com` (or
   `idc-open-data.s3.amazonaws.com`) under claude.ai Settings, Capabilities. I could then run the same scripts here.
   An entry opens the whole host to code in your chats, which can send data to it as well as read from it.

## What the index says (offline, verified for every CSV row)

- All 3,568 CSV rows (views) resolve to IDC series. Each row has exactly two candidate objects: 3,464 rows hold crop
  and mask in one series, and 104 rows hold them in two single-object series. No series is shared between rows.
- For every row, the IDC StudyInstanceUID, patient, breast side, view and abnormality number match the CSV.
  The partition (Mass or Calc, Training or Test) matches in all 3,411 rows whose IDC PatientID carries it. The other
  157 rows are all calcification-test rows, and their PatientID has the form `P_00038_LEFT_CC_1.dcm`, with no
  partition prefix and a `.dcm` suffix.
- **Crop and mask cannot be told apart from metadata.** In 3,464 rows one series holds both objects under a single
  SeriesDescription. Counted across rows, IDC labels the series of the CSV's "crop" path as "ROI mask images" in
  1,540 rows, and the series of the CSV's "mask" path as "cropped images" in 1,926 rows. The pipeline therefore
  decides crop versus mask from pixel content, as the protocol requires, and records the metadata only to count
  conflicts.
- All objects use Implicit VR Little Endian (uncompressed), so pydicom decodes them without extra codecs.
- Licence: CC BY 3.0. Source DOI: 10.7937/K9/TCIA.2016.7O02S9CY.

## Transfer needed (IDC's own series sizes, not estimates)

| Subset | Views | Objects | MB to stream |
| --- | --- | --- | --- |
| Pilot (240 mass-training patients) | 452 | 904 | 7,768 |
| Mass training | 1,318 | 2,636 | 22,460 |
| Mass test | 378 | 756 | 6,444 |
| Calcification training | 1,546 | 3,092 | 26,640 |
| Calcification test | 326 | 652 | 5,337 |
| All rows | 3,568 | 7,136 | 60,881 |
| Full mammograms of these rows (not needed for the primary analysis) | – | 3,103 series | 102,632 |

The ROI masks are full-image-sized, which is why each view costs about 17 MB of transfer although the crop is small.
Streaming means this is network traffic only. The bank keeps about 0.1 MB per view (embedding and float16 crop; measured on the software-test bank, which has the same array shapes).

## Measured on the software test (synthetic objects through a local stand-in for the GCS API)

See `results/smoke_test_idc_route/`. These figures check the code and the bounds, not IDC's speed:
`extraction_report.json` and `resource_log.csv` there give the bytes, the time by stage, the memory and the cache size.
The real figures come from the Colab run, which writes the same two files to Drive. Projections to the other subsets
(`resource_projection_from_pilot.csv`) are computed from the measured per-view time.

## Correction (package 1.3.0)

The Google Cloud bucket name used up to package 1.2.0, `public-datasets-idc`, is out of date. IDC's documentation
("Files and metadata", learn.canceridc.dev) gives `idc-open-data` for both AWS and Google Cloud and says that
`public-datasets-idc` was used until v19; IDC's announcement of its decommissioning (discourse.canceridc.dev) gives
the end of Q3 2025. Package 1.3.0 reads `https://storage.googleapis.com/idc-open-data/...`, and backend `auto` falls
back to `https://idc-open-data.s3.amazonaws.com/...` if a Google Cloud listing fails. The endpoints are still blocked
from this workspace, so neither has been read from here; the Colab reachability cell is the first real test.

