# Stage 0 on real CBIS-DDSM images (14 December 2026, 13:03 UTC)

**Evidence level: real-image technical validation.** This run shows that the real images are read, identified,
preprocessed and embedded correctly. It says nothing about whether the retrieval method works.

Gate 0: **passed**. All 11 checks passed and none failed (`bank/stage_gates.json`).

## Network and model

- **Images:** read from IDC on Google Cloud (bucket `idc-open-data`, data release v25). The listing returned HTTP 200 with an MD5 for every object. The AWS copy is still blocked from this workspace ("no rule allows host"), but it was not needed and no fallback occurred.
- **Model weights:** `resnet18-f37072fd.pth`, attached by the investigator.
  - SHA-256 `f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec`, which matches the `f37072fd` that torchvision puts in the file name of `ResNet18_Weights.IMAGENET1K_V1`.
  - All 102 tensors loaded with strict matching.

## The four views

| View | Pathology | Crop (px) | Mask frame (px) | Mask area (px) | Crop bytes | Mask bytes |
| --- | --- | --- | --- | --- | --- | --- |
| P_00779 LEFT mass CC | malignant | 543 x 469 | 5816 x 3720 | 141,471 | 510,426 | 21,636,614 |
| P_00779 LEFT mass MLO | malignant | 589 x 468 | 5816 x 3824 | 162,117 | 552,398 | 22,241,480 |
| P_00360 RIGHT calc CC | benign | 745 x 905 | 5491 x 2836 | 414,825 | 1,349,542 | 15,573,570 |
| P_00360 RIGHT calc MLO | benign | 569 x 1017 | 6616 x 3331 | 370,133 | 1,158,444 | 22,038,996 |

## Integrity

- Every object decoded: all 8 are uncompressed DICOM (Implicit VR Little Endian, 16 bits stored) and MONOCHROME2, so none needed inversion.
- All 8 MD5 hashes matched the store's listing, and all 8 objects' UIDs and patient/side/view/abnormality matched the CSV.
- SOP Instance UIDs are unique.
- Crop and mask were told apart by pixel content in 4 of 4 views. No object's metadata contradicted its pixels.
- In every view the crop is smaller than the mask frame. The crop is about 1.07 times the mask's bounding box (median, rows and columns).

## Preprocessing (protocol: percentile window 0.5-99.5, square padding, bilinear 224 x 224)

| View | Downscale factor | Padding share | Clipped high | Bright spots native -> 224 | Retention |
| --- | --- | --- | --- | --- | --- |
| mass CC | 2.42 | 0.14 | 0.49% | 97 -> 98 | 1.01 |
| mass MLO | 2.63 | 0.21 | 0.47% | 85 -> 110 | 1.29 |
| calc CC | 4.04 | 0.18 | 0.49% | 379 -> 130 | 0.34 |
| calc MLO | 4.54 | 0.44 | 0.49% | 623 -> 105 | 0.17 |

The calcification crops are shrunk four- to fivefold. Fewer than a third of their small bright spots (a proxy for
microcalcifications) survive at 224 x 224. `calcification_native_vs_224.png` shows both crops at native resolution
beside their model inputs.

This is an observation on 2 views of 1 lesion. It is not a decision. The protocol says any preprocessing remedy is an
amendment decided on training data before stage 4. Stage 1 adds 10 calcification views to inform it.

## Features

- ResNet-18 features: 4 x 512, all finite, L2 norms 20.3-26.2 (`resnet18_features.csv`).
- Sanity check only: the two views of the same lesion are more alike than views of different lesions (cosine 0.95 for the mass, 0.90 for the calcification; 0.81-0.84 across lesions). With two lesions this says nothing about retrieval.

## Resources (2 CPU cores, no GPU)

| Measure | Value |
| --- | --- |
| Bytes streamed | 85,062,968 (85.1 MB; plan: 85.1 MB) |
| Requests | 12, no retries |
| Transfer time | 6.9 s (about 12 MB/s) |
| Wall time | 10.3 s (2.6 s per view; p50 2.2 s, p95 3.4 s) |
| Peak memory | 1,092 MB |
| Raw DICOM written to disk | 0 bytes (cache limit 0) |
| Feature bank on disk | 0.48 MB |
