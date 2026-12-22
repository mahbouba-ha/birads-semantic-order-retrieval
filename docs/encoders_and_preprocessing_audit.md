# Encoders, licences and the preprocessing audit (package 1.3.0)

## Encoders extracted in the same streaming pass

| Name | Role under protocol 1.1.0 | Weights and source | Licence | Input | Dim |
| --- | --- | --- | --- | --- | --- |
| `resnet18` | **primary controlled backbone** of the concept model; also an eligible HI baseline | torchvision `ResNet18_Weights.IMAGENET1K_V1` | torchvision code BSD-3-Clause; ImageNet-trained weights (research use under ImageNet terms) | protocol 224 | 512 |
| `resnet50` | mandatory conventional visual baseline (HI) | torchvision `ResNet50_Weights.IMAGENET1K_V2` | as above | protocol 224 | 2048 |
| `dinov2_vits14` | mandatory self-supervised visual baseline (HI) | Hugging Face `facebook/dinov2-small` (ViT-S/14, LVD-142M), CLS token after the final layer norm | Apache-2.0, code and weights | protocol 224 (224 is a multiple of the 14-pixel patch) | 384 |
| `mammoclip_b5` | domain-specific HI baseline if its checkpoint passes the strict loader; off by default | Mammo-CLIP EfficientNet-B5 image encoder, `b5-model-best-epoch-7.tar` from `huggingface.co/shawn24/Mammo-CLIP`; GeM pooling, p = 3 | checkpoints CC BY 4.0 (Hugging Face model card). The repository's code is CC BY-NC-SA 4.0 and is **not** copied; the loader here is written independently | raw crop at Mammo-CLIP's pretraining pixel spacing | 2048 |

HI compares ResNet-18 soft concepts with the strongest eligible baseline, chosen on development data
(`docs/confirmatory_evaluation.md`). Hugging Face `facebook/dinov2-small` and the Mammo-CLIP file path were checked
on 14 December 2026; the torchvision weight enums resolve in torchvision 0.29.

**Mammo-CLIP provenance.** Its pretraining used UPMC screening mammograms with reports, plus VinDr-Mammo for one
variant. CBIS-DDSM and DDSM were not used, so there is no exposure of these images. It was pretrained on full
mammograms resized to 1520 x 912. Feeding it lesion crops is a use its authors did not evaluate. The crop is therefore
rescaled to the same pixel spacing (factor 1520 / full-image height, taken from the ROI mask's height). It is then
min-max scaled and normalised with the mean and standard deviation in the repository's classifier code
(0.3089, 0.2505), on one channel.

The loader refuses any checkpoint in which a single backbone tensor is missing or has the wrong shape, so it cannot
silently produce features from a partly random network. The checkpoint's SHA-256 goes into the bank manifest.

**What the extra encoders do and do not change.** The HI gate compares the concept key with the protocol's visual
keys (ImageNet ResNet-18 and, if run, Mammo-CLIP). ResNet-50 and DINOv2 are not added to that comparison, because that
would change a success criterion. If either beats the concept key inside ties, the paper must still report it. If you
want them in HI, that is a protocol amendment to make now, before any result.

**Frozen features are not fine-tuning.** Nothing here fine-tunes an encoder. The stored 224 crops allow the layer-4
ablation later, at 224 pixels only.

## Measured cost per view (this workspace, 2 CPU cores, no GPU; `results/smoke_test_staged/`)

The `protocol224` encoders cost the same per view whatever the crop size, because every crop is resized to 224 first.
These CPU times therefore carry over to real images on a similar CPU. The Mammo-CLIP time does not: it depends on the
crop size, and real crops are larger than the synthetic ones.

| Encoder | CPU time per view | All 3,568 views (CPU) |
| --- | --- | --- |
| ResNet-18 | 27 ms (9.7 s for 362 views) | about 1.6 min |
| ResNet-50 | 81 ms (29.5 s for 362 views) | about 4.8 min |
| DINOv2 ViT-S/14 | 73 ms (26.3 s for 362 views) | about 4.3 min |
| Mammo-CLIP B5 (synthetic crops of about 200 pixels, rescaled x1.7) | 0.89 s including the crop-only download (410 s for 462 views) | about 53 min on CPU; use a GPU runtime for Mammo-CLIP |

Peak resident memory of the extraction process: 1.95 GB with three encoders loaded. GPU memory per encoder is
recorded in `extraction_report.json` when a GPU is used; none was available here.

## Preprocessing audit (per view, in `preprocessing_audit.csv` and `extraction_report.json`)

| Item | How it is handled or measured |
| --- | --- |
| Photometric interpretation | Recorded per object. MONOCHROME1 is inverted, and a modality LUT applied, before identification and preprocessing. In the IDC index every CBIS-DDSM series is MONOCHROME2 (6,775 of 6,775), so this is a safeguard; the per-object tag is still read |
| Bits and dynamic range | BitsStored, raw minimum and maximum, distinct values, fraction of pixels at the maximum (saturation) and at zero |
| Intensity normalisation | The frozen percentile window [0.5, 99.5]; the fractions of pixels clipped below and above it are recorded |
| VOI LUT | Whether a WindowCenter tag exists (recorded; the protocol's window is used regardless) |
| Aspect ratio and padding | Crop height over width, and the fraction of the 224 input that is zero padding |
| Resolution and resizing | Native crop size, and the downscale factor to 224 |
| Microcalcification detail (proxy) | Bright spots in a white top-hat (7-pixel window at native resolution, scaled for 224), thresholded at mean + 4 SD and counted before and after resizing. The ratio is a **proxy** for loss of small bright structures; it is not a calcification detector |
| Crop/mask identification | Pixel content decides. Metadata conflicts are counted |
| Lesion correspondence (stage 1) | Each lesion's CC crop is located in its full mammogram and compared with the mask's box |

**If the audit shows a problem** (calcification spot retention far below 1, heavy padding, clipped intensities), any
remedy changes the frozen preprocessing: a larger input, tiles, or another window. That is a protocol amendment, for
you to decide before stage 4, on training-partition evidence only, and to log in CHANGELOG.md. No code here changes it.
