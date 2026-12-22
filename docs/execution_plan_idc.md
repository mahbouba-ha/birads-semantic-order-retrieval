# Execution plan without local DICOM storage (IDC route)

Package 1.2.0 runs the extraction in five gated stages (4, 20, 100, 462 and 3,568 views): see
`docs/staged_execution.md`. Steps 2 to 7 below are now stages 0 to 4. The split between experiments that need only
the feature bank and those that need pixels again is unchanged.

The scientific design is unchanged: frozen protocol v1.0.1, the same five gates, controls and statistics. Only the way
pixels reach the code changes. Objects are streamed from NCI Imaging Data Commons into memory, and only a compact
feature bank is kept, on Google Drive.

## Where each step runs

| Step | Where | Needs image pixels? | Output |
| --- | --- | --- | --- |
| 0. Descriptor checks, pilot selection, H1 power | anywhere (done) | no | `results/protocol_descriptor_only/` |
| 1. CSV-to-IDC mapping | anywhere (done here, 3,568 of 3,568 rows) | no (idc-index only) | `results/idc_mapping/` |
| 2. Remote read test | Colab (blocked in the Claude workspace) | one object | `feasibility_gcs.json` on Drive |
| 3. Feature extraction, pilot (452 views, 7.8 GB streamed) | Colab, CPU runtime is enough | yes, streamed and discarded | `bank_pilot/` on Drive |
| 4. Methodology on the bank (notebooks 02b to 07) | Colab, or here once the bank is attached | no | `results/pilot_idc/` on Drive |
| 5. Pilot stop rule | read `07_pilot_stop_rule.json` | no | go, or the failure-mechanism analysis |
| 6. Training-partition banks (mass 22.5 GB, calc 26.6 GB streamed) | Colab | yes, streamed | `bank_mass_train/`, `bank_calc_train/` |
| 7. Test-partition banks (mass 6.4 GB, calc 5.3 GB) | Colab, after the configuration is frozen | yes, streamed | `bank_mass_test/`, `bank_calc_test/`; integrity only, nothing evaluated |
| 8. Confirmatory evaluation (gates), once | Colab or here | no | not yet written: its code and configuration are hashed into CHANGELOG.md before it runs |

Extracting the test banks early is allowed, because a frozen encoder and fixed preprocessing involve no choices. Nothing
is computed on them beyond integrity until step 8.

## Which experiments run on the cached bank, and which need pixels again

| Needs only the feature bank (embeddings, labels, masks) | Needs the stored 224-pixel crops (in the bank; no new transfer) | Needs the DICOM objects again (streamed: network, no storage) |
| --- | --- | --- |
| masked BI-RADS concept heads and HF; Platt calibration by view count; mean-logit fusion, with noisy-OR and max ablations; fuzzy min/max Jaccard; tie-resolving, fusion (α 0.25 / 0.5 / 0.75), secondary-only and band modes; random, reader, pathology-classifier, ImageNet-embedding, hard-concept and soft-concept keys; log-ratio metric learning on frozen features; CTL, soft-over-hard, residual information, DIS and concept intervention; patient-bootstrap statistics; cross-view recall; strata and sensitivity analyses S1 to S5 | re-embedding with another encoder that takes the same 224-pixel input; the layer-4 fine-tuning ablation at 224 pixels (a GPU helps) | Mammo-CLIP (its own preprocessing and resolution); any change of windowing or resolution; end-to-end fine-tuning at native resolution; radiomics (needs the mask at crop resolution, and CBIS-DDSM does not record where the crop sits in the full image); fixed-context analyses on full mammograms (102.6 GB more to stream) |

Frozen-feature training, including the log-ratio arm on frozen features, is not end-to-end fine-tuning. Results from
it say nothing about what a fine-tuned encoder would do, and the paper must say so.

## What is not wired yet

- Notebooks 02b to 07 are written for the mass-training pilot. Running them on the calcification partitions needs the
  field names (calc type and distribution) to be taken from the protocol instead of written in. This is a small,
  mechanical change, to make after the pilot and before step 6.
- Steps 6 to 8 above.

## Resources

| Resource | Figure | Source |
| --- | --- | --- |
| Network, pilot | 7,768 MB (904 objects) | IDC series sizes (exact) |
| Network, all 3,568 views | 60,881 MB (7,136 objects) | IDC series sizes (exact) |
| Drive storage per view | 0.099 MB with float16 crops, 0.002 MB without | measured on the software-test bank (same array shapes as the real bank) |
| Drive storage, pilot / all views | 45 MB / about 350 MB, doubled while the shards are kept | from the line above |
| Disk on the runtime | 0 by default; at most `CACHE_MAX_MB` if a cache is turned on | bound checked in the software test (20 MB limit, peak 20.0 MB) |
| Embedding time, CPU (2 cores) | ResNet-18 27 ms, ResNet-50 81 ms, DINOv2-S 73 ms per view: about 11 minutes for all three on all 3,568 views; Mammo-CLIP B5 about 0.9 s per view on synthetic crops (more on real ones; use a GPU) | measured here (`results/smoke_test_staged/`; the computation is the same with or without pretrained weights) |
| GPU | not needed for the frozen-encoder protocol; useful only for the layer-4 and end-to-end fine-tuning ablations | – |
| Memory | peak resident 1.6 GB in the software test. Real masks are full-image-sized (median IDC series 14.5 MB), so expect more per view; a standard Colab runtime has about 12 GB | measured (test), not yet on real objects |
| Streaming time | not measured: it depends on the Colab runtime's throughput from Google Cloud Storage. The notebook measures it and writes `resource_projection_from_pilot.csv` | Colab run |
