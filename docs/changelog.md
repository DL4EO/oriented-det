# Changelog

All notable changes to OrientedDet will be documented in this file.

## [Unreleased]

### Changed

- **PKINet-S (v1) stays untrained.** The authors' Oriented R-CNN DOTA-v1.0 Task 1 is **78.39%** for PKINet-S and **80.46%** for PKINet-v2-S. The v1 recipe stays in the tree. PKINet-v2-S 1× Hub stays **76.71%**.
- **Deploy edge margin defaults to 0.** `production.ignore_margin_pixels` null no longer means `dataset.overlap / 2`. Unset keeps every detection. Recipes set the field to **0**. A positive value still drops centroids in the outer band.

### Fixed

- **Window-crop ground truth** — a `window_size` crop now drops every box whose center falls outside the window, on the training random crop and the validation center crop. The same rule applies to a native `resize_mode: crop`.

### Added

- **Swin-T Oriented R-CNN 3×** trained. Run `runs/oriented_rcnn/20261219-014113`, epoch 36. Official Task 1 **75.70%** (AP75 52.43, COCO mAP 47.58). Leaky eval-val **85.94%** at score ≥ 0.05. Below Swin-T 1× Hub **77.53%**. Not published. Recipe: [`dota_le90_3x_swin_t.json`](../configs/oriented_rcnn/dota_le90_3x_swin_t.json). Report: [`docs/eval-reports/oriented_rcnn_swin_t_dota_le90_3x/`](eval-reports/oriented_rcnn_swin_t_dota_le90_3x/model_analysis.md).
- **PKINet-v2-S 3× Hub** — `oriented_rcnn_pkinet_v2_s_dota_le90_3x`. Final epoch-36 official Task 1 **78.52%** (AP75 55.96, COCO mAP 50.41). Ahead of PKINet-v2-S 1× **76.71%**. The authors' published number is **80.46%**. No score-0.05 eval-val on the published weights. Recipe: [`dota_le90_3x_pkinet_v2_s.json`](../configs/oriented_rcnn/dota_le90_3x_pkinet_v2_s.json). Report: [`docs/eval-reports/oriented_rcnn_pkinet_v2_s_dota_le90_3x/`](eval-reports/oriented_rcnn_pkinet_v2_s_dota_le90_3x/model_analysis.md).
- **Swin-S + FPN** on the same Oriented R-CNN path as Swin-T. `backbone: swin_s` loads torchvision `Swin_S_Weights.IMAGENET1K_V1`. Channels stay 96 / 192 / 384 / 768. Stage 3 is 18 blocks and the drop-path peak is 0.3. Recipes: [`dota_le90_1x_swin_s.json`](../configs/oriented_rcnn/dota_le90_1x_swin_s.json) (Hub `oriented_rcnn_swin_s_dota_le90_1x`, official Task 1 **76.53%**, AP75 51.45, COCO mAP 47.74; leaky eval-val **82.11%**) and [`dota_le90_3x_swin_s.json`](../configs/oriented_rcnn/dota_le90_3x_swin_s.json) (not trained). Below Swin-T 1× **77.53%**. A full detector checkpoint skips the ImageNet download. Report: [`docs/eval-reports/oriented_rcnn_swin_s_dota_le90_1x/`](eval-reports/oriented_rcnn_swin_s_dota_le90_1x/model_analysis.md).
- **Training window crop** — `preprocessing.window_size` is now also the training source crop for `fixed` and `crop`. A random crop of that size is bilinear-resized onto `target_size` (validation uses the center crop). `window_size` `[512, 512]` with `target_size` `[1024, 1024]` trains at 2× without a 2048 canvas. Inference already slid the same window. `pad` and `keep_ratio` still ignore it.
- **`dataset.difficult_max_length_m`** — Airbus CSV load marks a box `difficult=1` when `max(width, height) * gsd_m` is at most that many metres. Pair it with `difficult_strategy: ignore`.

## [0.5.0] - 2026-12-09

Swin-T Oriented R-CNN. Hub [`oriented_rcnn_swin_t_dota_le90_1x`](https://huggingface.co/dl4eo/oriented-det-pretrained) official DOTA v1.0 Task 1 **77.53%** (AP75 50.67, COCO mAP 47.25), ahead of ResNet-50 1× **76.73%** (AP75 50.24, COCO mAP 46.59). Leaky eval-val is **81.66%** at score ≥ 0.05. Deploy `production.score_threshold` is **0.55**. Single-scale 1024 tiles. The 3× recipe was later trained: official Task 1 **75.70%**, below this 1× Hub. On the single-scale zoo, YOLO-OBB **77.80%** and RTMDet-S **77.60%** stay ahead. Swin-T is the leading FPN line.

```bash
odet pretrained download oriented_rcnn_swin_t_dota_le90_1x
```

### Added

- **PKINet-v2-S 1× Hub** — `oriented_rcnn_pkinet_v2_s_dota_le90_1x`. Official Task 1 **76.71%** (AP75 51.88, COCO mAP 47.70), the v0.4.5 run. No score-0.05 eval-val. PKINet-S has no trained checkpoint and no Hub file.
- **Swin-T + FPN** on Oriented R-CNN. ImageNet weights are torchvision `Swin_T_Weights.IMAGENET1K_V1`. Each stage output has its own LayerNorm. `relative_position_bias_table` joins the zero-decay group. Recipes: [`dota_le90_1x_swin_t.json`](../configs/oriented_rcnn/dota_le90_1x_swin_t.json) (the **77.53%** run) and [`dota_le90_3x_swin_t.json`](../configs/oriented_rcnn/dota_le90_3x_swin_t.json) (36 epochs; later trained, Task 1 **75.70%**, not published). A full detector checkpoint skips the ImageNet download. One ONNX pre-NMS parity check covers this backbone. Report: [`docs/eval-reports/oriented_rcnn_swin_t_dota_le90_1x/`](eval-reports/oriented_rcnn_swin_t_dota_le90_1x/model_analysis.md).

### Changed

- **`make eval-val`** scores every model at **0.05**. `evaluation.val_score_threshold` stays the in-train monitor (often 0.3) and no longer changes the published val sweep.
- **Roadmap** — **v0.5.0** ships the Swin-T 1× Hub. The 3× stays untrained. v0.5.1 and v0.5.2 are unchanged.

## [0.4.5] - 2026-12-07

PKINet backbones on Oriented R-CNN. PKINet-v2-S 1× official Task 1 **76.71%** (AP75 51.88, COCO mAP 47.70), level with ResNet-50 1× **76.73%** (AP75 50.24). The 3× recipe is in the tree and has not been trained. The authors' published **80.46%** is their 36-epoch run.

### Added

- **PKINet-S and PKINet-v2-S** — FPN backbones with a local ImageNet file (`pretrained_backbone_path`). Recipes: [`dota_le90_1x_pkinet_v2_s.json`](../configs/oriented_rcnn/dota_le90_1x_pkinet_v2_s.json) (the **76.71%** run), [`dota_le90_3x_pkinet_v2_s.json`](../configs/oriented_rcnn/dota_le90_3x_pkinet_v2_s.json) (36 epochs, random rotate, batch 4 with 2 accumulated steps, AdamW 0.0001), and [`dota_le90_3x_pkinet_s.json`](../configs/oriented_rcnn/dota_le90_3x_pkinet_s.json). A full detector checkpoint skips the ImageNet file. LayerNorm joins BatchNorm and GroupNorm in the weight-decay norm group.
- **Lesson 112** — [`112_yolo_obb_ms_one_image.ipynb`](../tutorial/112_yolo_obb_ms_one_image.ipynb). When a helicopter body counts, and why the MS/MS Task 1 rank is a three-rate leaderboard protocol.

### Changed

- **Random rotate drops boxes that leave the tile** — after the canvas rotate (mosaic off), a box whose center is outside the canvas is removed, as MMRotate `PolyRandomRotate.filter_border` does. When no real box would remain, the tile is kept un-rotated. This changes training for every recipe with `enable_random_rotate` on tiles where mosaic is not applied. Published weights are unaffected until retrained.
- **GPU rotated IoU** — containment tests one edge at a time, and the chunk budget counts the cross products as well as the point delta. Budgeting only the delta ran out of memory on a 22 GiB GPU during ROI matching.

## [0.4.4] - 2026-12-03

YOLO-OBB multi-scale Hub. `yolo_obb_dota_le90_12x_ms` official Task 1 **79.90%** MS/MS. RTMDet-S MS Hub stays ahead at **80.13%**. YOLO-OBB ONNX pre-NMS export ships in the same release.

### Added

- **YOLO-OBB 12× MS Hub** — `yolo_obb_dota_le90_12x_ms`. Official Task 1 **79.90%** MS/MS (score 0.01, NMS 0.3, helicopter long side ≥ 24 px). Same weights: unmodified MS/MS **78.14%**, MS/SS **76.32%**, MS/SS with the helicopter cut **78.05%**. SS Hub `yolo_obb_dota_le90_12x` stays **77.80%**. Recipe: [`dota_le90_12x_s_coco_ms.json`](../configs/yolo_obb/dota_le90_12x_s_coco_ms.json). Report: [`docs/eval-reports/yolo_obb_dota_le90_12x_ms/`](eval-reports/yolo_obb_dota_le90_12x_ms/model_analysis.md).
- **YOLO-OBB ONNX** — `odet export onnx --mode yolo_obb_pre_nms`. C2f + DFL decode in the graph; rotated NMS stays in Python. Fixed H×W, batch 1, same pre-NMS tensors as RTMDet and FCOS.

### Changed

- **Roadmap** — **v0.4.4** ships the YOLO-OBB MS Hub (previously listed as not a package release).

## [0.4.3] - 2026-11-26

DOTA multi-scale RTMDet Hub. Live MS Task 1 submit. Top of the zoo under **MS/MS**: **`rotated_rtmdet_dota_le90_3x_ms`** official Task 1 **80.13%** (same weights MS/SS **78.92%**). SS Hub lines stay: YOLO-OBB **77.80%**, RTMDet-S **77.60%**.

### Added

- **Live MS Task 1** — `odet dota-submit --resize-rates 0.5,1.0,1.5` (also `odet preds` / `make dota-submit RESIZE_RATES=…`). Per-rate resize → windows (default overlap **500** in resized space) → map boxes back → one NMS. SS submit unchanged.
- **RTMDet-S 3× MS Hub** — `rotated_rtmdet_dota_le90_3x_ms`. Official Task 1 **80.13%** (MS/MS); same weights MS/SS **78.92%**. SS Hub `rotated_rtmdet_dota_le90_3x` stays **77.60%**. Recipe: [`dota_le90_3x_s_ms.json`](../configs/rotated_rtmdet/dota_le90_3x_s_ms.json). Report: [`docs/eval-reports/rotated_rtmdet_dota_le90_3x_ms/`](eval-reports/rotated_rtmdet_dota_le90_3x_ms/model_analysis.md).
- **YOLO-OBB 12× MS train recipe** — [`dota_le90_12x_s_coco_ms.json`](../configs/yolo_obb/dota_le90_12x_s_coco_ms.json) (MS train / SS val; no Hub slug yet).
- **`odet tile-dota --resize-rate`** — MMRotate-style MS tile roots (`--overlap 500`, rates **0.5 / 1.0 / 1.5**, `--clean-output` / shared `--output-dir` for train+val merge).

### Changed

- **Roadmap** — **v0.4.3** ships RTMDet MS (previously listed as optional after v0.4.2). Accuracy tier after Swin: **v0.6** RoI Transformer (R50), **v0.6.1** RoI Transformer + Swin-T, **v0.7** ReDet (ReResNet + ReFPN). **v1.1** Oriented DINO Hub bar is the leading accuracy-tier Hub line. See [`docs/roadmap.md`](roadmap.md).

## [0.4.2] - 2026-11-22

Native YOLO-OBB Hub. Top of the DOTA zoo: **`yolo_obb_dota_le90_12x`** official Task 1 **77.80%** (AP75 52.13, COCO mAP 49.32); COCO trunk **`yolo_obb_coco_300e`** (mAP 0.50:0.95 **0.41**).

### Added

- **YOLO-OBB Hub** — `yolo_obb_dota_le90_12x` (12× from COCO; mosaic on, late cosine, DFL 0.75, BCE + TAL; Task 1 **77.80%**, ahead of RTMDet-S **77.60%**) and `yolo_obb_coco_300e` (horizontal 300e trunk). Recipe: [`dota_le90_12x_s_coco.json`](../configs/yolo_obb/dota_le90_12x_s_coco.json). Report: [`docs/eval-reports/yolo_obb_dota_le90_12x/`](eval-reports/yolo_obb_dota_le90_12x/model_analysis.md).
- **`preprocessing.window_size`** — optional sliding-window slice `[H, W]` in source pixels for `fixed` / `crop` inference. The network still receives `target_size`. Each slice is bilinear-resized onto that canvas (per-axis scale is `target_size / window_size`). Null keeps the slice equal to `target_size` and does not resize crops. `pad` and `keep_ratio` ignore it.
- **YOLO-OBB COCO 300e S** — [`coco_300e_s.json`](../configs/yolo_obb/coco_300e_s.json). Ultralytics-style SGD on COCO: 300 epochs, batch 64, HSV only, linear LR `0.01 → 1e-4`, momentum `0.937` warmed from `0.8`, Nesterov, weight decay `5e-4` on conv weights, EMA mix `0.0001`, 300 detections per image. Replaces the earlier cosine batch-16 300e recipe and the 500e schedule.
- **`lr_scheduler_type: linear`** — epoch-wise linear decay to `learning_rate * lr_scheduler_linear_end_factor` (default `0.01`). Optional warmup still wraps it.
- **`training.nesterov`** — SGD Nesterov momentum (default `false`).
- **`evaluation.map_ap_interpolation`** — per-threshold AP integral when `map_iou_thresholds` is set. `"all_point"` (default, DOTA / OSSDD) is the VOC area under the precision-recall curve; `"coco101"` is pycocotools (101 recall points, 100 detections per image and class, classes without ground truth left out of the mean) and matches `COCOeval` `stats[0]`. The COCO recipe sets `coco101`.

### Changed

- **HSV jitter is a multiplicative gain** — `augmentation.hsv_h / hsv_s / hsv_v` now drive `RandomHSVGain`, the Ultralytics / MMYOLO `1 ± U(0, fraction)` gain per channel through a uint8 LUT. They were fed to the additive Albumentations `HueSaturationValue`, which at the documented defaults `0.7 / 0.4` shifted saturation by ±178 and value by ±102 of 255 and collapsed a COCO run to 17.6% at epoch 10. The COCO recipe returns to `0.015 / 0.7 / 0.4`.
- **Exact IoU for horizontal boxes in validation** — the GPU sampling IoU path (`val_exact_rotated_iou: false`) now computes closed-form axis-aligned IoU when every box angle is a multiple of 90°. The sampling grid under-read COCO mAP 0.50:0.95 by about 1.3 points at the high IoU thresholds. Rotated boxes are unchanged.

- **Mosaic box keep** — `preprocessing.mosaic_min_visibility` defaults to `0.2`. A box is dropped once more than 80% of its area is outside the crop (previously 50%). Scale and translate use the same fraction.
- Roadmap: **v0.4.3** and **v0.4.4** are dropped as releases. DOTA multi-scale training (the old tile set: patch 1024, overlap 500, resize rates 0.5 / 1.0 / 1.5) is optional, as are recipe improvements on the six current models (AP75 or a weak class on a held-out split at the operating resolution). Swin-T stays **v0.5–v0.5.2** on the shared FPN and stays off RTMDet and YOLO-OBB. **v1.1** is oriented DINO in this repo, after the stable API.
- **YOLO-OBB horizontal box loss** — `yolo_obb_force_horizontal` trains the decoded box with CIoU. Oriented runs stay on ProbIoU.
- **YOLO-OBB assignment and loss** — soft targets are per object and scaled by that object's best exact IoU. Box and DFL follow those weights, classification gain is 0.5, and the angle L1 turns off for square ground truth.
- **Albumentations is optional** (`oriented-det[albumentations]`). A normal install no longer pulls it in. The extra stays capped at the last MIT release (`albumentations<=2.0.8`). No Hub recipe sets `enable_albumentation`.

## [0.4.1] - 2026-10-10

Citation and discoverability. No model or API changes.

### Added

- **`CITATION.cff`** — Citation File Format for GitHub “Cite this repository” and Zenodo.
- Shared project one-liner: oriented and rotated object detection in aerial and satellite images (README, docs, PyPI description, keywords). Overview: [oriented detection in aerial and satellite images](https://deeplearning.earth/oriented-detection-in-satellite-images/).

### Changed

- Roadmap: native YOLO-OBB moves to **v0.4.2**; Rotated RTMDet multi-scale DOTA to **v0.4.3**.

## [0.4.0] - 2026-10-10

Rotated RTMDet. `rotated_rtmdet_dota_le90_3x` (CSPNeXt-S + PAFPN) is on the Hub at official Task 1 **77.60%**. Native YOLO-OBB later leads the zoo at **77.80%** (`yolo_obb_dota_le90_12x`, v0.4.2).

### Added

- **Rotated RTMDet** (`model_type: rotated_rtmdet`) — clean-room CSPNeXt backbone + CSPNeXt-PAFPN neck, SepBN head (shared convs, per-level BN), dynamic soft-label assigner, Quality Focal Loss + decoded rotated IoU box loss. Base fragments: [`rotated_rtmdet_cspnext_s.json`](../configs/_base_/models/rotated_rtmdet_cspnext_s.json) and [`rotated_rtmdet_cspnext_tiny.json`](../configs/_base_/models/rotated_rtmdet_cspnext_tiny.json) (tiny has no Hub weights).
- **RTMDet-S 3× Hub** — `rotated_rtmdet_dota_le90_3x`. Official Task 1 **77.60%** (AP75 52.01, COCO mAP 49.02; deploy **0.45**; leaky eval-val 82.75%). Recipe: [`dota_le90_3x_s.json`](../configs/rotated_rtmdet/dota_le90_3x_s.json) (36 epochs, AdamW, EMA, random rotate p=0.5 ±180°, mosaic off). Report: [`docs/eval-reports/rotated_rtmdet_dota_le90_3x/`](eval-reports/rotated_rtmdet_dota_le90_3x/model_analysis.md).
- **EMA** — `training.use_ema` / `ema_momentum` / `ema_gamma`. Validation and `best_mAP_*.pth` use the EMA weights; epoch checkpoints keep raw weights plus `ema_state_dict` for resume.
- **AdamW and weight-decay groups** — `training.optimizer: adamw` (`adamw_betas`), `weight_decay_norm_mult` / `weight_decay_bias_mult`. `max_grad_norm: null` disables clipping. Defaults (SGD, multipliers 1, clip 1.0) are unchanged.
- **`lr_scheduler_type: cosine_annealing_late`** — flat LR after warmup until `lr_scheduler_cosine_start_epoch`, then cosine to `lr_scheduler_cosine_eta_min`.
- **`preprocessing.random_rotate_rect_labels`** — tiles containing those classes rotate by 90° steps only (RTMDet uses `storage-tank` and `roundabout`).
- **Cached mosaic** (`preprocessing.enable_mosaic` and `mosaic_*` keys), off by default and off in every published recipe.
- `tools/bench_latency.py` — single-tile forward latency (backbone + head + decode + NMS) for several detectors on the same canvas and device.
- **OSSDD FCOS and Faster R-CNN 3×** — [`ossdd_le90_vh_3x.json`](../configs/rotated_fcos/ossdd_le90_vh_3x.json) and [`ossdd_le90_vh_3x.json`](../configs/rotated_faster_rcnn/ossdd_le90_vh_3x.json) inherit VH 1× finetunes of the DOTA 1× hubs (36 epochs, MultiStep milestones 24/33, 512 crop, batch 4).
- **OSSDD mAP** — `evaluation.map_iou_thresholds` averages the area under the precision-recall curve over rotated IoU 0.10 to 0.95 step 0.05. Set on the OSSDD recipes only. `best_metric` mAP uses that average. `iou_threshold` stays 0.5 for GT-cover and the precision-recall operating point.
- **RTMDet ONNX** — `odet export onnx --mode rotated_rtmdet_pre_nms`. CSPNeXt + SepBN head + box decode in the graph; rotated NMS stays in Python. Fixed H×W, batch 1, same pre-NMS tensors as FCOS.

### Changed

- **Evaluation split into `val_*` and `test_*`.** Periodic val and `make eval-val` use `val_score_threshold` (often 0.3). `test_map` and `make eval-test` use `test_score_threshold` (null → **0.05**). The 1× schedule sets `test_map: true` and `val_map_at_end: false`. DOTA and FAIR1M point `test_tiles_dir` at the val tiles (leaky). `dota-submit` still requires the unlabeled official test and does not read `test_tiles_dir`. Older keys (`train_val_score_threshold`, `preds_score_threshold`, `compute_map_final`, `compute_map_test`, …) remap on load. Published Hub sidecars in `pretrained/` use the new names.
- **`odet preds` / `make metrics` metrics margin** defaults to **0** (every GT and detection is scored). It no longer reads `production.ignore_margin_pixels`, tile overlap, or a margin stored in `predictions.json`. Pass `--metrics-margin-pixels` for a positive band. Deploy / `image_demo` still use `production.ignore_margin_pixels`.
- Tutorial notebooks write to **`work_dirs/`** in a checkout (was `tutorial_work/`). `ORIENTED_DET_TUTORIAL_WORK` and the Kaggle `/kaggle/working` default are unchanged.

ONNX export covers Rotated FCOS, Rotated RTMDet, Oriented R-CNN, and Rotated Faster R-CNN.

## [0.3.1] - 2026-09-21

Patch: Rotated RetinaNet Hub default is **OBB** (no suffix). Circum-HBB lives at `*_hbb`. Official Task 1 **71.72%** (1×) / **73.89%** (3×).

### Added

- **Rotated RetinaNet 1× OBB Hub** — `rotated_retinanet_dota_le90_1x` is now exact convex IoU assign (`use_hbb_for_matching: false`). Official Task 1 **71.72%** (AP75 43.46, COCO mAP 42.18; deploy **0.25**; leaky eval-val 71.12%; ahead of MMRotate OBB 68.42%). Recipe: [`dota_le90_1x.json`](../configs/rotated_retinanet/dota_le90_1x.json).
- **Rotated RetinaNet 3× OBB Hub** — `rotated_retinanet_dota_le90_3x` inherits 1× OBB (36 epochs). Official Task 1 **73.89%** (AP75 47.11, COCO mAP 44.63; deploy **0.25**; leaky eval-val 78.56%). Recipe: [`dota_le90_3x.json`](../configs/rotated_retinanet/dota_le90_3x.json).
- **HBB Hub slugs** — previous circum-HBB weights: `rotated_retinanet_dota_le90_1x_hbb` (**67.87%** Task 1) and `rotated_retinanet_dota_le90_3x_hbb` (**70.70%** Task 1).
- **`odet export`** — ONNX-only (`onnx`, `infer`, `demo`, `preds`). Same CLI as `python -m export`. TensorFlow / SavedModel stay removed.

### Changed

- Un-suffixed RetinaNet 1×/3× recipes are OBB; HBB is `dota_le90_*_hbb.json`. v0.3.0 `hf://rotated_retinanet_dota_le90_1x` (HBB) and `…_3x` (HBB) map to the `_hbb` slugs in 0.3.1. Old Hub filenames stay for 0.3.0 clients.
- RetinaNet OBB deploy floor is **0.25** (eval-val F1 0.30 − 0.05). HBB stays **0.35**.

### Fixed

- Deploy `generate_description.py` treats a DOTA class list as **v1 full** by set equality (Hub sidecars are alphabetical, not `DOTA_V1_CLASSES` order).
- RetinaNet convex-IoU hull padding no longer fills unused shoelace slots with an exterior dummy vertex (that clamped some IoUs to 1.0). Unused slots repeat the first hull vertex.

## [0.3.0] - 2026-09-19

Dataset release: native **HRSC2016**, **FAIR1M**, **SSDD**, and **HRSID** loaders; HRSC Hub 3× zoo; DOTA zoo refreshed to official Task 1 numbers (advertise / finetune from **1×**). Restores **ONNX-only** export (`python -m export`) after dropping the 0.2 TensorFlow stack.

### Added

- **HRSC2016** (`dataset.format: hrsc2016`) — official XML + ImageSets, single-class `ship`, le90 via the DOTA polygon path. Whole-image `keep_ratio` + pad-32. Optional `odet hrsc-to-dota`. Recipes: Oriented R-CNN / Faster R-CNN / FCOS 1× and 3× under `configs/*/hrsc2016_le90_*.json`. Hub 3× held-out ImageSets test: **`oriented_rcnn_hrsc2016_le90_3x`** 90.41%, **`rotated_faster_rcnn_hrsc2016_le90_3x`** 88.77%, **`rotated_fcos_hrsc2016_le90_3x`** 88.34%. FCOS HRSC 1×/3× and two-stage 3× use random rotate p=0.5 **±20°**.
- **FAIR1M** (`dataset.format: fair1m`) — 37-class XML loader, official + Kaggle layouts, `odet fair1m-to-dota` then tile 1024/200. 1× recipes finetune the matching **DOTA 1× Hub** checkpoint (37-way classifier re-init; **no FAIR1M zoo**). Local Faster R-CNN 1× tiled-val mAP50 **36.70%**. Tutorial: [`tutorial/109_fair1m_finetune.ipynb`](../tutorial/109_fair1m_finetune.ipynb). See [data.md](user-guide/data.md#fair1m).
- **SSDD** (`dataset.format: ssdd`) — SAR ship chips, official last-digit train/test, VOC XML / COCO / DOTA, keep-ratio **608**. 1× Faster R-CNN finetunes `hf://rotated_faster_rcnn_dota_le90_1x` (**no SSDD zoo**). Local held-out test mAP50 **90.34%**. Optional `odet ssdd-to-dota`. Tutorial: [`tutorial/110_sar_ssdd_hrsid.ipynb`](../tutorial/110_sar_ssdd_hrsid.ipynb).
- **HRSID** (`dataset.format: hrsid`) — COCO polygons → le90 rbox (n-gons via min-area rect), official train/test (no val), keep-ratio **800**. 1× recipes finetune matching DOTA 1× Hub (**no HRSID zoo**). Local Faster R-CNN 1× held-out test mAP50 **78.55%** (Wei HBB AP50 **>84.7%**, not a drop-in match). Generic `odet coco-to-dota`.
- **DOTA Hub (official v1.0 Task 1)** — advertised / finetune init is **1×**. 3× stays on Hub for AP75. Deploy `production.score_threshold` is eval-val global F1 − **0.05**. Reports under [`docs/eval-reports/`](eval-reports/).
  - **`oriented_rcnn_dota_le90_1x`** 76.73% (AP75 50.24, COCO mAP 46.59; deploy **0.55**; leaky eval-val 77.66%)
  - **`oriented_rcnn_dota_le90_3x`** 74.88% (AP75 51.23, COCO mAP 46.91; deploy **0.55**; leaky eval-val 82.92%) — September retrain with the diagonal-flip θ fix
  - **`rotated_faster_rcnn_dota_le90_1x`** 74.42% (AP75 41.90, COCO mAP 42.74; deploy **0.6**; leaky eval-val 77.55%)
  - **`rotated_faster_rcnn_dota_le90_3x`** 74.48% (AP75 45.39, COCO mAP 43.94; deploy **0.6**; leaky eval-val 83.46%)
  - **`rotated_fcos_dota_le90_1x`** 73.07% (AP75 40.40, COCO mAP 41.56; deploy **0.2**; leaky eval-val 75.13%)
  - **`rotated_fcos_dota_le90_3x`** 72.91% (AP75 45.39, COCO mAP 44.18; deploy **0.2**; leaky eval-val 82.32%)
  - **`rotated_retinanet_dota_le90_1x`** 67.87% circum-HBB (AP75 40.08, COCO mAP 38.91; deploy **0.35**; leaky eval-val 68.20%; ahead of MMRotate HBB 64.55%)
  - **`rotated_retinanet_dota_le90_3x`** 70.70% circum-HBB (AP75 43.34, COCO mAP 41.59; deploy **0.35**; leaky eval-val 76.51%)
- **DOTA Task 1 submit** — `odet dota-submit` / `make dota-submit` writes `Task1_*.txt` + zip from unlabeled official test (`--checkpoint hf://<slug>`, `--experiment-dir`, or `--from-json`). Inference NMS is **0.1**. Test labels stay private; upload to the [DOTA v1.0 Task 1 server](https://captain-whu.github.io/DOTA/evaluation.html).
- **`resize_mode: keep_ratio`** — MMRotate-style long-edge scale without square pad; then `pad_size_divisor` (bottom-right). HRSC Oriented R-CNN / Faster R-CNN / FCOS 1×/3× use this canvas.
- **Random rotate** (train only) — `preprocessing.enable_random_rotate` / `random_rotate_prob` / `random_rotate_angle_range`. MMRotate `PolyRandomRotate` after flips. RetinaNet 1× RR ablation: [`dota_le90_1x_rr.json`](../configs/rotated_retinanet/dota_le90_1x_rr.json) (p=0.5 **±180°**; not Hub).
- **`training.lr_scheduler_gamma`** accepts a number or a list (one factor per milestone).
- **`evaluation.train_val_score_threshold: 0.3`** on all leaf recipes (in-train mAP / `best_mAP`; dataclass/schema default). `preds_score_threshold` / `production.score_threshold` unchanged.
- **`dataset.drop_easy_empty_tiles`** and **`dataset.class_tile_oversample_classes`** for train-tile sampling.
- **Class-agnostic final NMS** on FCOS / RetinaNet via `model.nms_class_agnostic` / `production.nms_class_agnostic` (default `false`). DOTA / HRSC recipes stay class-aware.
- **`model.anchor_angles`** (degrees) for Rotated RetinaNet; Hub 1×/3× stay `[0]`.
- **Rotated RetinaNet 1× OBB** — [`dota_le90_1x_obb.json`](../configs/rotated_retinanet/dota_le90_1x_obb.json) sets `use_hbb_for_matching: false` (not Hub).
- **ONNX export restored** (`export/`, `python -m export` / `make export-onnx`) — pre-NMS ONNX plus Python preprocess / rotated NMS for **Rotated FCOS**, **Oriented R-CNN**, and **Rotated Faster R-CNN**. Supported canvas is **fixed H×W** (DOTA **1024** tiles). Consumers need only numpy, Pillow, and ONNX Runtime (no PyTorch, no oriented-det). Producer extra: `uv pip install -e ".[export]"`. Not an `odet` subcommand. **Out of this graph:** `keep_ratio` (HRSC / SSDD / HRSID), sliding-window tiling, RetinaNet detect (heads-only subgraph only). TensorFlow / SavedModel / TFLite are not brought back.

### Changed

- **`evaluation.train_val_score_threshold`** renames the former `evaluation.score_threshold`. Legacy `score_threshold` still loads with a deprecation warning. In-train mAP uses **`evaluation` only** (`production.score_threshold` stays deploy / `image_demo`). `make eval-val` / `odet preds` use CLI → `evaluation.preds_score_threshold` → **0.05**.
- DOTA / HRSC recipes and Hub sidecars set **`production.final_nms_iou_threshold: 0.1`** (was 0.3 / 0.5 on some sidecars) so deploy / `image_demo` match train val and eval-val NMS. Weights are unchanged. HRSC two-stage `max_detections_per_image` is **2000**.
- Deploy floors are eval-val global F1 − **0.05**: DOTA Oriented R-CNN **0.55**, Faster R-CNN **0.6**, RetinaNet **0.35**, FCOS **0.2**; HRSC Oriented R-CNN / Faster R-CNN **0.85**, FCOS **0.2**. 3× inherits the 1× floor. `make eval-val` still uses **0.05**.
- **DOTA 3× recipes** are 1× + 36 epochs (milestones `[24, 33]`) only. **Finetune from 1×**, not 3× — 3× leaky eval-val is train+val tile memorization; official AP50 is a wash or a drop; AP75 is the 3× gain.
- **Rotated RetinaNet DOTA Hub** pins `use_hbb_for_matching: true` (circum-HBB). `_base_/models/rotated_retinanet_r50.json` remains `false` (MMRotate OBB default). MaxIoU concatenates P3–P7 then splits by level; assignment is RetinaNet-only (`retinanet_assign.py`).
- Manifest **`eval_map50`** is leaky eval-val for DOTA Task 1 slugs; official scores live in **`eval_task1_map50`**. **`make eval-val` is leaky on DOTA** and **held-out on HRSC / FAIR1M / SSDD / HRSID**. Canonical table: [Train / eval splits](user-guide/data.md#train--eval-splits).
- DOTA FCOS / RetinaNet 1× inherit [`dota_le90.json`](../configs/_base_/datasets/dota_le90.json) mean/std (were ImageNet). FCOS DOTA **`dota_le90_3x.json`** is the decoded rIoU 3× recipe (was `dota_le90_3x_riou.json`).
- **Sliding-window last tiles flush to the image edge** (`tile_dota.py` parity). Per-window centroid margin default is **0**. Micro-batch default is **8** (GPU) / **4** (CPU); unset `ORIENTED_DET_WINDOW_BATCH_SIZE` no longer VRAM-probes. Set `auto` to restore probing.
- **`odet tile-dota`** reads JPEG/TIFF/BMP as well as PNG (`--output-format auto`). **`odet fair1m-to-dota`** default `--image-format original` copies JPEG/PNG.
- Minimum PyTorch 2.4 / torchvision 0.19; NumPy 2 is supported. Docs, convert-tool examples, Gradio viewer default, and published Hub sidecar `source_code_root` use `/path/to/data` and `/path/to/oriented-det`.
- **`loss.focal_weighted`** scales FCOS / RetinaNet sigmoid focal per class. ROI box-reg aux keys rename to `roi_box_reg_aux_weight` + `roi_box_reg_aux_loss_type`. **`training.lr_scheduler_cosine_t_max`** remaps to **`lr_scheduler_cosine_epochs`**. Old keys still load with a deprecation warning.
- **`make wizard` / `--wizard`** FCOS FPN nudges are class-agnostic (pooled GT width vs finest stride). HRSC `keep_ratio` / `pad` eval uses the same whole-image scale as training. `make eval-val` takes `EXPERIMENT=`, not `CONFIG=`.

### Fixed

- **Diagonal flip angle** — MMRotate `RRandomFlip(direction='diagonal')` mirrors box centers and **keeps θ**. We incorrectly applied `π − θ`.
- **`keep_ratio` + `pad_size_divisor` 32** no longer crashes on P6 (odd feature-map `max_pool`); stride derivation falls back to `[4, 8, 16, 32, 64]`. Collate bottom-right pads a batch to a shared H×W.
- **Rotated RetinaNet `proj_xy`** — encode/decode dx/dy in the anchor local frame (no-op for Hub `θ = 0` priors).
- **`odet preds --checkpoint hf://<slug>`** uses the pretrained sidecar (no longer the latest `runs/` JSON). **`dota-submit` after Hub inference** includes `output_dir` / `predictions_json` in metadata.
- **SSDD dump discovery** no longer treats `HRSID_JPG` as SSDD. `python -m oriented_det.cli` works via `__main__.py`. FAIR1M large rasters set `Image.MAX_IMAGE_PIXELS = None`.

### Removed

- TensorFlow / SavedModel / TFLite export, and `odet export-*`. ONNX is `python -m export` with `oriented-det[export]`.
- Hub slugs **`rotated_faster_rcnn_dota_le90_3x_ce`** and **`rotated_fcos_dota_le90_3x_kfiou_aux`** (eval reports stay under [`docs/eval-reports/`](eval-reports/)).
- Rotated RetinaNet 1× oriented-priors ablation (`dota_le90_1x_oriented_anchors.json`). Hub stays `θ = 0`.
- HRSC2016 **6×** recipes. 3× ±20° is the long schedule.
- Notebook geometric transform classes (`Rotate`, `HorizontalFlip`, …). Image+box augs are `apply_random_train_flips` / `apply_random_train_rotate` and `apply_flip_to_*` / `apply_rotate_to_*`.

## [0.2.0] - 2026-08-25

### Added

- **Rotated FCOS** (`model_type: rotated_fcos`) — anchor-free single-stage detector: DistanceAnglePointCoder, center-in-OBB assigner, centerness, and L1 / KFIoU / decoded rIoU box regression. Recipes under [`configs/rotated_fcos/`](../configs/rotated_fcos/).
- Differentiable polygon IoU (`oriented_det.ops.diff_iou_rotated`) for FCOS **`box_reg_loss_type: riou`** (`1 - IoU`). Distinct from sampling `pairwise_rotated_iou`. Recipes [`dota_le90_1x_riou.json`](../configs/rotated_fcos/dota_le90_1x_riou.json) / [`dota_le90_3x.json`](../configs/rotated_fcos/dota_le90_3x.json) (lr 2.5e-3).
- Hub slug **`rotated_fcos_dota_le90_3x`** (81.58% eval-val mAP50) — Rotated FCOS 3× decoded rIoU; report [`docs/eval-reports/rotated_fcos_dota_le90_3x/`](eval-reports/rotated_fcos_dota_le90_3x/model_analysis.md).
- Hub slug **`rotated_fcos_dota_le90_3x_kfiou_aux`** (77.18% eval-val mAP50) — Rotated FCOS 3× L1 + KFIoU aux; report [`docs/eval-reports/rotated_fcos_dota_le90_3x_kfiou_aux/`](eval-reports/rotated_fcos_dota_le90_3x_kfiou_aux/model_analysis.md).
- TF/ONNX export mode **`rotated_fcos_pre_nms`** — Rotated FCOS decode + pad uses the same Keras detect bundle as two-stage models.

### Removed

- FCOS 1× ProbIoU-aux recipe (`dota_le90_1x_probiou_aux.json`). Train-time mAP50 66.8% vs 76.5% for 1× KFIoU aux on the same protocol.

## [0.1.1] - 2026-07-11

### Added

- **ProbIoU ROI regression** for Rotated Faster R-CNN (`roi_box_reg_main_loss_type: probiou` + Smooth L1 aux).
- Hub slugs **`rotated_faster_rcnn_dota_le90_3x`** (83.42% eval-val mAP50) and **`rotated_faster_rcnn_dota_le90_1x`** (77.57% eval-val mAP50).
- `dataset.train_includes_val` config flag (Airbus Playground: train on all folds; val fold for monitoring only).
- Source provenance metadata in training runs (`git_commit`, package version, config hash).
- Eval reports under `docs/eval-reports/`; `make eval-val` full-tile protocol documented.

### Changed (MMRotate parity)

- ROI regression loss: encoded-space Smooth L1 on all 5 channels (MMRotate), replacing radian periodic angle loss that under-weighted angle gradients vs MMRotate.
- Oriented R-CNN: MMDet `avg_factor` for midpoint RPN and oriented ROI losses; training RPN proposals no longer score-filtered; ROI matching defaults to rotated IoU (`roi_use_hbb_for_matching: false`); oriented RoIAlign uses first 4 FPN levels only.
- Rotated RetinaNet: separate cls/reg 4-conv towers with 3×3 prediction heads; P6/P7 via `LastLevelP6P7` on C5; rotated IoU assignment; encoded L1 reg loss with `avg_factor` normalization.

### Breaking

- **RetinaNet checkpoints** from before this release are incompatible (`head.convs` / 1×1 heads / `extra_fpn_conv` removed). Re-train or use Hub weights published after this change.

## [0.1.0] - 2026-05-27

### Added

- Core geometry (Polygon, QBox, RBox) and transforms
- Rotated IoU, NMS, and optional GPU kernels
- DOTA loader, tiling, augmentations, oriented mAP
- Airbus Playground CSV dataset support
- Oriented R-CNN, Rotated Faster R-CNN, Rotated RetinaNet
- JSON config training via `odet train`
- Pretrained weights on Hugging Face Hub (`dl4eo/oriented-det-pretrained`), including Oriented R-CNN 1× DOTA le90 (`74.79%` eval-val mAP50) and Oriented R-CNN 3× DOTA le90 (`79.40%` eval-val mAP50)
- MkDocs user guide and API reference

### Notes

- Public home: https://github.com/DL4EO/oriented-det
