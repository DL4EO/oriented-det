# Configuration reference

Training and checkpoint inference are driven by **JSON experiment configs** loaded by `TrainingExperimentConfig` (`oriented_det/train/config.py`) and `tools/train.py`. Machine-readable field definitions: `configs/config.schema.json`.

## Overview

| Mechanism | Module | Role |
|-----------|--------|------|
| JSON files + `_base_` | `oriented_det/utils/config.py` — `load_config()` | MMRotate-style inheritance, merge, path resolution |
| Strict dataclasses | `oriented_det/train/config.py` | Unknown keys raise `ValueError` |
| Saved runs | `runs/<model_type>/<timestamp>/config.json` | Written at train start; used by eval/inference tools |

Saved `config.json` writes the `model` keys that `model_type` reads (`MODEL_SAVE_KEYS_BY_TYPE` in `oriented_det/train/config.py`). A YOLO-OBB run keeps `yolo_obb_*` and the shared backbone/NMS fields, and omits FCOS, RTMDet, anchor, and ROI/RPN knobs. A key stays when that detector reads it, including when the value matches today's default. Load still accepts every `ModelConfig` field, so older verbose run configs open unchanged. Hand-written recipes are unchanged.

### Inheritance (`_base_`)

Child configs list one or more base paths (relative to the child file):

```json
{
  "_base_": [
    "../_base_/models/oriented_rcnn_r50.json",
    "../_base_/schedules/1x.json"
  ],
  "training": { "learning_rate": 0.002 }
}
```

Bases are loaded recursively and merged in order; the child overrides earlier values.

### Muted keys (`_muted_*`)

Keys prefixed with `_muted_` are stripped before validation so you can keep alternate values in the same file without affecting behavior:

```json
{
  "training": {
    "learning_rate": 0.002,
    "_muted_learning_rate": 0.005
  }
}
```

### CLI overrides (`tools/train.py`)

| Flag | Effect |
|------|--------|
| `--config` | Required path to JSON |
| `--batch-size` | Overrides `data_loader.batch_size` |
| `--use-amp` / `--no-amp` | Overrides `training.use_amp` |
| `--debug` | Extra logging, TensorBoard diagnostics, per-class mAP breakdown |
| `--wizard` | Data/config diagnostics before training |
| `--local-rank` | Set by `torchrun` for DDP |

Distributed training: use `tools/train_multi_gpu.py` with `torchrun`.

## `model_type`

Must be one of the values accepted by `tools/train.py` (also sets `runs/<model_type>/`):

| Value | Detector | Notes |
|-------|----------|--------|
| `oriented_rcnn` | `OrientedRCNN` | Horizontal RPN + midpoint-offset proposals + oriented ROI |
| `rotated_faster_rcnn` | `RotatedFasterRCNN` | Oriented RPN + oriented ROI (MMRotate-style) |
| `rotated_retinanet` | `RotatedRetinaNet` | One-stage; focal head; no RPN/ROI |
| `rotated_fcos` | `RotatedFCOS` | Anchor-free one-stage; centerness; no anchors/RPN/ROI |
| `rotated_rtmdet` | `RotatedRTMDet` | CSPNeXt + PAFPN one-stage; SepBN head, dynamic soft-label assigner; `rtmdet_*` head knobs |
| `yolo_obb` | `YoloOBB` | C2f CSP + PAFPN one-stage; DFL box head, task-aligned assigner; `yolo_obb_*` knobs; Hub `yolo_obb_dota_le90_12x` (**77.80%** SS Task 1), `yolo_obb_dota_le90_12x_ms` (**79.90%** MS/MS) |

Base model fragments: `configs/_base_/models/oriented_rcnn_r50.json`, `rotated_faster_rcnn_r50.json`, `rotated_retinanet_r50.json`, `rotated_fcos_r50.json`, `rotated_rtmdet_cspnext_s.json` (`rotated_rtmdet_cspnext_tiny.json` has no Hub weights), `yolo_obb_s.json` / `yolo_obb_n.json`.

## Top-level sections

| Section | Purpose |
|---------|---------|
| `model_type` | Which detector `train.py` builds |
| `dataset` | Paths, format, tiling overlap, difficult GT, caps, hard-tile oversampling |
| `preprocessing` | Resize, normalize (MMDet-style RGB mean/std on [0,1]), pad, train flips, optional random rotate |
| `data_loader` | `batch_size`, `num_workers`, `shuffle`, `pin_memory` |
| `model` | Backbone, FPN, anchors, RPN/ROI/NMS, inference thresholds |
| `training` | Epochs, LR, schedulers, AMP, grad accum, freeze phases, early stopping |
| `loss` | ROI loss recipe + class weights (two-stage); RetinaNet / FCOS use focal from `loss` / `model` |
| `evaluation` | Score/IoU thresholds, mAP during training |
| `production` | Deploy/inference overrides (see below) |
| `checkpoint` | Resume, discover prior run, best-metric selection |
| `tensorboard` | Debug anchor/proposal images, viz score floor |
| `enable_albumentation` | Toggle the optional Albumentations extra (`oriented-det[albumentations]`). Default false; no Hub recipe sets it |
| `enable_profiling` | Training step profiler |
| `augmentation` | Albumentations limits/probabilities when enabled |

Saved-only metadata (optional in hand-written configs): `class_map`, `class_names`, `num_classes`, `experiment_timestamp`.

## Section reference

Full key lists, types, and defaults: **`configs/config.schema.json`**. Below: behavior that is easy to misconfigure.

### `dataset`

| Key | Default | Notes |
|-----|---------|--------|
| `format` | `dota` | `dota` → `train_tiles_dir` / `val_tiles_dir`; `airbus_playground` → `annotations_file` + `split_file`; `hrsc2016` → official `FullDataSet` + `ImageSets` under `data_root`; `fair1m` → official / Kaggle FAIR1M under `data_root` (tiled recipes use `dota` after convert); `ssdd` → official last-digit train/test; `hrsid` → COCO train2017/test2017; `yolo_obb` → `images/<split>` + `labels/<split>` + `classes.txt`; `coco` → official COCO 2017 `train2017`/`val2017` plus `annotations/instances_*2017.json` (bbox as horizontal le90) |
| `train_split` / `val_split` | null | Native split names for the train/val roles. HRSC null → `trainval` / `test`; FAIR1M / YOLO-OBB null → `train` / `val`; SSDD/HRSID null → `train` / `test`; COCO null → `train2017` / `val2017` |
| `same_folder` | `false` | If true, images and `.txt` labels live directly under tile dirs |
| `overlap` | `16` | Tile overlap (px, even); `0` = none. Does not set the deploy edge margin |
| `difficult_strategy` | `drop` | `drop` \| `ignore` \| `keep` for DOTA difficult flag |
| `difficult_tags` | null | Airbus: exact tags (e.g. `["Partially Hidden"]`) → `difficult=1` and strip from class name at load/generation |
| `filter_empty_gt` | `false` | Drop samples with no GT after difficult/class filters (DOTA tiles and HRSC2016 images; MMRotate parity). Don't-care-only / lookalike-only tiles are kept when those boxes remain |
| `max_train_samples` / `max_val_samples` | null | Cap dataset size; use `max_samples_shuffle_seed` for spread sampling |
| `tile_metrics_csv` | null | From `save_predictions --save-tile-metrics-csv`; enables hard-tile oversampling |
| `hard_tile_metric_column` / `hard_tile_threshold` / `hard_tile_oversample_factor` | `f1` / `0.8` / `2.0` | Tiles with metric strictly below the threshold are oversampled |
| `class_tile_oversample_classes` | null | Train-tile oversampling by GT class presence (no CSV). Tiles with at least `class_tile_oversample_min_count` remaining GT boxes whose `class_name` is in this list are upweighted. `null` or `[]` disables. Case-sensitive exact match (same as `class_map` / `map_labels`). Lookalike routing labels are never a match. Unknown names are warned once and ignored |
| `class_tile_oversample_factor` | `1.0` | Weight multiplier for class-matched train tiles (`1.0` = no extra weight). When hard-tile CSV is also set: `final_weight = hard_weight * class_weight` |
| `class_tile_oversample_min_count` | `1` | Minimum target-class GT boxes (after loader ignore/difficult/lookalike filtering) for a tile to match |
| `drop_easy_empty_tiles` | `false` | Requires `tile_metrics_csv`. Drops train tiles with `tp=fp=fn=0` (no GT, no preds) before `max_train_samples` and oversampling. Empty tiles with FPs stay and can be oversampled. Keep `filter_empty_gt: false` so those hard empties remain in the loader |
| `annotations_file` / `split_file` | null | Required for `format: airbus_playground` |
| `val_split_id` / `train_includes_val` | `0` / `false` | Airbus fold CSVs |
| `ignore_labels` / `map_labels` / `lookalike_labels` | null | Drop / rename / hard-negative aliases (see [Data Loading](data.md)) |

Class-tile oversampling is off unless `class_tile_oversample_classes` is a non-empty list and `class_tile_oversample_factor` is not `1.0`. It shares the hard-tile sampler (no second sampler):

```json
"class_tile_oversample_classes": ["class-a", "class-b"],
"class_tile_oversample_factor": 3.0,
"class_tile_oversample_min_count": 1
```

### `model` (by detector)

**Shared:** `backbone`, `pretrained_backbone`, `pretrained_backbone_path` (local ImageNet file for `pkinet_s` and `pkinet_v2_s`; `swin_t` and `swin_s` download torchvision ImageNet-1K and leave the path unset), `frozen_stages` / `trainable_layers`, `fpn_*`, `anchor_scales`, `anchor_ratios`, `target_means` / `target_stds`, `inference_pre_nms_score_threshold`, `final_nms_*`, `max_detections_per_image`, `use_hbb_for_matching`.

| Key | Oriented R-CNN | Rotated Faster R-CNN | RetinaNet |
|-----|----------------|----------------------|-----------|
| `roi_proj_xy` | Yes (MMRotate parity) | Yes (no-op for horizontal RoIs) | Encode/decode always `proj_xy=True` (MMRotate; no-op at θ=0) |
| `anchor_angles` | — | — | Degrees; `null` → `[0]`. No Hub recipe other than `[0]` |
| `roi_proj_xy` | Yes (MMRotate parity) | Yes (no-op for horizontal RoIs) | Encode/decode always `proj_xy=True` (MMRotate; no-op at θ=0) |
| `anchor_angles` | — | — | Degrees; `null` → `[0]`. No Hub recipe other than `[0]` |
| `rpn_min_size` | — | Yes | Reuses `rpn_*` for **anchor assign** thresholds (pos/neg IoU, batch size); not an RPN head |
| `add_gt_as_proposals` | Yes | Yes | N/A |
| RPN IoU thresholds | Midpoint-offset RPN defaults | Standard oriented RPN | See `rpn_positive_iou_threshold`, `rpn_negative_iou_threshold`, … |
| `roi_focal_*`, `roi_norm_factor`, `roi_edge_swap` | ROI head | ROI head | Reused for **RetinaNet focal cls** (`loss.loss_type: focal` wires these in `train.py`) |

**RetinaNet note:** There is no RPN or ROI module. `tools/train.py` maps `model.rpn_*` to oriented-anchor matching and `model.roi_*` / `loss.focal_*` to the classification head. Final NMS is class-aware by default; set `model.nms_class_agnostic: true` (and `production.nms_class_agnostic` if deploy should match) to suppress overlapping lookalike classes (car/truck). See [configs/rotated_retinanet/README.md](https://github.com/DL4EO/oriented-det/blob/main/configs/rotated_retinanet/README.md).

**FCOS note:** Anchor-free; ignore `anchor_*` / RPN / ROI keys. Box regression is `model.box_reg_loss_type` (`l1`, `kfiou`, `riou`) plus optional `aux_loss_type` / `aux_loss_weight`. Head knobs are `fcos_*`. Final NMS is class-aware by default; set `model.nms_class_agnostic: true` (and `production.nms_class_agnostic` if deploy should match) to suppress overlapping lookalike classes (car/truck). See [configs/rotated_fcos/README.md](https://github.com/DL4EO/oriented-det/blob/main/configs/rotated_fcos/README.md).

`roi_box_reg_angle_weight` scales the angle (5th encoded dim) SmoothL1 term in ROI box regression (two-stage models only). Optional `roi_box_reg_angle_schedule_epochs` / `roi_box_reg_angle_schedule_values` piecewise-schedule that weight by 0-based epoch (`values` length = `len(epochs) + 1`; when either field is null, `roi_box_reg_angle_weight` stays constant). The engine calls `set_roi_box_reg_angle_weight_for_epoch(epoch)` each epoch.

`roi_box_reg_aux_weight` > 0 enables an auxiliary box-reg term that is **not** the primary loss. Set **`roi_box_reg_aux_loss_type`** (`probiou` / `riou` / `kfiou` when main is `smooth_l1`; `smooth_l1` when main is decoded). Optional `roi_box_reg_aux_schedule_epochs` / `roi_box_reg_aux_schedule_values` piecewise-schedule that weight by 0-based epoch. Use `roi_box_reg_kfiou_fun` / `roi_box_reg_probiou_mode` for the decoded metric, whichever side it is on.

For **ProbIoU (or rIoU/KFIoU) as primary** ROI loss on Rotated Faster R-CNN, set `roi_box_reg_main_loss_type` and add encoded Smooth L1 aux with `roi_box_reg_aux_weight` / `roi_box_reg_aux_loss_type: smooth_l1`. Control Smooth L1 scale with `roi_box_reg_norm` (`sampled_all` = MMRotate, `positives_only` = mean over positives). Recipe: [`configs/rotated_faster_rcnn/dota_le90_1x.json`](../../configs/rotated_faster_rcnn/dota_le90_1x.json). Legacy keys `roi_box_reg_iou_weight` / `roi_box_reg_smooth_l1_aux_weight` still load with a deprecation warning.
For **ProbIoU (or rIoU/KFIoU) as primary** ROI loss on Rotated Faster R-CNN, set `roi_box_reg_main_loss_type` and add encoded Smooth L1 aux with `roi_box_reg_aux_weight` / `roi_box_reg_aux_loss_type: smooth_l1`. Control Smooth L1 scale with `roi_box_reg_norm` (`sampled_all` = MMRotate, `positives_only` = mean over positives). Recipe: [`configs/rotated_faster_rcnn/dota_le90_1x.json`](../../configs/rotated_faster_rcnn/dota_le90_1x.json). Legacy keys `roi_box_reg_iou_weight` / `roi_box_reg_smooth_l1_aux_weight` still load with a deprecation warning.

### `training`

- **`lr_scheduler_type`**: `multistep`/`step`, `reduce_on_plateau`, `one_cycle`, `cosine_annealing`, `cosine_annealing_with_tail`, `linear` — see `configs/_base_/schedules/README.md` and [Training — Learning rate scheduling](training.md#learning-rate-scheduling). **`lr_scheduler_gamma`** is a number (same factor every drop) or a list (one factor per milestone). Cosine phase length is **`lr_scheduler_cosine_epochs`** (legacy `lr_scheduler_cosine_t_max` remaps). Linear decay uses **`lr_scheduler_linear_end_factor`** (default `0.01`). **`nesterov`** is SGD-only (default `false`).
- **`freeze_backbone_epochs` / `freeze_rpn_epochs`**: Freeze modules for early epochs (ROI still trains).
- **`early_stop_*`**: Optional stop when metric plateaus.

### `loss`

| `loss_type` | Behavior |
|-------------|----------|
| `cross_entropy` | Plain ROI CE (two-stage) |
| `class_weighted` | CE + dataset-derived weights (two-stage; default) |
| `focal` | Unweighted focal (ROI, or FCOS/RetinaNet sigmoid focal) |
| `focal_weighted` | Same focal plus dataset-derived class weights. Two-stage ROI heads use the full `[C+1]` tensor; FCOS/RetinaNet scale each sigmoid-focal class column (positives and negatives). `background_weight` is ignored on one-stage one-hot focal (no background class). |
| `none` | Legacy: falls back to `model.roi_loss_type` |

`class_weight_method`, `class_weight_beta`, `class_weight_overrides`, and optional `class_weight_schedule_type` (`linear_ramp`) are shared. Recipes keep their default `loss_type` (FCOS/RetinaNet stay `focal` unless you set `focal_weighted`).

### `evaluation` vs `production`

| Context | Score threshold | IoU for mAP | Final detection NMS |
|---------|-----------------|-------------|---------------------|
| Periodic val, `val_map_at_end` | `evaluation.val_score_threshold` (`production` does **not** override) | `evaluation.iou_threshold`, or the mean over `evaluation.map_iou_thresholds` when that list is set | **`model.final_nms_iou_threshold`** during training (recipes: **0.1**) |
| `make eval-val` | **0.05** for every model | Same IoU list | **`evaluation.final_nms_iou_threshold`** when set |
| `test_map`, `make eval-test`, `dota-submit` | **`evaluation.test_score_threshold`** when set, else **0.05** | Same IoU list. `test_exact_rotated_iou` when set, else the val backend | Training `test_map` uses **`model.final_nms_iou_threshold`**. Offline preds use **`evaluation.final_nms_iou_threshold`** when set |
| Deploy / `image_demo` | `production.score_threshold` else `evaluation.val_score_threshold` | n/a | **`production.final_nms_iou_threshold`** (recipes: **0.1**) via `apply_inference_config_to_model` |

**`evaluation.val_score_threshold` vs `evaluation.test_score_threshold`:**

| Field | Who uses it | Typical value | Purpose |
|-------|-------------|---------------|---------|
| `evaluation.val_score_threshold` | Periodic val, `best_mAP`, `val_map_at_end` | Often **0.3** | Fast monitor and checkpoint picking. Raise it to make periodic val faster. `make eval-val` does not use it. Legacy aliases: `score_threshold`, `train_val_score_threshold`. |
| `evaluation.test_score_threshold` | `test_map`, `make eval-test`, `dota-submit` | Usually **null → 0.05** | Published floor. The val floor cannot raise this number. Legacy alias: `preds_score_threshold`. |

CLI `--score-threshold` overrides the split being scored. Deploy still uses `production.score_threshold`. `dota-submit` scores unlabeled official test images (`--test-dir`), not `dataset.test_tiles_dir` (DOTA points that at the leaky val tiles).

DOTA 1× recipes set `production.score_threshold` to the eval-val global F1 threshold minus **0.05** (Oriented R-CNN **0.55**, Faster R-CNN **0.6**, RetinaNet OBB **0.25** / HBB **0.35**, FCOS **0.2**). 3× inherits those floors. HRSC 1× recipes use the same rule (Oriented R-CNN / Faster R-CNN **0.85**, FCOS **0.2**). On DOTA, that F1 sweep is leaky eval-val; the real test is Task 1. On HRSC, eval-val is held-out ImageSets test.

`production.overlap_pixels` (default 200 when null) and `ignore_margin_pixels` (default **0**) control native sliding-window overlap and the optional **full-image** deploy edge filter for `fixed`/`crop` in `oriented_det.runtime.inference` (`odet preds`, `save_predictions`, deploy). Last tiles flush to the image edge (same as `tile_dota.py`). Per-window stitch margin default is **0** (keep overlap copies, then NMS); pass `--window-margin-pixels` to drop the overlap band. `resize_mode: pad` / `keep_ratio` do not native-tile; they use the training whole-image scale path (`keep_ratio` then `pad_size_divisor`). Optional `preprocessing.window_size` is a source-pixel crop for `fixed` and `crop`. The network still receives `target_size`. Training randomly crops that window and bilinear-resizes it onto `target_size` (validation center-crops). A box whose center falls outside the window is dropped. Inference slides the same window. Per-axis scale is `target_size / window_size` (512 onto 1024 is 2×). Null keeps training on the whole image and does not resize inference crops. `pad` and `keep_ratio` ignore `window_size`.

### `checkpoint`

| Key | Notes |
|-----|--------|
| `discover_previous_run` | Newest run under `runs/<model_type>/` when no explicit load path |
| `resume_from_checkpoint_epoch` | `true` → latest `checkpoint_epoch_*.pth`; `false` → prefer `best_*` |
| `best_metric` | e.g. `mAP` or `total_loss`; pairs with `higher_is_better` |

## Recipe catalog

Top-level configs (inherit bases under `configs/_base_/`):

| Config | Model | Use |
|--------|-------|-----|
| `configs/oriented_rcnn/dota_le90_1x.json` | Oriented R-CNN | 1× DOTA pretrain (full recipe) |
| `configs/oriented_rcnn/dota_le90_3x.json` | Oriented R-CNN | 3× pretrain (inherits 1×) |
| `configs/rotated_faster_rcnn/dota_le90_1x.json` | Rotated Faster R-CNN | **Hub** 1× DOTA pretrain |
| `configs/rotated_faster_rcnn/dota_le90_3x.json` | Rotated Faster R-CNN | 3× pretrain (inherits 1×; Hub Task 1 74.48%) |
| `configs/rotated_faster_rcnn/hrsc2016_le90_1x.json` | Rotated Faster R-CNN | 1× HRSC2016 (keep-ratio, rotate off) |
| `configs/rotated_faster_rcnn/hrsc2016_le90_3x.json` | Rotated Faster R-CNN | 3× HRSC2016 (inherits 1×, ±20° rotate) |
| `configs/rotated_retinanet/dota_le90_1x.json` | RetinaNet | **1× DOTA pretrain (OBB, default)** |
| `configs/rotated_retinanet/dota_le90_1x_hbb.json` | RetinaNet | 1× circum-HBB |
| `configs/rotated_retinanet/dota_le90_1x_rr.json` | RetinaNet | 1× OBB + RR p=0.5 ±180° (not Hub) |
| `configs/rotated_retinanet/dota_le90_3x.json` | RetinaNet | 3× OBB (inherits 1×; Hub) |
| `configs/rotated_retinanet/dota_le90_3x_hbb.json` | RetinaNet | 3× circum-HBB (Hub) |
| `configs/rotated_fcos/dota_le90_1x.json` | Rotated FCOS | **Hub** 1× DOTA decoded rIoU |
| `configs/rotated_fcos/dota_le90_3x.json` | Rotated FCOS | 3× DOTA decoded rIoU (inherits 1×; 36 epochs) |
| `configs/rotated_fcos/dota_le90_1x_l1_kfiou_aux.json` | Rotated FCOS | 1× L1 + KFIoU aux |
| `configs/rotated_fcos/hrsc2016_le90_1x.json` | Rotated FCOS | 1× HRSC2016 rIoU |
| `configs/rotated_fcos/hrsc2016_le90_3x.json` | Rotated FCOS | 3× HRSC2016 rIoU |
| `configs/rotated_rtmdet/dota_le90_3x_s.json` | Rotated RTMDet | **Default** `make train`; Hub 3× DOTA CSPNeXt-S (AdamW, EMA, rotate ±180°; Task 1 **77.60%**) |
| `configs/rotated_rtmdet/ossdd_le90_vh_1x_s.json` | Rotated RTMDet | 1× OSSDD VH finetune of the DOTA Hub checkpoint (12 epochs) |
| `configs/yolo_obb/coco_300e_s.json` | YOLO-OBB | Horizontal COCO 300e trunk; Hub `yolo_obb_coco_300e` |
| `configs/yolo_obb/dota_le90_12x_s_coco.json` | YOLO-OBB | **Hub** 12× DOTA from COCO (mosaic on, late cosine; Task 1 **77.80%**) |
| `configs/rotated_fcos/ossdd_le90_vh_1x.json` | Rotated FCOS | 1× OSSDD VH finetune of `hf://rotated_fcos_dota_le90_1x` (512 crop) |
| `configs/rotated_fcos/ossdd_le90_vh_3x.json` | Rotated FCOS | 3× OSSDD VH finetune (inherits 1×; 36 epochs, milestones 24/33, batch 4) |
| `configs/rotated_faster_rcnn/ossdd_le90_vh_1x.json` | Rotated Faster R-CNN | 1× OSSDD VH finetune of `hf://rotated_faster_rcnn_dota_le90_1x` (512 crop) |
| `configs/rotated_faster_rcnn/ossdd_le90_vh_3x.json` | Rotated Faster R-CNN | 3× OSSDD VH finetune (inherits 1×; 36 epochs, milestones 24/33, batch 4) |
| `configs/oriented_rcnn/fair1m_le90_1x.json` | Oriented R-CNN | 1× FAIR1M tiled (init `hf://oriented_rcnn_dota_le90_1x`) |
| `configs/rotated_faster_rcnn/fair1m_le90_1x.json` | Rotated Faster R-CNN | 1× FAIR1M tiled (init `hf://rotated_faster_rcnn_dota_le90_1x`; local tiled-val **36.70%**) |
| `configs/rotated_fcos/fair1m_le90_1x.json` | Rotated FCOS | 1× FAIR1M tiled rIoU (init `hf://rotated_fcos_dota_le90_1x`) |
| `configs/rotated_faster_rcnn/ssdd_le90_1x.json` | Rotated Faster R-CNN | 1× SSDD keep-ratio 608, 12 epochs (init `hf://rotated_faster_rcnn_dota_le90_1x`; held-out **90.34%**) |
| `configs/oriented_rcnn/hrsid_le90_1x.json` | Oriented R-CNN | 1× HRSID keep-ratio 800, 12 epochs (init `hf://oriented_rcnn_dota_le90_1x`; not yet run) |
| `configs/rotated_faster_rcnn/hrsid_le90_1x.json` | Rotated Faster R-CNN | 1× HRSID keep-ratio 800, 12 epochs (init `hf://rotated_faster_rcnn_dota_le90_1x`; held-out **78.55%**) |
| `configs/rotated_fcos/hrsid_le90_1x.json` | Rotated FCOS | 1× HRSID rIoU, 12 epochs (init `hf://rotated_fcos_dota_le90_1x`; not yet run) |

**Bases (not run directly):** `configs/_base_/datasets/`, `configs/_base_/schedules/{1x,3x,6x,12x}.json`, `fp16`, `preprocessing`, `augmentation`.

Layout and muted-key examples: see repo `configs/README.md`.

## Programmatic use

```python
from pathlib import Path
from oriented_det.train.config import TrainingExperimentConfig

config = TrainingExperimentConfig.load(Path("configs/oriented_rcnn/dota_le90_1x.json"))
config.print_summary()
config.save(Path("my_experiment.json"))
```

For the training engine (AMP, checkpoints, schedulers), see [Training](training.md).

## See also

- [Training](training.md) — `train()`, `CheckpointManager`, LR schedules
- [Data Loading](data.md) — DOTA and Airbus loaders
- [Models](models.md) — detector APIs and loss components
- [Utilities](utils.md) — `load_config`, `FrozenConfig`, dotted overrides
