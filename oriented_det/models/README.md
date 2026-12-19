# Models

Detectors: **Oriented R-CNN**, **Rotated Faster R-CNN**, **Rotated RetinaNet**, **Rotated FCOS**. Config: [Configuration](../../docs/user-guide/configuration.md) (`model_type`). User guide: [Models](../../docs/user-guide/models.md).

## RetinaNet / RPN anchor angles

Training JSON **`model.anchor_angles`** is **degrees** (RetinaNet). `null` or omitted → horizontal `[0]`. Constructors take **radians**. Two-stage detectors still default to `[0.0]` in JSON (the key is ignored by those constructors).

## Training vs export paths

| Mode | Code path | Notes |
|------|-----------|--------|
| **Training** (`model.train()`) | `RotatedFasterRCNN.forward` → `self.roi_align` → eager `horizontal_roi_align` (per-FPN loop) | Never calls `faster_rcnn_inference.py`. `torch.onnx.is_in_onnx_export()` is false. |
| **Eval / deploy (Faster)** | `faster_rcnn_inference.faster_rcnn_inference()` | Shared with PyTorch inference. |
| **ONNX export (Faster)** | Same as eval + `horizontal_roi_align` **masked** branch when `is_in_onnx_export()` | Fixed-shape RoIAlign for traceability; numerically equivalent to eager path (see `tests/test_roi.py::test_horizontal_roi_align_eager_matches_onnx_export_path`). |
| **Eval (Oriented R-CNN)** | Inline in `OrientedRCNN.forward` (midpoint RPN + `OrientedROIAlign`) | Set `model._deterministic_rpn = True` for deterministic RPN top-k. |
| **ONNX export (Oriented)** | `oriented_rcnn_inference_pre_nms_padded` + `oriented_roi_align` **masked** branch | Packed `grid_sample` (no feature `Expand`); always-on proposal `cat` pad. |
| **Eval (FCOS)** | `rotated_fcos_decode_pre_nms` + rotated NMS (`model.nms_class_agnostic`, default class-aware) | Anchor-free decode (`DistanceAnglePointCoder`). |
| **ONNX export (FCOS)** | `rotated_fcos_inference_pre_nms_padded` | Backbone + head + decode, padded to `nms_pre ×` FPN levels. |
| **Eval (YOLO-OBB)** | `yolo_obb_decode_pre_nms` + rotated NMS | DFL expectation, then `DistanceAnglePointCoder`. |
| **ONNX export (YOLO-OBB)** | `yolo_obb_inference_pre_nms_padded` (`yolo_obb_pre_nms`) | Same decode, padded to `nms_pre ×` FPN levels. NMS stays in Python. |

Regression guards: `tests/test_roi.py` (eager vs ONNX-export RoIAlign), `tests/test_models.py::TestRotatedFasterRCNN::test_full_training_forward_and_backward`.

## Shared inference (`faster_rcnn_inference.py` / `oriented_rcnn_inference.py`)

`RotatedFasterRCNN` eval forwards through `faster_rcnn_inference()` (decode + rotated NMS). The same path is used when `torch.onnx.is_in_onnx_export()` is true (deterministic RPN top-k and padded proposals for traceable ROI align).

`OrientedRCNN` ONNX export uses `oriented_rcnn_inference_pre_nms_padded` with deterministic midpoint RPN and padded oriented proposals.

`RotatedFCOS` ONNX export uses `rotated_fcos_inference_pre_nms_padded`: backbone + head + decode, padded to `nms_pre ×` FPN levels.

`YoloOBB` ONNX export uses `yolo_obb_inference_pre_nms_padded` (`odet export onnx --mode yolo_obb_pre_nms`): C2f backbone, DFL box head, and the same padded pre-NMS tensors. Rotated NMS stays in Python.

Producer CLI: `odet export` ([export/README.md](../../export/README.md)).

## Rotated Faster R-CNN Proposal Filtering

`RotatedFasterRCNN` defaults (RPN/ROI IoU assign thresholds, ROI `target_stds`, post-RPN caps, final rotated NMS IoU) follow MMRotate’s DOTA le90 Faster R-CNN config unless overridden.

ROI training loss uses `compute_horizontal_roi_loss` (Rotated Faster R-CNN). Defaults match MMRotate via `compute_horizontal_roi_loss_mmrotate` (`reg_norm='sampled_all'`). Configurable via:

- `roi_box_reg_main_loss_type`: `smooth_l1` (encoded primary, default) or decoded `probiou` / `riou` / `kfiou`
- `roi_box_reg_norm`: `sampled_all` (MMDet avg_factor over pos+neg sample count) or `positives_only` (per-dim mean over positives)
- `roi_box_reg_aux_weight` / `roi_box_reg_aux_loss_type`: the other family (decoded when main is Smooth L1; encoded Smooth L1 when main is decoded). Optional `roi_box_reg_aux_schedule_*`
- `roi_box_reg_angle_weight` (5th encoded dim; optional `roi_box_reg_angle_schedule_*`), `roi_match_low_quality`, `roi_min_pos_iou`
- `roi_proj_xy`: encode/decode ROI dx/dy in the proposal local frame (`true` in DOTA base configs; no-op for axis-aligned xyxy RoIs, required for non-horizontal proposal angles)

Encoded Smooth L1 (main or aux) applies **directly to all five encoded channels** (MMRotate / MMDet `L1Loss` on bbox targets), including the angle channel after `norm_factor` and `target_stds` normalization. Optional `roi_box_reg_angle_weight` scales only the 5th channel.

**Oriented R-CNN** uses `compute_oriented_roi_loss` with the same encoded Smooth L1 and MMDet `avg_factor` normalization (`roi_box_reg_norm: sampled_all` by default).

**Rotated RetinaNet** uses `compute_oriented_retinanet_loss`. Set `roi_box_reg_main_loss_type: probiou` (or `riou` / `kfiou`) for a decoded primary loss; add encoded L1/Smooth L1 aux via `roi_box_reg_aux_weight` with `roi_box_reg_aux_loss_type: smooth_l1` (encoded flavor from `box_reg_loss_type`, default `l1` in DOTA recipes). Decoded regression randomly subsamples at most `roi_batch_size_per_image` (default **512**) **positive anchors per image across all FPN levels** (not per level). `loss_box_reg` normalizes by the number of sampled positives used in regression. Classification still uses every matched anchor. When main is `smooth_l1` (default), optional decoded aux uses `roi_box_reg_aux_weight` / `roi_box_reg_aux_loss_type`.

### `roi_inference_top_class_only` (two-stage models)

`RotatedFasterRCNN` and `OrientedRCNN` use **`model.roi_inference_top_class_only`** only in **eval / inference** (after the ROI head), not during training loss:

- **`false` (default):** keep every foreground class whose softmax probability is above `inference_pre_nms_score_threshold` for each proposal. This recovers more candidates when the classifier is still weak.
- **`true`:** take the **argmax** foreground class per proposal, then apply the same threshold to that score (MMRotate-style one detection hypothesis per RoI).

**Recommended:** leave **`false` during early training** (validation / snapshots where the head is immature). Switch to **`true` for late fine-tuning and final inference** when you want MMRotate-like behavior, fewer duplicate class hypotheses per RoI, and scores comparable to single-label decoding.

`RotatedFasterRCNN` applies **no objectness score threshold** when generating RPN proposals (training or inference): the RPN keeps top-k proposals by score only, like MMRotate. `model.inference_pre_nms_score_threshold` applies exclusively to **ROI-head** class scores before final rotated NMS (MMRotate `test_cfg.rcnn.score_thr`).

### MMRotate parity notes (two-stage detectors)

- **FPN levels:** the RPN runs on all 5 levels (P2–P6, strides 4–64; `include_pool_level=True` keeps torchvision's stride-64 max-pool level). **Both** two-stage detectors restrict ROI extraction to the **first 4 FPN levels** (strides 4–32): `horizontal_roi_align` (Rotated Faster R-CNN) and `oriented_roi_align` (Oriented R-CNN), matching MMRotate `SingleRoIExtractor` / `RotatedSingleRoIExtractor`. When `Pad(size_divisor=32)` leaves a side not divisible by 64, P6 `max_pool` is anisotropic (`derive_fpn_strides_from_grid` then uses configured `[4, 8, 16, 32, 64]`, same as MMRotate).
- **RoIAlign:** `horizontal_roi_align` uses `aligned=True` (half-pixel aligned), matching mmcv's `RoIAlign` default.
- **Backbone BN:** frozen statistics (`FrozenBatchNorm2d`) by default, matching MMRotate `norm_eval=True`. See `backbones/README.md`. `pkinet_s` and `pkinet_v2_s` are the exceptions: every BatchNorm is trainable, and `frozen_stages` must be null. `swin_t` and `swin_s` have no BatchNorm; every stage trains, and `frozen_stages` must be null.
- **Loss normalization:** RPN and ROI SmoothL1 box-regression losses are summed over positives and divided by the **total** number of sampled anchors/RoIs (MMDet `avg_factor`), including Oriented R-CNN midpoint RPN and oriented ROI stages.
- **Assignment IoU:** RPN stages use HBB IoU when `use_hbb_for_matching: true` (MMRotate horizontal RPN). Oriented R-CNN ROI matching uses rotated IoU by default (`roi_use_hbb_for_matching: false`). RetinaNet Hub DOTA default is OBB (`false`); circum-HBB is the `*_hbb` recipes. Base model JSON is also OBB (`false`).

RPN proposal pruning uses horizontal xyxy proposals and `torchvision.ops.nms` on GPU.
The RPN proposal geometry is horizontal; rotated geometry is introduced by the ROI
regression head.

This is intentional for MMRotate-style Rotated Faster R-CNN behavior. Final ROI
classification/regression predicts oriented boxes and final detections use the
rotated backend abstraction.

Rotated final NMS and rotated assignment should route through
`oriented_det.ops.rotated_ops`. The default backend is this repo's parallel GPU
sampling implementation (`ORIENTED_DET_ROTATED_BACKEND=gpu_sample`); CPU is for
debug/reference checks. We do not rely on MMCV. If profiling shows a large win,
add in-repo CUDA kernels behind the same abstraction after the first release.

## Rotated RetinaNet classification (sigmoid focal loss)

`RotatedRetinaNet` follows MMRotate's `FocalLoss(use_sigmoid=True)` exactly:

- The head outputs **`num_anchors * num_classes`** classification channels (K independent binary classifiers per anchor, **no background channel**). Bias init is `-log((1-π)/π)` with π=0.01 so every class starts at sigmoid ≈ 0.01.
- Training uses **sigmoid focal loss** (`sigmoid_focal_loss_sum`): one-hot binary targets per anchor, `alpha` (default 0.25) weighting positive entries and `1-alpha` weighting negatives, summed over all anchors/levels and normalized by the **total number of positive anchors** in the batch (MMDet `avg_factor`). Set `loss.loss_type` to **`focal_weighted`** to scale each class column (positives and negatives) by the same dataset-derived `loss.class_weight_*` used for ROI heads. `focal` (recipe default) stays unweighted. `background_weight` does not apply (no background class).
- Inference scores are **`sigmoid(logits)`** per class; the best class per anchor is kept (labels stay 1-indexed downstream). Final NMS is **class-aware** by default (`model.nms_class_agnostic: false`). Set **`model.nms_class_agnostic: true`** (and **`production.nms_class_agnostic`** if deploy should match) for one NMS over all classes.

This replaced an earlier softmax background+K formulation whose background-bias init plus uniform-alpha focal loss starved the classification head of gradients (cls grad norm ~1000x smaller than bbox), producing 0 detections after 12 epochs.

## Rotated FCOS (anchor-free)

`RotatedFCOS` (`model_type: rotated_fcos`) follows MMRotate’s Rotated FCOS architecture:

- **Coder:** `DistanceAnglePointCoder` — point → `(left, top, right, bottom, angle)` (channel order matches MMRotate code).
- **Assigner:** center-in-OBB + per-level `regress_ranges` + optional center sampling (radius 1.5×stride).
- **Head:** GN+ReLU cls/reg towers, `conv_cls` / `conv_bbox`(4) / `conv_angle` / `conv_centerness`; `norm_on_bbox`, `centerness_on_reg`, `scale_angle`.
- **Losses:** sigmoid focal (cls; `focal_weighted` applies the same `loss.class_weight_*` column scales as RetinaNet), centerness BCE, and box reg via **`box_reg_loss_type`**:
  - **`l1`** (default / L1 recipes): centerness-weighted L1 on encoded ltrb + le90-wrapped angle L1.
  - **`kfiou`**: decode to absolute OBBs (×stride when `norm_on_bbox`), then centerness-weighted [`kfiou_loss_per_box`](../ops/kfiou.py).
  - **`riou`**: same decode path, then centerness-weighted [`riou_loss_per_box`](../ops/diff_iou_rotated.py) (`1 -` differentiable polygon IoU). Not sampling `pairwise_rotated_iou`.
- **Aux:** **`aux_loss_type`** (`kfiou` / `probiou`) + **`aux_loss_weight`** (0 disables). Decoded, centerness-weighted; logged as `loss_box_reg_aux`. Gaussian overlap plus an aspect-gated heading term (`aux_angle_weight`, default 1.0; `aux_angle_lambda` default 1.0). Prefer L1 primary + aux 0.1. Aux `riou` is rejected.
- **Inference:** `sigmoid(cls) * sigmoid(centerness)` → decode → rotated NMS. Default is **class-aware** (`model.nms_class_agnostic: false`, DOTA / HRSC). Set **`model.nms_class_agnostic: true`** (and **`production.nms_class_agnostic`** if deploy should match) for one NMS over all classes (lookalike vehicles). Recipes: **`model` / `evaluation` / `production.final_nms_iou_threshold: 0.1`** for train val, `odet preds` / eval-val, and deploy / `image_demo`.

Configs: `configs/rotated_fcos/dota_le90_1x.json` (rIoU 1× Hub recipe), `dota_le90_1x_l1_kfiou_aux.json` (L1 + KFIoU aux 1×). Results: [`configs/rotated_fcos/README.md`](../../configs/rotated_fcos/README.md).

**Hub:** 1× decoded rIoU official Task 1 **73.07%** (`rotated_fcos_dota_le90_1x`, `runs/rotated_fcos/20260908-023531`); report [`docs/eval-reports/rotated_fcos_dota_le90_1x/`](../../docs/eval-reports/rotated_fcos_dota_le90_1x/model_analysis.md).

**Checkpoint break (v0.1.1):** RetinaNet now uses MMRotate-style **separate cls/reg 4-conv towers** with **3×3 prediction heads** and **P6/P7 convs on C5** (`LastLevelP6P7`). Pre-change checkpoints (`head.convs`, 1×1 `conv_cls`/`conv_bbox`, `extra_fpn_conv`) are incompatible.

### Rotated RetinaNet MMRotate alignment

- **Head:** independent `cls_convs` / `reg_convs` (default 4×3×3 each) + 3×3 `conv_cls` / `conv_bbox` (MMRotate `RetinaHead`).
- **FPN P6/P7:** `fpn_extra_level: true` attaches torchvision `LastLevelP6P7` on C5 (`add_extra_convs='on_input'`), not max-pool P6 + manual P7 conv.
- **5 FPN levels (P3–P7)** with strides `[8, 16, 32, 64, 128]` when `fpn_returned_layers: [2,3,4]`.
- **`min_pos_iou=0`** in all-level MaxIoU (MMRotate `MaxIoUAssigner`); low-quality match requires max IoU `> 0`.
- **Regression loss:** encoded L1/SmoothL1 summed over positives, normalized by batch positive count (MMDet `avg_factor`).
- **Assignment IoU:** Hub DOTA default is OBB (`use_hbb_for_matching: false`). Matching concatenates P3–P7 then splits labels by level (MMRotate `get_targets`). `retinanet_assign.match_retinanet_anchors_to_gt` uses AABB prune + exact convex IoU (`diff_iou_rotated_2d`, MMRotate `RBboxOverlaps2D`). Circum-HBB is the `*_hbb` recipes (`true`). Two-stage RPN/ROI matching is unchanged.
- **le90 angle wrap in `edge_swap` encoding** (`norm_angle_le90` in `encode_oriented_boxes`).

### `final_nms_use_cpu` (exact final NMS)

Set **`model.final_nms_use_cpu`** to **`true`** in JSON / `ModelConfig` so **post-head final oriented NMS only** uses the **polygon IoU Python path on CPU** (`rotated_nms(..., force_cpu=True)` for two-stage models; RetinaNet skips its GPU NMS branch). RPN NMS, anchor/ROI matching, and `ORIENTED_DET_ROTATED_BACKEND` elsewhere are unchanged—so training stays fast; validation/inference final dedup is slower but matches exact greedy NMS on true rotated IoU.

RPN anchor assignment also uses HBB overlap when `use_hbb_for_matching` is true. That path computes HBB IoU in large chunks and keeps only the best GT per anchor and best anchor per GT. This avoids thousands of tiny GPU launches and avoids materializing a full `anchors x GT` matrix for P2, where a single image can have millions of anchors.

**Rotated RetinaNet** does not call `match_oriented_anchors_to_gt` for rotated assignment. `retinanet_assign.py` keeps MaxIoU (pos 0.5 / neg 0.4, `min_pos_iou=0` only if max IoU `> 0`) but only evaluates exact rotated IoU on AABB-overlapping pairs (`diff_iou_rotated_2d`). Loss concatenates P3–P7 priors, assigns once, then splits labels by level. That is what makes 27-anchor P3 grids trainable; `oriented_box_iou_gpu` (geometry-sized grids, per-chunk `.item()` syncs) stays on two-stage / shared ops. HBB RetinaNet still delegates to the shared matcher.

First-batch timing probes are gated by code-only debug flags and are disabled by
default: `TRACE_FIRST_TRAIN_FORWARD_TIMING` in `oriented_rcnn.py` and
`TRACE_RPN_LOSS_TIMING` in `oriented_rpn.py`.

## Rotated RTMDet don't-care points

`RotatedRTMDet` does not switch on `dataset.difficult_strategy`. The reader and collate already apply it: `drop` removes difficult boxes, `keep` leaves them in `rboxes`, and `ignore` routes them to `rboxes_ignore`. Training passes those tensors, plus lookalikes, from `prepare_targets()` into the same point rules as FCOS.

- A background point inside an ignore OBB gets label `-1`. Positives are not overwritten. Quality focal loss sums only `labels >= 0`, so a detection on a don't-care box is not punished and a miss adds no positive loss.
- A lookalike point is forced back to background and wins over ignore, so it trains as a negative.
- `drop` and `keep` leave the ignore and lookalike tensors empty, and assignment is unchanged.
- When every point is ignore, classification returns `pred.sum() * 0` so the graph stays connected.

Eval still records `rboxes_ignore` as `difficult=1` in the training engine.

## YOLO-OBB box loss

`YoloOBB` (`model_type: yolo_obb`) trains BCE, DFL, and a decoded box loss. Soft targets are normalized per ground-truth object and scaled by that object's best exact IoU. Box and DFL use those targets as weights; classification gain is 0.5; every term divides by the sum of soft targets and is then multiplied by the batch size. With `yolo_obb_force_horizontal` the angle is a constant 0 and the box loss is horizontal CIoU on image-axis width and height. A le90 ground-truth box is converted to that axis-aligned rectangle before assignment, DFL, and CIoU, so a tall box is not trained as its transpose. Otherwise the box loss is ProbIoU, or `1 -` rotated IoU when `box_reg_loss_type` is `riou`, plus a le90 angle L1 that is gated off for square ground truth. `yolo_obb_cls_loss_type: "qfl"` (default `"bce"`) swaps BCE for the Rotated RTMDet `quality_focal_loss` on the same soft targets, with beta 2 and gain 3 instead of 0.5. `yolo_obb_assigner: "dynamic_soft"` (default `"tal"`) uses the Rotated RTMDet assigner: inside the box and within 3 strides of the center, ranked by classification cost plus 3 × (−log IoU), with that IoU as the soft target.

The classifier bias is `log(0.01 / 0.99)` on every level. `yolo_obb_stride_cls_prior` (default false) replaces that with `log(5 / num_classes / (640 / stride) ** 2)` on the last conv of each level. For 80 classes that is about −11.5, −10.2, and −8.8 at strides 8, 16, and 32. `yolo_obb_min_gt_side` (default 0) clamps width and height to at least that many pixels for the anchor-center test only. IoU, the soft target, and the encoded regression target keep the real box, so a 4 px object expanded to a 16 px floor is still regressed at width 4. 16 matches Ultralytics `select_candidates_in_gts` with a 16 px floor. Recipes: [`configs/yolo_obb/README.md`](../../configs/yolo_obb/README.md).
