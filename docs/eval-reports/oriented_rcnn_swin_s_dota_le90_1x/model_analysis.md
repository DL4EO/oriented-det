# Model Analysis Report

Hub slug **`oriented_rcnn_swin_s_dota_le90_1x`**. Official DOTA v1.0 Task 1 **76.53%** (AP75 51.45, COCO mAP 47.74). Swin-T 1× is **77.53%** (AP75 50.67, COCO mAP 47.25). ResNet-50 Oriented R-CNN 1× is **76.73%** (AP75 50.24, COCO mAP 46.59). Deploy `production.score_threshold` **0.55** (this sweep’s best F1 threshold 0.60 − 0.05). The mAP50 below is leaky eval-val at score ≥ 0.05 on all 7,669 val tiles. In-train periodic mAP was **82.17%** at score ≥ 0.3 on non-empty tiles only.

## Official Task 1 (hidden test)

Submitted as “oriented-det pretrained weights ORCNN Swin-S 1x”. Server result, 2026-12-19.

| Class | AP50 |
| --- | ---: |
| plane | 0.8906 |
| baseball-diamond | 0.8552 |
| bridge | 0.5504 |
| ground-track-field | 0.7381 |
| small-vehicle | 0.7333 |
| large-vehicle | 0.7867 |
| ship | 0.8825 |
| tennis-court | 0.9018 |
| basketball-court | 0.8512 |
| storage-tank | 0.8577 |
| soccer-ball-field | 0.6554 |
| roundabout | 0.6393 |
| harbor | 0.7658 |
| swimming-pool | 0.7321 |
| helicopter | 0.6401 |
| **mAP50** | **0.7653** |

- AP75: 0.5145
- COCO-style mAP: 0.4774

## Model metadata

- Experiment dir: `runs/oriented_rcnn/20261216-035502`
- Checkpoint: `runs/oriented_rcnn/20261216-035502/checkpoints/best_mAP_0.82.pth`
- Checkpoint modified: `2026-12-18T03:42:25.791330`
- Config: `runs/oriented_rcnn/20261216-035502/config.json`

## Source data
- Data root: `/path/to/data/DOTA-v1.0-tiled`
- Data split: `val`
- Total images: `7669`
- Total ground truth objects: `57768`
- Total predictions: `91722`

## Evaluation setup
- mAP / PR matching IoU (rotated boxes, VOC-style; **not** NMS IoU): `0.50`
- NMS IoU (deduplication): `0.10`
- Threshold sweep: `0.0` to `1.0` step `0.05`

## Key outcomes
- Best threshold (F1): `0.6000`
- Precision at best threshold: `0.7992`
- Recall at best threshold: `0.8775`
- F1 at best threshold: `0.8365`
- F2 at best threshold: `0.8606`
- mAP50: `0.8211` (82.11%)

## GT alignment (mean best IoU vs raw detections)

- Global mean best IoU (any class): `0.7950`
- Global mean best IoU (same class): `0.7927` (median `0.8366`)

Per-class breakdown (each GT: max rotated IoU vs detections on the same image):

| Class | gts | mean_any | mean_same | med_same |
| --- | ---: | ---: | ---: | ---: |
| `baseball-diamond` | 364 | 0.8363 | 0.8359 | 0.8546 |
| `basketball-court` | 278 | 0.8942 | 0.8942 | 0.9084 |
| `bridge` | 666 | 0.7125 | 0.7111 | 0.7699 |
| `ground-track-field` | 216 | 0.8561 | 0.8528 | 0.8965 |
| `harbor` | 4298 | 0.7755 | 0.7747 | 0.8183 |
| `helicopter` | 157 | 0.8219 | 0.8166 | 0.8298 |
| `large-vehicle` | 9398 | 0.8256 | 0.8194 | 0.8488 |
| `plane` | 4731 | 0.8568 | 0.8568 | 0.8908 |
| `roundabout` | 256 | 0.8060 | 0.8060 | 0.8631 |
| `ship` | 18534 | 0.8194 | 0.8189 | 0.8368 |
| `small-vehicle` | 11357 | 0.7567 | 0.7519 | 0.7958 |
| `soccer-ball-field` | 260 | 0.8409 | 0.8284 | 0.8957 |
| `storage-tank` | 5031 | 0.6669 | 0.6668 | 0.8296 |
| `swimming-pool` | 693 | 0.6829 | 0.6829 | 0.7413 |
| `tennis-court` | 1529 | 0.9193 | 0.9157 | 0.9347 |
| **global** | 57768 | 0.7950 | 0.7927 | 0.8366 |

## Per-class metrics (mAP50)

| Class | gts | dets | recall | AP |
| --- | ---: | ---: | ---: | ---: |
| `baseball-diamond` | 364 | 857 | 0.986 | 0.8330 |
| `basketball-court` | 278 | 413 | 0.996 | 0.8842 |
| `bridge` | 666 | 2706 | 0.884 | 0.6967 |
| `ground-track-field` | 216 | 558 | 0.968 | 0.8542 |
| `harbor` | 4298 | 6558 | 0.941 | 0.8444 |
| `helicopter` | 157 | 216 | 0.981 | 0.9078 |
| `large-vehicle` | 9398 | 14319 | 0.973 | 0.8914 |
| `plane` | 4731 | 5611 | 0.970 | 0.8880 |
| `roundabout` | 256 | 619 | 0.938 | 0.8177 |
| `ship` | 18534 | 29892 | 0.985 | 0.7127 |
| `small-vehicle` | 11357 | 19107 | 0.945 | 0.8543 |
| `soccer-ball-field` | 260 | 505 | 0.931 | 0.8723 |
| `storage-tank` | 5031 | 6858 | 0.782 | 0.6965 |
| `swimming-pool` | 693 | 1614 | 0.873 | 0.6997 |
| `tennis-court` | 1529 | 1889 | 0.990 | 0.8636 |
| **mAP** | | | | 0.8211 |

## Per-class best thresholds (max F1 over the same sweep)

| Class | Threshold | Precision | Recall | F1 | TP | FP | FN |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `baseball-diamond` | 0.9500 | 0.7378 | 0.9588 | 0.8339 | 349 | 124 | 15 |
| `basketball-court` | 0.9500 | 0.8958 | 0.9892 | 0.9402 | 275 | 32 | 3 |
| `bridge` | 0.8500 | 0.6970 | 0.7598 | 0.7270 | 506 | 220 | 160 |
| `ground-track-field` | 0.9500 | 0.8065 | 0.9259 | 0.8621 | 200 | 48 | 16 |
| `harbor` | 0.6000 | 0.8465 | 0.8518 | 0.8491 | 3661 | 664 | 637 |
| `helicopter` | 0.7000 | 0.9739 | 0.9490 | 0.9613 | 149 | 4 | 8 |
| `large-vehicle` | 0.7500 | 0.9232 | 0.9034 | 0.9132 | 8490 | 706 | 908 |
| `plane` | 0.8500 | 0.9352 | 0.9486 | 0.9419 | 4488 | 311 | 243 |
| `roundabout` | 0.9500 | 0.7943 | 0.8750 | 0.8327 | 224 | 58 | 32 |
| `ship` | 0.6500 | 0.7059 | 0.9411 | 0.8067 | 17443 | 7269 | 1091 |
| `small-vehicle` | 0.4000 | 0.8312 | 0.8277 | 0.8294 | 9400 | 1909 | 1957 |
| `soccer-ball-field` | 0.9500 | 0.8774 | 0.8808 | 0.8791 | 229 | 32 | 31 |
| `storage-tank` | 0.6000 | 0.8813 | 0.6836 | 0.7700 | 3439 | 463 | 1592 |
| `swimming-pool` | 0.8000 | 0.7180 | 0.7532 | 0.7352 | 522 | 205 | 171 |
| `tennis-court` | 0.9000 | 0.9192 | 0.9745 | 0.9460 | 1490 | 131 | 39 |

## Confusion matrix

Computed at score threshold `0.6000` and IoU `0.50`.

Rows are ground-truth classes; columns are predicted classes. The `False Positive` row contains unmatched detections; the `Missed` column contains unmatched GTs.

| Actual \ Predicted | baseball-diamond | basketball-court | bridge | ground-track-field | harbor | helicopter | large-vehicle | plane | roundabout | ship | small-vehicle | soccer-ball-field | storage-tank | swimming-pool | tennis-court | Missed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `baseball-diamond` | 356 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 8 |
| `basketball-court` | 0 | 277 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 1 |
| `bridge` | 0 | 0 | 563 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 103 |
| `ground-track-field` | 0 | 0 | 0 | 205 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 11 |
| `harbor` | 0 | 0 | 0 | 0 | 3661 | 0 | 0 | 0 | 0 | 4 | 0 | 0 | 0 | 0 | 0 | 633 |
| `helicopter` | 0 | 0 | 0 | 0 | 0 | 150 | 0 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 6 |
| `large-vehicle` | 0 | 0 | 0 | 0 | 0 | 0 | 8702 | 0 | 0 | 0 | 42 | 0 | 0 | 0 | 0 | 654 |
| `plane` | 0 | 0 | 0 | 0 | 0 | 1 | 0 | 4545 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 185 |
| `roundabout` | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 237 | 0 | 0 | 0 | 0 | 0 | 0 | 19 |
| `ship` | 0 | 0 | 2 | 0 | 3 | 0 | 3 | 0 | 0 | 17567 | 0 | 0 | 0 | 0 | 0 | 959 |
| `small-vehicle` | 0 | 0 | 0 | 0 | 0 | 0 | 79 | 0 | 0 | 0 | 8682 | 0 | 0 | 0 | 0 | 2596 |
| `soccer-ball-field` | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 238 | 0 | 0 | 0 | 22 |
| `storage-tank` | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 1 | 0 | 0 | 0 | 3439 | 0 | 0 | 1591 |
| `swimming-pool` | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 563 | 0 | 130 |
| `tennis-court` | 4 | 5 | 0 | 0 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 1500 | 19 |
| `False Positive` | 205 | 53 | 427 | 103 | 660 | 9 | 955 | 416 | 128 | 7487 | 1121 | 94 | 463 | 307 | 162 | 0 |

## Artifacts
- Predictions JSON: `predictions.json`
- Analysis JSON: `analysis_iou0.50.json`
- PR curve: `pr_curve.png`
- Threshold metrics: `threshold_metrics.png`

## Notes
- Global threshold selected by maximizing F1; tie-breaks favor recall, then lower threshold.
- Per-class table: best threshold per class maximizes F1 on the same threshold grid (see `best_threshold_per_class` in the analysis JSON).
- Precision/recall are computed using class-aware IoU matching with one-to-one assignment.
