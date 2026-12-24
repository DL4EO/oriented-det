# Model Analysis Report

Official DOTA v1.0 Task 1 **75.70%** (AP75 52.43, COCO mAP 47.58). Swin-T 1× is **77.53%** (AP75 50.67, COCO mAP 47.25). The extra 24 epochs raised leaky eval-val and AP75, and lost official AP50. The advertised Swin-T checkpoint stays the 1× Hub slug `oriented_rcnn_swin_t_dota_le90_1x`. This 3× run is not on the Hub. Deploy `production.score_threshold` on the recipe stays **0.55**, inherited from the 1× sweep. This run’s leaky eval-val best F1 threshold is **0.65**.

The mAP50 below is leaky eval-val at score ≥ 0.05 on all 7,669 val tiles. In-train periodic mAP was **85.16%** at score ≥ 0.3 on non-empty tiles only. Checkpoint `best_mAP_0.85.pth` is epoch 36.

## Official Task 1 (hidden test)

Submitted as “oriented-det pretrained weights ORCNN Swin-T 3x”. Server result, 2026-12-24.

| Class | AP50 |
| --- | ---: |
| plane | 0.8915 |
| baseball-diamond | 0.8479 |
| bridge | 0.5474 |
| ground-track-field | 0.7853 |
| small-vehicle | 0.7424 |
| large-vehicle | 0.7845 |
| ship | 0.8838 |
| tennis-court | 0.8970 |
| basketball-court | 0.7644 |
| storage-tank | 0.8600 |
| soccer-ball-field | 0.6179 |
| roundabout | 0.6508 |
| harbor | 0.7717 |
| swimming-pool | 0.7291 |
| helicopter | 0.5817 |
| **mAP50** | **0.7570** |

- AP75: 0.5243
- COCO-style mAP: 0.4758

- Generated at: `2026-12-24T09:27:43.604297`

## Model metadata
- Experiment dir: `runs/oriented_rcnn/20261219-014113`
- Checkpoint: `runs/oriented_rcnn/20261219-014113/checkpoints/best_mAP_0.85.pth`
- Checkpoint modified: `2026-12-24T07:07:06.864921`
- Config: `runs/oriented_rcnn/20261219-014113/config.json`

## Source data
- Data root: `/path/to/data/DOTA-v1.0-tiled`
- Data split: `val`
- Total images: `7669`
- Total ground truth objects: `57768`
- Total predictions: `83637`

## Evaluation setup
- mAP / PR matching IoU (rotated boxes, VOC-style; **not** NMS IoU): `0.50`
- NMS IoU (deduplication): `0.10`
- Threshold sweep: `0.0` to `1.0` step `0.05`

## Key outcomes
- Best threshold (F1): `0.6500`
- Precision at best threshold: `0.8290`
- Recall at best threshold: `0.9078`
- F1 at best threshold: `0.8666`
- F2 at best threshold: `0.8909`
- mAP50: `0.8594` (85.94%)

## GT alignment (mean best IoU vs raw detections)

- Global mean best IoU (any class): `0.8113`
- Global mean best IoU (same class): `0.8101` (median `0.8497`)

Per-class breakdown (each GT: max rotated IoU vs detections on the same image):

| Class | gts | mean_any | mean_same | med_same |
| --- | ---: | ---: | ---: | ---: |
| `baseball-diamond` | 364 | 0.8793 | 0.8793 | 0.8927 |
| `basketball-court` | 278 | 0.9102 | 0.9102 | 0.9165 |
| `bridge` | 666 | 0.7684 | 0.7674 | 0.8256 |
| `ground-track-field` | 216 | 0.8754 | 0.8712 | 0.9047 |
| `harbor` | 4298 | 0.8031 | 0.8025 | 0.8432 |
| `helicopter` | 157 | 0.8470 | 0.8467 | 0.8628 |
| `large-vehicle` | 9398 | 0.8423 | 0.8381 | 0.8611 |
| `plane` | 4731 | 0.8702 | 0.8700 | 0.9017 |
| `roundabout` | 256 | 0.8442 | 0.8442 | 0.9052 |
| `ship` | 18534 | 0.8300 | 0.8299 | 0.8462 |
| `small-vehicle` | 11357 | 0.7797 | 0.7781 | 0.8104 |
| `soccer-ball-field` | 260 | 0.8662 | 0.8620 | 0.9073 |
| `storage-tank` | 5031 | 0.6721 | 0.6721 | 0.8457 |
| `swimming-pool` | 693 | 0.7250 | 0.7250 | 0.7849 |
| `tennis-court` | 1529 | 0.9248 | 0.9229 | 0.9436 |
| **global** | 57768 | 0.8113 | 0.8101 | 0.8497 |

## Per-class metrics (mAP50)

| Class | gts | dets | recall | AP |
| --- | ---: | ---: | ---: | ---: |
| `baseball-diamond` | 364 | 703 | 1.000 | 0.9126 |
| `basketball-court` | 278 | 382 | 1.000 | 0.9732 |
| `bridge` | 666 | 2124 | 0.928 | 0.8112 |
| `ground-track-field` | 216 | 471 | 0.977 | 0.8800 |
| `harbor` | 4298 | 6136 | 0.955 | 0.8650 |
| `helicopter` | 157 | 197 | 0.994 | 0.9091 |
| `large-vehicle` | 9398 | 12616 | 0.982 | 0.9028 |
| `plane` | 4731 | 5413 | 0.972 | 0.8936 |
| `roundabout` | 256 | 563 | 0.941 | 0.8357 |
| `ship` | 18534 | 29240 | 0.988 | 0.7465 |
| `small-vehicle` | 11357 | 16595 | 0.966 | 0.8862 |
| `soccer-ball-field` | 260 | 494 | 0.969 | 0.8996 |
| `storage-tank` | 5031 | 5644 | 0.785 | 0.7067 |
| `swimming-pool` | 693 | 1325 | 0.905 | 0.8085 |
| `tennis-court` | 1529 | 1734 | 0.988 | 0.8607 |
| **mAP** | | | | 0.8594 |

## Per-class best thresholds (max F1 over the same sweep)

| Class | Threshold | Precision | Recall | F1 | TP | FP | FN |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `baseball-diamond` | 0.9500 | 0.8062 | 0.9945 | 0.8905 | 362 | 87 | 2 |
| `basketball-court` | 0.9500 | 0.9085 | 1.0000 | 0.9521 | 278 | 28 | 0 |
| `bridge` | 0.9500 | 0.8212 | 0.7793 | 0.7997 | 519 | 113 | 147 |
| `ground-track-field` | 0.9500 | 0.8000 | 0.9444 | 0.8662 | 204 | 51 | 12 |
| `harbor` | 0.6500 | 0.8803 | 0.8918 | 0.8860 | 3833 | 521 | 465 |
| `helicopter` | 0.8500 | 1.0000 | 0.9873 | 0.9936 | 155 | 0 | 2 |
| `large-vehicle` | 0.7500 | 0.9494 | 0.9422 | 0.9458 | 8855 | 472 | 543 |
| `plane` | 0.8500 | 0.9442 | 0.9588 | 0.9514 | 4536 | 268 | 195 |
| `roundabout` | 0.9500 | 0.8061 | 0.9258 | 0.8618 | 237 | 57 | 19 |
| `ship` | 0.8000 | 0.7312 | 0.9392 | 0.8223 | 17408 | 6398 | 1126 |
| `small-vehicle` | 0.5000 | 0.8884 | 0.8851 | 0.8867 | 10052 | 1263 | 1305 |
| `soccer-ball-field` | 0.9500 | 0.9219 | 0.9077 | 0.9147 | 236 | 20 | 24 |
| `storage-tank` | 0.4000 | 0.8818 | 0.7189 | 0.7921 | 3617 | 485 | 1414 |
| `swimming-pool` | 0.8000 | 0.7959 | 0.8384 | 0.8166 | 581 | 149 | 112 |
| `tennis-court` | 0.8500 | 0.9332 | 0.9869 | 0.9593 | 1509 | 108 | 20 |

## Confusion matrix

Computed at score threshold `0.6500` and IoU `0.50`.

Rows are ground-truth classes; columns are predicted classes. The `False Positive` row contains unmatched detections; the `Missed` column contains unmatched GTs.

| Actual \ Predicted | baseball-diamond | basketball-court | bridge | ground-track-field | harbor | helicopter | large-vehicle | plane | roundabout | ship | small-vehicle | soccer-ball-field | storage-tank | swimming-pool | tennis-court | Missed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `baseball-diamond` | 363 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 1 |
| `basketball-court` | 0 | 278 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| `bridge` | 0 | 0 | 595 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 71 |
| `ground-track-field` | 0 | 0 | 0 | 206 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 10 |
| `harbor` | 0 | 0 | 0 | 0 | 3833 | 0 | 0 | 0 | 0 | 2 | 0 | 0 | 0 | 0 | 0 | 463 |
| `helicopter` | 0 | 0 | 0 | 0 | 0 | 156 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 1 |
| `large-vehicle` | 0 | 0 | 0 | 0 | 0 | 0 | 8953 | 0 | 0 | 0 | 42 | 0 | 0 | 0 | 0 | 403 |
| `plane` | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 4557 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 174 |
| `roundabout` | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 240 | 0 | 0 | 0 | 0 | 0 | 0 | 16 |
| `ship` | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 17784 | 0 | 0 | 0 | 0 | 0 | 750 |
| `small-vehicle` | 0 | 0 | 0 | 0 | 0 | 0 | 27 | 0 | 0 | 0 | 9637 | 0 | 0 | 0 | 0 | 1693 |
| `soccer-ball-field` | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 246 | 0 | 0 | 0 | 14 |
| `storage-tank` | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 3480 | 0 | 0 | 1551 |
| `swimming-pool` | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 597 | 0 | 96 |
| `tennis-court` | 0 | 5 | 0 | 0 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 1507 | 16 |
| `False Positive` | 165 | 43 | 380 | 77 | 520 | 3 | 575 | 347 | 110 | 7008 | 832 | 52 | 308 | 207 | 127 | 0 |

## Artifacts
- Predictions JSON: `predictions.json`
- Analysis JSON: `analysis_iou0.50.json`
- PR curve: `pr_curve.png`
- Threshold metrics: `threshold_metrics.png`

## Notes
- Global threshold selected by maximizing F1; tie-breaks favor recall, then lower threshold.
- Per-class table: best threshold per class maximizes F1 on the same threshold grid (see `best_threshold_per_class` in the analysis JSON).
- Precision/recall are computed using class-aware IoU matching with one-to-one assignment.
