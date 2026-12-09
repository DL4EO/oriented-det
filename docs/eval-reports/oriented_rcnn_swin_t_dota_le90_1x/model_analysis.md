# Model Analysis Report

Hub slug **`oriented_rcnn_swin_t_dota_le90_1x`**. Official DOTA v1.0 Task 1 **77.53%** (AP75 50.67, COCO mAP 47.25). ResNet-50 Oriented R-CNN 1× is **76.73%** (AP75 50.24, COCO mAP 46.59). Deploy `production.score_threshold` **0.55** (this sweep’s best F1 threshold 0.60 − 0.05). The mAP50 below is leaky eval-val at score ≥ 0.05 on all 7,669 val tiles. In-train periodic mAP was **81.59%** at score ≥ 0.3 on non-empty tiles only.

## Official Task 1 (hidden test)

Submitted as “oriented-det pretrained weights ORCNN Swin-T 1x”. Server result, 2026-12-09.

| Class | AP50 |
| --- | ---: |
| plane | 0.8946 |
| baseball-diamond | 0.8419 |
| bridge | 0.5545 |
| ground-track-field | 0.7397 |
| small-vehicle | 0.7943 |
| large-vehicle | 0.8384 |
| ship | 0.8859 |
| tennis-court | 0.8950 |
| basketball-court | 0.8474 |
| storage-tank | 0.8629 |
| soccer-ball-field | 0.6445 |
| roundabout | 0.6951 |
| harbor | 0.7648 |
| swimming-pool | 0.7239 |
| helicopter | 0.6471 |
| **mAP50** | **0.7753** |

- AP75: 0.5067
- COCO-style mAP: 0.4725

## Model metadata
- Experiment dir: `runs/oriented_rcnn/20261207-071854`
- Checkpoint: `runs/oriented_rcnn/20261207-071854/checkpoints/best_mAP_0.82.pth`
- Checkpoint modified: `2026-12-08T23:36:14.510899`
- Config: `runs/oriented_rcnn/20261207-071854/config.json`

## Source data
- Data root: `/path/to/data/DOTA-v1.0-tiled`
- Data split: `val`
- Total images: `7669`
- Total ground truth objects: `57768`
- Total predictions: `98699`

## Evaluation setup
- mAP / PR matching IoU (rotated boxes, VOC-style; **not** NMS IoU): `0.50`
- NMS IoU (deduplication): `0.10`
- Threshold sweep: `0.0` to `1.0` step `0.05`

## Key outcomes
- Best threshold (F1): `0.6000`
- Precision at best threshold: `0.7938`
- Recall at best threshold: `0.8654`
- F1 at best threshold: `0.8281`
- F2 at best threshold: `0.8501`
- Score floor: `0.05`
- mAP50: `0.8166` (81.66%)

## GT alignment (mean best IoU vs raw detections)

- Global mean best IoU (any class): `0.7896`
- Global mean best IoU (same class): `0.7866` (median `0.8319`)

Per-class breakdown (each GT: max rotated IoU vs detections on the same image):

| Class | gts | mean_any | mean_same | med_same |
| --- | ---: | ---: | ---: | ---: |
| `baseball-diamond` | 364 | 0.8238 | 0.8238 | 0.8472 |
| `basketball-court` | 278 | 0.8878 | 0.8878 | 0.8985 |
| `bridge` | 666 | 0.6839 | 0.6826 | 0.7389 |
| `ground-track-field` | 216 | 0.8456 | 0.8364 | 0.8851 |
| `harbor` | 4298 | 0.7581 | 0.7571 | 0.8052 |
| `helicopter` | 157 | 0.7932 | 0.7714 | 0.8168 |
| `large-vehicle` | 9398 | 0.8175 | 0.8118 | 0.8417 |
| `plane` | 4731 | 0.8474 | 0.8474 | 0.8836 |
| `roundabout` | 256 | 0.7865 | 0.7865 | 0.8501 |
| `ship` | 18534 | 0.8188 | 0.8182 | 0.8362 |
| `small-vehicle` | 11357 | 0.7519 | 0.7439 | 0.7888 |
| `soccer-ball-field` | 260 | 0.8316 | 0.8253 | 0.8856 |
| `storage-tank` | 5031 | 0.6691 | 0.6688 | 0.8226 |
| `swimming-pool` | 693 | 0.6733 | 0.6733 | 0.7151 |
| `tennis-court` | 1529 | 0.9089 | 0.9035 | 0.9304 |
| **global** | 57768 | 0.7896 | 0.7866 | 0.8319 |

## Per-class metrics (mAP50)

| Class | gts | dets | recall | AP |
| --- | ---: | ---: | ---: | ---: |
| `baseball-diamond` | 364 | 871 | 0.978 | 0.8301 |
| `basketball-court` | 278 | 479 | 1.000 | 0.9329 |
| `bridge` | 666 | 3441 | 0.872 | 0.6710 |
| `ground-track-field` | 216 | 655 | 0.954 | 0.8228 |
| `harbor` | 4298 | 6992 | 0.931 | 0.8385 |
| `helicopter` | 157 | 252 | 0.949 | 0.8975 |
| `large-vehicle` | 9398 | 15943 | 0.970 | 0.8918 |
| `plane` | 4731 | 5871 | 0.967 | 0.8888 |
| `roundabout` | 256 | 797 | 0.922 | 0.7952 |
| `ship` | 18534 | 31133 | 0.985 | 0.7298 |
| `small-vehicle` | 11357 | 20889 | 0.940 | 0.8402 |
| `soccer-ball-field` | 260 | 664 | 0.946 | 0.8688 |
| `storage-tank` | 5031 | 7141 | 0.787 | 0.7018 |
| `swimming-pool` | 693 | 1702 | 0.877 | 0.6763 |
| `tennis-court` | 1529 | 1869 | 0.982 | 0.8636 |
| **mAP** | | | | 0.8166 |

## Per-class best thresholds (max F1 over the same sweep)

| Class | Threshold | Precision | Recall | F1 | TP | FP | FN |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `baseball-diamond` | 0.9500 | 0.8189 | 0.8819 | 0.8492 | 321 | 71 | 43 |
| `basketball-court` | 0.9000 | 0.8567 | 0.9892 | 0.9182 | 275 | 46 | 3 |
| `bridge` | 0.9000 | 0.7416 | 0.6592 | 0.6979 | 439 | 153 | 227 |
| `ground-track-field` | 0.9500 | 0.8017 | 0.8981 | 0.8472 | 194 | 48 | 22 |
| `harbor` | 0.5000 | 0.8186 | 0.8644 | 0.8409 | 3715 | 823 | 583 |
| `helicopter` | 0.7500 | 0.9521 | 0.8854 | 0.9175 | 139 | 7 | 18 |
| `large-vehicle` | 0.7000 | 0.9161 | 0.8926 | 0.9042 | 8389 | 768 | 1009 |
| `plane` | 0.8500 | 0.9418 | 0.9368 | 0.9393 | 4432 | 274 | 299 |
| `roundabout` | 0.9500 | 0.7712 | 0.8164 | 0.7932 | 209 | 62 | 47 |
| `ship` | 0.6500 | 0.7041 | 0.9373 | 0.8041 | 17372 | 7302 | 1162 |
| `small-vehicle` | 0.4000 | 0.8165 | 0.8183 | 0.8174 | 9293 | 2088 | 2064 |
| `soccer-ball-field` | 0.9500 | 0.8902 | 0.8423 | 0.8656 | 219 | 27 | 41 |
| `storage-tank` | 0.4500 | 0.8451 | 0.7092 | 0.7712 | 3568 | 654 | 1463 |
| `swimming-pool` | 0.7000 | 0.6566 | 0.7864 | 0.7157 | 545 | 285 | 148 |
| `tennis-court` | 0.9000 | 0.9249 | 0.9666 | 0.9453 | 1478 | 120 | 51 |

## Confusion matrix

Computed at score threshold `0.6000` and IoU `0.50`.

Rows are ground-truth classes; columns are predicted classes. The `False Positive` row contains unmatched detections; the `Missed` column contains unmatched GTs.

| Actual \ Predicted | baseball-diamond | basketball-court | bridge | ground-track-field | harbor | helicopter | large-vehicle | plane | roundabout | ship | small-vehicle | soccer-ball-field | storage-tank | swimming-pool | tennis-court | Missed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `baseball-diamond` | 353 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 11 |
| `basketball-court` | 0 | 277 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 1 |
| `bridge` | 0 | 0 | 533 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 133 |
| `ground-track-field` | 0 | 0 | 0 | 203 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 13 |
| `harbor` | 0 | 0 | 0 | 0 | 3570 | 0 | 0 | 0 | 0 | 6 | 0 | 0 | 0 | 0 | 0 | 722 |
| `helicopter` | 0 | 0 | 0 | 0 | 0 | 142 | 0 | 2 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 13 |
| `large-vehicle` | 0 | 0 | 0 | 0 | 0 | 0 | 8544 | 0 | 0 | 0 | 41 | 0 | 0 | 0 | 0 | 813 |
| `plane` | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 4505 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 226 |
| `roundabout` | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 233 | 0 | 0 | 0 | 0 | 0 | 0 | 23 |
| `ship` | 0 | 0 | 2 | 0 | 2 | 0 | 4 | 0 | 0 | 17494 | 0 | 0 | 0 | 0 | 0 | 1032 |
| `small-vehicle` | 0 | 0 | 0 | 0 | 0 | 0 | 105 | 0 | 0 | 0 | 8388 | 0 | 0 | 0 | 0 | 2864 |
| `soccer-ball-field` | 0 | 0 | 0 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 240 | 0 | 0 | 0 | 19 |
| `storage-tank` | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 1 | 0 | 0 | 0 | 3450 | 0 | 0 | 1580 |
| `swimming-pool` | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 566 | 0 | 127 |
| `tennis-court` | 4 | 5 | 0 | 0 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 1495 | 24 |
| `False Positive` | 182 | 71 | 486 | 106 | 662 | 16 | 917 | 424 | 146 | 7547 | 1193 | 97 | 485 | 333 | 148 | 0 |

## Artifacts
- Predictions JSON: `predictions.json`
- Analysis JSON: `analysis_iou0.50.json`
- PR curve: `pr_curve.png`
- Threshold metrics: `threshold_metrics.png`

## Notes
- Global threshold selected by maximizing F1; tie-breaks favor recall, then lower threshold.
- Per-class table: best threshold per class maximizes F1 on the same threshold grid (see `best_threshold_per_class` in the analysis JSON).
- Precision/recall are computed using class-aware IoU matching with one-to-one assignment.
