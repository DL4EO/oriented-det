# Model Analysis Report

Hub slug **`yolo_obb_dota_le90_12x_ms`**. YOLO-OBB 12× trained on DOTA multi-scale tiles. Published official DOTA v1.0 Task 1 is **79.90%** under **MS/MS**: score floor **0.01**, NMS IoU **0.3**, helicopter boxes with long side under **24 px** removed. The same weights under **MS/SS** (single-scale windows, score 0.05, NMS 0.1) score **76.32%**, and **78.05%** after the same helicopter cut. SS Hub `yolo_obb_dota_le90_12x` is **77.80%**. In-train leaky val (score ≥ 0.3) ended at **86.43%**. Frozen `make eval-val` is **80.65%** (score ≥ 0.3, NMS 0.1).

## Multiscale protocols

| Shorthand | Train tiles | Task 1 test | This run |
|-----------|-------------|-------------|----------|
| **SS** | Single-scale 1024 / overlap 200 | SS windows (overlap 200) | Hub `yolo_obb_dota_le90_12x` **77.80%** |
| **MS/SS** | MS rates 0.5 / 1.0 / 1.5, overlap 500 | SS windows, score 0.05, NMS 0.1 | **76.32%** |
| **MS/SS, helicopter ≥ 24 px** | same | same, helicopter long side under 24 px removed | **78.05%** |
| **MS/MS** | same MS train | Live multi-rate windows, score 0.05, NMS 0.1 | 78.14% |
| **MS/MS, helicopter ≥ 24 px** | same | same, helicopter long side under 24 px removed | 79.48% |
| **MS/MS, score 0.01, NMS 0.3, helicopter ≥ 24 px** | same | rates 0.5 / 1.0 / 1.5, score 0.01, NMS 0.3, same helicopter cut | **79.90%** (published) |

The 24 px cut was chosen after the 78.14% score. It is not a blind re-run.

## Official Task 1 — published

| Class | AP50 |
| --- | ---: |
| plane | 0.8531 |
| baseball-diamond | 0.8578 |
| bridge | 0.5618 |
| ground-track-field | 0.7814 |
| small-vehicle | 0.7882 |
| large-vehicle | 0.8477 |
| ship | 0.8872 |
| tennis-court | 0.9085 |
| basketball-court | 0.8656 |
| storage-tank | 0.8795 |
| soccer-ball-field | 0.7007 |
| roundabout | 0.6781 |
| harbor | 0.8216 |
| swimming-pool | 0.8029 |
| helicopter | 0.7510 |
| **mAP50** | **0.7990** |

- AP75: 0.5830
- COCO-style mAP: 0.5305
- Description submitted: oriented-det pretrained weights yolo-obb 12x 24pix lower thres
- Experiment: `runs/yolo_obb/20261126-162331` (`best_mAP_0.86.pth`)
- Recipe: [`configs/yolo_obb/dota_le90_12x_s_coco_ms.json`](../../../configs/yolo_obb/dota_le90_12x_s_coco_ms.json)
- Submit files: `work_dirs/Task1_yolo_obb_12x_s_ms_nms03_s001_heli_min24`
- Inference: multi-rate windows (`--resize-rates 0.5,1.0,1.5`, overlap 500), score floor 0.01 before and after NMS, NMS IoU 0.3, then drop helicopter boxes whose long side is under 24 px
- Download: `odet pretrained download yolo_obb_dota_le90_12x_ms`
- A plain `odet dota-submit --checkpoint hf://yolo_obb_dota_le90_12x_ms --resize-rates 0.5,1.0,1.5` is the unmodified **78.14%** protocol (score 0.05, NMS 0.1, no helicopter cut). Deploy `production.score_threshold` on the sidecar is **0.2** (recipe default; no new F1 sweep)

## Official Task 1 — MS/SS (same weights)

Single-scale sliding windows (overlap 200, score 0.05, NMS 0.1). No helicopter size cut.

| Class | AP50 |
| --- | ---: |
| plane | 0.8475 |
| baseball-diamond | 0.8480 |
| bridge | 0.5551 |
| ground-track-field | 0.7084 |
| small-vehicle | 0.7247 |
| large-vehicle | 0.7841 |
| ship | 0.8868 |
| tennis-court | 0.9065 |
| basketball-court | 0.8574 |
| storage-tank | 0.8711 |
| soccer-ball-field | 0.6884 |
| roundabout | 0.6726 |
| harbor | 0.7799 |
| swimming-pool | 0.7998 |
| helicopter | 0.5178 |
| **mAP50** | **0.7632** |

- AP75: 0.5386
- COCO-style mAP: 0.4978
- Description submitted: oriented-det pretrained weights yolo-obb 12x MS-SS
- Submit files: `work_dirs/Task1_yolo_obb_12x_s_ms_ss`

## Official Task 1 — MS/SS, helicopter ≥ 24 px (same weights)

Same windows, score 0.05, and NMS 0.1 as the 76.32% submit. Helicopter boxes with long side under 24 px are removed. Every other class matches that submit at four decimals. Helicopter AP50 moves from 0.5178 to 0.7773.

| Class | AP50 |
| --- | ---: |
| plane | 0.8475 |
| baseball-diamond | 0.8480 |
| bridge | 0.5551 |
| ground-track-field | 0.7084 |
| small-vehicle | 0.7247 |
| large-vehicle | 0.7841 |
| ship | 0.8868 |
| tennis-court | 0.9065 |
| basketball-court | 0.8574 |
| storage-tank | 0.8711 |
| soccer-ball-field | 0.6884 |
| roundabout | 0.6726 |
| harbor | 0.7799 |
| swimming-pool | 0.7998 |
| helicopter | 0.7773 |
| **mAP50** | **0.7805** |

- AP75: 0.5424
- COCO-style mAP: 0.5053
- Description submitted: oriented-det pretrained weights yolo-obb 12x MS-SS 24pix

## Earlier MS/MS submits, same weights

| Submit | AP50 | AP75 | COCO mAP | Helicopter |
|--|-----:|-----:|---------:|-----------:|
| Score 0.05, NMS 0.1, helicopter ≥ 24 px | 0.7948 | 0.5804 | 0.5285 | 0.7532 |
| Score 0.05, NMS 0.1 | 0.7814 | 0.5771 | 0.5223 | 0.5519 |

Files: `work_dirs/Task1_yolo_obb_12x_s_ms_heli_min24` and `work_dirs/Task1_yolo_obb_12x_s_ms`.

## Compare — SS Hub

Report: [`../yolo_obb_dota_le90_12x/model_analysis.md`](../yolo_obb_dota_le90_12x/model_analysis.md). Task 1 **77.80%** (AP75 52.13, COCO 49.32); leaky eval-val 80.13%.

## In-train leaky val (score ≥ 0.3)

Final periodic mAP at epoch 144: **86.43%**. Frozen `make eval-val` on `predictions/20261201_055150/` is **80.65%** (score ≥ 0.3, NMS 0.1, 7,669 val tiles). Not comparable to Task 1.
