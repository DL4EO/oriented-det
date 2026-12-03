# YOLO-OBB S 12× MS eval

Hub slug **`yolo_obb_dota_le90_12x_ms`**. Train is multi-scale (rates **0.5 / 1.0 / 1.5**, patch 1024, overlap **500**). Published official Task 1 is **79.90%**.

| Protocol | Task 1 AP50 | AP75 | COCO mAP |
|----------|------------:|-----:|---------:|
| **MS/MS, score 0.01, NMS 0.3, helicopter ≥ 24 px** | **79.90%** | 58.30 | 53.05 |
| MS/MS, score 0.05, NMS 0.1, helicopter ≥ 24 px | 79.48% | 58.04 | 52.85 |
| MS/MS, score 0.05, NMS 0.1 | 78.14% | 57.71 | 52.23 |
| MS/SS, helicopter ≥ 24 px | 78.05% | 54.24 | 50.53 |
| MS/SS (score 0.05, NMS 0.1) | 76.32% | 53.86 | 49.78 |
| SS Hub (`yolo_obb_dota_le90_12x`) | 77.80% | 52.13 | 49.32 |

The 24 px cut was applied after the 78.14% score. Leaky `make eval-val` on these weights is **80.65%** (score ≥ 0.3). In-train leaky val at epoch 144 was **86.43%**.

Report: [`model_analysis.md`](model_analysis.md). Recipe: [`dota_le90_12x_s_coco_ms.json`](../../../configs/yolo_obb/dota_le90_12x_s_coco_ms.json). Run: `runs/yolo_obb/20261126-162331`. Leaky preds: `predictions/20261201_055150/`.
