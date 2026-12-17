# Model Analysis Report

Hub slug **`oriented_rcnn_pkinet_v2_s_dota_le90_1x`**. Official DOTA v1.0 Task 1 **76.71%** (AP75 51.88, COCO mAP 47.70). ResNet-50 Oriented R-CNN 1× is **76.73%** (AP75 50.24, COCO mAP 46.59). Deploy `production.score_threshold` stays **0.55**, inherited from the ResNet-50 1× recipe. No new F1 sweep was run.

There is no score-0.05 `make eval-val` for this checkpoint. In-train leaky val at score ≥ 0.3 was **79.61%** on non-empty tiles. That number is not `eval_map50`.

## Model metadata

- Experiment dir: `runs/oriented_rcnn/20261205-050225`
- Checkpoint: `runs/oriented_rcnn/20261205-050225/checkpoints/best_mAP_0.80.pth`
- Config: `configs/oriented_rcnn/dota_le90_1x_pkinet_v2_s.json`
- Schedule: 12 epochs, AdamW 0.0001. Finished 2026-12-06.
