# Model Analysis Report

Hub slug **`oriented_rcnn_pkinet_v2_s_dota_le90_3x`**. Official DOTA v1.0 Task 1 **78.52%** (AP75 55.96, COCO mAP 50.41). This is the final epoch-36 checkpoint. PKINet-v2-S 1× is **76.71%** (AP75 51.88, COCO mAP 47.70). The authors' published PKINet-v2-S Oriented R-CNN number is **80.46%**. Deploy `production.score_threshold` stays **0.55**, inherited from the 1× recipe. No new F1 sweep was run on these weights.

There is no score-0.05 `make eval-val` for this published checkpoint. In-train leaky val at score ≥ 0.3 was **84.30%** on non-empty tiles at epoch 36. That number is not `eval_map50`.

The epoch-32 `best_mAP_0.84.pth` checkpoint scored **78.21%** Task 1 (AP75 55.29, COCO mAP 49.92) and leaky eval-val **84.63%** at score ≥ 0.05. Those numbers belong to that other checkpoint.

## Official Task 1 (hidden test)

Submitted as “oriented-det pretrained weights ORCNN PKINet v2 S 3x final”. Server result, 2026-12-22.

| Class | AP50 |
| --- | ---: |
| plane | 0.8960 |
| baseball-diamond | 0.8563 |
| bridge | 0.5741 |
| ground-track-field | 0.7387 |
| small-vehicle | 0.7552 |
| large-vehicle | 0.7883 |
| ship | 0.8872 |
| tennis-court | 0.9055 |
| basketball-court | 0.8711 |
| storage-tank | 0.8686 |
| soccer-ball-field | 0.6969 |
| roundabout | 0.6673 |
| harbor | 0.7810 |
| swimming-pool | 0.7351 |
| helicopter | 0.7571 |
| **mAP50** | **0.7852** |

- AP75: 0.5596
- COCO-style mAP: 0.5041

## Model metadata

- Experiment dir: `runs/oriented_rcnn/20261217-052101`
- Checkpoint: `runs/oriented_rcnn/20261217-052101/checkpoints/checkpoint_epoch_0035.pth`
- Published file: `pretrained/oriented_rcnn_pkinet_v2_s_fpn_dota_le90_3x-08257642.pth`
- Config: `configs/oriented_rcnn/dota_le90_3x_pkinet_v2_s.json`
- Schedule: 36 epochs, AdamW 0.0001, batch 4 with 2 accumulated steps. Finished 2026-12-22.
