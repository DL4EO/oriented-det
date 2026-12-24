# oriented_rcnn_swin_t_dota_le90_3x

Swin-T Oriented R-CNN 3×, run `runs/oriented_rcnn/20261219-014113`, checkpoint `best_mAP_0.85.pth` (epoch 36). Official DOTA v1.0 Task 1 is **75.70%** (AP75 52.43, COCO mAP 47.58). Leaky `make eval-val` is **85.94%** at score ≥ 0.05 on all 7,669 val tiles.

Swin-T 1× stays the advertised checkpoint: Hub `oriented_rcnn_swin_t_dota_le90_1x`, Task 1 **77.53%**. This 3× result is not published on the Hub.

Report: [`model_analysis.md`](model_analysis.md).
