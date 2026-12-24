# Pretrained weights

Large checkpoint files live here (typically **gitignored**). Registered assets are listed in [`oriented_det/pretrained/manifest.json`](../oriented_det/pretrained/manifest.json) and downloaded from Hugging Face Hub (`dl4eo/oriented-det-pretrained`). Zoo write-ups: [v0.1.1](https://deeplearning.earth/posts/2026-07-11_oriented-det_v0_1_1_prob_iou_mmrotate_parity_and_the_updated_zoo/) · [v0.2.0](https://deeplearning.earth/posts/2026-08-28_oriented-det_v0_2_0_rotated_fcos_decoded_riou_and_the_updated_zoo/).

## Naming

| Piece | Role | Example |
|-------|------|---------|
| **Manifest slug** | Stable id for `hf://` and `odet pretrained download` | `oriented_rcnn_dota_le90_3x` |
| **`.pth` filename** | Content-addressed blob on disk / Hub | `oriented_rcnn_r50_fpn_dota_le90_3x-3730d3a9.pth` |
| **mAP** | Metadata only (`eval_task1_map50` when present, else `eval_map50`) | See tables below |

**Do not compare manifest `eval_map50` to training `val_map_at_end` mAP, or to official Task 1.** They use different pipelines:

| Metric | Source | Typical use |
|--------|--------|-------------|
| **`eval_task1_map50`** | DOTA v1.0 Task 1 qualification server (hidden test) | **Real DOTA test** — advertised zoo mAP50 when present |
| **`eval_map50`** | `odet preds` on the recipe val split (`make eval-val` / `make metrics`) | **DOTA:** leaky val tiles (train includes val). **HRSC:** held-out ImageSets **test** (not in train) |
| **Periodic mAP during training** | `evaluation.val_map_every_n_epochs` on non-empty val tiles; often GPU-sampled IoU (`val_exact_rotated_iou: false`) | Monitor convergence |
| **Final mAP after training** | `evaluation.val_map_at_end` or `evaluation.test_map` on the best checkpoint; IoU backend is `test_exact_rotated_iou` (null inherits `val_exact_rotated_iou`) | Training log headline number |

Example (Oriented R-CNN 3×): Hub `eval_map50` is **82.92%** from `odet preds` on val tiles using the published `oriented_rcnn_dota_le90_3x` checkpoint. Official Task 1 is **`eval_task1_map50` 74.88%**.

Publish or refresh a checkpoint:

```bash
python tools/publish_checkpoint.py runs/<model>/<run>/checkpoints/best_mAP_*.pth \
  pretrained/<basename_without_hash>
cp runs/<model>/<run>/config.json pretrained/<weight-stem>.json
cp runs/<model>/<run>/train.log pretrained/<weight-stem>.log
```

Then update `oriented_det/pretrained/manifest.json` with the new `filename` and `sha256`.

Upload to Hugging Face Hub (weights plus sidecar `.json` / `.log` when present):

```bash
hf auth login   # once
make upload-pretrained
```

**RetinaNet checkpoint compatibility:** weights trained before the MMRotate parity release (separate cls/reg subnets, 3×3 heads, `LastLevelP6P7` FPN) will not load. Use newly trained or re-published Hub slugs after that release.

Overrides: `HF_REPO_ID=`, `HF_REVISION=`, `HF_COMMIT_MESSAGE=`, `PRETRAINED_DIR=`.

## Download

```bash
odet pretrained list
odet pretrained download oriented_rcnn_dota_le90_3x
odet dota-submit --checkpoint hf://oriented_rcnn_dota_le90_3x \
  --test-dir /path/to/data/DOTA-v1.0/test --output-dir work_dirs/Task1_orcnn
```

```json
"load_from_checkpoint": "hf://oriented_rcnn_dota_le90_3x"
```

Environment overrides: see [oriented_det/pretrained/README.md](../oriented_det/pretrained/README.md).

## DOTA le90 pretrain zoo

**Training split: train+val** (`train` + `val` tile roots). **`make eval-val` is leaky** (mAP on val tiles that were also in train). The **real test is official DOTA v1.0 Task 1** (`make dota-submit`; labels not public). This is DOTA **pretrain** convention, not a fine-tune train/val holdout. HRSC and FAIR1M do **not** train on their test/val holdouts — see [Train / eval splits](../docs/user-guide/data.md#train--eval-splits).

**mAP** below is **official DOTA v1.0 Task 1** when the slug has `eval_task1_map50`. Training-time periodic mAP uses non-empty val tiles only and may be higher.

**Deploy `production.score_threshold`** on DOTA recipes is the eval-val global F1 threshold minus **0.05** (Oriented R-CNN **0.55**, Faster R-CNN **0.6**, RetinaNet OBB **0.25** / HBB **0.35**, FCOS **0.2**, RTMDet **0.45**, YOLO-OBB **0.45**). 3× inherits the 1× floor. `make eval-val` uses **0.05** for every model. `make eval-test` and `test_map` use `evaluation.test_score_threshold` (null → **0.05**). Published `eval_map50` numbers were scored at **0.05** (YOLO-OBB DOTA leaky eval-val **80.13%**; in-train at score ≥ 0.3 was 84.42%). Oriented R-CNN 3× Hub advertises Task 1 **74.88%** (leaky eval-val 82.92%); RetinaNet 3× OBB Hub advertises Task 1 **73.89%** (leaky eval-val 78.56%); FCOS 3× Hub advertises Task 1 **72.91%** (leaky eval-val 82.32%); YOLO-OBB 12× Hub advertises Task 1 **77.80%**; YOLO-OBB 12× MS advertises **79.90%** MS/MS (leaky eval-val **80.65%** at score ≥ 0.3; deploy floor **0.2**). **Finetune from 1×**, not 3× — see [oriented_rcnn/README.md — 1x vs 3x](../configs/oriented_rcnn/README.md#1x-vs-3x).

### Oriented R-CNN R50-FPN

| Slug | Recipe | mAP50 | Config | Final config | Final log |
|------|--------|-------|--------|--------------|-----------|
| `oriented_rcnn_dota_le90_1x` | 1× (12 ep) | **76.73%** official Task 1 | [`dota_le90_1x.json`](../configs/oriented_rcnn/dota_le90_1x.json) | [`oriented_rcnn_r50_fpn_dota_le90_1x-725c244f.json`](./oriented_rcnn_r50_fpn_dota_le90_1x-725c244f.json) | [`oriented_rcnn_r50_fpn_dota_le90_1x-725c244f.log`](./oriented_rcnn_r50_fpn_dota_le90_1x-725c244f.log) |
| `oriented_rcnn_dota_le90_3x` | 3× (36 ep) | **74.88%** official Task 1 | [`dota_le90_3x.json`](../configs/oriented_rcnn/dota_le90_3x.json) | [`oriented_rcnn_r50_fpn_dota_le90_3x-3730d3a9.json`](./oriented_rcnn_r50_fpn_dota_le90_3x-3730d3a9.json) | [`oriented_rcnn_r50_fpn_dota_le90_3x-3730d3a9.log`](./oriented_rcnn_r50_fpn_dota_le90_3x-3730d3a9.log) |

**Finetune from 1×, not 3×.** Official Task 1 AP50 drops (76.73 → 74.88); 3× leaky eval-val (82.92%) is train+val tile memorization (eval-val − Task 1 is 8.0 vs 0.93 on 1×). AP75 is the 3× gain (51.23 vs 50.24) if the target needs tight boxes. See [oriented_rcnn/README.md](../configs/oriented_rcnn/README.md#1x-vs-3x).

### Oriented R-CNN PKINet-v2-S FPN

| Slug | Recipe | mAP50 | Config | Final config | Final log |
|------|--------|-------|--------|--------------|-----------|
| `oriented_rcnn_pkinet_v2_s_dota_le90_1x` | 1× (12 ep) | **76.71%** official Task 1 | [`dota_le90_1x_pkinet_v2_s.json`](../configs/oriented_rcnn/dota_le90_1x_pkinet_v2_s.json) | [`oriented_rcnn_pkinet_v2_s_fpn_dota_le90_1x-65b84229.json`](./oriented_rcnn_pkinet_v2_s_fpn_dota_le90_1x-65b84229.json) | [`oriented_rcnn_pkinet_v2_s_fpn_dota_le90_1x-65b84229.log`](./oriented_rcnn_pkinet_v2_s_fpn_dota_le90_1x-65b84229.log) |
| `oriented_rcnn_pkinet_v2_s_dota_le90_3x` | 3× (36 ep) | **78.52%** official Task 1 | [`dota_le90_3x_pkinet_v2_s.json`](../configs/oriented_rcnn/dota_le90_3x_pkinet_v2_s.json) | [`oriented_rcnn_pkinet_v2_s_fpn_dota_le90_3x-08257642.json`](./oriented_rcnn_pkinet_v2_s_fpn_dota_le90_3x-08257642.json) | [`oriented_rcnn_pkinet_v2_s_fpn_dota_le90_3x-08257642.log`](./oriented_rcnn_pkinet_v2_s_fpn_dota_le90_3x-08257642.log) |

1× AP75 **51.88**, COCO mAP **47.70**. Level with ResNet-50 1× **76.73%** (AP75 50.24, COCO mAP 46.59). No score-0.05 `make eval-val`. In-train leaky val at score ≥ 0.3 was **79.61%**. Report: [`model_analysis.md`](../docs/eval-reports/oriented_rcnn_pkinet_v2_s_dota_le90_1x/model_analysis.md).

3× Hub weights are the final epoch-36 checkpoint. AP75 **55.96**, COCO mAP **50.41**. Ahead of PKINet-v2-S 1× **76.71%** and of the previous single-scale zoo top, YOLO-OBB **77.80%**. No score-0.05 `make eval-val` on these published weights. In-train leaky val at score ≥ 0.3 was **84.30%**. The authors' published number is **80.46%**. Deploy `production.score_threshold` stays **0.55**. Report: [`model_analysis.md`](../docs/eval-reports/oriented_rcnn_pkinet_v2_s_dota_le90_3x/model_analysis.md).

### Oriented R-CNN Swin-T FPN

| Slug | Recipe | mAP50 | Config | Final config | Final log |
|------|--------|-------|--------|--------------|-----------|
| `oriented_rcnn_swin_t_dota_le90_1x` | 1× (12 ep) | **77.53%** official Task 1 | [`dota_le90_1x_swin_t.json`](../configs/oriented_rcnn/dota_le90_1x_swin_t.json) | [`oriented_rcnn_swin_t_fpn_dota_le90_1x-eff7995f.json`](./oriented_rcnn_swin_t_fpn_dota_le90_1x-eff7995f.json) | [`oriented_rcnn_swin_t_fpn_dota_le90_1x-eff7995f.log`](./oriented_rcnn_swin_t_fpn_dota_le90_1x-eff7995f.log) |

AP75 **50.67**, COCO mAP **47.25**. Ahead of ResNet-50 1× **76.73%** (AP75 50.24, COCO mAP 46.59). Leaky `make eval-val` is **81.66%** at score ≥ 0.05 on all 7,669 val tiles. Deploy `production.score_threshold` is **0.55** (this sweep’s best F1 threshold 0.60 − 0.05). The 3× recipe was trained: run `runs/oriented_rcnn/20261219-014113`, epoch 36, official Task 1 **75.70%** (AP75 52.43, COCO mAP 47.58), leaky eval-val **85.94%**. That is below 1× **77.53%**. The 3× weights are not on the Hub. Report: [`model_analysis.md`](../docs/eval-reports/oriented_rcnn_swin_t_dota_le90_1x/model_analysis.md). 3× report: [`model_analysis.md`](../docs/eval-reports/oriented_rcnn_swin_t_dota_le90_3x/model_analysis.md).

### Oriented R-CNN Swin-S FPN

| Slug | Recipe | mAP50 | Config | Final config | Final log |
|------|--------|-------|--------|--------------|-----------|
| `oriented_rcnn_swin_s_dota_le90_1x` | 1× (12 ep) | **76.53%** official Task 1 | [`dota_le90_1x_swin_s.json`](../configs/oriented_rcnn/dota_le90_1x_swin_s.json) | [`oriented_rcnn_swin_s_fpn_dota_le90_1x-4570c622.json`](./oriented_rcnn_swin_s_fpn_dota_le90_1x-4570c622.json) | [`oriented_rcnn_swin_s_fpn_dota_le90_1x-4570c622.log`](./oriented_rcnn_swin_s_fpn_dota_le90_1x-4570c622.log) |

AP75 **51.45**, COCO mAP **47.74**. Below Swin-T 1× **77.53%** (AP75 50.67, COCO mAP 47.25) and ResNet-50 1× **76.73%**. Leaky `make eval-val` is **82.11%** at score ≥ 0.05 on all 7,669 val tiles. Deploy `production.score_threshold` is **0.55** (this sweep’s best F1 threshold 0.60 − 0.05). The 3× recipe is in the tree and has not been trained. Report: [`model_analysis.md`](../docs/eval-reports/oriented_rcnn_swin_s_dota_le90_1x/model_analysis.md).

### Rotated Faster R-CNN R50-FPN

| Slug | Recipe | Official Task 1 | Config | Final config | Final log |
|------|--------|-----------------|--------|--------------|-----------|
| `rotated_faster_rcnn_dota_le90_1x` | 1× ProbIoU main | **74.42%** | [`dota_le90_1x.json`](../configs/rotated_faster_rcnn/dota_le90_1x.json) | [`rotated_faster_rcnn_r50_fpn_dota_le90_1x-1e3dabeb.json`](./rotated_faster_rcnn_r50_fpn_dota_le90_1x-1e3dabeb.json) | [`rotated_faster_rcnn_r50_fpn_dota_le90_1x-1e3dabeb.log`](./rotated_faster_rcnn_r50_fpn_dota_le90_1x-1e3dabeb.log) |
| `rotated_faster_rcnn_dota_le90_3x` | 3× ProbIoU main | **74.48%** | [`dota_le90_3x.json`](../configs/rotated_faster_rcnn/dota_le90_3x.json) | [`rotated_faster_rcnn_r50_fpn_dota_le90_3x-9951acc6.json`](./rotated_faster_rcnn_r50_fpn_dota_le90_3x-9951acc6.json) | [`rotated_faster_rcnn_r50_fpn_dota_le90_3x-9951acc6.log`](./rotated_faster_rcnn_r50_fpn_dota_le90_3x-9951acc6.log) |

**Finetune from 1×, not 3×.** Official Task 1 AP50 is a wash (74.42 vs 74.48); 3× leaky eval-val (83.46%) is train+val tile memorization (eval-val − Task 1 is 9.0 vs 3.1 on 1×). AP75 is the 3× gain (45.39 vs 41.90) if the target needs tight boxes. See [rotated_faster_rcnn/README.md](../configs/rotated_faster_rcnn/README.md#1x-vs-3x-for-finetune).

### Rotated RetinaNet R50-FPN

Hub **1× / 3×** are **OBB** assign (`use_hbb_for_matching: false`, MMRotate `RBboxOverlaps2D`); ahead of MMRotate OBB **68.42%**. Circum-HBB lives at `*_hbb`. See [configs/rotated_retinanet/README.md](../configs/rotated_retinanet/README.md#obb-vs-hbb-assignment).

| Slug | Recipe | Official Task 1 | Config | Final config | Final log |
|------|--------|-----------------|--------|--------------|-----------|
| `rotated_retinanet_dota_le90_1x` | 1× OBB (default) | **71.72%** (eval-val 71.12%) | [`dota_le90_1x.json`](../configs/rotated_retinanet/dota_le90_1x.json) | [`rotated_retinanet_r50_fpn_dota_le90_1x-b9190270.json`](./rotated_retinanet_r50_fpn_dota_le90_1x-b9190270.json) | [`rotated_retinanet_r50_fpn_dota_le90_1x-b9190270.log`](./rotated_retinanet_r50_fpn_dota_le90_1x-b9190270.log) |
| `rotated_retinanet_dota_le90_3x` | 3× OBB | **73.89%** (eval-val 78.56%) | [`dota_le90_3x.json`](../configs/rotated_retinanet/dota_le90_3x.json) | [`rotated_retinanet_r50_fpn_dota_le90_3x-961aaf73.json`](./rotated_retinanet_r50_fpn_dota_le90_3x-961aaf73.json) | [`rotated_retinanet_r50_fpn_dota_le90_3x-961aaf73.log`](./rotated_retinanet_r50_fpn_dota_le90_3x-961aaf73.log) |
| `rotated_retinanet_dota_le90_1x_hbb` | 1× circum-HBB | **67.87%** (eval-val 68.20%) | [`dota_le90_1x_hbb.json`](../configs/rotated_retinanet/dota_le90_1x_hbb.json) | [`rotated_retinanet_r50_fpn_dota_le90_1x_hbb-9eb38d49.json`](./rotated_retinanet_r50_fpn_dota_le90_1x_hbb-9eb38d49.json) | [`rotated_retinanet_r50_fpn_dota_le90_1x_hbb-9eb38d49.log`](./rotated_retinanet_r50_fpn_dota_le90_1x_hbb-9eb38d49.log) |
| `rotated_retinanet_dota_le90_3x_hbb` | 3× circum-HBB | **70.70%** (eval-val 76.51%) | [`dota_le90_3x_hbb.json`](../configs/rotated_retinanet/dota_le90_3x_hbb.json) | [`rotated_retinanet_r50_fpn_dota_le90_3x_hbb-42968545.json`](./rotated_retinanet_r50_fpn_dota_le90_3x_hbb-42968545.json) | [`rotated_retinanet_r50_fpn_dota_le90_3x_hbb-42968545.log`](./rotated_retinanet_r50_fpn_dota_le90_3x_hbb-42968545.log) |

### Rotated FCOS R50-FPN

| Slug | Recipe | Official Task 1 | Config | Final config | Final log |
|------|--------|-----------------|--------|--------------|-----------|
| `rotated_fcos_dota_le90_1x` | 1× decoded rIoU primary | **73.07%** | [`dota_le90_1x.json`](../configs/rotated_fcos/dota_le90_1x.json) | [`rotated_fcos_r50_fpn_dota_le90_1x-a87b6dba.json`](./rotated_fcos_r50_fpn_dota_le90_1x-a87b6dba.json) | [`rotated_fcos_r50_fpn_dota_le90_1x-a87b6dba.log`](./rotated_fcos_r50_fpn_dota_le90_1x-a87b6dba.log) |
| `rotated_fcos_dota_le90_3x` | 3× decoded rIoU | **72.91%** (eval-val 82.32%) | [`dota_le90_3x.json`](../configs/rotated_fcos/dota_le90_3x.json) | [`rotated_fcos_r50_fpn_dota_le90_3x-6e383331.json`](./rotated_fcos_r50_fpn_dota_le90_3x-6e383331.json) | [`rotated_fcos_r50_fpn_dota_le90_3x-6e383331.log`](./rotated_fcos_r50_fpn_dota_le90_3x-6e383331.log) |

### Rotated RTMDet CSPNeXt-S

| Slug | Recipe | Official Task 1 | Config | Final config | Final log |
|------|--------|-----------------|--------|--------------|-----------|
| `rotated_rtmdet_dota_le90_3x` | 3× SS | **77.60%** (eval-val 82.75%) | [`dota_le90_3x_s.json`](../configs/rotated_rtmdet/dota_le90_3x_s.json) | [`rotated_rtmdet_cspnext_s_dota_le90_3x-3f6a1a0b.json`](./rotated_rtmdet_cspnext_s_dota_le90_3x-3f6a1a0b.json) | [`rotated_rtmdet_cspnext_s_dota_le90_3x-3f6a1a0b.log`](./rotated_rtmdet_cspnext_s_dota_le90_3x-3f6a1a0b.log) |
| `rotated_rtmdet_dota_le90_3x_ms` | 3× MS train | **80.13%** MS/MS (MS/SS 78.92%; in-train leaky 90.41%) | [`dota_le90_3x_s_ms.json`](../configs/rotated_rtmdet/dota_le90_3x_s_ms.json) | [`rotated_rtmdet_cspnext_s_dota_le90_3x_ms-9c401932.json`](./rotated_rtmdet_cspnext_s_dota_le90_3x_ms-9c401932.json) | [`rotated_rtmdet_cspnext_s_dota_le90_3x_ms-9c401932.log`](./rotated_rtmdet_cspnext_s_dota_le90_3x_ms-9c401932.log) |

**SS vs MS/SS vs MS/MS:** train and Task 1 test can each be single-scale or multi-scale (rates **0.5 / 1.0 / 1.5**). The MS Hub advertises **MS/MS** (`odet dota-submit --resize-rates 0.5,1.0,1.5`). Same weights under default SS windows are **MS/SS**. See [rotated_rtmdet/README.md](../configs/rotated_rtmdet/README.md#multiscale-ss--msss--msms).

### YOLO-OBB S

| Slug | Recipe | Official Task 1 | Config | Final config | Final log |
|------|--------|-----------------|--------|--------------|-----------|
| `yolo_obb_dota_le90_12x` | 12× from COCO, mosaic on | **77.80%** (leaky eval-val 80.13%) | [`dota_le90_12x_s_coco.json`](../configs/yolo_obb/dota_le90_12x_s_coco.json) | [`yolo_obb_s_dota_le90_12x-fb2a43bd.json`](./yolo_obb_s_dota_le90_12x-fb2a43bd.json) | [`yolo_obb_s_dota_le90_12x-fb2a43bd.log`](./yolo_obb_s_dota_le90_12x-fb2a43bd.log) |
| `yolo_obb_dota_le90_12x_ms` | 12× MS train | **79.90%** MS/MS (MS/SS 76.32%; leaky eval-val 80.65%) | [`dota_le90_12x_s_coco_ms.json`](../configs/yolo_obb/dota_le90_12x_s_coco_ms.json) | [`yolo_obb_s_dota_le90_12x_ms-b6601847.json`](./yolo_obb_s_dota_le90_12x_ms-b6601847.json) | [`yolo_obb_s_dota_le90_12x_ms-b6601847.log`](./yolo_obb_s_dota_le90_12x_ms-b6601847.log) |

`yolo_obb_dota_le90_12x` loads `hf://yolo_obb_coco_300e`. Deploy `production.score_threshold` **0.45**. Report: [`docs/eval-reports/yolo_obb_dota_le90_12x/`](../docs/eval-reports/yolo_obb_dota_le90_12x/model_analysis.md).

`yolo_obb_dota_le90_12x_ms` is the same schedule on multi-scale tiles. Advertised Task 1 is **MS/MS 79.90%** (score **0.01**, NMS **0.3**, helicopter long side under 24 px removed). A plain `odet dota-submit --resize-rates 0.5,1.0,1.5` on these weights is the unmodified **78.14%**. Same weights **MS/SS 76.32%**. The same helicopter cut on that MS/SS submit is **78.05%** (AP75 54.24, COCO 50.53). Deploy `production.score_threshold` stays the recipe **0.2** (no new F1 sweep). Report: [`docs/eval-reports/yolo_obb_dota_le90_12x_ms/`](../docs/eval-reports/yolo_obb_dota_le90_12x_ms/model_analysis.md).

## COCO horizontal pretrain

| Slug | Recipe | mAP | Config | Final config | Final log |
|------|--------|-----|--------|--------------|-----------|
| `yolo_obb_coco_300e` | 300e S horizontal | **0.41** (COCO mAP 0.50:0.95) | [`coco_300e_s.json`](../configs/yolo_obb/coco_300e_s.json) | [`yolo_obb_s_coco_300e-62358604.json`](./yolo_obb_s_coco_300e-62358604.json) | — (train log lost) |

Trunk for `yolo_obb_dota_le90_12x` and `yolo_obb_dota_le90_12x_ms`. Not a DOTA Task 1 weight.

## HRSC2016 le90 zoo

**Training split: ImageSets trainval.** **Eval split: ImageSets test** (453 images; 15 empty) — **held-out**, not in training. Unlike DOTA, `make eval-val` here **is** the real test. Whole-image `keep_ratio` + pad-32 (no native sliding windows).

**mAP** below is **`make eval-val`** mAP50 on that held-out test (rotated IoU ≥ 0.50, `evaluation.final_nms_iou_threshold` **0.1**; recipes and Hub sidecars also set production NMS **0.1**).

**Deploy `production.score_threshold`** on these three HRSC recipes is the eval-val global F1 threshold minus **0.05** (Oriented R-CNN / Faster R-CNN **0.85**, FCOS **0.2**). 3× inherits the 1× floor. `make eval-val` uses **0.05** for every model. `make eval-test` and `test_map` use `evaluation.test_score_threshold` (null → **0.05**). Published `eval_map50` numbers were scored at **0.05**.

### Oriented R-CNN R50-FPN

| Slug | Recipe | held-out test mAP50 | Config | Final config | Final log |
|------|--------|----------------|--------|--------------|-----------|
| `oriented_rcnn_hrsc2016_le90_3x` | 3× keep-ratio + pad-32, rotate ±20° | 90.41% | [`hrsc2016_le90_3x.json`](../configs/oriented_rcnn/hrsc2016_le90_3x.json) | [`oriented_rcnn_r50_fpn_hrsc2016_le90_3x-dd8a195b.json`](./oriented_rcnn_r50_fpn_hrsc2016_le90_3x-dd8a195b.json) | [`oriented_rcnn_r50_fpn_hrsc2016_le90_3x-dd8a195b.log`](./oriented_rcnn_r50_fpn_hrsc2016_le90_3x-dd8a195b.log) |

### Rotated Faster R-CNN R50-FPN

| Slug | Recipe | held-out test mAP50 | Config | Final config | Final log |
|------|--------|----------------|--------|--------------|-----------|
| `rotated_faster_rcnn_hrsc2016_le90_3x` | 3× keep-ratio + pad-32, rotate ±20° | 88.77% | [`hrsc2016_le90_3x.json`](../configs/rotated_faster_rcnn/hrsc2016_le90_3x.json) | [`rotated_faster_rcnn_r50_fpn_hrsc2016_le90_3x-a755ae37.json`](./rotated_faster_rcnn_r50_fpn_hrsc2016_le90_3x-a755ae37.json) | [`rotated_faster_rcnn_r50_fpn_hrsc2016_le90_3x-a755ae37.log`](./rotated_faster_rcnn_r50_fpn_hrsc2016_le90_3x-a755ae37.log) |

### Rotated FCOS R50-FPN

| Slug | Recipe | held-out test mAP50 | Config | Final config | Final log |
|------|--------|----------------|--------|--------------|-----------|
| `rotated_fcos_hrsc2016_le90_3x` | 3× decoded rIoU, rotate ±20° | 88.34% | [`hrsc2016_le90_3x.json`](../configs/rotated_fcos/hrsc2016_le90_3x.json) | [`rotated_fcos_r50_fpn_hrsc2016_le90_3x-ad7b8f44.json`](./rotated_fcos_r50_fpn_hrsc2016_le90_3x-ad7b8f44.json) | [`rotated_fcos_r50_fpn_hrsc2016_le90_3x-ad7b8f44.log`](./rotated_fcos_r50_fpn_hrsc2016_le90_3x-ad7b8f44.log) |

Per-class AP and eval reports: [`docs/eval-reports/`](../docs/eval-reports/) (tracked reports; raw `predictions.json` under gitignored [`predictions/`](../predictions/) for `odet viewer`).
