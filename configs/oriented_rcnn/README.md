# Oriented R-CNN

See the [main README](../../README.md) for installation and [configs/README.md](../README.md) for config layout.

> [Oriented R-CNN for Object Detection](https://openaccess.thecvf.com/content/ICCV2021/papers/Xie_Oriented_R-CNN_for_Object_Detection_ICCV_2021_paper.pdf)

<!-- [ALGORITHM] -->

## Abstract

Current state-of-the-art two-stage detectors generate oriented proposals through time-consuming schemes. This diminishes the detectors' speed, thereby becoming the computational bottleneck in advanced oriented object detection systems. This work proposes an effective and simple oriented object detection framework, termed Oriented R-CNN, which is a general two-stage oriented detector with promising accuracy and efficiency. To be specific, in the first stage, we propose an oriented Region Proposal Network (oriented RPN) that directly generates high-quality oriented proposals in a nearly cost-free manner. The second stage is oriented R-CNN head for refining oriented Regions of Interest (oriented RoIs) and recognizing them.

## Architecture Overview

Oriented R-CNN is a two-stage detector that addresses the computational bottleneck in oriented proposal generation. The architecture consists of:

### Stage 1: Oriented RPN

The oriented RPN in this codebase follows the Oriented R-CNN paper: it starts from **horizontal anchors** (axis‑aligned, angle = 0) and uses a **midpoint offset representation** to obtain oriented proposals:

- **Anchor Design**: Uses horizontal anchors with 3 aspect ratios (1:2, 1:1, 2:1) at each spatial location across FPN levels {P2, P3, P4, P5, P6}
- **Anchor Scales**: Anchor areas are 32², 64², 128², 256², 512² pixels on respective FPN levels
- **RPN Head**: Lightweight fully-convolutional network with:
  - Shared 3×3 convolutional layer
  - Classification branch: outputs objectness scores (1 channel per anchor)
  - Regression branch: outputs 6 parameters per anchor (δx, δy, δw, δh, δα, δβ)
- **Parameter Efficiency**: Uses approximately 1/3000 the parameters of RoI Transformer+ and 1/15 of rotated RPN

### Stage 2: Oriented R-CNN Head

The second stage refines oriented proposals and performs classification:

- **Rotated RoIAlign**: Extracts rotation-invariant features from oriented proposals
  - Converts oriented proposals (parallelograms) to oriented rectangles by extending the shorter diagonal
  - Projects oriented rectangles to feature maps using rotation transformation
  - Divides each RoI into m×m grids (default m=7) and samples features using bilinear interpolation
  - Processes boxes in chunks for memory efficiency during training
- **Classification**: Predicts probability over K+1 classes (K object classes + background)
- **Regression**: Refines oriented bounding boxes for each object class (class-agnostic regression)

## Midpoint Offset Representation

The key innovation of Oriented R-CNN is the **midpoint offset representation** for oriented objects. An oriented bounding box is represented by 6 parameters:

**O = (x, y, w, h, Δα, Δβ)**

Where:
- **(x, y)**: Center coordinates of the external rectangle (axis-aligned bounding box)
- **(w, h)**: Width and height of the external rectangle
- **Δα**: Offset of the top vertex (v₁) relative to the midpoint of the top side (x, y - h/2)
- **Δβ**: Offset of the right vertex (v₂) relative to the midpoint of the right side (x + w/2, y)

The four vertices of the oriented box are computed as:
- v₁ = (x + Δα, y - h/2)
- v₂ = (x + w/2, y + Δβ)
- v₃ = (x - Δα, y + h/2)
- v₄ = (x - w/2, y - Δβ)

**Encoding Process** (from horizontal proposal to oriented box):
Given a horizontal proposal (px, py, pw, ph) and ground-truth oriented box O = (xg, yg, wg, hg, Δαg, Δβg):
- dx = (xg - px) / pw
- dy = (yg - py) / ph
- dw = log(wg / pw)
- dh = log(hg / ph)
- da = (ga - gx) / gw, where ga is the x-coordinate of the top vertex
- db = (gb - gy) / gh, where gb is the y-coordinate of the right vertex

**Decoding Process** (from horizontal proposal + deltas to oriented box):
Given horizontal proposal (px, py, pw, ph) and deltas (dx, dy, dw, dh, da, db):
- gx = px + pw × dx
- gy = py + ph × dy
- gw = pw × exp(dw)
- gh = ph × exp(dh)
- ga = gx + da × gw (top vertex x-coordinate)
- gb = gy + db × gh (right vertex y-coordinate)
- Then reconstruct the oriented box from these parameters

This representation:
- Inherits the horizontal regression mechanism from Faster R-CNN
- Provides bounded constraints for predicting oriented proposals (Δα, Δβ are bounded to [-0.5, 0.5])
- Enables efficient proposal generation without dense rotated anchors
- Uses approximately 1/3000 the parameters of RoI Transformer+ and 1/15 of rotated RPN

## Implementation Details

### Model Variants

This repository exposes two MMRotate‑style two‑stage detectors:

1. **`OrientedRCNN`** (paper-faithful)
   - Stage 1: **6D midpoint RPN** (axis‑aligned anchors, predicts midpoint deltas directly and is supervised in the RPN loss)
   - Stage 2: Rotated RoIAlign + oriented ROI head

2. **`RotatedFasterRCNN`** (MMRotate-style)
   - Stage 1: Horizontal RPN (xyxy proposals)
   - Stage 2: Horizontal RoIAlign + rotated box regression

### Alignment with Original Paper

Our `OrientedRCNN` implementation aligns with the original Oriented R-CNN paper (ICCV 2021):

1. **Horizontal Anchors**: Uses axis-aligned anchors (not rotated anchors) with standard aspect ratios
   - Default configs in `configs/_base_/models/oriented_rcnn_r50.json`:  
     `anchor_scales=[8]`, `anchor_ratios=[0.5, 1.0, 2.0]` (horizontal RPN priors; fixed in code)
2. **6-Parameter Regression**: RPN regression branch outputs 6 parameters (dx, dy, dw, dh, da, db) via `MidpointOffsetCoder`
3. **Two-Stage Design**: 6D midpoint RPN → oriented proposals → Oriented ROI head
4. **Rotated RoIAlign**: Uses oriented ROI alignment to extract rotation-invariant features

### Alignment with MMRotate

Our implementation is compatible with MMRotate's Oriented R-CNN implementation:

- **RPN Stage**:
  - Horizontal RPN priors (not configurable via JSON).
  - Regression outputs **6 parameters** (dx, dy, dw, dh, da, db) and is trained with `MidpointOffsetCoder`.

- **ROI Head**:
  - Uses `DeltaXYWHTRBBoxCoder`-style targets with optional `proj_xy`.
  - Parity config sets `roi_proj_xy=true`, `roi_norm_factor=null`, and `edge_swap=true`.

## Config files in this folder

| File | Purpose |
|------|---------|
| [`dota_le90_1x.json`](./dota_le90_1x.json) | **Full DOTA 1× recipe** — Smooth L1 main + ProbIoU aux (`roi_box_reg_aux_weight` 0.1). Official Task 1 **76.73%** (AP75 50.24). Deploy `production.score_threshold` **0.55** (eval-val F1 0.60 − 0.05). Hub: `oriented_rcnn_dota_le90_1x`. |
| [`dota_le90_3x.json`](./dota_le90_3x.json) | **3× DOTA pretrain** — inherits 1×; 36 epochs, milestones [24, 33]. Deploy `production.score_threshold` **0.55** (eval-val F1 0.60 − 0.05). Hub: `oriented_rcnn_dota_le90_3x`. **Advertised zoo / finetune init is 1×** — see [1x vs 3x](#1x-vs-3x). |
| [`dota_le90_3x_pkinet_s.json`](./dota_le90_3x_pkinet_s.json) | **PKINet-S (v1), 3×** — inherits 1×; 36 epochs, milestones [24, 33]. Stays untrained. The authors' Oriented R-CNN Task 1 is **78.39%** for PKINet-S and **80.46%** for PKINet-v2-S. See [PKINet-S](#pkinet-s-3x). |
| [`dota_le90_1x_pkinet_v2_s.json`](./dota_le90_1x_pkinet_v2_s.json) | **PKINet-v2-S, 1×** — inherits 1×; AdamW 0.0001. Official Task 1 **76.71%** (AP75 51.88, COCO mAP 47.70). ResNet-50 1× is **76.73%** (AP75 50.24). The published **80.46%** is the authors' 36-epoch recipe. See [PKINet-v2-S](#pkinet-v2-s-1x). |
| [`dota_le90_3x_pkinet_v2_s.json`](./dota_le90_3x_pkinet_v2_s.json) | **PKINet-v2-S, 3×** — the authors' 36-epoch schedule (milestones [24, 33], AdamW 0.0001, flips at 0.25, rotate p=0.5 ±180°) with this repo's Smooth L1 + ProbIoU aux and DOTA tile stats. Batch 4 with 2 accumulated steps stands in for 4×2. Final epoch official Task 1 **78.52%** (AP75 55.96, COCO mAP 50.41). Hub: `oriented_rcnn_pkinet_v2_s_dota_le90_3x`. The authors' published number is **80.46%**. See [PKINet-v2-S 3×](#pkinet-v2-s-3x). |
| [`dota_le90_1x_swin_t.json`](./dota_le90_1x_swin_t.json) | **Swin-T, 1×** — inherits 1×; AdamW 0.0001, norm decay 0. Official Task 1 **77.53%** (AP75 50.67, COCO mAP 47.25). Hub: `oriented_rcnn_swin_t_dota_le90_1x`. See [Swin-T](#swin-t). |
| [`dota_le90_3x_swin_t.json`](./dota_le90_3x_swin_t.json) | **Swin-T, 3×** — inherits the 1× Swin recipe; 36 epochs, milestones [24, 33]. Official Task 1 **75.70%** (AP75 52.43, COCO mAP 47.58). Below Swin-T 1× **77.53%**. Not on the Hub. See [Swin-T](#swin-t). |
| [`dota_le90_1x_swin_s.json`](./dota_le90_1x_swin_s.json) | **Swin-S, 1×** — inherits the Swin-T 1× recipe and swaps the backbone. Official Task 1 **76.53%** (AP75 51.45, COCO mAP 47.74). Hub: `oriented_rcnn_swin_s_dota_le90_1x`. See [Swin-S](#swin-s). |
| [`dota_le90_3x_swin_s.json`](./dota_le90_3x_swin_s.json) | **Swin-S, 3×** — inherits the Swin-T 3× recipe and swaps the backbone. Not trained. See [Swin-S](#swin-s). |
| [`hrsc2016_le90_1x.json`](./hrsc2016_le90_1x.json) | **1× HRSC2016** — native XML loader, single-class ship, `keep_ratio` + pad-32, H+V+diagonal flips (random rotate **off**), Smooth L1 + ProbIoU aux (`roi_box_reg_aux_weight` 0.1); model/eval-val/production NMS **0.1**, `max_detections_per_image` **2000**. Deploy `production.score_threshold` **0.85** (eval-val F1 0.90 − 0.05). |
| [`hrsc2016_le90_3x.json`](./hrsc2016_le90_3x.json) | **3× HRSC2016** — inherits 1×; 36 epochs, milestones [24, 33], `lr_scheduler_gamma` 0.1, random rotate p=0.5 **±20°**. Hub: `oriented_rcnn_hrsc2016_le90_3x`. |
| [`hrsid_le90_1x.json`](./hrsid_le90_1x.json) | **1× HRSID** — native COCO, keep-ratio 800 + pad-32, finetune `hf://oriented_rcnn_dota_le90_1x` (1-way ship re-init). 12 epochs. Wei HBB AP50 **>84.7%**; OrientedDet OBB not yet run. No Hub. |

### PKINet-S 3×

[`dota_le90_3x_pkinet_s.json`](./dota_le90_3x_pkinet_s.json) inherits the DOTA 1× recipe and swaps in PKINet-S on the repo 3× schedule (36 epochs, milestones [24, 33]). This recipe stays untrained. The authors' published Oriented R-CNN Task 1 is **78.39%** for PKINet-S and **80.46%** for PKINet-v2-S. PKINet-v2-S 3× is trained; see [PKINet-v2-S 3×](#pkinet-v2-s-3x). The recipe does not claim the 78.39% result. The gaps versus that published setup are below.

Download the ImageNet-300e PKINet-S backbone from the [PKINet model zoo](https://github.com/PKINet/PKINet) (PKINet-S backbone, ImageNet, 300 epochs). That link is a share page, not a direct file. A maintainer mirror is on [Baidu Pan](https://pan.baidu.com/s/1ZGVE4g1-ww00pBEfbZPWhQ?pwd=raem) (issue 7, password `raem`). The recipe reads `pretrained/pkinet_s_pretrain.pth` from the repository root. The zoo file is an MMEngine checkpoint; the loader keeps the tensors and ignores the logged buffers.

```bash
odet train --config configs/oriented_rcnn/dota_le90_3x_pkinet_s.json
```

Single L4, batch 2, AMP off, several days. A fresh start raises if the ImageNet file is missing. Resume from a full detector checkpoint does not read it. A selective restore (`load_include_prefixes` / `load_exclude_prefixes`) still does. If batch 2 runs out of memory, turn `use_amp` on before lowering the batch size.

`make eval-val` on this recipe is leaky: the 1× dataset puts val tiles in train. The number that counts is official Task 1.

Differences from the published setup:

- **Schedule.** The published config is `schedule_30e`: 30 epochs, milestones [16, 22, 27]. This recipe uses the repo 3× schedule: 36 epochs, milestones [24, 33].
- **Batch size.** The official comments say 4 GPUs × 2 images (batch 8) with SyncBN at LR 0.0002. This recipe is batch 2 with plain BN, so BN statistics come from 2 images and there are 4× as many optimizer steps at the same LR. This is the largest gap.
- **BN constants.** The official detection config swaps in SyncBN without eps or momentum, so it trained at PyTorch defaults (1e-5, 0.1). This recipe uses the backbone defaults, 0.001 / 0.03.
- **ROI loss.** `dota_le90_1x.json` carries a ProbIoU auxiliary loss at weight 0.1. The published head is Smooth L1 only.
- **Warmup.** This repo ramps LR from 0 over 500 steps. The official schedule starts at one third.

### PKINet-v2-S 1×

[`dota_le90_1x_pkinet_v2_s.json`](./dota_le90_1x_pkinet_v2_s.json) inherits the DOTA 1× recipe and swaps in PKINet-v2-S with the official v2 AdamW settings (lr 0.0001, weight decay 0.05, betas 0.9 / 0.999). Norm and bias decay stay at 1. Random rotate stays off, matching the official 30-epoch v2 config and this repo's ResNet-50 1× run.

Run `runs/oriented_rcnn/20261205-050225` (`best_mAP_0.80.pth`, epoch 12) scores **76.71%** official DOTA-v1.0 Task 1 (AP75 **51.88**, COCO mAP **47.70**). ResNet-50 1× is **76.73%** (AP75 50.24, COCO mAP 46.59). AP50 is a tie; localization is ahead. In-train leaky val at score ≥ 0.30 was **79.61%**, 2.90 points above the hidden test. Hub slug: `oriented_rcnn_pkinet_v2_s_dota_le90_1x`. The published PKINet-v2-S number is **80.46%**, from a 36-epoch recipe with random rotate at batch 8. This 1× run does not claim that result.

The recipe reads `pretrained/pkinet-v2-s_pretrain.pth.tar` from the repository root (PKINet-v2-S ImageNet, from the [PKINet model zoo](https://github.com/PKINet/PKINet)).

```bash
odet train --config configs/oriented_rcnn/dota_le90_1x_pkinet_v2_s.json
```

Single L4, batch 2, AMP off, about two days if an epoch stays near four hours. A fresh start raises if the ImageNet file is missing. Resume from a full detector checkpoint does not read it. A selective restore (`load_include_prefixes` / `load_exclude_prefixes`) still does. If batch 2 runs out of memory, turn `use_amp` on before lowering the batch size.

`make eval-val` on this recipe is leaky: the 1× dataset puts val tiles in train. The number that counts is official Task 1.

Differences from the published setup:

- **Schedule.** The published config is 36 epochs with milestones [24, 33] and random rotate (p 0.5, ±180°, storage-tank and roundabout at right angles). This recipe is the repo 1× schedule: 12 epochs, milestones [8, 11], flips only.
- **Batch size.** The official comment is lr 0.0001 at 4 GPUs × 2 images (batch 8) with SyncBN. This recipe is batch 2 with plain BN, so BN statistics come from 2 images and there are 4× as many optimizer steps at the same LR.
- **Warmup.** This repo ramps LR from 0 over 500 steps. The official schedule starts at one third.
- **ROI loss.** `dota_le90_1x.json` carries a ProbIoU auxiliary loss at weight 0.1. The published head is Smooth L1 only.

### PKINet-v2-S 3×

[`dota_le90_3x_pkinet_v2_s.json`](./dota_le90_3x_pkinet_v2_s.json) is the PKINet-v2-S 3× recipe. PKINet-S (v1) stays untrained: the authors' Oriented R-CNN Task 1 is **80.46%** for PKINet-v2-S and **78.39%** for PKINet-S. This recipe is the closest single-L4 match to [`pkinet-v2-s_fpn_o-rcnn_3x_dotav1-ss_le90.py`](https://github.com/PKINet/PKINet/blob/main/configs/pkinet-v2/pkinet-v2-s_fpn_o-rcnn_3x_dotav1-ss_le90.py), the run published at **80.46%** DOTA-v1.0 Task 1. It inherits the 1× v2 backbone and AdamW settings, then follows that config:

- **Schedule.** 36 epochs, milestones [24, 33], gamma 0.1. Warmup is 500 optimizer steps starting at one third of the base LR (`lr_warmup_start_factor` 1/3), the same as `warmup_ratio=1/3`.
- **Augmentation.** Horizontal, vertical, and diagonal flips each at probability 0.25. Random rotate p=0.5, ±180°, with storage-tank and roundabout restricted to 90° steps (`PolyRandomRotate`, `rect_classes` 9 and 11). A box whose center leaves the tile is dropped. On 4,000 training tiles that is 3.3% of the boxes, and 1.0% of the tiles keep their un-rotated version because no box would remain.
- **Effective batch 8.** Batch 4 with `gradient_accumulation_steps` 2, and `lr_scaling_with_accumulation` set to `"none"`, so AdamW stays at 0.0001. The official run is 4 GPUs × 2 images at that rate. One epoch is about 1,712 optimizer steps instead of 6,846. Warmup is 500 optimizer steps, 4,000 images, the same as the official 500 iterations.

Kept from the 1× v2 run, on purpose:

- **ROI loss.** Smooth L1 plus a ProbIoU auxiliary at weight 0.1. The published head is Smooth L1 only.
- **Normalization.** DOTA tile mean and std from [`dota_le90.json`](../_base_/datasets/dota_le90.json). The official config uses ImageNet mean and std.

Validation stays every 4 epochs. The official config evaluates every 3. That cadence does not change the weights.

```bash
odet train --config configs/oriented_rcnn/dota_le90_3x_pkinet_v2_s.json
```

Run `runs/oriented_rcnn/20261217-052101` finished 36 epochs in 4d 23h. The published Hub checkpoint is the final epoch, `checkpoint_epoch_0035.pth`. Official Task 1 is **78.52%** (AP75 **55.96**, COCO mAP **50.41**). That is 1.81 points above PKINet-v2-S 1× **76.71%**, and 1.94 points below the authors' **80.46%**. The epoch-32 `best_mAP_0.84.pth` checkpoint scored **78.21%** Task 1. In-train leaky val at score ≥ 0.30 was **84.30%** at epoch 36. There is no score-0.05 `make eval-val` on the published final weights. Hub slug: `oriented_rcnn_pkinet_v2_s_dota_le90_3x`. Deploy `production.score_threshold` stays **0.55**.

`make eval-val` on this recipe is leaky: the dataset puts val tiles in train. The number that counts is official Task 1.

Still different from the published run:

- **Batch-norm statistics** come from 4 images. The official SyncBN batch is 8. One GPU makes SyncBN the same as BN, so the recipe leaves BN as it is.
- **Batch 8 does not fit.** The backbone forward filled 21.75 GB and the run died on batch 0. Batch 4 with AMP off peaked at 17.2 GB of 23.0 GB.
- **AMP stays off.** AMP runs out of memory on this L4 at batch 2 (11.6 GB with AMP off): under autocast the oriented ROI Align copies the feature map once per ROI, 2 GiB for each chunk of 32 ROIs.

### Swin-T

[`dota_le90_1x_swin_t.json`](./dota_le90_1x_swin_t.json) inherits the DOTA 1× recipe and swaps in Swin-T. Run `runs/oriented_rcnn/20261207-071854` reaches **77.53%** official Task 1 (AP75 50.67, COCO mAP 47.25), ahead of ResNet-50 1× **76.73%** (AP75 50.24, COCO mAP 46.59). Hub slug: `oriented_rcnn_swin_t_dota_le90_1x`. Leaky `make eval-val` is **81.66%** at score ≥ 0.05 (all 7,669 val tiles). In-train periodic mAP was **81.59%** at score ≥ 0.3 on non-empty tiles only. [`dota_le90_3x_swin_t.json`](./dota_le90_3x_swin_t.json) inherits the 1× Swin recipe and sets 36 epochs with milestones [24, 33]. Run `runs/oriented_rcnn/20261219-014113` finished in 5d 5h. Epoch 36 (`best_mAP_0.85.pth`) is the best in-train checkpoint: leaky val mAP at score ≥ 0.3 rose through epoch 36 (**85.16%**). Official Task 1 is **75.70%** (AP75 **52.43**, COCO mAP **47.58**), 1.83 points below Swin-T 1× **77.53%**. AP75 is 1.76 points above 1×. Leaky `make eval-val` is **85.94%** at score ≥ 0.05. The advertised Swin-T checkpoint stays 1×. These 3× weights are not on the Hub. Report: [`docs/eval-reports/oriented_rcnn_swin_t_dota_le90_3x/model_analysis.md`](../../docs/eval-reports/oriented_rcnn_swin_t_dota_le90_3x/model_analysis.md).

MMRotate ships `oriented_rcnn_swin_tiny_fpn_1x_dota_le90.py` with no published result. Its README and metafile list ResNet-50 only (**75.69**). This recipe cites no external number. Optimizer, learning rate, batch 2, drop-path (peak 0.2), grad clip 35, and the 256-d FPN with a max-pool level match that config.

```bash
odet train --config configs/oriented_rcnn/dota_le90_1x_swin_t.json
```

ImageNet weights are torchvision `Swin_T_Weights.IMAGENET1K_V1`, downloaded on a fresh start. A full detector checkpoint skips that download. `pretrained_backbone_path` stays unset.

Differences from the MMRotate config:

- **ImageNet weights.** Torchvision `IMAGENET1K_V1`, not the Microsoft `swin_tiny_patch4_window7_224.pth`.
- **ROI loss.** ProbIoU auxiliary at weight 0.1. The MMRotate head is Smooth L1 only.
- **Warmup.** LR ramps from 0 over 500 steps. MMRotate starts at one third.

Norm decay is 0, including each `relative_position_bias_table`. Bias decay stays 1. `frozen_stages` is null: the 1× base freezes one ResNet stage, and Swin rejects that.

### Swin-S

[`dota_le90_1x_swin_s.json`](./dota_le90_1x_swin_s.json) inherits the Swin-T 1× recipe and sets `backbone` to `swin_s`. Run `runs/oriented_rcnn/20261216-035502` reaches **76.53%** official Task 1 (AP75 51.45, COCO mAP 47.74), below Swin-T 1× **77.53%** (AP75 50.67, COCO mAP 47.25) and ResNet-50 1× **76.73%**. Hub slug: `oriented_rcnn_swin_s_dota_le90_1x`. Leaky `make eval-val` is **82.11%** at score ≥ 0.05 (all 7,669 val tiles). In-train periodic mAP was **82.17%** at score ≥ 0.3 on non-empty tiles only. [`dota_le90_3x_swin_s.json`](./dota_le90_3x_swin_s.json) inherits the 3× Swin-T recipe and swaps the backbone. It has not been trained.

Swin-S keeps the Swin-T channels (96 / 192 / 384 / 768) and window size 7. Stage 3 grows from 6 blocks to 18, and torchvision's drop-path peak is 0.3 instead of 0.2. ImageNet weights are `Swin_S_Weights.IMAGENET1K_V1`, downloaded on a fresh start. A full detector checkpoint skips that download. `pretrained_backbone_path` stays unset. Optimizer, learning rate, batch 2, grad clip 35, and the 256-d FPN with a max-pool level stay as in the Swin-T recipe.

```bash
odet train --config configs/oriented_rcnn/dota_le90_1x_swin_s.json
```

Norm decay is 0, including each of the 24 `relative_position_bias_table` parameters. `frozen_stages` is null.

### Loss Functions

**RPN Loss**:
- Classification: Cross-entropy loss for objectness prediction
- Regression: Smooth L1 loss for 6D midpoint-offset regression (dx, dy, dw, dh, da, db)

**ROI Loss**:
- Classification: Cross-entropy loss (or focal loss with `roi_loss_type="focal"`)
- Regression: Smooth L1 loss for oriented box refinement (5 parameters: dx, dy, dw, dh, da)

### Anchor Assignment Strategy

Following the paper's design:
- **Positive anchors**: IoU > 0.7 with ground-truth external rectangle, OR highest IoU > 0.3
- **Negative anchors**: IoU < 0.3 with all ground-truth boxes
- **Invalid anchors**: Ignored during training (0.3 ≤ IoU ≤ 0.7, not highest)

Note: IoU computation uses the **external rectangles** (axis-aligned bounding boxes) of oriented ground-truth boxes, not the oriented boxes themselves.

**Train-time matching:** RPN uses **HBB IoU** on external rectangles (`use_hbb_for_matching: true`, paper design). ROI stage uses **rotated IoU** by default (`roi_use_hbb_for_matching: false`, MMRotate `RBboxOverlaps2D`). Set `roi_use_hbb_for_matching: true` only if you need legacy HBB ROI assignment.

### Training Configuration

Default hyperparameters (DOTA dataset):
- **Learning rate**: 0.005 (initial), divided by 10 at epochs 8 and 11
- **Optimizer**: SGD with momentum 0.9, weight decay 0.0001
- **Batch size**: 2 (MMRotate default; see **Throughput** below)
- **Epochs**: 12
- **Image size**: 1024×1024 patches (stride 824, overlap 200)
- **Data augmentation**: Horizontal and vertical flipping

### Throughput and batch size

Oriented R-CNN is slower per step than Rotated Faster R-CNN (~2–3×) because **`OrientedROIAlign`** (rotated `grid_sample` over ~2000 proposals/image) dominates — not anchor/proposal IoU matching.

| Setting | Guidance |
|---------|----------|
| **`batch_size: 2`** | Default in DOTA recipes; matches MMRotate; safe on 24 GB GPUs (e.g. L4). |
| **Larger batch (4+)** | Can improve GPU utilization **if memory allows**. Memory scales roughly with `batch_size × rpn_post_nms_top_n` RoIs. Try `batch_size: 4` with **`use_amp: true`** first; batch 6 is unlikely to fit without lowering `rpn_post_nms_top_n` or `roi_batch_size_per_image`. |
| **Learning rate** | If you increase batch size, scale LR linearly (e.g. bs 4 → `learning_rate: 0.01` at the reference bs 2). |
| **vs RetinaNet batch 6** | One-stage RetinaNet has no per-image RoI align over thousands of proposals; Oriented R-CNN usually **cannot** use the same batch size on the same GPU. |

**Do not** disable HBB matching on the RPN for speed experiments — ROI rotated IoU is already the default at stage 2.

### Inference Configuration

- **Training validation** (`model.*`): poly NMS IoU **0.1**; RPN top-2000, horizontal NMS 0.8
- **eval-val / Hub mAP** (`evaluation.final_nms_iou_threshold: 0.1`): MMRotate test-cfg NMS for `odet preds` / `make eval-val` (DOTA + HRSC)
- **Production / deploy** (`production.*`): poly NMS IoU **0.1** (DOTA + HRSC); DOTA also RPN top-6000 / `max_detections_per_image: 3000`; HRSC keeps max **2000** / RPN top-2000. Deploy and `image_demo` use `production.*`
- **mAP metrics** (`evaluation.iou_threshold: 0.5`): rotated IoU for GT–det matching in `make eval-val` / `make metrics` — **not** the detection NMS threshold

### HRSC2016 vs MMRotate knobs

| Knob | MMRotate Oriented R-CNN / HRSC | This recipe | Retrain? |
|------|--------------------------------|-------------|----------|
| Final NMS IoU | `nms.iou_thr=0.1` | `evaluation.final_nms_iou_threshold: 0.1` (eval-val); `production` ships **0.1** | no |
| Max dets / image | `max_per_img=2000` | `production.max_detections_per_image: 2000` | no |
| Score floor | `score_thr=0.05` | `production.score_threshold: 0.85` (eval-val F1 0.90 − 0.05) | no |
| RPN pre/post NMS | 2000 / NMS 0.8 | 2000 / 0.8 | no |
| Image pipeline | `RResize(800,800)` keep-ratio + `Pad(divisor=32)` | `keep_ratio` + `pad_size_divisor` 32 | yes (canvas) |
| ROI box loss | Smooth L1 | Smooth L1 main + ProbIoU aux 0.1 | yes |
| Random rotate (RR) | some HRSC one-stage recipes use `PolyRandomRotate`; official Oriented R-CNN has no HRSC zoo config | **off** on 1×; 3× uses p=0.5 ±20° | yes |
| Schedule | 3× common for two-stage HRSC | 3× hub (36 ep, drops 24/33, gamma 0.1) | already |

### Rotated RoIAlign Implementation

The Rotated RoIAlign operation extracts rotation-invariant features from oriented proposals:

1. **Parallelogram to Rectangle Conversion**: Oriented proposals from RPN are typically parallelograms. Each parallelogram is converted to an oriented rectangle by extending the shorter diagonal to match the longer diagonal length.

2. **Feature Map Projection**: The oriented rectangle (x, y, w, h, θ) is projected to the feature map F with stride s:
   - x_r = x / s, y_r = y / s, w_r = w / s, h_r = h / s, θ_r = θ

3. **Grid Sampling**: Each rotated RoI is divided into m×m grids (default m=7). For each grid cell (i, j), features are sampled using bilinear interpolation with rotation transformation R(·) applied to map from box-local coordinates to feature map coordinates.

4. **Memory Optimization**: Our implementation processes boxes in chunks (default `chunk_size=32`) to avoid memory explosion during backward pass. Gradient checkpointing can be enabled for further memory reduction (~2x less memory, ~30% slower).

This implementation aligns with the paper's description and provides efficient feature extraction while maintaining rotation invariance.

## Performance

Reported results on DOTA dataset (from paper):
- **ResNet50-FPN**: 75.87% mAP at 15.1 FPS (1024×1024, RTX 2080Ti)
- **ResNet101-FPN**: 76.28% mAP
- **Multi-scale**: 80.87% mAP (R-50-FPN)

The method achieves state-of-the-art accuracy while maintaining competitive efficiency compared to one-stage detectors.

## Results and models

### OrientedDet

`dota_le90_1x.json` trained on DOTA train+val tiles reaches **76.73%** official DOTA v1.0 Task 1 (AP75 50.24, COCO mAP 46.59); leaky eval-val is **77.66% mAP50**. This is the **advertised DOTA slug and the finetune init**. Hub slug: `oriented_rcnn_dota_le90_1x`; eval report: [`docs/eval-reports/oriented_rcnn_dota_le90_1x/model_analysis.md`](../../docs/eval-reports/oriented_rcnn_dota_le90_1x/model_analysis.md).

`dota_le90_1x_swin_t.json` (run `runs/oriented_rcnn/20261207-071854`, `best_mAP_0.82.pth`) reaches **77.53%** official Task 1 (AP75 50.67, COCO mAP 47.25). Leaky `make eval-val` is **81.66%** at score ≥ 0.05. Hub slug: `oriented_rcnn_swin_t_dota_le90_1x`; eval report: [`docs/eval-reports/oriented_rcnn_swin_t_dota_le90_1x/model_analysis.md`](../../docs/eval-reports/oriented_rcnn_swin_t_dota_le90_1x/model_analysis.md).

`dota_le90_3x_swin_t.json` (run `runs/oriented_rcnn/20261219-014113`, `best_mAP_0.85.pth`) reaches **75.70%** official Task 1 (AP75 52.43, COCO mAP 47.58). Leaky `make eval-val` is **85.94%**. Not on the Hub. Eval report: [`docs/eval-reports/oriented_rcnn_swin_t_dota_le90_3x/model_analysis.md`](../../docs/eval-reports/oriented_rcnn_swin_t_dota_le90_3x/model_analysis.md).

`dota_le90_1x_swin_s.json` (run `runs/oriented_rcnn/20261216-035502`, `best_mAP_0.82.pth`) reaches **76.53%** official Task 1 (AP75 51.45, COCO mAP 47.74). Leaky `make eval-val` is **82.11%** at score ≥ 0.05. Hub slug: `oriented_rcnn_swin_s_dota_le90_1x`; eval report: [`docs/eval-reports/oriented_rcnn_swin_s_dota_le90_1x/model_analysis.md`](../../docs/eval-reports/oriented_rcnn_swin_s_dota_le90_1x/model_analysis.md).

`dota_le90_1x_pkinet_v2_s.json` (run `runs/oriented_rcnn/20261205-050225`, `best_mAP_0.80.pth`) reaches **76.71%** official Task 1 (AP75 51.88, COCO mAP 47.70). In-train leaky val was **79.61%**. Hub slug: `oriented_rcnn_pkinet_v2_s_dota_le90_1x`. There is no score-0.05 `make eval-val`.

`dota_le90_3x_pkinet_v2_s.json` (run `runs/oriented_rcnn/20261217-052101`, final `checkpoint_epoch_0035.pth`) reaches **78.52%** official Task 1 (AP75 55.96, COCO mAP 50.41). In-train leaky val was **84.30%**. Hub slug: `oriented_rcnn_pkinet_v2_s_dota_le90_3x`. There is no score-0.05 `make eval-val` on the published final weights.

`dota_le90_3x.json` (36 epochs, LR milestones at 24 and 33, September retrain `20260911-102320` with the diagonal-flip θ fix) reaches **74.88%** official Task 1 (AP75 51.23, COCO mAP 46.91); leaky eval-val is **82.92%**. Hub slug: `oriented_rcnn_dota_le90_3x`; eval report: [`docs/eval-reports/oriented_rcnn_dota_le90_3x/model_analysis.md`](../../docs/eval-reports/oriented_rcnn_dota_le90_3x/model_analysis.md).

`hrsc2016_le90_3x.json` (keep-ratio + pad-32, Smooth L1 + ProbIoU aux, rotate p=0.5 ±20°) reaches **90.41% mAP50** on held-out HRSC2016 ImageSets **test** (`make eval-val`, 453 images; train is trainval only). Hub slug: `oriented_rcnn_hrsc2016_le90_3x`; eval report: [`docs/eval-reports/oriented_rcnn_hrsc2016_le90_3x/model_analysis.md`](../../docs/eval-reports/oriented_rcnn_hrsc2016_le90_3x/model_analysis.md).

| Config | Final config | Final log | Schedule | Training run | Checkpoint | mAP50 | Hub slug |
|--------|--------------|-----------|----------|--------------|------------|-------|----------|
| [`dota_le90_1x_swin_t.json`](./dota_le90_1x_swin_t.json) | [`oriented_rcnn_swin_t_fpn_dota_le90_1x-eff7995f.json`](../../pretrained/oriented_rcnn_swin_t_fpn_dota_le90_1x-eff7995f.json) | [`oriented_rcnn_swin_t_fpn_dota_le90_1x-eff7995f.log`](../../pretrained/oriented_rcnn_swin_t_fpn_dota_le90_1x-eff7995f.log) | 1× (12 ep) | `runs/oriented_rcnn/20261207-071854` | `best_mAP_0.82.pth` | **77.53%** Task 1 (eval-val 81.66%) | `oriented_rcnn_swin_t_dota_le90_1x` |
| [`dota_le90_3x_swin_t.json`](./dota_le90_3x_swin_t.json) | — | — | 3× (36 ep) | `runs/oriented_rcnn/20261219-014113` | `best_mAP_0.85.pth` | **75.70%** Task 1 (eval-val 85.94%) | — |
| [`dota_le90_1x_swin_s.json`](./dota_le90_1x_swin_s.json) | [`oriented_rcnn_swin_s_fpn_dota_le90_1x-4570c622.json`](../../pretrained/oriented_rcnn_swin_s_fpn_dota_le90_1x-4570c622.json) | [`oriented_rcnn_swin_s_fpn_dota_le90_1x-4570c622.log`](../../pretrained/oriented_rcnn_swin_s_fpn_dota_le90_1x-4570c622.log) | 1× (12 ep) | `runs/oriented_rcnn/20261216-035502` | `best_mAP_0.82.pth` | **76.53%** Task 1 (eval-val 82.11%) | `oriented_rcnn_swin_s_dota_le90_1x` |
| [`dota_le90_1x.json`](./dota_le90_1x.json) | [`oriented_rcnn_r50_fpn_dota_le90_1x-725c244f.json`](../../pretrained/oriented_rcnn_r50_fpn_dota_le90_1x-725c244f.json) | [`oriented_rcnn_r50_fpn_dota_le90_1x-725c244f.log`](../../pretrained/oriented_rcnn_r50_fpn_dota_le90_1x-725c244f.log) | 1× (12 ep) | `runs/oriented_rcnn/20260908-144807` | `best_mAP_0.80.pth` | **76.73%** Task 1 (eval-val 77.66%) | `oriented_rcnn_dota_le90_1x` |
| [`dota_le90_3x.json`](./dota_le90_3x.json) | [`oriented_rcnn_r50_fpn_dota_le90_3x-3730d3a9.json`](../../pretrained/oriented_rcnn_r50_fpn_dota_le90_3x-3730d3a9.json) | [`oriented_rcnn_r50_fpn_dota_le90_3x-3730d3a9.log`](../../pretrained/oriented_rcnn_r50_fpn_dota_le90_3x-3730d3a9.log) | 3× (36 ep) | `runs/oriented_rcnn/20260911-102320` | `best_mAP_0.80.pth` | **74.88%** Task 1 (eval-val 82.92%) | `oriented_rcnn_dota_le90_3x` |
| [`dota_le90_3x_pkinet_v2_s.json`](./dota_le90_3x_pkinet_v2_s.json) | [`oriented_rcnn_pkinet_v2_s_fpn_dota_le90_3x-08257642.json`](../../pretrained/oriented_rcnn_pkinet_v2_s_fpn_dota_le90_3x-08257642.json) | [`oriented_rcnn_pkinet_v2_s_fpn_dota_le90_3x-08257642.log`](../../pretrained/oriented_rcnn_pkinet_v2_s_fpn_dota_le90_3x-08257642.log) | 3× (36 ep) | `runs/oriented_rcnn/20261217-052101` | `checkpoint_epoch_0035.pth` | **78.52%** Task 1 | `oriented_rcnn_pkinet_v2_s_dota_le90_3x` |
| [`hrsc2016_le90_3x.json`](./hrsc2016_le90_3x.json) | [`oriented_rcnn_r50_fpn_hrsc2016_le90_3x-dd8a195b.json`](../../pretrained/oriented_rcnn_r50_fpn_hrsc2016_le90_3x-dd8a195b.json) | [`oriented_rcnn_r50_fpn_hrsc2016_le90_3x-dd8a195b.log`](../../pretrained/oriented_rcnn_r50_fpn_hrsc2016_le90_3x-dd8a195b.log) | 3× (36 ep) | `runs/oriented_rcnn/20260830-163857` | `best_mAP_0.90.pth` | 90.41% held-out test | `oriented_rcnn_hrsc2016_le90_3x` |

### 1x vs 3x

Use **1×** (`hf://oriented_rcnn_dota_le90_1x`) as the advertised DOTA checkpoint and the finetune init. The extra 24 epochs overfit the train+val *tiles*; they do not buy official Task 1 AP50. Swin-T 1× is `hf://oriented_rcnn_swin_t_dota_le90_1x` (Task 1 **77.53%**). Swin-T 3× Task 1 is **75.70%**.

| Checkpoint | Leaky eval-val | Official AP50 | Official AP75 | eval-val − Task 1 |
|------------|----------------|---------------|---------------|-------------------|
| ResNet-50 1× | 77.66 | **76.73** | 50.24 | **0.93** |
| ResNet-50 3× | 82.92 | 74.88 | **51.23** | **8.04** |
| Swin-T 1× | 81.66 | **77.53** | 50.67 | **4.13** |
| Swin-T 3× | 85.94 | 75.70 | **52.43** | **10.24** |

Train-time mAP on 3× still climbs after the 1× schedule. Official AP50 does not — 3× is **1.85 points below** 1× on the hidden test (and below the paper R50-FPN 75.87). AP75 **did** generalize (+0.99): localization got slightly better; ranking at IoU 0.5 did not. Rare classes pay the most (helicopter Task 1 57.52 vs 1× 64.58; eval-val 90.72).

- **Default:** 1×. Better held-out AP50, less tile specialization. FAIR1M / HRSID recipes already load this slug.
- **Try 3×** only if the target needs **tight boxes** (high IoU / AP75) and you have a real holdout. Do not pick it because 82.92% eval-val looks better.

## Usage

### Training

```bash
# Advertised DOTA pretrain (12 epochs):
odet train --config configs/oriented_rcnn/dota_le90_1x.json

# Long schedule (36 epochs) — AP75, not AP50; see 1x vs 3x above:
odet train --config configs/oriented_rcnn/dota_le90_3x.json

# HRSC2016 (set dataset.data_root to the official FullDataSet layout):
odet train --config configs/oriented_rcnn/hrsc2016_le90_1x.json
odet train --config configs/oriented_rcnn/hrsc2016_le90_3x.json

# HRSID 12-epoch 1× (held-out test; see docs/user-guide/data.md#hrsid-1x):
odet train --config configs/oriented_rcnn/hrsid_le90_1x.json
```

### Override Parameters

You can override parameters from the command line:

```bash
odet train \
    --config configs/oriented_rcnn/dota_le90_3x.json \
    --batch-size 4 \
    --use-amp
```

## Citation

```
@InProceedings{Xie_2021_ICCV,
  author = {Xie, Xingxing and Cheng, Gong and Wang, Jiabao and Yao, Xiwen and Han, Junwei},
  title = {Oriented R-CNN for Object Detection},
  booktitle = {Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV)},
  month = {October},
  year = {2021},
  pages = {3520-3529} }
```
