# backbones

Feature extractors for detectors:

| Module | Role |
|--------|------|
| `resnet_fpn.py` | ResNet + FPN (`setup_backbone`, MMDet-style returned layers) |
| `pkinet.py` | PKINet-S + FPN. ImageNet load is strict after dropping the classifier `head`. The official zoo file also pickles MMEngine objects beside `state_dict`; those are ignored. `stem.*` must equal `stages.0.*` (the reference registers the stem twice). BatchNorm is trainable. `pkinet_s` rejects `frozen_stages` and any `trainable_layers` other than 5. |
| `pkinet_v2.py` | PKINet-v2-S + FPN (channels 64, 128, 320, 512). Training graph only: five PKS branches, no fused 19×19 deploy kernel. ImageNet load is strict after dropping `head`. BatchNorm is trainable. `pkinet_v2_s` rejects `frozen_stages` and any `trainable_layers` other than 5. |
| `swin.py` | Swin-T and Swin-S + FPN. Wraps torchvision `swin_t` / `swin_s` (window 7, channels 96 / 192 / 384 / 768). Swin-S deepens stage 3 (depths 2, 2, 18, 2; drop-path peak 0.3). Swin-T stays at depths 2, 2, 6, 2 and peak 0.2. Each stage output gets a new LayerNorm; the classifier `norm` and `head` are dropped. `pretrained=True` loads `Swin_T_Weights.IMAGENET1K_V1` or `Swin_S_Weights.IMAGENET1K_V1` and raises if that download fails. `swin_t` and `swin_s` reject `frozen_stages` and any `trainable_layers` other than 5. |
| `cspnext.py` | CSPNeXt + PAFPN. ImageNet load is `strict=True` after dropping the classifier `head` and aliasing `depthwise_conv` / `pointwise_conv` to `depthwise` / `pointwise`. |
| `utils.py` | Backbone helpers shared by model constructors |

Configured via `model.backbone`, `model.fpn_returned_layers`, `model.frozen_stages` / `model.trainable_layers` in [Configuration](../../docs/user-guide/configuration.md).

`build_resnet_fpn_backbone` keeps torchvision's `FrozenBatchNorm2d` default (frozen BN statistics), matching MMRotate's `norm_eval=True` detection recipe. Pass `norm_layer=torch.nn.BatchNorm2d` explicitly to train with live batch statistics.

Parent package: [models/README.md](../README.md).
