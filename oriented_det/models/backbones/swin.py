"""Swin-T backbone and FPN for Oriented R-CNN.

Wraps ``torchvision.models.swin_t`` (ImageNet-1K, window 7). Each of the four
stage outputs gets a new LayerNorm, matching the MMDet Swin backbone MMRotate
uses. The classifier ``norm`` and ``head`` are not kept. Channels are
96 / 192 / 384 / 768 at strides 4 / 8 / 16 / 32.
"""

from __future__ import annotations

from collections import OrderedDict
from typing import List, Tuple

try:
    import torch
    from torch import nn
except Exception:  # pragma: no cover
    torch = None  # type: ignore
    nn = None  # type: ignore

# torchvision 0.20 ``features`` layout: patch+stage0, stage0 blocks, merge,
# stage1, merge, stage2, merge, stage3. Stage outputs are channels-last.
_STAGE_INDICES: Tuple[int, ...] = (1, 3, 5, 7)
_OUT_CHANNELS: Tuple[int, ...] = (96, 192, 384, 768)


def _require_torch() -> None:
    if torch is None or nn is None:
        raise RuntimeError("PyTorch is required for Swin-T.")


class SwinT(nn.Module):
    """Swin-T body. Four NCHW maps, each passed through its own LayerNorm."""

    def __init__(self, pretrained: bool = False) -> None:
        _require_torch()
        super().__init__()
        from torchvision.models import Swin_T_Weights, swin_t

        if pretrained:
            try:
                tv = swin_t(weights=Swin_T_Weights.IMAGENET1K_V1)
            except Exception as exc:
                raise RuntimeError(
                    "Swin-T ImageNet weights failed to load (Swin_T_Weights.IMAGENET1K_V1). "
                    "There is no random-init fallback."
                ) from exc
        else:
            tv = swin_t(weights=None)
        self.features = tv.features
        self.norms = nn.ModuleList(nn.LayerNorm(channels) for channels in _OUT_CHANNELS)

    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        outs: List[torch.Tensor] = []
        slots = {index: slot for slot, index in enumerate(_STAGE_INDICES)}
        for index, layer in enumerate(self.features):
            x = layer(x)
            slot = slots.get(index)
            if slot is None:
                continue
            y = self.norms[slot](x)
            outs.append(y.permute(0, 3, 1, 2).contiguous())
        if len(outs) != len(_STAGE_INDICES):
            raise RuntimeError(
                f"Swin-T expected {len(_STAGE_INDICES)} stage outputs, got {len(outs)}. "
                "torchvision's features layout may have changed."
            )
        return outs


class SwinTWithFPN(nn.Module):
    """Swin-T plus a 256-d FPN and ``LastLevelMaxPool`` (keys ``0``–``3`` and ``pool``)."""

    def __init__(self, body: SwinT) -> None:
        _require_torch()
        super().__init__()
        from torchvision.ops.feature_pyramid_network import FeaturePyramidNetwork, LastLevelMaxPool

        self.body = body
        self.fpn = FeaturePyramidNetwork(
            list(_OUT_CHANNELS),
            256,
            extra_blocks=LastLevelMaxPool(),
        )
        self.out_channels = 256

    def forward(self, x: torch.Tensor) -> "OrderedDict[str, torch.Tensor]":
        feats = self.body(x)
        named = OrderedDict((str(i), feat) for i, feat in enumerate(feats))
        return self.fpn(named)


def build_swin_fpn_backbone(
    backbone_name: str,
    *,
    pretrained: bool = False,
) -> SwinTWithFPN:
    """Build Swin-T + FPN. ``pretrained=True`` downloads torchvision ImageNet-1K weights."""
    _require_torch()
    if backbone_name != "swin_t":
        raise ValueError(f"build_swin_fpn_backbone only supports 'swin_t', got {backbone_name!r}.")
    return SwinTWithFPN(SwinT(pretrained=pretrained))
