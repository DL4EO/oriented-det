"""Swin Transformer backbone and FPN for Oriented R-CNN.

Wraps torchvision ``swin_t`` and ``swin_s`` (ImageNet-1K, window 7). Each of
the four stage outputs gets a new LayerNorm, matching the MMDet Swin backbone
MMRotate uses. The classifier ``norm`` and ``head`` are not kept. Both
variants emit channels 96 / 192 / 384 / 768 at strides 4 / 8 / 16 / 32.
Swin-S uses depths (2, 2, 18, 2) and a drop-path peak of 0.3. Swin-T uses
depths (2, 2, 6, 2) and a peak of 0.2.
"""

from __future__ import annotations

from collections import OrderedDict
from typing import Dict, List, Tuple

try:
    import torch
    from torch import nn
except Exception:  # pragma: no cover
    torch = None  # type: ignore
    nn = None  # type: ignore

# torchvision 0.20+ ``features`` layout: patch+stage0, stage0 blocks, merge,
# stage1, merge, stage2, merge, stage3. Stage outputs are channels-last.
# Swin-T and Swin-S share this layout; only the block counts inside stages differ.
_STAGE_INDICES: Tuple[int, ...] = (1, 3, 5, 7)
_OUT_CHANNELS: Tuple[int, ...] = (96, 192, 384, 768)

# builder function, weights enum, short label
_VARIANTS: Dict[str, Tuple[str, str, str]] = {
    "swin_t": ("swin_t", "Swin_T_Weights", "Swin-T"),
    "swin_s": ("swin_s", "Swin_S_Weights", "Swin-S"),
}


def _require_torch() -> None:
    if torch is None or nn is None:
        raise RuntimeError("PyTorch is required for Swin.")


def _load_torchvision_swin(variant: str, pretrained: bool):
    builder_name, weights_name, label = _VARIANTS[variant]
    import torchvision.models as tvm

    builder = getattr(tvm, builder_name)
    if not pretrained:
        return builder(weights=None)
    weights_enum = getattr(tvm, weights_name)
    try:
        return builder(weights=weights_enum.IMAGENET1K_V1)
    except Exception as exc:
        raise RuntimeError(
            f"{label} ImageNet weights failed to load ({weights_name}.IMAGENET1K_V1). "
            "There is no random-init fallback."
        ) from exc


class Swin(nn.Module):
    """Swin body. Four NCHW maps, each passed through its own LayerNorm."""

    def __init__(self, variant: str = "swin_t", pretrained: bool = False) -> None:
        _require_torch()
        super().__init__()
        if variant not in _VARIANTS:
            raise ValueError(
                f"Swin variant must be one of {sorted(_VARIANTS)}, got {variant!r}."
            )
        self.variant = variant
        self.variant_label = _VARIANTS[variant][2]
        tv = _load_torchvision_swin(variant, pretrained)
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
                f"{self.variant_label} expected {len(_STAGE_INDICES)} stage outputs, got {len(outs)}. "
                "torchvision's features layout may have changed."
            )
        return outs


class SwinT(Swin):
    """Swin-T. ``Swin('swin_t')`` is the same module."""

    def __init__(self, pretrained: bool = False) -> None:
        super().__init__("swin_t", pretrained=pretrained)


class SwinWithFPN(nn.Module):
    """Swin plus a 256-d FPN and ``LastLevelMaxPool`` (keys ``0``–``3`` and ``pool``)."""

    def __init__(self, body: Swin) -> None:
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
) -> SwinWithFPN:
    """Build Swin-T or Swin-S + FPN.

    ``pretrained=True`` downloads the matching torchvision ImageNet-1K weights.
    """
    _require_torch()
    if backbone_name not in _VARIANTS:
        raise ValueError(
            f"build_swin_fpn_backbone only supports {sorted(_VARIANTS)}, got {backbone_name!r}."
        )
    return SwinWithFPN(Swin(backbone_name, pretrained=pretrained))
