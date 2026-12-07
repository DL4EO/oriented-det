"""PKINet-v2-S backbone and FPN for Oriented R-CNN.

Clean-room port of the Apache-2.0 reference
``mmrotate/models/backbones/pkinet_v2.py`` from
https://github.com/PKINet/PKINet (Cai et al., PKINet-v2, ECCV 2026). Module
names match ``PKINetV2_S`` in training mode (``deploy=False``,
``branch_scale=1.0``) so an ImageNet checkpoint loads strictly. The fused
19×19 deploy kernel is not ported. Arch ``S`` only.
"""

from __future__ import annotations

from collections import OrderedDict
from pathlib import Path
from typing import List, Optional, Tuple

try:
    import torch
    from torch import nn
except Exception:  # pragma: no cover
    torch = None  # type: ignore
    nn = None  # type: ignore

try:
    from torchvision.ops import StochasticDepth
except Exception:  # pragma: no cover
    StochasticDepth = None  # type: ignore

from .pkinet import _checkpoint_tensors, _load_imagenet_blob, _require_torch

_OUT_CHANNELS = (64, 128, 320, 512)


def _bn(num_features: int) -> nn.BatchNorm2d:
    return nn.BatchNorm2d(num_features)


def _drop_path(rate: float) -> nn.Module:
    if rate <= 0.0:
        return nn.Identity()
    if StochasticDepth is None:
        raise RuntimeError("torchvision is required for PKINet-v2 drop path.")
    return StochasticDepth(rate, mode="row")


class _PKSModule(nn.Module):
    """Five-branch poly-kernel scope. Names match the ImageNet checkpoint."""

    def __init__(self, channels: int, branch_scale: float = 1.0) -> None:
        _require_torch()
        super().__init__()
        self.branch_scale = branch_scale
        self.conv0 = nn.Conv2d(channels, channels, 5, padding=2, groups=channels)
        self.branch1_axial = nn.Sequential(
            nn.Conv2d(channels, channels, (1, 19), padding=(0, 9), groups=channels, bias=False),
            nn.Conv2d(channels, channels, (19, 1), padding=(9, 0), groups=channels, bias=False),
            _bn(channels),
        )
        self.branch2_sparse = nn.Sequential(
            nn.Conv2d(channels, channels, 7, padding=9, dilation=3, groups=channels, bias=False),
            _bn(channels),
        )
        self.branch3_sparse = nn.Sequential(
            nn.Conv2d(channels, channels, 5, padding=6, dilation=3, groups=channels, bias=False),
            _bn(channels),
        )
        self.branch4_sparse = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=3, dilation=3, groups=channels, bias=False),
            _bn(channels),
        )
        self.branch5_dense = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1, groups=channels, bias=False),
            _bn(channels),
        )
        self.conv1 = nn.Conv2d(channels, channels, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.conv0(x)
        attn = self.branch1_axial(feat)
        attn = attn + self.branch2_sparse(feat)
        attn = attn + self.branch3_sparse(feat)
        attn = attn + self.branch4_sparse(feat)
        attn = attn + self.branch5_dense(feat)
        attn = attn * self.branch_scale
        return x * self.conv1(attn)


class _PKSBlock(nn.Module):
    def __init__(self, channels: int, branch_scale: float = 1.0) -> None:
        _require_torch()
        super().__init__()
        self.proj_1 = nn.Conv2d(channels, channels, 1)
        self.activation = nn.GELU()
        self.spatial_gating_unit = _PKSModule(channels, branch_scale=branch_scale)
        self.proj_2 = nn.Conv2d(channels, channels, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shortcut = x
        x = self.proj_2(self.spatial_gating_unit(self.activation(self.proj_1(x))))
        return x + shortcut


class _Mlp(nn.Module):
    def __init__(self, channels: int, hidden: int, drop: float) -> None:
        _require_torch()
        super().__init__()
        self.fc1 = nn.Conv2d(channels, hidden, 1)
        self.dwconv = nn.Conv2d(hidden, hidden, 3, padding=1, groups=hidden, bias=True)
        self.act = nn.GELU()
        self.drop = nn.Dropout(drop)
        self.fc2 = nn.Conv2d(hidden, channels, 1)
        self.drop2 = nn.Dropout(drop)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.drop(self.act(self.dwconv(self.fc1(x))))
        return self.drop2(self.fc2(x))


class _OverlapPatchEmbed(nn.Module):
    def __init__(self, in_channels: int, embed_dim: int, kernel_size: int, stride: int) -> None:
        _require_torch()
        super().__init__()
        self.proj = nn.Conv2d(
            in_channels,
            embed_dim,
            kernel_size=kernel_size,
            stride=stride,
            padding=kernel_size // 2,
        )
        self.norm = _bn(embed_dim)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, int, int]:
        x = self.proj(x)
        _, _, height, width = x.shape
        return self.norm(x), height, width


class _PKINetV2Block(nn.Module):
    def __init__(self, channels: int, mlp_ratio: float, drop: float, drop_path: float) -> None:
        _require_torch()
        super().__init__()
        self.norm1 = _bn(channels)
        self.norm2 = _bn(channels)
        self.attn = _PKSBlock(channels)
        self.drop_path = _drop_path(drop_path)
        self.mlp = _Mlp(channels, int(channels * mlp_ratio), drop)
        scale = 1e-2
        self.layer_scale_1 = nn.Parameter(scale * torch.ones(channels))
        self.layer_scale_2 = nn.Parameter(scale * torch.ones(channels))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.drop_path(self.layer_scale_1.unsqueeze(-1).unsqueeze(-1) * self.attn(self.norm1(x)))
        x = x + self.drop_path(self.layer_scale_2.unsqueeze(-1).unsqueeze(-1) * self.mlp(self.norm2(x)))
        return x


class PKINetV2S(nn.Module):
    """PKINet-v2-S. Stage outputs are strides 4, 8, 16, and 32."""

    def __init__(self) -> None:
        _require_torch()
        super().__init__()
        embed_dims = _OUT_CHANNELS
        depths = (2, 2, 4, 2)
        mlp_ratios = (8.0, 8.0, 4.0, 4.0)
        drop_rate = 0.1
        rates = [float(v) for v in torch.linspace(0, 0.15, sum(depths))]
        cursor = 0
        in_channels = 3
        for index, (channels, depth, ratio) in enumerate(zip(embed_dims, depths, mlp_ratios)):
            patch = _OverlapPatchEmbed(
                in_channels,
                channels,
                kernel_size=7 if index == 0 else 3,
                stride=4 if index == 0 else 2,
            )
            blocks = nn.ModuleList(
                [
                    _PKINetV2Block(channels, ratio, drop_rate, rates[cursor + block])
                    for block in range(depth)
                ]
            )
            norm = nn.LayerNorm(channels, eps=1e-6)
            cursor += depth
            in_channels = channels
            setattr(self, f"patch_embed{index + 1}", patch)
            setattr(self, f"block{index + 1}", blocks)
            setattr(self, f"norm{index + 1}", norm)
        self.num_stages = 4

    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        batch = x.shape[0]
        outs: List[torch.Tensor] = []
        for index in range(self.num_stages):
            patch = getattr(self, f"patch_embed{index + 1}")
            blocks = getattr(self, f"block{index + 1}")
            norm = getattr(self, f"norm{index + 1}")
            x, height, width = patch(x)
            for block in blocks:
                x = block(x)
            x = x.flatten(2).transpose(1, 2)
            x = norm(x)
            x = x.reshape(batch, height, width, -1).permute(0, 3, 1, 2).contiguous()
            outs.append(x)
        return outs


class PKINetV2WithFPN(nn.Module):
    """PKINet-v2-S plus a 256-d FPN and ``LastLevelMaxPool`` (keys ``0``–``3`` and ``pool``)."""

    def __init__(self, body: PKINetV2S) -> None:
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


def load_pkinet_v2_imagenet_weights(module: nn.Module, path: Optional[str]) -> None:
    """Load a local PKINet-v2-S ImageNet checkpoint. Raises unless every key matches.

    Classifier ``head.*`` keys are dropped. There is no random-init fallback.
    """
    _require_torch()
    if path is None or not str(path).strip():
        raise RuntimeError(
            "pretrained_backbone is true but pretrained_backbone_path is unset. "
            "There is no random-init fallback."
        )
    file_path = Path(path)
    if not file_path.is_file():
        raise RuntimeError(f"ImageNet checkpoint not found: {file_path}")
    state = _checkpoint_tensors(_load_imagenet_blob(file_path))
    state = {key: value for key, value in state.items() if not key.startswith("head.") and key != "head"}
    incompatible = module.load_state_dict(state, strict=False)
    missing = list(incompatible.missing_keys)
    unexpected = list(incompatible.unexpected_keys)
    print(f"PKINet-v2 ImageNet load missing keys ({len(missing)}): {missing}")
    print(f"PKINet-v2 ImageNet load unexpected keys ({len(unexpected)}): {unexpected}")
    if missing or unexpected:
        raise RuntimeError(
            f"PKINet-v2 ImageNet checkpoint does not match the model "
            f"({len(missing)} missing, {len(unexpected)} unexpected)."
        )


def build_pkinet_v2_fpn_backbone(
    backbone_name: str,
    *,
    pretrained: bool = False,
    pretrained_path: Optional[str] = None,
) -> PKINetV2WithFPN:
    """Build PKINet-v2-S + FPN. ``pretrained=True`` requires a local ImageNet file."""
    _require_torch()
    if backbone_name != "pkinet_v2_s":
        raise ValueError(
            f"build_pkinet_v2_fpn_backbone only supports 'pkinet_v2_s', got {backbone_name!r}."
        )
    body = PKINetV2S()
    if pretrained:
        load_pkinet_v2_imagenet_weights(body, pretrained_path)
    return PKINetV2WithFPN(body)
