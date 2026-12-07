"""PKINet-S backbone and FPN for Oriented R-CNN.

Clean-room port of the Apache-2.0 reference
``mmrotate/models/backbones/pkinet.py`` from
https://github.com/PKINet/PKINet (Cai et al., Poly Kernel Inception Network
for Remote Sensing Detection, CVPR 2024). Module names match that file so an
ImageNet checkpoint loads strictly. Arch ``S`` only.
"""

from __future__ import annotations

from collections import OrderedDict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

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

from .cspnext import ConvBNAct

# Arch S: in_ch, out_ch, blocks, ffn_scale, ffn_kernel, dropout,
# shortcut_ffn_scale, shortcut_ffn_kernel. CAA base kernel is 11.
_ARCH_S: Tuple[Tuple[int, int, int, float, int, float, float, int], ...] = (
    (32, 64, 4, 4.0, 3, 0.1, 8.0, 5),
    (64, 128, 12, 4.0, 3, 0.1, 8.0, 7),
    (128, 256, 20, 4.0, 3, 0.1, 4.0, 9),
    (256, 512, 4, 4.0, 3, 0.1, 4.0, 11),
)
_KERNEL_SIZES = (3, 5, 7, 9, 11)
_OUT_CHANNELS = (64, 128, 256, 512)


def _require_torch() -> None:
    if torch is None or nn is None:
        raise RuntimeError("PyTorch is required for PKINet.")


def _bn(num_features: int) -> nn.BatchNorm2d:
    return nn.BatchNorm2d(num_features, eps=1e-3, momentum=0.03)


class _BCHW2BHWC(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x.permute(0, 2, 3, 1)


class _BHWC2BCHW(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x.permute(0, 3, 1, 2)


class _BiasConv(nn.Module):
    """Conv2d with a bias and no BN or activation. State-dict key is ``.conv``."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: Union[int, Tuple[int, int]],
        stride: int = 1,
        padding: Union[int, Tuple[int, int]] = 0,
        dilation: int = 1,
        groups: int = 1,
    ):
        _require_torch()
        super().__init__()
        self.conv = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size,
            stride=stride,
            padding=padding,
            dilation=dilation,
            groups=groups,
            bias=True,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class _GSiLU(nn.Module):
    def __init__(self) -> None:
        _require_torch()
        super().__init__()
        self.adpool = nn.AdaptiveAvgPool2d(1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.sigmoid(self.adpool(x))


class _CAA(nn.Module):
    """Context Anchor Attention. All four convs have a bias and no BN."""

    def __init__(self, channels: int, kernel_size: int) -> None:
        _require_torch()
        super().__init__()
        self.avg_pool = nn.AvgPool2d(7, 1, 3)
        self.conv1 = _BiasConv(channels, channels, 1)
        self.h_conv = _BiasConv(
            channels,
            channels,
            (1, kernel_size),
            padding=(0, kernel_size // 2),
            groups=channels,
        )
        self.v_conv = _BiasConv(
            channels,
            channels,
            (kernel_size, 1),
            padding=(kernel_size // 2, 0),
            groups=channels,
        )
        self.conv2 = _BiasConv(channels, channels, 1)
        self.act = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        attn = self.conv2(self.v_conv(self.h_conv(self.conv1(self.avg_pool(x)))))
        return self.act(attn)


class _ConvFFN(nn.Module):
    """Conv FFN. ``ffn_layers`` indices match the reference (LayerNorm at 1, convs at 3, 4, 7)."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        hidden_scale: float,
        hidden_kernel_size: int,
        dropout_rate: float,
        *,
        add_identity: bool,
    ) -> None:
        _require_torch()
        super().__init__()
        hidden = int(in_channels * hidden_scale)
        self.ffn_layers = nn.Sequential(
            _BCHW2BHWC(),
            nn.LayerNorm(in_channels),
            _BHWC2BCHW(),
            _BiasConv(in_channels, hidden, 1),
            _BiasConv(
                hidden,
                hidden,
                hidden_kernel_size,
                padding=hidden_kernel_size // 2,
                groups=hidden,
            ),
            _GSiLU(),
            nn.Dropout(dropout_rate),
            _BiasConv(hidden, out_channels, 1),
            nn.Dropout(dropout_rate),
        )
        self.add_identity = add_identity

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.ffn_layers(x)
        return x + y if self.add_identity else y


class _Stem(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        _require_torch()
        super().__init__()
        hidden = out_channels
        self.down_conv = ConvBNAct(in_channels, hidden, kernel_size=3, stride=2)
        self.conv1 = ConvBNAct(hidden, hidden, kernel_size=3, stride=1)
        self.conv2 = ConvBNAct(hidden, out_channels, kernel_size=3, stride=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv2(self.conv1(self.down_conv(x)))


class _Downsample(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        _require_torch()
        super().__init__()
        self.down_conv = ConvBNAct(in_channels, out_channels, kernel_size=3, stride=2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_conv(x)


class _InceptionBottleneck(nn.Module):
    def __init__(self, channels: int, caa_kernel_size: int) -> None:
        _require_torch()
        super().__init__()
        self.pre_conv = ConvBNAct(channels, channels, kernel_size=1, stride=1)
        for name, kernel in (
            ("dw_conv", _KERNEL_SIZES[0]),
            ("dw_conv1", _KERNEL_SIZES[1]),
            ("dw_conv2", _KERNEL_SIZES[2]),
            ("dw_conv3", _KERNEL_SIZES[3]),
            ("dw_conv4", _KERNEL_SIZES[4]),
        ):
            setattr(
                self,
                name,
                _BiasConv(channels, channels, kernel, padding=kernel // 2, groups=channels),
            )
        self.pw_conv = ConvBNAct(channels, channels, kernel_size=1, stride=1)
        self.caa_factor = _CAA(channels, caa_kernel_size)
        self.post_conv = ConvBNAct(channels, channels, kernel_size=1, stride=1)
        self.add_identity = True

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.pre_conv(x)
        y = x
        x = self.dw_conv(x)
        x = x + self.dw_conv1(x) + self.dw_conv2(x) + self.dw_conv3(x) + self.dw_conv4(x)
        x = self.pw_conv(x)
        y = self.caa_factor(y)
        if self.add_identity:
            y = x * y
            x = x + y
        else:
            x = x * y
        return self.post_conv(x)


class _PKIBlock(nn.Module):
    def __init__(self, channels: int, caa_kernel_size: int, ffn_kernel_size: int, dropout_rate: float, drop_path_rate: float) -> None:
        _require_torch()
        super().__init__()
        self.norm1 = _bn(channels)
        self.norm2 = _bn(channels)
        self.block = _InceptionBottleneck(channels, caa_kernel_size)
        self.ffn = _ConvFFN(channels, channels, 4.0, ffn_kernel_size, dropout_rate, add_identity=False)
        if StochasticDepth is None:
            raise RuntimeError("torchvision is required for PKINet drop-path.")
        self.drop_path = StochasticDepth(drop_path_rate, mode="row")
        self.gamma1 = nn.Parameter(torch.ones(channels))
        self.gamma2 = nn.Parameter(torch.ones(channels))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        g1 = self.gamma1.unsqueeze(-1).unsqueeze(-1)
        g2 = self.gamma2.unsqueeze(-1).unsqueeze(-1)
        x = x + self.drop_path(g1 * self.block(self.norm1(x)))
        x = x + self.drop_path(g2 * self.ffn(self.norm2(x)))
        return x


class _PKIStage(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        num_blocks: int,
        ffn_kernel_size: int,
        dropout_rate: float,
        drop_path_rates: Sequence[float],
        shortcut_ffn_scale: float,
        shortcut_ffn_kernel: int,
    ) -> None:
        _require_torch()
        super().__init__()
        hidden = out_channels // 2
        self.downsample = _Downsample(in_channels, out_channels)
        self.conv1 = ConvBNAct(out_channels, 2 * hidden, kernel_size=1, stride=1)
        self.conv2 = ConvBNAct(2 * hidden, out_channels, kernel_size=1, stride=1)
        self.conv3 = ConvBNAct(out_channels, out_channels, kernel_size=1, stride=1)
        self.ffn = _ConvFFN(
            hidden,
            hidden,
            shortcut_ffn_scale,
            shortcut_ffn_kernel,
            0.0,
            add_identity=True,
        )
        self.blocks = nn.ModuleList(
            [
                _PKIBlock(hidden, 11 + 2 * i, ffn_kernel_size, dropout_rate, drop_path_rates[i])
                for i in range(num_blocks)
            ]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.downsample(x)
        x, y = list(self.conv1(x).chunk(2, 1))
        x = self.ffn(x)
        parts = [x]
        total = torch.zeros_like(y)
        for block in self.blocks:
            total = total + block(y)
        parts.append(total)
        z = torch.cat(parts, dim=1)
        z = self.conv2(z)
        return self.conv3(z)


class PKINet(nn.Module):
    """PKINet-S. ``stages.0`` is the stem, also registered as ``stem`` (reference alias)."""

    def __init__(self) -> None:
        _require_torch()
        super().__init__()
        depths = [row[2] for row in _ARCH_S]
        dpr = [float(v) for v in torch.linspace(0, 0.1, sum(depths))]
        stem_out = _ARCH_S[0][0]
        self.stem = _Stem(3, stem_out)
        self.stages = nn.ModuleList([self.stem])
        cursor = 0
        for in_ch, out_ch, n_blocks, _ffn_scale, ffn_kernel, dropout, sc_scale, sc_kernel in _ARCH_S:
            rates = dpr[cursor : cursor + n_blocks]
            cursor += n_blocks
            self.stages.append(
                _PKIStage(
                    in_ch,
                    out_ch,
                    n_blocks,
                    ffn_kernel,
                    dropout,
                    rates,
                    sc_scale,
                    sc_kernel,
                )
            )

    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        outs: List[torch.Tensor] = []
        for index, stage in enumerate(self.stages):
            x = stage(x)
            if index > 0:
                outs.append(x)
        return outs


class PKINetWithFPN(nn.Module):
    """PKINet-S plus a 256-d FPN and ``LastLevelMaxPool`` (keys ``0``–``3`` and ``pool``)."""

    def __init__(self, body: PKINet) -> None:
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


def _checkpoint_tensors(blob: object) -> Dict[str, torch.Tensor]:
    if isinstance(blob, dict) and isinstance(blob.get("state_dict"), dict):
        state = blob["state_dict"]
    elif isinstance(blob, dict) and blob and all(torch.is_tensor(v) for v in blob.values()):
        state = blob
    else:
        raise RuntimeError(
            "ImageNet checkpoint must be a tensor dict or a dict with a tensor state_dict."
        )
    if any(str(key).startswith("backbone.") for key in state):
        state = {
            (key[len("backbone.") :] if str(key).startswith("backbone.") else key): value
            for key, value in state.items()
        }
    return {str(key): value for key, value in state.items() if torch.is_tensor(value)}


class _ForeignPickleMeta(type):
    def __getattr__(cls, name):
        return cls


class _ForeignPickleStub(metaclass=_ForeignPickleMeta):
    """Stand-in for MMEngine objects stored beside the tensors (``HistoryBuffer``)."""

    def __new__(cls, *args, **kwargs):
        return object.__new__(cls)

    def __init__(self, *args, **kwargs):
        pass

    def __setstate__(self, state):
        pass

    def __call__(self, *args, **kwargs):
        return self

    def __getattr__(self, name):
        return self


def _load_imagenet_blob(file_path: Path):
    """Load an ImageNet file. The official zoo file pickles MMEngine objects next to ``state_dict``."""
    try:
        return torch.load(file_path, map_location="cpu", weights_only=True)
    except TypeError:
        return torch.load(file_path, map_location="cpu")
    except Exception:
        import sys
        import types

        before = set(sys.modules)

        class _Flex(types.ModuleType):
            def __getattr__(self, name):
                if name.startswith("__"):
                    raise AttributeError(name)
                obj = type(name, (_ForeignPickleStub,), {})
                setattr(self, name, obj)
                return obj

        for name in ("mmengine", "mmengine.logging", "mmengine.logging.history_buffer"):
            if name not in sys.modules:
                sys.modules[name] = _Flex(name)
        history = sys.modules["mmengine.logging.history_buffer"]
        if not hasattr(history, "HistoryBuffer"):
            history.HistoryBuffer = type("HistoryBuffer", (_ForeignPickleStub,), {})
        try:
            return torch.load(file_path, map_location="cpu", weights_only=False)
        finally:
            for name in list(sys.modules):
                if name not in before and name.startswith("mmengine"):
                    sys.modules.pop(name, None)


def load_pkinet_imagenet_weights(module: nn.Module, path: Optional[str]) -> None:
    """Load a local PKINet-S ImageNet checkpoint. Raises unless every key matches.

    ``stem.*`` must equal ``stages.0.*`` (the reference registers the stem twice).
    Those keys are kept when this module has them, and dropped only when it does
    not, so a strict load still lines up. Classifier ``head.*`` keys are dropped.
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
    blob = _load_imagenet_blob(file_path)
    state = _checkpoint_tensors(blob)
    state = {key: value for key, value in state.items() if not key.startswith("head.") and key != "head"}
    for key in [k for k in state if k.startswith("stem.")]:
        alt = "stages.0." + key[len("stem.") :]
        if alt not in state:
            raise RuntimeError(f"{key} has no matching {alt} tensor.")
        if not torch.equal(state[key], state[alt]):
            raise RuntimeError(f"{key} differs from {alt}.")
        if key not in module.state_dict():
            del state[key]
    incompatible = module.load_state_dict(state, strict=False)
    missing = list(incompatible.missing_keys)
    unexpected = list(incompatible.unexpected_keys)
    print(f"PKINet ImageNet load missing keys ({len(missing)}): {missing}")
    print(f"PKINet ImageNet load unexpected keys ({len(unexpected)}): {unexpected}")
    if missing or unexpected:
        raise RuntimeError(
            f"PKINet ImageNet checkpoint does not match the model "
            f"({len(missing)} missing, {len(unexpected)} unexpected)."
        )


def build_pkinet_fpn_backbone(
    backbone_name: str,
    *,
    pretrained: bool = False,
    pretrained_path: Optional[str] = None,
) -> PKINetWithFPN:
    """Build PKINet-S + FPN. ``pretrained=True`` requires a local ImageNet file."""
    _require_torch()
    if backbone_name != "pkinet_s":
        raise ValueError(f"build_pkinet_fpn_backbone only supports 'pkinet_s', got {backbone_name!r}.")
    body = PKINet()
    if pretrained:
        load_pkinet_imagenet_weights(body, pretrained_path)
    return PKINetWithFPN(body)
