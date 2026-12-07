"""PKINet-S backbone, ImageNet loader, and the 3× Oriented R-CNN recipe."""

from __future__ import annotations

import importlib
import os
import sys
from copy import deepcopy
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

pytest.importorskip("torch")
pytest.importorskip("torchvision")

import torch
from torch import nn

from oriented_det.geometry import RBox
from oriented_det.models.backbones.pkinet import PKINet, build_pkinet_fpn_backbone, load_pkinet_imagenet_weights
from oriented_det.models.oriented_rcnn import OrientedRCNN
from oriented_det.models.utils import setup_backbone
from oriented_det.train.config import CheckpointConfig, ModelConfig, TrainingExperimentConfig
from oriented_det.train.utils import apply_weight_decay_multipliers

_ROOT = Path(__file__).resolve().parents[1]
_KEYS = Path(__file__).with_name("pkinet_s_official_keys.txt")
_RECIPE = _ROOT / "configs" / "oriented_rcnn" / "dota_le90_3x_pkinet_s.json"
_ONE_X = _ROOT / "configs" / "oriented_rcnn" / "dota_le90_1x.json"


def _train():
    tools_dir = str(_ROOT / "tools")
    if tools_dir not in sys.path:
        sys.path.insert(0, tools_dir)
    return importlib.import_module("train")


def _official_checkpoint(body: PKINet) -> dict:
    state = {f"backbone.{key}": value.detach().clone() for key, value in body.state_dict().items()}
    state["head.fc.weight"] = torch.zeros(10, 8)
    state["head.fc.bias"] = torch.zeros(10)
    return state


def test_pkinet_fpn_shapes():
    net = build_pkinet_fpn_backbone("pkinet_s", pretrained=False)
    feats = net(torch.zeros(1, 3, 256, 256))
    assert list(feats) == ["0", "1", "2", "3", "pool"]
    for key, stride in zip(["0", "1", "2", "3", "pool"], (4, 8, 16, 32, 64)):
        assert feats[key].shape == (1, 256, 256 // stride, 256 // stride)
    assert net.out_channels == 256


def test_parameter_counts_and_official_keys():
    body = PKINet()
    assert sum(p.numel() for p in body.parameters()) == 13_739_584
    keys = sorted(body.state_dict())
    expected = _KEYS.read_text(encoding="utf-8").splitlines()
    assert keys == expected
    assert len(keys) == 2404

    model = OrientedRCNN(
        num_classes=15,
        backbone_name="pkinet_s",
        pretrained_backbone=False,
        frozen_stages=None,
        trainable_layers=5,
    )
    assert sum(p.numel() for p in model.parameters()) == 30_859_370


def test_blocks_in_a_stage_share_one_input():
    body = PKINet()
    seen = []

    def _hook(_module, inputs):
        seen.append(inputs[0].detach().clone())

    handles = [block.register_forward_pre_hook(_hook) for block in body.stages[1].blocks]
    body(torch.zeros(1, 3, 64, 64))
    for handle in handles:
        handle.remove()
    assert len(seen) == len(body.stages[1].blocks)
    for tensor in seen[1:]:
        assert torch.equal(tensor, seen[0])


def test_trainable_bn_caa_kernels_and_drop_path():
    body = PKINet()
    frozen = torch.nn.SyncBatchNorm
    try:
        from torchvision.ops import FrozenBatchNorm2d
    except Exception:  # pragma: no cover
        FrozenBatchNorm2d = ()
    for module in body.modules():
        assert not isinstance(module, frozen)
        if FrozenBatchNorm2d:
            assert not isinstance(module, FrozenBatchNorm2d)
    assert all(param.requires_grad for param in body.parameters())

    expected = [float(v) for v in torch.linspace(0, 0.1, 40)]
    got = []
    for stage in body.stages[1:]:
        for index, block in enumerate(stage.blocks):
            kernel = block.block.caa_factor.h_conv.conv.kernel_size
            assert kernel == (1, 11 + 2 * index)
            got.append(float(block.drop_path.p))
    assert got == pytest.approx(expected)


def test_oriented_rcnn_backward_reaches_stem():
    model = OrientedRCNN(
        num_classes=2,
        backbone_name="pkinet_s",
        pretrained_backbone=False,
        frozen_stages=None,
        trainable_layers=5,
        fpn_strides=[4, 8, 16, 32, 64],
    )
    image = torch.rand(3, 256, 256)
    target = {"rboxes": [RBox(128, 128, 64, 32, 0.0)], "labels": torch.tensor([1])}
    model.train()
    losses = model([image], [target])
    loss = sum(value for value in losses.values() if torch.is_tensor(value) and value.ndim == 0)
    loss.backward()
    grad = model.backbone.body.stem.down_conv.conv.weight.grad
    assert grad is not None
    assert float(grad.abs().sum()) > 0


def test_imagenet_loader_round_trip_and_failures(tmp_path):
    body = PKINet()
    wrapped = {"state_dict": _official_checkpoint(body)}
    raw = {key[len("backbone.") :]: value for key, value in wrapped["state_dict"].items() if key.startswith("backbone.")}
    path = tmp_path / "pkinet.pth"
    torch.save(wrapped, path)
    fresh = PKINet()
    load_pkinet_imagenet_weights(fresh, str(path))
    for key, value in body.state_dict().items():
        assert torch.equal(fresh.state_dict()[key], value)

    raw_path = tmp_path / "raw.pth"
    torch.save(raw, raw_path)
    load_pkinet_imagenet_weights(PKINet(), str(raw_path))

    with pytest.raises(RuntimeError, match="not found"):
        load_pkinet_imagenet_weights(PKINet(), str(tmp_path / "missing.pth"))
    with pytest.raises(RuntimeError, match="unset"):
        load_pkinet_imagenet_weights(PKINet(), None)

    broken = deepcopy(wrapped)
    del broken["state_dict"]["backbone.stages.1.blocks.0.gamma1"]
    broken_path = tmp_path / "broken.pth"
    torch.save(broken, broken_path)
    with pytest.raises(RuntimeError, match="does not match"):
        load_pkinet_imagenet_weights(PKINet(), str(broken_path))

    mismatched = deepcopy(wrapped)
    mismatched["state_dict"]["backbone.stem.down_conv.conv.weight"].add_(1)
    bad_stem = tmp_path / "bad_stem.pth"
    torch.save(mismatched, bad_stem)
    with pytest.raises(RuntimeError, match="differs"):
        load_pkinet_imagenet_weights(PKINet(), str(bad_stem))


def test_imagenet_loader_reads_mmengine_checkpoint(tmp_path):
    import types

    body = PKINet()

    class HistoryBuffer:
        def __init__(self):
            self._log = [1.0]

    HistoryBuffer.__module__ = "mmengine.logging.history_buffer"
    HistoryBuffer.__qualname__ = "HistoryBuffer"
    for name in ("mmengine", "mmengine.logging", "mmengine.logging.history_buffer"):
        sys.modules.setdefault(name, types.ModuleType(name))
    sys.modules["mmengine.logging.history_buffer"].HistoryBuffer = HistoryBuffer
    path = tmp_path / "mmengine.pth"
    torch.save(
        {"meta": {}, "state_dict": _official_checkpoint(body), "message_hub": HistoryBuffer()},
        path,
    )
    for name in list(sys.modules):
        if name == "mmengine" or name.startswith("mmengine."):
            del sys.modules[name]

    fresh = PKINet()
    load_pkinet_imagenet_weights(fresh, str(path))
    for key, value in body.state_dict().items():
        assert torch.equal(fresh.state_dict()[key], value)


def test_setup_backbone_resnet_and_pkinet_freeze_rules():
    backbone, channels = setup_backbone(None, "resnet18", pretrained_backbone=False, trainable_layers=3)
    assert channels == 256
    assert type(backbone).__name__ != "PKINetWithFPN"

    with pytest.raises(ValueError, match="frozen_stages"):
        setup_backbone(None, "pkinet_s", pretrained_backbone=False, frozen_stages=1, trainable_layers=5)
    with pytest.raises(ValueError, match="trainable_layers"):
        setup_backbone(None, "pkinet_s", pretrained_backbone=False, trainable_layers=3)
    with pytest.raises(ValueError, match="returned_layers"):
        setup_backbone(None, "pkinet_s", pretrained_backbone=False, returned_layers=[2, 3, 4])


def test_recipe_overrides_only_the_listed_keys():
    one = TrainingExperimentConfig.load(_ONE_X)
    recipe = TrainingExperimentConfig.load(_RECIPE)
    assert recipe.model.backbone == "pkinet_s"
    assert recipe.model.pretrained_backbone is True
    assert recipe.model.pretrained_backbone_path == "pretrained/pkinet_s_pretrain.pth"
    assert recipe.model.frozen_stages is None
    assert recipe.model.fpn_returned_layers == [1, 2, 3, 4]
    assert recipe.model.fpn_strides == [4, 8, 16, 32, 64]
    assert recipe.training.num_epochs == 36
    assert recipe.training.optimizer == "adamw"
    assert recipe.training.learning_rate == pytest.approx(0.0002)
    assert recipe.training.weight_decay == pytest.approx(0.05)
    assert recipe.training.adamw_betas == [0.9, 0.999]
    assert recipe.training.weight_decay_norm_mult == pytest.approx(0.0)
    assert recipe.training.weight_decay_bias_mult == pytest.approx(0.0)
    assert list(recipe.training.lr_scheduler_milestones) == [24, 33]
    assert recipe.training.lr_scheduler_gamma == pytest.approx(0.1)
    assert recipe.training.lr_warmup_steps == 500
    assert recipe.training.max_grad_norm == pytest.approx(35.0)
    assert recipe.training.use_amp is False
    assert recipe.data_loader.batch_size == 2
    assert recipe.evaluation.val_map_every_n_epochs == 3

    one_dict = one.to_dict()
    recipe_dict = recipe.to_dict()
    recipe_dict["model"]["backbone"] = one_dict["model"]["backbone"]
    recipe_dict["model"]["pretrained_backbone_path"] = one_dict["model"].get("pretrained_backbone_path")
    recipe_dict["model"]["frozen_stages"] = one_dict["model"]["frozen_stages"]
    for key in (
        "num_epochs",
        "optimizer",
        "learning_rate",
        "weight_decay",
        "adamw_betas",
        "weight_decay_norm_mult",
        "weight_decay_bias_mult",
        "lr_scheduler_milestones",
    ):
        recipe_dict["training"][key] = one_dict["training"][key]
    recipe_dict["evaluation"]["val_map_every_n_epochs"] = one_dict["evaluation"]["val_map_every_n_epochs"]
    assert recipe_dict == one_dict


def test_layernorm_weight_decay_group_and_gamma_stays_in_decay():
    body = PKINet()
    groups = apply_weight_decay_multipliers(
        [{"params": list(body.parameters())}],
        body,
        0.05,
        0.0,
        0.0,
    )
    norm_ids = {id(param) for group in groups if group["name"] == "norm" for param in group["params"]}
    decay_ids = {id(param) for group in groups if group["name"] == "decay" for param in group["params"]}
    layer_norm = next(module for module in body.modules() if isinstance(module, nn.LayerNorm))
    assert id(layer_norm.weight) in norm_ids
    assert id(layer_norm.bias) in norm_ids
    assert id(body.stages[1].blocks[0].gamma1) in decay_ids
    assert id(body.stages[1].blocks[0].gamma2) in decay_ids


def test_inference_load_does_not_need_the_imagenet_file(tmp_path):
    model = OrientedRCNN(
        num_classes=2,
        backbone_name="pkinet_s",
        pretrained_backbone=False,
        frozen_stages=None,
        trainable_layers=5,
        returned_layers=[1, 2, 3, 4],
        fpn_strides=[4, 8, 16, 32, 64],
    )
    ckpt = tmp_path / "detector.pth"
    torch.save({"model_state_dict": model.state_dict()}, ckpt)
    cfg = TrainingExperimentConfig(
        model_type="oriented_rcnn",
        num_classes=2,
        model=ModelConfig(
            backbone="pkinet_s",
            pretrained_backbone=True,
            pretrained_backbone_path=str(tmp_path / "missing-imagenet.pth"),
            frozen_stages=None,
            trainable_layers=5,
            fpn_returned_layers=[1, 2, 3, 4],
            fpn_strides=[4, 8, 16, 32, 64],
        ),
    )
    cfg_path = tmp_path / "config.json"
    cfg.save(cfg_path)
    from oriented_det.runtime.checkpoint import load_model_from_checkpoint

    loaded, _, _ = load_model_from_checkpoint(str(ckpt), str(cfg_path), "cpu")
    assert type(loaded.backbone).__name__ == "PKINetWithFPN"
    for key, value in model.state_dict().items():
        assert torch.equal(loaded.state_dict()[key], value)


def test_fresh_start_loads_imagenet_and_resume_skips_it(tmp_path):
    train = _train()
    cfg = TrainingExperimentConfig(
        model_type="oriented_rcnn",
        model=ModelConfig(
            backbone="pkinet_s",
            pretrained_backbone=True,
            pretrained_backbone_path=str(tmp_path / "missing-imagenet.pth"),
            frozen_stages=None,
            trainable_layers=5,
            fpn_returned_layers=[1, 2, 3, 4],
        ),
    )
    mock_cls = MagicMock()
    inst = MagicMock()
    inst.to = MagicMock(return_value=inst)
    mock_cls.return_value = inst
    with patch.object(train, "OrientedRCNN", mock_cls):
        train.create_model_from_config(cfg, num_classes=2, device=torch.device("cpu"), roi_class_weights=None)
    assert mock_cls.call_args.kwargs["pretrained_backbone"] is True

    detector = tmp_path / "detector.pth"
    torch.save({}, detector)
    cfg.checkpoint = CheckpointConfig(load_from_checkpoint=str(detector))
    with patch.object(train, "OrientedRCNN", mock_cls):
        train.create_model_from_config(cfg, num_classes=2, device=torch.device("cpu"), roi_class_weights=None)
    assert mock_cls.call_args.kwargs["pretrained_backbone"] is False

    cfg.checkpoint = CheckpointConfig(
        load_from_checkpoint=str(detector),
        load_include_prefixes=["backbone."],
    )
    with patch.object(train, "OrientedRCNN", mock_cls):
        train.create_model_from_config(cfg, num_classes=2, device=torch.device("cpu"), roi_class_weights=None)
    assert mock_cls.call_args.kwargs["pretrained_backbone"] is True


@pytest.mark.skipif(not os.environ.get("PKINET_S_IMAGENET"), reason="PKINET_S_IMAGENET is not set")
def test_real_imagenet_checkpoint_stem_matches_stages():
    path = os.environ["PKINET_S_IMAGENET"]
    body = PKINet()
    load_pkinet_imagenet_weights(body, path)
    state = body.state_dict()
    stem_keys = [key for key in state if key.startswith("stem.")]
    assert stem_keys
    for key in stem_keys:
        alt = "stages.0." + key[len("stem.") :]
        assert torch.equal(state[key], state[alt])
