"""PKINet-v2-S backbone, ImageNet loader, and the 1× Oriented R-CNN recipe."""

from __future__ import annotations

import importlib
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
from oriented_det.models.backbones.pkinet_v2 import (
    PKINetV2S,
    build_pkinet_v2_fpn_backbone,
    load_pkinet_v2_imagenet_weights,
)
from oriented_det.models.oriented_rcnn import OrientedRCNN
from oriented_det.models.utils import setup_backbone
from oriented_det.train.config import CheckpointConfig, ModelConfig, TrainingExperimentConfig

_ROOT = Path(__file__).resolve().parents[1]
_KEYS = Path(__file__).with_name("pkinet_v2_s_official_keys.txt")
_RECIPE = _ROOT / "configs" / "oriented_rcnn" / "dota_le90_1x_pkinet_v2_s.json"
_THREE_X = _ROOT / "configs" / "oriented_rcnn" / "dota_le90_3x_pkinet_v2_s.json"
_ONE_X = _ROOT / "configs" / "oriented_rcnn" / "dota_le90_1x.json"
_IMAGENET = _ROOT / "pretrained" / "pkinet-v2-s_pretrain.pth.tar"


def _train():
    tools_dir = str(_ROOT / "tools")
    if tools_dir not in sys.path:
        sys.path.insert(0, tools_dir)
    return importlib.import_module("train")


def _official_checkpoint(body: PKINetV2S) -> dict:
    state = {f"backbone.{key}": value.detach().clone() for key, value in body.state_dict().items()}
    state["head.weight"] = torch.zeros(1000, 512)
    state["head.bias"] = torch.zeros(1000)
    return state


def _drop_rates(body: PKINetV2S) -> list[float]:
    rates = []
    for stage in range(1, body.num_stages + 1):
        for block in getattr(body, f"block{stage}"):
            drop = block.drop_path
            rates.append(0.0 if isinstance(drop, nn.Identity) else float(drop.p))
    return rates


def test_pkinet_v2_fpn_shapes():
    net = build_pkinet_v2_fpn_backbone("pkinet_v2_s", pretrained=False)
    feats = net(torch.zeros(1, 3, 256, 256))
    assert list(feats) == ["0", "1", "2", "3", "pool"]
    for key, stride in zip(["0", "1", "2", "3", "pool"], (4, 8, 16, 32, 64)):
        assert feats[key].shape == (1, 256, 256 // stride, 256 // stride)
    assert net.out_channels == 256


def test_parameter_counts_and_official_keys():
    body = PKINetV2S()
    assert sum(p.numel() for p in body.parameters()) == 13_590_720
    keys = sorted(body.state_dict())
    expected = _KEYS.read_text(encoding="utf-8").splitlines()
    assert keys == expected
    assert len(keys) == 606

    model = OrientedRCNN(
        num_classes=15,
        backbone_name="pkinet_v2_s",
        pretrained_backbone=False,
        frozen_stages=None,
        trainable_layers=5,
    )
    assert sum(p.numel() for p in model.parameters()) == 30_726_890


def test_trainable_bn_and_drop_path():
    body = PKINetV2S()
    try:
        from torchvision.ops import FrozenBatchNorm2d
    except Exception:  # pragma: no cover
        FrozenBatchNorm2d = ()
    for module in body.modules():
        assert not isinstance(module, nn.SyncBatchNorm)
        if FrozenBatchNorm2d:
            assert not isinstance(module, FrozenBatchNorm2d)
    assert all(param.requires_grad for param in body.parameters())
    assert _drop_rates(body) == pytest.approx([float(v) for v in torch.linspace(0, 0.15, 10)])


def test_oriented_rcnn_backward_reaches_patch_embed():
    model = OrientedRCNN(
        num_classes=2,
        backbone_name="pkinet_v2_s",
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
    grad = model.backbone.body.patch_embed1.proj.weight.grad
    assert grad is not None
    assert float(grad.abs().sum()) > 0


def test_imagenet_loader_round_trip_and_failures(tmp_path):
    body = PKINetV2S()
    wrapped = {"state_dict": _official_checkpoint(body)}
    raw = {key[len("backbone.") :]: value for key, value in wrapped["state_dict"].items() if key.startswith("backbone.")}
    path = tmp_path / "pkinet.pth"
    torch.save(wrapped, path)
    fresh = PKINetV2S()
    load_pkinet_v2_imagenet_weights(fresh, str(path))
    for key, value in body.state_dict().items():
        assert torch.equal(fresh.state_dict()[key], value)

    raw_path = tmp_path / "raw.pth"
    torch.save(raw, raw_path)
    load_pkinet_v2_imagenet_weights(PKINetV2S(), str(raw_path))

    with pytest.raises(RuntimeError, match="not found"):
        load_pkinet_v2_imagenet_weights(PKINetV2S(), str(tmp_path / "missing.pth"))
    with pytest.raises(RuntimeError, match="unset"):
        load_pkinet_v2_imagenet_weights(PKINetV2S(), None)

    broken = deepcopy(wrapped)
    del broken["state_dict"]["backbone.block1.0.layer_scale_1"]
    broken_path = tmp_path / "broken.pth"
    torch.save(broken, broken_path)
    with pytest.raises(RuntimeError, match="does not match"):
        load_pkinet_v2_imagenet_weights(PKINetV2S(), str(broken_path))


def test_setup_backbone_rejects_freeze():
    with pytest.raises(ValueError, match="frozen_stages"):
        setup_backbone(None, "pkinet_v2_s", pretrained_backbone=False, frozen_stages=1, trainable_layers=5)
    with pytest.raises(ValueError, match="trainable_layers"):
        setup_backbone(None, "pkinet_v2_s", pretrained_backbone=False, trainable_layers=3)
    with pytest.raises(ValueError, match="returned_layers"):
        setup_backbone(None, "pkinet_v2_s", pretrained_backbone=False, returned_layers=[2, 3, 4])


def test_recipe_overrides_only_the_listed_keys():
    one = TrainingExperimentConfig.load(_ONE_X)
    recipe = TrainingExperimentConfig.load(_RECIPE)
    assert recipe.model.backbone == "pkinet_v2_s"
    assert recipe.model.pretrained_backbone is True
    assert recipe.model.pretrained_backbone_path == "pretrained/pkinet-v2-s_pretrain.pth.tar"
    assert recipe.model.frozen_stages is None
    assert recipe.model.fpn_returned_layers == [1, 2, 3, 4]
    assert recipe.model.fpn_strides == [4, 8, 16, 32, 64]
    assert recipe.training.num_epochs == 12
    assert recipe.training.optimizer == "adamw"
    assert recipe.training.learning_rate == pytest.approx(0.0001)
    assert recipe.training.weight_decay == pytest.approx(0.05)
    assert recipe.training.adamw_betas == [0.9, 0.999]
    assert recipe.training.weight_decay_norm_mult == pytest.approx(1.0)
    assert recipe.training.weight_decay_bias_mult == pytest.approx(1.0)
    assert list(recipe.training.lr_scheduler_milestones) == [8, 11]
    assert recipe.training.lr_scheduler_gamma == pytest.approx(0.1)
    assert recipe.training.lr_warmup_steps == 500
    assert recipe.training.max_grad_norm == pytest.approx(35.0)
    assert recipe.training.use_amp is False
    assert recipe.data_loader.batch_size == 2
    assert recipe.evaluation.val_map_every_n_epochs == 4
    assert recipe.preprocessing.enable_random_rotate is False

    one_dict = one.to_dict()
    recipe_dict = recipe.to_dict()
    recipe_dict["model"]["backbone"] = one_dict["model"]["backbone"]
    recipe_dict["model"]["pretrained_backbone_path"] = one_dict["model"].get("pretrained_backbone_path")
    recipe_dict["model"]["frozen_stages"] = one_dict["model"]["frozen_stages"]
    for key in ("optimizer", "learning_rate", "weight_decay", "adamw_betas"):
        recipe_dict["training"][key] = one_dict["training"][key]
    assert recipe_dict == one_dict


def test_three_x_recipe_adds_schedule_and_rotate():
    one = TrainingExperimentConfig.load(_RECIPE)
    recipe = TrainingExperimentConfig.load(_THREE_X)
    assert recipe.training.num_epochs == 36
    assert list(recipe.training.lr_scheduler_milestones) == [24, 33]
    assert recipe.training.learning_rate == pytest.approx(0.0001)
    assert recipe.training.optimizer == "adamw"
    assert recipe.data_loader.batch_size == 4
    assert recipe.training.gradient_accumulation_steps == 2
    assert recipe.training.lr_scaling_with_accumulation == "none"
    assert recipe.training.lr_warmup_steps == 500
    assert recipe.training.lr_warmup_start_factor == pytest.approx(1.0 / 3)
    assert recipe.model.roi_box_reg_aux_weight == pytest.approx(0.1)
    assert recipe.model.roi_box_reg_aux_loss_type == "probiou"
    assert recipe.model.roi_box_reg_main_loss_type == "smooth_l1"
    assert recipe.evaluation.val_map_every_n_epochs == 4
    assert recipe.preprocessing.enable_random_rotate is True
    assert recipe.preprocessing.random_rotate_prob == pytest.approx(0.5)
    assert recipe.preprocessing.random_rotate_angle_range == pytest.approx(180)
    assert recipe.preprocessing.random_rotate_rect_labels == ["storage-tank", "roundabout"]
    assert recipe.preprocessing.flip_prob == pytest.approx(0.25)
    assert recipe.preprocessing.enable_flip_horizontal is True
    assert recipe.preprocessing.enable_flip_vertical is True
    assert recipe.preprocessing.enable_flip_diagonal is True
    assert recipe.preprocessing.normalize_mean == pytest.approx(one.preprocessing.normalize_mean)
    assert recipe.preprocessing.normalize_std == pytest.approx(one.preprocessing.normalize_std)

    one_dict = one.to_dict()
    recipe_dict = recipe.to_dict()
    recipe_dict["training"]["num_epochs"] = one_dict["training"]["num_epochs"]
    recipe_dict["training"]["lr_scheduler_milestones"] = one_dict["training"]["lr_scheduler_milestones"]
    for key in (
        "gradient_accumulation_steps",
        "lr_scaling_with_accumulation",
        "lr_warmup_start_factor",
    ):
        recipe_dict["training"][key] = one_dict["training"][key]
    recipe_dict["data_loader"]["batch_size"] = one_dict["data_loader"]["batch_size"]
    recipe_dict["preprocessing"] = one_dict["preprocessing"]
    assert recipe_dict == one_dict


def test_inference_load_does_not_need_the_imagenet_file(tmp_path):
    model = OrientedRCNN(
        num_classes=2,
        backbone_name="pkinet_v2_s",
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
            backbone="pkinet_v2_s",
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
    assert type(loaded.backbone).__name__ == "PKINetV2WithFPN"
    for key, value in model.state_dict().items():
        assert torch.equal(loaded.state_dict()[key], value)


def test_fresh_start_loads_imagenet_and_resume_skips_it(tmp_path):
    train = _train()
    cfg = TrainingExperimentConfig(
        model_type="oriented_rcnn",
        model=ModelConfig(
            backbone="pkinet_v2_s",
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


@pytest.mark.skipif(not _IMAGENET.is_file(), reason="PKINet-v2-S ImageNet file is absent")
def test_real_imagenet_checkpoint_loads_strictly():
    body = PKINetV2S()
    load_pkinet_v2_imagenet_weights(body, str(_IMAGENET))
    assert sum(p.numel() for p in body.parameters()) == 13_590_720
