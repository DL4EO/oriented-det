"""Swin-T backbone, weight-decay group, and the Oriented R-CNN recipes."""

from __future__ import annotations

import importlib
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

pytest.importorskip("torch")
pytest.importorskip("torchvision")

import torch
from torch import nn
from torchvision.ops import StochasticDepth

from oriented_det.geometry import RBox
from oriented_det.models.backbones.swin import Swin, build_swin_fpn_backbone
from oriented_det.models.oriented_rcnn import OrientedRCNN
from oriented_det.models.utils import setup_backbone
from oriented_det.train.config import CheckpointConfig, ModelConfig, TrainingExperimentConfig
from oriented_det.train.utils import apply_weight_decay_multipliers

_ROOT = Path(__file__).resolve().parents[1]
_ONE_X = _ROOT / "configs" / "oriented_rcnn" / "dota_le90_1x.json"
_RECIPE = _ROOT / "configs" / "oriented_rcnn" / "dota_le90_1x_swin_t.json"
_THREE_X = _ROOT / "configs" / "oriented_rcnn" / "dota_le90_3x_swin_t.json"
_RECIPE_S = _ROOT / "configs" / "oriented_rcnn" / "dota_le90_1x_swin_s.json"
_THREE_X_S = _ROOT / "configs" / "oriented_rcnn" / "dota_le90_3x_swin_s.json"


def _train():
    tools_dir = str(_ROOT / "tools")
    if tools_dir not in sys.path:
        sys.path.insert(0, tools_dir)
    return importlib.import_module("train")


@pytest.mark.parametrize("variant", ["swin_t", "swin_s"])
def test_swin_fpn_shapes(variant):
    net = build_swin_fpn_backbone(variant, pretrained=False)
    net.eval()
    with torch.no_grad():
        out = net(torch.zeros(1, 3, 1024, 1024))
    assert list(out) == ["0", "1", "2", "3", "pool"]
    expected = {
        "0": (1, 256, 256, 256),
        "1": (1, 256, 128, 128),
        "2": (1, 256, 64, 64),
        "3": (1, 256, 32, 32),
        "pool": (1, 256, 16, 16),
    }
    for key, shape in expected.items():
        assert tuple(out[key].shape) == shape


@pytest.mark.parametrize("variant", ["swin_t", "swin_s"])
def test_swin_fpn_shapes_when_side_is_not_a_multiple_of_32(variant):
    net = build_swin_fpn_backbone(variant, pretrained=False)
    net.eval()
    with torch.no_grad():
        out = net(torch.zeros(1, 3, 1000, 1000))
    assert tuple(out["0"].shape) == (1, 256, 250, 250)
    assert tuple(out["1"].shape) == (1, 256, 125, 125)
    assert tuple(out["2"].shape) == (1, 256, 63, 63)
    assert tuple(out["3"].shape) == (1, 256, 32, 32)
    assert tuple(out["pool"].shape) == (1, 256, 16, 16)


@pytest.mark.parametrize(
    "variant,drop_peak,n_blocks",
    [("swin_t", 0.2, 12), ("swin_s", 0.3, 24)],
)
def test_stage_norms_replace_the_classifier(variant, drop_peak, n_blocks):
    body = Swin(variant, pretrained=False)
    assert len(body.norms) == 4
    assert [tuple(norm.normalized_shape) for norm in body.norms] == [(96,), (192,), (384,), (768,)]
    keys = set(body.state_dict())
    assert not any(key == "norm.weight" or key.startswith("head.") for key in keys)
    probs = [float(module.p) for module in body.modules() if isinstance(module, StochasticDepth)]
    assert len(probs) == n_blocks
    assert max(probs) == pytest.approx(drop_peak)


@pytest.mark.parametrize("variant", ["swin_t", "swin_s"])
def test_oriented_rcnn_backward_reaches_patch_embed(variant):
    model = OrientedRCNN(
        num_classes=2,
        backbone_name=variant,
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
    grad = model.backbone.body.features[0][0].weight.grad
    assert grad is not None
    assert torch.count_nonzero(grad) > 0


@pytest.mark.parametrize("variant", ["swin_t", "swin_s"])
def test_setup_backbone_rejects_freeze_and_short_returned_layers(variant):
    with pytest.raises(ValueError, match="frozen_stages"):
        setup_backbone(None, variant, pretrained_backbone=False, frozen_stages=1, trainable_layers=5)
    with pytest.raises(ValueError, match="trainable_layers"):
        setup_backbone(None, variant, pretrained_backbone=False, trainable_layers=3)
    with pytest.raises(ValueError, match="returned_layers"):
        setup_backbone(None, variant, pretrained_backbone=False, returned_layers=[2, 3, 4])


def test_build_rejects_an_unknown_swin_name():
    with pytest.raises(ValueError, match="only supports"):
        build_swin_fpn_backbone("swin_b", pretrained=False)


@pytest.mark.parametrize("variant,n_tables", [("swin_t", 12), ("swin_s", 24)])
def test_relative_position_bias_joins_the_norm_group(variant, n_tables):
    body = Swin(variant, pretrained=False)
    groups = apply_weight_decay_multipliers(
        [{"params": list(body.parameters())}],
        body,
        0.05,
        0.0,
        1.0,
    )
    norm_ids = {id(param) for group in groups if group["name"] == "norm" for param in group["params"]}
    decay_ids = {id(param) for group in groups if group["name"] == "decay" for param in group["params"]}
    tables = [param for name, param in body.named_parameters() if name.endswith("relative_position_bias_table")]
    assert len(tables) == n_tables
    assert all(id(param) in norm_ids for param in tables)
    assert all(group["weight_decay"] == pytest.approx(0.0) for group in groups if group["name"] == "norm")
    linear = next(module for module in body.modules() if isinstance(module, nn.Linear))
    assert id(linear.weight) in decay_ids


def test_recipes_match_the_resnet_1x_except_the_listed_keys():
    one = TrainingExperimentConfig.load(_ONE_X)
    recipe = TrainingExperimentConfig.load(_RECIPE)
    three = TrainingExperimentConfig.load(_THREE_X)
    assert recipe.model.backbone == "swin_t"
    assert recipe.model.pretrained_backbone is True
    assert recipe.model.pretrained_backbone_path is None
    assert recipe.model.frozen_stages is None
    assert recipe.training.num_epochs == 12
    assert recipe.training.optimizer == "adamw"
    assert recipe.training.learning_rate == pytest.approx(0.0001)
    assert recipe.training.weight_decay == pytest.approx(0.05)
    assert recipe.training.adamw_betas == [0.9, 0.999]
    assert recipe.training.weight_decay_norm_mult == pytest.approx(0.0)
    assert recipe.training.weight_decay_bias_mult == pytest.approx(1.0)
    assert list(recipe.training.lr_scheduler_milestones) == [8, 11]
    assert recipe.training.max_grad_norm == pytest.approx(35.0)
    assert recipe.data_loader.batch_size == 2

    one_dict = one.to_dict()
    recipe_dict = recipe.to_dict()
    recipe_dict["model"]["backbone"] = one_dict["model"]["backbone"]
    recipe_dict["model"]["frozen_stages"] = one_dict["model"]["frozen_stages"]
    for key in (
        "optimizer",
        "learning_rate",
        "weight_decay",
        "adamw_betas",
        "weight_decay_norm_mult",
    ):
        recipe_dict["training"][key] = one_dict["training"][key]
    assert recipe_dict == one_dict

    assert three.model.backbone == "swin_t"
    assert three.model.frozen_stages is None
    assert three.training.num_epochs == 36
    assert list(three.training.lr_scheduler_milestones) == [24, 33]
    assert three.training.learning_rate == pytest.approx(0.0001)
    assert three.training.weight_decay_norm_mult == pytest.approx(0.0)
    assert three.data_loader.batch_size == 2
    fresh = recipe.to_dict()
    three_dict = three.to_dict()
    three_dict["training"]["num_epochs"] = fresh["training"]["num_epochs"]
    three_dict["training"]["lr_scheduler_milestones"] = fresh["training"]["lr_scheduler_milestones"]
    assert three_dict == fresh

    model = OrientedRCNN(
        num_classes=2,
        backbone_name=recipe.model.backbone,
        pretrained_backbone=False,
        frozen_stages=recipe.model.frozen_stages,
        trainable_layers=recipe.model.trainable_layers,
        returned_layers=recipe.model.fpn_returned_layers,
    )
    assert type(model.backbone).__name__ == "SwinWithFPN"


def test_swin_s_recipes_match_swin_t_except_the_backbone():
    tiny = TrainingExperimentConfig.load(_RECIPE)
    small = TrainingExperimentConfig.load(_RECIPE_S)
    three_tiny = TrainingExperimentConfig.load(_THREE_X)
    three_small = TrainingExperimentConfig.load(_THREE_X_S)
    assert small.model.backbone == "swin_s"
    assert small.model.pretrained_backbone is True
    assert small.model.pretrained_backbone_path is None
    assert small.model.frozen_stages is None
    assert small.training.num_epochs == 12
    assert small.data_loader.batch_size == 2
    tiny_dict = tiny.to_dict()
    small_dict = small.to_dict()
    small_dict["model"]["backbone"] = tiny_dict["model"]["backbone"]
    assert small_dict == tiny_dict

    assert three_small.model.backbone == "swin_s"
    assert three_small.training.num_epochs == 36
    assert list(three_small.training.lr_scheduler_milestones) == [24, 33]
    three_tiny_dict = three_tiny.to_dict()
    three_small_dict = three_small.to_dict()
    three_small_dict["model"]["backbone"] = three_tiny_dict["model"]["backbone"]
    assert three_small_dict == three_tiny_dict


@pytest.mark.parametrize("variant", ["swin_t", "swin_s"])
def test_fresh_start_loads_imagenet_and_resume_skips_it(tmp_path, variant):
    train = _train()
    cfg = TrainingExperimentConfig(
        model_type="oriented_rcnn",
        model=ModelConfig(
            backbone=variant,
            pretrained_backbone=True,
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


@pytest.mark.parametrize("variant", ["swin_t", "swin_s"])
def test_inference_load_does_not_download_imagenet(tmp_path, variant):
    model = OrientedRCNN(
        num_classes=2,
        backbone_name=variant,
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
            backbone=variant,
            pretrained_backbone=True,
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
    assert type(loaded.backbone).__name__ == "SwinWithFPN"
    for key, value in model.state_dict().items():
        assert torch.equal(loaded.state_dict()[key], value)
