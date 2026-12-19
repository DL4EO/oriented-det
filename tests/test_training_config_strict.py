"""Tests for strict TrainingExperimentConfig loading and config/schema alignment."""

import json
from pathlib import Path
from dataclasses import fields

import pytest

from oriented_det.train.config import (
    TrainingExperimentConfig,
    AugmentationConfig,
    CheckpointConfig,
    DataLoaderConfig,
    DatasetConfig,
    EvaluationConfig,
    ProductionConfig,
    LossConfig,
    ModelConfig,
    PreprocessingConfig,
    TensorboardConfig,
    TrainingConfig,
    MODEL_SAVE_KEYS_BY_TYPE,
    resolve_ignore_margin_pixels,
    resolve_inference_score_threshold,
    resolve_inference_sliding_window_overlap_pixels,
    resolve_preds_score_threshold,
    resolve_preds_final_nms_iou_threshold,
    effective_eval_metric_thresholds,
    apply_inference_config_to_model,
    _strict_section,
    _field_names,
)


def test_strict_section_rejects_unknown_keys():
    with pytest.raises(ValueError, match="Unknown key"):
        _strict_section({"data_root": "/x", "typo": 1}, "dataset", DatasetConfig)


def test_strict_section_ignores_muted_keys():
    kwargs = _strict_section(
        {"data_root": "/x", "_muted_data_root": "/y", "_muted_typo": 1},
        "dataset",
        DatasetConfig,
    )

    assert kwargs == {"data_root": "/x"}


def test_load_accepts_model_anchor_angles_degrees(tmp_path: Path):
    """RetinaNet JSON stores prior angles in degrees; two-stage recipes may set the same key."""
    p = tmp_path / "anchor_angles.json"
    p.write_text(
        json.dumps(
            {
                "model_type": "rotated_retinanet",
                "dataset": {"data_root": str(tmp_path)},
                "model": {"anchor_angles": [-45, 0, 45], "backbone": "resnet18"},
            }
        ),
        encoding="utf-8",
    )
    cfg = TrainingExperimentConfig.load(p)
    assert cfg.model.anchor_angles == [-45, 0, 45]


def test_production_section_load_and_strict(tmp_path: Path):
    p = tmp_path / "inf.json"
    p.write_text(
        json.dumps(
            {
                "model_type": "rotated_faster_rcnn",
                "dataset": {"data_root": str(tmp_path)},
                "evaluation": {"train_val_score_threshold": 0.1, "iou_threshold": 0.4},
                "production": {"overlap_pixels": 192, "score_threshold": 0.35},
            }
        ),
        encoding="utf-8",
    )
    cfg = TrainingExperimentConfig.load(p)
    assert cfg.production.overlap_pixels == 192
    assert cfg.production.score_threshold == 0.35
    assert resolve_inference_score_threshold(cfg) == 0.35
    assert resolve_inference_sliding_window_overlap_pixels(cfg) == 192
    assert cfg.production.ignore_margin_pixels is None
    assert resolve_ignore_margin_pixels(cfg) == 0.0
    sc, pc, iou = effective_eval_metric_thresholds(cfg)
    assert sc == 0.1  # train-val uses evaluation only; production is deploy
    assert pc is None
    assert iou == 0.4

    p_default = tmp_path / "inf_default_overlap.json"
    p_default.write_text(
        json.dumps(
            {
                "model_type": "rotated_faster_rcnn",
                "dataset": {"data_root": str(tmp_path)},
                "production": {},
            }
        ),
        encoding="utf-8",
    )
    cfg_default = TrainingExperimentConfig.load(p_default)
    assert resolve_inference_sliding_window_overlap_pixels(cfg_default) == 200

    bad = tmp_path / "bad_inf.json"
    bad.write_text(
        json.dumps(
            {
                "model_type": "rotated_faster_rcnn",
                "dataset": {"data_root": str(tmp_path)},
                "production": {"typo_key": 1},
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Unknown key"):
        TrainingExperimentConfig.load(bad)


def test_effective_eval_per_class_merges_with_evaluation(tmp_path: Path):
    from oriented_det.train.config import merge_per_class_score_thresholds

    p = tmp_path / "merge_pc.json"
    p.write_text(
        json.dumps(
            {
                "model_type": "rotated_faster_rcnn",
                "dataset": {"data_root": str(tmp_path)},
                "evaluation": {
                    "train_val_score_threshold": 0.05,
                    "per_class_score_threshold": {"plane": 0.2, "ship": 0.3},
                },
                "production": {
                    "score_threshold": 0.45,
                    "per_class_score_threshold": {"ship": 0.5},
                },
            }
        ),
        encoding="utf-8",
    )
    cfg = TrainingExperimentConfig.load(p)
    sc, pc, iou = effective_eval_metric_thresholds(cfg)
    assert sc == pytest.approx(0.05)
    assert pc is not None
    assert pc["plane"] == 0.2
    assert pc["ship"] == 0.3  # train-val ignores production per-class
    merged = merge_per_class_score_thresholds(cfg)
    assert merged is not None
    assert merged["plane"] == 0.2
    assert merged["ship"] == 0.5  # preds/deploy apply production override
    assert resolve_inference_score_threshold(cfg) == pytest.approx(0.45)


def test_apply_inference_config_to_model_sets_existing_attrs():
    class _M:
        inference_pre_nms_score_threshold = 0.05
        rpn_pre_nms_top_n = 2000
        final_nms_iou_threshold = 0.1

    m = _M()
    apply_inference_config_to_model(
        m,
        ProductionConfig(
            inference_pre_nms_score_threshold=0.12,
            rpn_pre_nms_top_n=4000,
            final_nms_iou_threshold=0.35,
        ),
    )
    assert m.inference_pre_nms_score_threshold == 0.12
    assert m.rpn_pre_nms_top_n == 4000
    assert m.final_nms_iou_threshold == 0.35


def test_resolve_score_eval_val_is_shared_floor_train_monitor_stays_separate(tmp_path: Path):
    p = tmp_path / "preds_score.json"
    p.write_text(
        json.dumps(
            {
                "model_type": "rotated_fcos",
                "dataset": {"data_root": str(tmp_path)},
                "evaluation": {"train_val_score_threshold": 0.3},
                "production": {"score_threshold": 0.3},
            }
        ),
        encoding="utf-8",
    )
    cfg = TrainingExperimentConfig.load(p)
    val_sc, val_src = resolve_preds_score_threshold(cfg, data_split="val")
    assert val_sc == pytest.approx(0.05)
    assert "0.05" in val_src
    test_sc, test_src = resolve_preds_score_threshold(cfg, data_split="test")
    assert test_sc == pytest.approx(0.05)
    assert "0.05" in test_src
    assert resolve_inference_score_threshold(cfg) == pytest.approx(0.3)
    train_sc, _, _ = effective_eval_metric_thresholds(cfg)
    assert train_sc == pytest.approx(0.3)

    sc_cli, src_cli = resolve_preds_score_threshold(cfg, data_split="test", cli_score_threshold=0.12)
    assert sc_cli == pytest.approx(0.12)
    assert "CLI" in src_cli

    p_set = tmp_path / "preds_score_set.json"
    p_set.write_text(
        json.dumps(
            {
                "model_type": "rotated_fcos",
                "dataset": {"data_root": str(tmp_path)},
                "evaluation": {"train_val_score_threshold": 0.3, "preds_score_threshold": 0.08},
                "production": {"score_threshold": 0.3},
            }
        ),
        encoding="utf-8",
    )
    cfg_set = TrainingExperimentConfig.load(p_set)
    sc_set, src_set = resolve_preds_score_threshold(cfg_set, data_split="test")
    assert sc_set == pytest.approx(0.08)
    assert "test_score_threshold" in src_set


def test_legacy_evaluation_score_threshold_alias(tmp_path: Path):
    p = tmp_path / "legacy_score.json"
    p.write_text(
        json.dumps(
            {
                "model_type": "rotated_fcos",
                "dataset": {"data_root": str(tmp_path)},
                "evaluation": {"score_threshold": 0.27},
            }
        ),
        encoding="utf-8",
    )
    with pytest.warns(DeprecationWarning, match="val_score_threshold"):
        cfg = TrainingExperimentConfig.load(p)
    assert cfg.evaluation.val_score_threshold == pytest.approx(0.27)
    train_sc, _, _ = effective_eval_metric_thresholds(cfg)
    assert train_sc == pytest.approx(0.27)

    conflict = tmp_path / "conflict_score.json"
    conflict.write_text(
        json.dumps(
            {
                "model_type": "rotated_fcos",
                "dataset": {"data_root": str(tmp_path)},
                "evaluation": {
                    "score_threshold": 0.2,
                    "train_val_score_threshold": 0.3,
                },
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="both set"):
        TrainingExperimentConfig.load(conflict)


def test_resolve_preds_final_nms_prefers_evaluation_over_production(tmp_path: Path):
    p = tmp_path / "nms_split.json"
    p.write_text(
        json.dumps(
            {
                "model_type": "rotated_faster_rcnn",
                "dataset": {"data_root": str(tmp_path)},
                "model": {"final_nms_iou_threshold": 0.1},
                "evaluation": {"final_nms_iou_threshold": 0.1},
                "production": {"final_nms_iou_threshold": 0.3},
            }
        ),
        encoding="utf-8",
    )
    cfg = TrainingExperimentConfig.load(p)
    nms, src = resolve_preds_final_nms_iou_threshold(cfg, model_nms_threshold=0.3)
    assert nms == 0.1
    assert "evaluation" in src
    nms_cli, src_cli = resolve_preds_final_nms_iou_threshold(
        cfg, cli_nms_threshold=0.25, model_nms_threshold=0.3
    )
    assert nms_cli == 0.25
    assert "CLI" in src_cli
    # Deploy path still patches production onto the model.
    class _M:
        final_nms_iou_threshold = 0.1

    m = _M()
    apply_inference_config_to_model(m, cfg.production)
    assert m.final_nms_iou_threshold == 0.3


def test_load_rejects_unknown_root_key(tmp_path: Path):
    p = tmp_path / "c.json"
    p.write_text(
        json.dumps(
            {
                "model_type": "rotated_faster_rcnn",
                "dataset": {
                    "data_root": str(tmp_path),
                    "format": "dota",
                },
                "bogus_root": 1,
            }
        )
    )
    with pytest.raises(ValueError, match="Unknown key\\(s\\) at config root"):
        TrainingExperimentConfig.load(p)


def test_load_ignores_muted_root_and_section_keys(tmp_path: Path):
    p = tmp_path / "muted.json"
    p.write_text(
        json.dumps(
            {
                "model_type": "rotated_faster_rcnn",
                "_muted_model_type": "rotated_retinanet",
                "_muted_bogus_root": 1,
                "dataset": {
                    "data_root": str(tmp_path),
                    "_muted_data_root": "/unused",
                    "_muted_bogus_dataset": 2,
                },
                "training": {
                    "learning_rate": 0.01,
                    "_muted_learning_rate": 0.2,
                    "_muted_unknown_training": True,
                },
            }
        ),
        encoding="utf-8",
    )

    cfg = TrainingExperimentConfig.load(p)

    assert cfg.model_type == "rotated_faster_rcnn"
    assert cfg.dataset is not None
    assert cfg.dataset.data_root == tmp_path
    assert cfg.training.learning_rate == 0.01


def test_legacy_loss_none_serializes_as_cross_entropy(tmp_path: Path):
    p = tmp_path / "legacy_loss.json"
    p.write_text(
        json.dumps(
            {
                "model_type": "rotated_faster_rcnn",
                "dataset": {"data_root": str(tmp_path)},
                "model": {"roi_loss_type": "cross_entropy"},
                "loss": {"loss_type": "none"},
            }
        ),
        encoding="utf-8",
    )

    cfg = TrainingExperimentConfig.load(p)
    assert cfg.loss.loss_type == "cross_entropy"

    saved = tmp_path / "saved.json"
    cfg.save(saved)
    saved_cfg = json.loads(saved.read_text(encoding="utf-8"))
    assert saved_cfg["loss"]["loss_type"] == "cross_entropy"


def test_legacy_gpu_oriented_iou_samples_stripped(tmp_path: Path):
    p = tmp_path / "legacy_gpu_iou.json"
    p.write_text(
        json.dumps(
            {
                "model_type": "rotated_faster_rcnn",
                "dataset": {"data_root": str(tmp_path)},
                "model": {"gpu_oriented_iou_samples": 225},
            }
        ),
        encoding="utf-8",
    )

    cfg = TrainingExperimentConfig.load(p)
    assert not hasattr(cfg.model, "gpu_oriented_iou_samples")


def test_config_schema_fieldnames_align_with_dataclasses():
    """config.schema.json properties should cover TrainingExperimentConfig + nested dataclasses."""
    schema_path = Path(__file__).resolve().parents[1] / "configs" / "config.schema.json"
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    root_props = set(schema.get("properties", {}))

    def nested_keys(name: str) -> set[str]:
        return set(schema["properties"][name]["properties"])

    # Root keys that exist only in saved runs / optional metadata
    allowed_extra_schema = {
        "_base_",
    }
    dataclass_root = {f.name for f in fields(TrainingExperimentConfig)}
    missing_in_schema = dataclass_root - root_props - allowed_extra_schema
    extra_in_schema = (
        root_props
        - dataclass_root
        - {"_base_"}
    )
    assert not missing_in_schema, f"Schema missing top-level keys: {missing_in_schema}"
    # Schema may document _base_ only; that is not a dataclass field.
    assert not (extra_in_schema - {"_base_"}), f"Schema has unknown top-level keys vs dataclass: {extra_in_schema}"

    expected_sections = {
        "dataset": DatasetConfig,
        "data_loader": DataLoaderConfig,
        "augmentation": AugmentationConfig,
        "model": ModelConfig,
        "training": TrainingConfig,
        "evaluation": EvaluationConfig,
        "production": ProductionConfig,
        "checkpoint": CheckpointConfig,
        "loss": LossConfig,
        "tensorboard": TensorboardConfig,
        "preprocessing": PreprocessingConfig,
    }
    for section, dcls in expected_sections.items():
        assert nested_keys(section) == _field_names(dcls), section


@pytest.mark.parametrize(
    ("section", "key"),
    [
        ("dataset", "exclude_difficult"),
        ("model", "nms_threshold"),
        ("model", "nms_iou_schedule_epochs"),
        ("model", "nms_iou_schedule_values"),
        ("training", "lr_scheduler_step_size"),
    ],
)
def test_deleted_compatibility_keys_fail(tmp_path: Path, section: str, key: str):
    p = tmp_path / "legacy.json"
    cfg = {
        "model_type": "rotated_faster_rcnn",
        "dataset": {"data_root": str(tmp_path)},
        section: {key: True},
    }
    if section == "model":
        cfg[section][key] = 0.5
    p.write_text(json.dumps(cfg), encoding="utf-8")
    with pytest.raises(ValueError, match="Unknown key"):
        TrainingExperimentConfig.load(p)


def test_deleted_root_compatibility_key_fails(tmp_path: Path):
    p = tmp_path / "legacy_root.json"
    p.write_text(
        json.dumps(
            {
                "model_type": "rotated_faster_rcnn",
                "dataset": {"data_root": str(tmp_path)},
                "enable_augmentation": True,
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Unknown key"):
        TrainingExperimentConfig.load(p)


def test_model_save_keys_are_real_model_fields():
    model_fields = _field_names(ModelConfig)
    assert set(MODEL_SAVE_KEYS_BY_TYPE) == {
        "rotated_faster_rcnn",
        "oriented_rcnn",
        "rotated_retinanet",
        "rotated_fcos",
        "rotated_rtmdet",
        "yolo_obb",
    }
    for model_type, keys in MODEL_SAVE_KEYS_BY_TYPE.items():
        unknown = keys - model_fields
        assert not unknown, f"{model_type} allowlist has unknown fields: {sorted(unknown)}"
        assert keys < model_fields


def test_save_keeps_only_model_keys_the_detector_reads(tmp_path: Path):
    cfg = TrainingExperimentConfig(
        model_type="yolo_obb",
        model=ModelConfig(
            backbone="yolo_obb_s",
            yolo_obb_reg_max=8,
            fcos_stacked_convs=9,
            roi_box_reg_main_loss_type="probiou",
        ),
    )
    saved = cfg.to_dict()["model"]
    assert set(saved) == MODEL_SAVE_KEYS_BY_TYPE["yolo_obb"]
    assert saved["yolo_obb_reg_max"] == 8
    assert saved["yolo_obb_angle_weight"] == 0.2
    assert "fcos_stacked_convs" not in saved
    assert "roi_box_reg_main_loss_type" not in saved

    path = tmp_path / "yolo.json"
    cfg.save(path)
    reloaded = TrainingExperimentConfig.load(path)
    assert reloaded.model.yolo_obb_reg_max == 8
    assert reloaded.model.fcos_stacked_convs == 4
    assert reloaded.model.roi_box_reg_main_loss_type == "smooth_l1"


def test_save_keeps_two_stage_and_retinanet_keys(tmp_path: Path):
    faster = TrainingExperimentConfig(
        model_type="rotated_faster_rcnn",
        model=ModelConfig(
            roi_box_reg_main_loss_type="probiou",
            roi_box_reg_aux_weight=0.1,
            roi_box_reg_aux_loss_type="smooth_l1",
            yolo_obb_reg_max=4,
            rpn_min_size=3,
        ),
    )
    faster_model = faster.to_dict()["model"]
    assert set(faster_model) == MODEL_SAVE_KEYS_BY_TYPE["rotated_faster_rcnn"]
    assert faster_model["roi_box_reg_main_loss_type"] == "probiou"
    assert faster_model["rpn_min_size"] == 3
    assert "yolo_obb_reg_max" not in faster_model

    oriented = TrainingExperimentConfig(
        model_type="oriented_rcnn",
        model=ModelConfig(rpn_min_size=4, roi_use_hbb_for_matching=True),
    )
    oriented_model = oriented.to_dict()["model"]
    assert set(oriented_model) == MODEL_SAVE_KEYS_BY_TYPE["oriented_rcnn"]
    assert oriented_model["roi_use_hbb_for_matching"] is True
    assert "rpn_min_size" not in oriented_model
    assert "roi_box_reg_main_loss_type" not in oriented_model

    retina = TrainingExperimentConfig(
        model_type="rotated_retinanet",
        model=ModelConfig(
            anchor_angles=[-45, 0, 45],
            rpn_positive_iou_threshold=0.55,
            rpn_pre_nms_top_n=100,
            fcos_stacked_convs=2,
        ),
    )
    retina_model = retina.to_dict()["model"]
    assert set(retina_model) == MODEL_SAVE_KEYS_BY_TYPE["rotated_retinanet"]
    assert retina_model["anchor_angles"] == [-45, 0, 45]
    assert retina_model["rpn_positive_iou_threshold"] == 0.55
    assert "rpn_pre_nms_top_n" not in retina_model
    assert "fcos_stacked_convs" not in retina_model

    fcos = TrainingExperimentConfig(
        model_type="rotated_fcos",
        model=ModelConfig(fcos_angle_weight=0.4, anchor_scales=[4]),
    )
    fcos_model = fcos.to_dict()["model"]
    assert set(fcos_model) == MODEL_SAVE_KEYS_BY_TYPE["rotated_fcos"]
    assert fcos_model["fcos_angle_weight"] == 0.4
    assert "anchor_scales" not in fcos_model

    rtmdet = TrainingExperimentConfig(
        model_type="rotated_rtmdet",
        model=ModelConfig(rtmdet_assign_topk=7, box_reg_loss_type="riou"),
    )
    rtmdet_model = rtmdet.to_dict()["model"]
    assert set(rtmdet_model) == MODEL_SAVE_KEYS_BY_TYPE["rotated_rtmdet"]
    assert rtmdet_model["rtmdet_assign_topk"] == 7
    assert "box_reg_loss_type" not in rtmdet_model


def test_unknown_model_type_saves_every_model_field():
    cfg = TrainingExperimentConfig(
        model_type="custom_det",
        model=ModelConfig(fcos_stacked_convs=9),
    )
    saved = cfg.to_dict()["model"]
    assert set(saved) == _field_names(ModelConfig)
    assert saved["fcos_stacked_convs"] == 9


def test_verbose_saved_model_still_loads(tmp_path: Path):
    """Older run configs that stored unused ModelConfig fields still open."""
    path = tmp_path / "verbose.json"
    path.write_text(
        json.dumps(
            {
                "model_type": "yolo_obb",
                "model": {
                    "backbone": "yolo_obb_s",
                    "yolo_obb_reg_max": 8,
                    "fcos_stacked_convs": 9,
                    "roi_box_reg_angle_weight": 3.0,
                    "anchor_scales": [4, 8],
                },
            }
        ),
        encoding="utf-8",
    )
    loaded = TrainingExperimentConfig.load(path)
    assert loaded.model.yolo_obb_reg_max == 8
    assert loaded.model.fcos_stacked_convs == 9
    assert loaded.model.roi_box_reg_angle_weight == 3.0
    assert loaded.model.anchor_scales == [4, 8]


def test_all_repo_json_configs_load():
    root = Path(__file__).resolve().parents[1] / "configs"
    for p in sorted(root.rglob("*.json")):
        if p.name == "config.schema.json":
            continue
        cfg = TrainingExperimentConfig.load(p)
        assert isinstance(cfg, TrainingExperimentConfig)
        if "_base_" not in p.parts:
            assert cfg.production is not None, p.name
            assert cfg.production.ignore_margin_pixels == 0
            assert resolve_ignore_margin_pixels(cfg) == 0.0
        if cfg.model is not None:
            # Rotated RetinaNet uses the same pre-NMS score field as R-CNN;
            # ensure it is a real attribute (regression: must not be dropped or alias-only).
            assert isinstance(cfg.model.inference_pre_nms_score_threshold, float)
