"""Training experiment configuration (JSON + strict dataclasses).

See docs/user-guide/configuration.md and configs/config.schema.json for every key.
"""

from dataclasses import dataclass, field, asdict, fields
from pathlib import Path
from typing import Optional, Dict, List, Any, Union, Tuple
import json
import math
import warnings

from oriented_det.utils.config import MUTED_KEY_PREFIX, load_config


def _field_names(dcls: type) -> set[str]:
    return {f.name for f in fields(dcls)}


def _strict_section(
    raw: Any,
    section: str,
    dcls: type,
) -> Dict[str, Any]:
    """Build kwargs for *dcls*; raise with unknown keys (no silent drops)."""
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise TypeError(
            f"Config section {section!r} must be a JSON object, got {type(raw).__name__!r}."
        )
    active_raw = {
        k: v
        for k, v in raw.items()
        if not (isinstance(k, str) and k.startswith(MUTED_KEY_PREFIX))
    }
    allowed = _field_names(dcls)
    extra = set(active_raw) - allowed
    if extra:
        raise ValueError(
            f"Unknown key(s) in config section {section!r}: {sorted(extra)}. "
            f"Valid keys: {sorted(allowed)}"
        )
    return {k: active_raw[k] for k in allowed if k in active_raw}


def anchor_angles_deg_to_rad(
    angles_deg: Optional[List[float]],
) -> Optional[List[float]]:
    """JSON ``model.anchor_angles`` is degrees; model constructors take radians.

    ``None`` or empty keeps the constructor default (horizontal ``[0.0]``).
    """
    if angles_deg is None or len(angles_deg) == 0:
        return None
    return [math.radians(float(a)) for a in angles_deg]


def _normalize_legacy_loss_type(config_dict: Dict[str, Any]) -> None:
    """Rewrite legacy loss_type=none to explicit cross_entropy when it resolves to CE."""
    loss = config_dict.get("loss")
    if not isinstance(loss, dict) or loss.get("loss_type") != "none":
        return

    model = config_dict.get("model")
    roi_loss_type = "cross_entropy"
    if isinstance(model, dict):
        roi_loss_type = model.get("roi_loss_type", roi_loss_type)

    if roi_loss_type == "cross_entropy":
        loss["loss_type"] = "cross_entropy"


# Removed from ModelConfig; GPU IoU sample count is now env-driven (see ops/README.md).
_LEGACY_MODEL_KEYS = frozenset({"gpu_oriented_iou_samples"})

_LEGACY_ROI_BOX_REG_KEYS = (
    "roi_box_reg_iou_weight",
    "roi_box_reg_iou_loss_type",
    "roi_box_reg_iou_schedule_epochs",
    "roi_box_reg_iou_schedule_values",
    "roi_box_reg_smooth_l1_aux_weight",
)
_NEW_ROI_BOX_REG_AUX_KEYS = (
    "roi_box_reg_aux_weight",
    "roi_box_reg_aux_loss_type",
    "roi_box_reg_aux_schedule_epochs",
    "roi_box_reg_aux_schedule_values",
)
_DECODED_REG_LOSS_TYPES = frozenset({"probiou", "riou", "kfiou"})


def _normalize_legacy_model_keys(config_dict: Dict[str, Any]) -> None:
    """Drop obsolete ``model.*`` keys so older experiment configs still load."""
    model = config_dict.get("model")
    if not isinstance(model, dict):
        return
    for key in _LEGACY_MODEL_KEYS:
        model.pop(key, None)


# Older evaluation keys, including the intermediate names from the 0.4 rename.
# ``score_threshold`` was the in-train floor before ``train_val_score_threshold``.
_LEGACY_EVALUATION_KEYS = {
    "score_threshold": "val_score_threshold",
    "train_val_score_threshold": "val_score_threshold",
    "per_class_score_threshold": "val_per_class_score_threshold",
    "compute_map_every_n_epochs": "val_map_every_n_epochs",
    "extended_gt_metrics": "val_extended_gt_metrics",
    "use_exact_rotated_iou": "val_exact_rotated_iou",
    "compute_map_final": "val_map_at_end",
    "compute_test_map": "test_map",
    "compute_map_test": "test_map",
    "preds_score_threshold": "test_score_threshold",
    "use_exact_rotated_iou_for_final_map": "test_exact_rotated_iou",
}


def _legacy_eval_values_conflict(old: Any, new: Any) -> bool:
    if old is None or new is None:
        return old is not new
    if isinstance(old, bool) or isinstance(new, bool):
        return bool(old) != bool(new)
    if isinstance(old, (int, float)) and isinstance(new, (int, float)):
        return float(old) != float(new)
    return old != new


def _normalize_legacy_evaluation_keys(config_dict: Dict[str, Any]) -> None:
    """Rewrite pre-split evaluation keys onto ``val_*`` / ``test_*``."""
    evaluation = config_dict.get("evaluation")
    if not isinstance(evaluation, dict):
        return
    remapped: List[str] = []
    for old, new in _LEGACY_EVALUATION_KEYS.items():
        if old not in evaluation:
            continue
        legacy = evaluation.pop(old)
        if new in evaluation and _legacy_eval_values_conflict(legacy, evaluation[new]):
            raise ValueError(
                f"evaluation.{old} and evaluation.{new} both set with different "
                f"values ({legacy!r} vs {evaluation[new]!r}). Use {new} only."
            )
        if new not in evaluation:
            evaluation[new] = legacy
            remapped.append(old)
    if remapped:
        warnings.warn(
            "evaluation keys renamed: "
            + ", ".join(f"{old} → {_LEGACY_EVALUATION_KEYS[old]}" for old in remapped)
            + ". Use the val_* / test_* names.",
            DeprecationWarning,
            stacklevel=2,
        )


def _normalize_legacy_roi_box_reg_keys(config_dict: Dict[str, Any]) -> None:
    """Rewrite pre-rename ROI box-reg aux keys onto ``roi_box_reg_aux_*``.

    ``roi_box_reg_iou_weight`` was decoded aux when main is Smooth L1.
    ``roi_box_reg_smooth_l1_aux_weight`` was encoded aux when main is decoded.
    """
    model = config_dict.get("model")
    if not isinstance(model, dict):
        return
    present_legacy = [k for k in _LEGACY_ROI_BOX_REG_KEYS if k in model]
    if not present_legacy:
        return
    present_new = [k for k in _NEW_ROI_BOX_REG_AUX_KEYS if k in model]
    if present_new:
        raise ValueError(
            "Cannot mix legacy ROI box-reg keys "
            f"{present_legacy} with {present_new}. Use roi_box_reg_aux_weight / "
            "roi_box_reg_aux_loss_type only."
        )

    main = str(model.get("roi_box_reg_main_loss_type") or "smooth_l1").strip().lower()
    decoded_main = main in _DECODED_REG_LOSS_TYPES
    iou_w = model.pop("roi_box_reg_iou_weight", None)
    iou_type = model.pop("roi_box_reg_iou_loss_type", None)
    encoded_w = model.pop("roi_box_reg_smooth_l1_aux_weight", None)
    if "roi_box_reg_iou_schedule_epochs" in model:
        model["roi_box_reg_aux_schedule_epochs"] = model.pop(
            "roi_box_reg_iou_schedule_epochs"
        )
    if "roi_box_reg_iou_schedule_values" in model:
        model["roi_box_reg_aux_schedule_values"] = model.pop(
            "roi_box_reg_iou_schedule_values"
        )

    iou_w_f = float(iou_w) if iou_w is not None else 0.0
    encoded_w_f = float(encoded_w) if encoded_w is not None else 0.0
    if iou_w_f > 0.0 and encoded_w_f > 0.0:
        raise ValueError(
            "Legacy ROI box-reg configs cannot enable both "
            "roi_box_reg_iou_weight and roi_box_reg_smooth_l1_aux_weight."
        )

    if decoded_main:
        if iou_w_f > 0.0:
            raise ValueError(
                "roi_box_reg_iou_weight is decoded aux; when "
                "roi_box_reg_main_loss_type is decoded, use "
                "roi_box_reg_aux_weight with roi_box_reg_aux_loss_type "
                "'smooth_l1' (legacy: roi_box_reg_smooth_l1_aux_weight)."
            )
        if encoded_w is not None:
            model["roi_box_reg_aux_weight"] = encoded_w_f
            if encoded_w_f > 0.0:
                model["roi_box_reg_aux_loss_type"] = "smooth_l1"
    else:
        if encoded_w_f > 0.0:
            raise ValueError(
                "roi_box_reg_smooth_l1_aux_weight is encoded aux; when "
                "roi_box_reg_main_loss_type is smooth_l1, use "
                "roi_box_reg_aux_weight with a decoded "
                "roi_box_reg_aux_loss_type (legacy: roi_box_reg_iou_weight)."
            )
        if iou_w is not None:
            model["roi_box_reg_aux_weight"] = iou_w_f
        if iou_type is not None:
            model["roi_box_reg_aux_loss_type"] = iou_type

    warnings.warn(
        "Deprecated ROI box-reg keys "
        f"{present_legacy} were remapped to roi_box_reg_aux_weight / "
        "roi_box_reg_aux_loss_type. Update the config to the new names.",
        DeprecationWarning,
        stacklevel=2,
    )


def _normalize_legacy_cosine_t_max(config_dict: Dict[str, Any]) -> None:
    """Rewrite ``training.lr_scheduler_cosine_t_max`` onto ``lr_scheduler_cosine_epochs``."""
    training = config_dict.get("training")
    if not isinstance(training, dict) or "lr_scheduler_cosine_t_max" not in training:
        return
    t_max = training.pop("lr_scheduler_cosine_t_max")
    if t_max is None:
        return
    t_max_i = int(t_max)
    epochs = training.get("lr_scheduler_cosine_epochs")
    if epochs is not None and int(epochs) != t_max_i:
        raise ValueError(
            "Cannot set both lr_scheduler_cosine_t_max and "
            "lr_scheduler_cosine_epochs to different values. "
            "Use lr_scheduler_cosine_epochs only."
        )
    if epochs is None:
        training["lr_scheduler_cosine_epochs"] = t_max_i
    warnings.warn(
        "Deprecated training.lr_scheduler_cosine_t_max was remapped to "
        "lr_scheduler_cosine_epochs. Update the config to the new name.",
        DeprecationWarning,
        stacklevel=2,
    )


@dataclass
class DatasetConfig:
    """Dataset configuration."""
    data_root: Path
    format: str = "dota"  # Options: "dota", "airbus_playground", "hrsc2016", "fair1m", "ssdd", "hrsid", "yolo_obb", "coco"
    train_tiles_dir: Optional[Path] = None
    val_tiles_dir: Optional[Path] = None
    # Optional list of tile roots (MMRotate trainval-style union without on-disk merge).
    train_tiles_dirs: Optional[List[Path]] = None
    val_tiles_dirs: Optional[List[Path]] = None
    # Optional labeled test split (DOTA-layout folders). Null means no test tiles.
    test_tiles_dir: Optional[Path] = None
    test_tiles_dirs: Optional[List[Path]] = None
    same_folder: bool = False  # If True (DOTA), images and labels are in the same directory as train_tiles_dir/val_tiles_dir
    overlap: int = 16  # Tile overlap in pixels (even). Does not set the deploy edge margin.
    annotations_file: Optional[Path] = None
    split_file: Optional[Path] = None
    # Airbus Playground split.csv: integer fold id used as validation (default 0). Ignored for
    # legacy CSVs whose split column uses only the strings train/val.
    val_split_id: int = 0
    # Airbus Playground fold mode: when true, train split includes all folds (DOTA trainval parity);
    # val split still uses val_split_id for monitoring only.
    train_includes_val: bool = False
    ignore_labels: Optional[List[str]] = None
    # Extra aliases treated as hard-negative lookalikes. Reserved name "lookalike"
    # is always included even when this list is null/empty.
    lookalike_labels: Optional[List[str]] = None
    map_labels: Optional[Dict[str, str]] = None
    # Exact Playground tags (e.g. "Partially Hidden") that set DOTA difficult=1 and are
    # stripped from the semantic class_name at Airbus CSV load / generation time.
    # Not the same as ignore_labels (drop) or lookalike (hard negative).
    difficult_tags: Optional[List[str]] = None
    # How to handle DOTA "difficult" annotations (last field in label lines):
    # - "drop": remove difficult objects at read-time (fast; they never reach training/eval targets)
    # - "ignore": keep difficult objects but route them into ignore targets (MMRotate/MMDet-style)
    # - "keep": treat difficult objects as normal GT
    difficult_strategy: str = "drop"
    # When both are set, a box whose long side (pixels × gsd_m) is at most this
    # many metres is marked difficult=1 at Airbus CSV load. Exactly the cutoff
    # counts. Pair with difficult_strategy "ignore" so those boxes are don't-care.
    difficult_max_length_m: Optional[float] = None
    gsd_m: Optional[float] = None
    # Drop tiles with no GT after difficult_strategy / allowed_classes / ignore_labels (MMRotate parity).
    filter_empty_gt: bool = False
    max_train_samples: Optional[int] = None
    max_val_samples: Optional[int] = None
    # When set with max_train_samples / max_val_samples: pick indices via deterministic shuffle
    # instead of the first N in dataset order (see capped_subset_indices in train.utils).
    max_samples_shuffle_seed: Optional[int] = None
    allowed_classes: Optional[List[str]] = None
    # HRSC2016 / FAIR1M / SSDD / HRSID split name used for the training-loop train/val roles.
    # HRSC defaults (when null): train → trainval, val → test (MMRotate).
    # FAIR1M defaults (when null): train → train, val → val.
    # SSDD / HRSID defaults (when null): train → train, val → test (no official val).
    train_split: Optional[str] = None
    val_split: Optional[str] = None
    # Native formats (HRSC, FAIR1M, SSDD, HRSID, YOLO-OBB, COCO). Null means no third split.
    # DOTA-layout test data uses test_tiles_dir / test_tiles_dirs instead.
    test_split: Optional[str] = None
    # Optional CSV from tools/save_predictions (--save-tile-metrics-csv); join on image_id / stem
    tile_metrics_csv: Optional[Path] = None
    hard_tile_metric_column: str = "f1"
    hard_tile_threshold: float = 0.8
    hard_tile_oversample_factor: float = 2.0
    # Optional train-tile oversampling by GT class presence (no metrics CSV).
    # null / [] disables. Matching is case-sensitive exact class_name after the
    # loader's ignore / difficult / lookalike filtering. Lookalike routing labels
    # are never a match. Unknown names are warned once and ignored.
    class_tile_oversample_classes: Optional[List[str]] = None
    class_tile_oversample_factor: float = 1.0
    class_tile_oversample_min_count: int = 1
    # When tile_metrics_csv is set: drop vacuous true-negative tiles (tp=fp=fn=0) from train
    # before max_train_samples / hard-tile oversampling. Empty tiles with FPs stay and can
    # be oversampled. Requires filter_empty_gt=false in the loader to keep those hard empties.
    drop_easy_empty_tiles: bool = False

    def __post_init__(self):
        """Convert string paths to Path objects."""
        self.data_root = Path(self.data_root)
        if self.train_tiles_dir is not None:
            self.train_tiles_dir = Path(self.train_tiles_dir)
        if self.val_tiles_dir is not None:
            self.val_tiles_dir = Path(self.val_tiles_dir)
        if self.train_tiles_dirs is not None:
            self.train_tiles_dirs = [Path(p) for p in self.train_tiles_dirs]
        if self.val_tiles_dirs is not None:
            self.val_tiles_dirs = [Path(p) for p in self.val_tiles_dirs]
        if self.test_tiles_dir is not None:
            self.test_tiles_dir = Path(self.test_tiles_dir)
        if self.test_tiles_dirs is not None:
            self.test_tiles_dirs = [Path(p) for p in self.test_tiles_dirs]
        if self.annotations_file is not None:
            self.annotations_file = Path(self.annotations_file)
        if self.split_file is not None:
            self.split_file = Path(self.split_file)
        if self.tile_metrics_csv is not None:
            self.tile_metrics_csv = Path(self.tile_metrics_csv)

    def has_dota_tiles_config(self) -> bool:
        """True when train and val tile root(s) are configured."""
        train_ok = bool(self.train_tiles_dirs) or self.train_tiles_dir is not None
        val_ok = bool(self.val_tiles_dirs) or self.val_tiles_dir is not None
        return train_ok and val_ok

    def get_train_tile_roots(self) -> List[Path]:
        from ..data.dota import resolve_dota_tile_roots

        return resolve_dota_tile_roots(
            tiles_dirs=self.train_tiles_dirs,
            tiles_dir=self.train_tiles_dir,
            split_label="train",
        )

    def get_val_tile_roots(self) -> List[Path]:
        from ..data.dota import resolve_dota_tile_roots

        return resolve_dota_tile_roots(
            tiles_dirs=self.val_tiles_dirs,
            tiles_dir=self.val_tiles_dir,
            split_label="val",
        )

    def has_test_tiles(self) -> bool:
        """True when DOTA-layout test tile root(s) are configured."""
        return bool(self.test_tiles_dirs) or self.test_tiles_dir is not None

    def has_test_split(self) -> bool:
        """True when a labeled test split is configured (tiles or native ``test_split``)."""
        if self.has_test_tiles():
            return True
        return bool((self.test_split or "").strip())

    def get_test_tile_roots(self) -> List[Path]:
        from ..data.dota import resolve_dota_tile_roots

        return resolve_dota_tile_roots(
            tiles_dirs=self.test_tiles_dirs,
            tiles_dir=self.test_tiles_dir,
            split_label="test",
        )


@dataclass
class AugmentationConfig:
    """Augmentation configuration. Keys ordered: limits first, then p_* (probabilities)."""
    brightness_limit: float = 0.2
    contrast_limit: float = 0.2
    gamma_limit: tuple[int, int] = (80, 120)
    gauss_noise_var_limit: tuple[float, float] = (10.0, 50.0)
    blur_limit: int = 3
    clahe_clip_limit: float = 4.0
    # Ultralytics fractions: hue is a fraction of 180°, saturation and value of 255.
    hsv_h: float = 0.015
    hsv_s: float = 0.7
    hsv_v: float = 0.4
    p_brightness_contrast: float = 0.5
    p_gamma: float = 0.3
    p_noise: float = 0.2
    p_blur: float = 0.2
    p_clahe: float = 0.3
    p_hsv: float = 0.0


@dataclass
class DataLoaderConfig:
    """DataLoader configuration."""
    batch_size: int = 16
    num_workers: int = 4
    shuffle: bool = True
    pin_memory: bool = True


@dataclass
class ModelConfig:
    """Model configuration. Keys ordered by prefix: backbone, fpn_, anchor_, target_, roi_*, rpn_*, final_nms_*, etc."""
    # Backbone
    backbone: str = "resnet50"
    pretrained_backbone: bool = True
    # Local ImageNet file for backbones that do not download weights (PKINet-S, PKINet-v2-S).
    # swin_t and swin_s download torchvision weights and leave this unset.
    pretrained_backbone_path: Optional[str] = None
    trainable_layers: int = 5
    frozen_stages: Optional[int] = None
    # FPN
    fpn_returned_layers: Optional[List[int]] = None
    # Nominal strides (ROI init / logging); RPN/ROI forward uses strides derived from image_size and feature maps
    fpn_strides: Optional[List[int]] = None
    fpn_extra_level: bool = False
    # Anchors
    anchor_scales: List[int] = field(default_factory=lambda: [8, 16, 32])
    anchor_ratios: List[float] = field(default_factory=lambda: [0.5, 1.0, 2.0])
    # Degrees. ``None`` / empty → model default (horizontal ``[0]`` rad). Constructors take radians.
    anchor_angles: Optional[List[float]] = None
    anchor_octave_base_scale: Optional[float] = None
    anchor_scales_per_octave: Optional[int] = None
    # Box regression targets [dx, dy, dw, dh, dangle]
    target_means: tuple[float, float, float, float, float] = (0.0, 0.0, 0.0, 0.0, 0.0)
    target_stds: tuple[float, float, float, float, float] = (0.1, 0.1, 0.2, 0.2, 0.1)
    # ROI head (switch + params)
    roi_loss_type: str = "cross_entropy"
    roi_focal_alpha: float = 1.0
    roi_focal_gamma: float = 2.0
    roi_norm_factor: Optional[float] = 2.0
    roi_edge_swap: bool = True
    roi_proj_xy: bool = False
    roi_box_reg_angle_weight: float = 1.0
    roi_box_reg_angle_schedule_epochs: Optional[List[int]] = None
    roi_box_reg_angle_schedule_values: Optional[List[float]] = None
    roi_box_reg_aux_weight: float = 0.0
    roi_box_reg_aux_schedule_epochs: Optional[List[int]] = None
    roi_box_reg_aux_schedule_values: Optional[List[float]] = None
    roi_batch_size_per_image: int = 512
    roi_positive_iou_threshold: float = 0.5
    roi_negative_iou_threshold: float = 0.5
    roi_match_low_quality: bool = False
    roi_min_pos_iou: float = 0.5
    roi_box_reg_aux_loss_type: Optional[str] = None
    roi_box_reg_kfiou_fun: Optional[str] = None
    roi_box_reg_probiou_mode: Optional[str] = None
    roi_box_reg_main_loss_type: str = "smooth_l1"
    roi_box_reg_norm: str = "sampled_all"
    # RetinaNet head / regression
    retinanet_stacked_convs: int = 4
    box_reg_loss_type: str = "smooth_l1"
    box_reg_weight: float = 1.0
    # Rotated FCOS
    fcos_stacked_convs: int = 4
    fcos_center_sampling: bool = True
    fcos_center_sample_radius: float = 1.5
    fcos_norm_on_bbox: bool = True
    fcos_centerness_on_reg: bool = True
    fcos_scale_angle: bool = True
    fcos_regress_ranges: Optional[List[List[float]]] = None
    fcos_angle_weight: float = 1.0
    fcos_nms_pre: int = 2000
    # Rotated RTMDet
    rtmdet_stacked_convs: int = 2
    rtmdet_norm_on_bbox: bool = True
    rtmdet_scale_angle: bool = True
    rtmdet_exp_on_reg: bool = True
    rtmdet_qfl_beta: float = 2.0
    rtmdet_angle_weight: float = 0.2
    rtmdet_assign_topk: int = 13
    rtmdet_soft_center_radius: float = 3.0
    rtmdet_assign_iou_weight: float = 3.0
    rtmdet_nms_pre: int = 2000
    # YOLO-OBB
    yolo_obb_reg_max: int = 16
    yolo_obb_tal_topk: int = 13
    yolo_obb_tal_alpha: float = 0.5
    yolo_obb_tal_beta: float = 6.0
    yolo_obb_dfl_weight: float = 1.5
    yolo_obb_angle_weight: float = 0.2
    # Hold the angle at 0 and train the decoded box with CIoU (COCO pretrain).
    yolo_obb_force_horizontal: bool = False
    # Per-level classifier bias log(5 / num_classes / (640 / stride) ** 2).
    # False keeps log(0.01 / 0.99) on every level.
    yolo_obb_stride_cls_prior: bool = False
    # Anchor-center test only. 0 uses the raw box. Regression keeps the real size.
    yolo_obb_min_gt_side: float = 0.0
    # "bce" or "qfl" (quality focal loss on the same soft targets).
    yolo_obb_cls_loss_type: str = "bce"
    # "tal" or "dynamic_soft" (Rotated RTMDet center prior and IoU soft label).
    yolo_obb_assigner: str = "tal"
    yolo_obb_nms_pre: int = 2000
    aux_loss_type: Optional[str] = None
    aux_loss_weight: float = 0.0
    aux_angle_weight: float = 1.0
    aux_angle_lambda: float = 1.0
    # RPN
    rpn_min_size: float = 0.0
    rpn_pre_nms_top_n: int = 2000
    rpn_post_nms_top_n: int = 1000
    rpn_nms_threshold: float = 0.7
    rpn_batch_size_per_image: int = 256
    rpn_positive_iou_threshold: float = 0.7
    rpn_negative_iou_threshold: float = 0.3
    rpn_min_pos_iou: float = 0.3
    rpn_match_low_quality: bool = True
    # Matching / proposals
    use_hbb_for_matching: bool = True
    roi_use_hbb_for_matching: bool = False
    add_gt_as_proposals: bool = True
    # NMS and inference (after ROI head; distinct from rpn_nms_threshold)
    final_nms_iou_threshold: float = 0.5
    # If True, final ROI NMS runs on all classes together (reduces overlapping car/truck duplicates).
    nms_class_agnostic: bool = False
    # If True, post-ROI final oriented NMS uses exact polygon IoU on CPU (ignores GPU sampling NMS).
    final_nms_use_cpu: bool = False
    final_nms_iou_schedule_epochs: Optional[List[int]] = None
    final_nms_iou_schedule_values: Optional[List[float]] = None
    max_detections_per_image: int = 100
    inference_pre_nms_score_threshold: float = 0.05
    # If True, ROI inference uses argmax foreground class per proposal (MMRotate-style); if False,
    # keep every foreground class above inference_pre_nms_score_threshold (helps weak classifiers).
    roi_inference_top_class_only: bool = False

    def __post_init__(self) -> None:
        aux_w = float(self.roi_box_reg_aux_weight)
        aux_t = self.roi_box_reg_aux_loss_type
        if aux_t is not None:
            aux_t = str(aux_t).strip().lower()
            self.roi_box_reg_aux_loss_type = aux_t or None
            aux_t = self.roi_box_reg_aux_loss_type
        main_t = str(self.roi_box_reg_main_loss_type or "smooth_l1").strip().lower()
        self.roi_box_reg_main_loss_type = main_t
        allowed_aux = {"smooth_l1", "probiou", "riou", "kfiou"}
        if aux_w > 0.0:
            if not aux_t:
                raise ValueError(
                    "roi_box_reg_aux_weight > 0 requires roi_box_reg_aux_loss_type "
                    "(smooth_l1|probiou|riou|kfiou)."
                )
            if aux_t not in allowed_aux:
                raise ValueError(
                    f"roi_box_reg_aux_loss_type must be one of {sorted(allowed_aux)}, got {aux_t!r}."
                )
            if aux_t == main_t:
                raise ValueError(
                    "roi_box_reg_aux_loss_type must differ from roi_box_reg_main_loss_type "
                    f"(both {main_t!r})."
                )
            if main_t == "smooth_l1" and aux_t not in _DECODED_REG_LOSS_TYPES:
                raise ValueError(
                    "When roi_box_reg_main_loss_type is smooth_l1, "
                    "roi_box_reg_aux_loss_type must be probiou, riou, or kfiou."
                )
            if main_t in _DECODED_REG_LOSS_TYPES and aux_t != "smooth_l1":
                raise ValueError(
                    "When roi_box_reg_main_loss_type is decoded "
                    "(probiou/riou/kfiou), roi_box_reg_aux_loss_type must be smooth_l1."
                )
        elif aux_t is not None and aux_t not in allowed_aux:
            raise ValueError(
                f"roi_box_reg_aux_loss_type must be one of {sorted(allowed_aux)}, got {aux_t!r}."
            )


def _model_keys(*names: str) -> frozenset[str]:
    return frozenset(names)


# Written under ``model`` for each detector. Keep this aligned with
# ``tools/train.py:create_model_from_config`` and the YOLO / RTMDet builders.
# A key stays even when it equals the dataclass default, so a later default
# change cannot rewrite a saved run. Unknown model types keep every field.
_MODEL_SAVE_SHARED = _model_keys(
    "backbone",
    "pretrained_backbone",
    "frozen_stages",
    "fpn_strides",
    "inference_pre_nms_score_threshold",
    "final_nms_iou_threshold",
    "final_nms_use_cpu",
    "final_nms_iou_schedule_epochs",
    "final_nms_iou_schedule_values",
    "nms_class_agnostic",
    "max_detections_per_image",
)
_MODEL_SAVE_RESNET_FPN = _model_keys("trainable_layers", "fpn_returned_layers")
_MODEL_SAVE_ANCHORS = _model_keys("anchor_scales", "anchor_ratios")
_MODEL_SAVE_TARGETS = _model_keys("target_means", "target_stds")
_MODEL_SAVE_ROI_CLS = _model_keys("roi_loss_type", "roi_focal_alpha", "roi_focal_gamma")
_MODEL_SAVE_TWO_STAGE = (
    _MODEL_SAVE_SHARED
    | _MODEL_SAVE_RESNET_FPN
    | _MODEL_SAVE_ANCHORS
    | _MODEL_SAVE_TARGETS
    | _MODEL_SAVE_ROI_CLS
    | _model_keys(
        "roi_norm_factor",
        "roi_edge_swap",
        "roi_proj_xy",
        "roi_box_reg_angle_weight",
        "roi_box_reg_angle_schedule_epochs",
        "roi_box_reg_angle_schedule_values",
        "roi_box_reg_aux_weight",
        "roi_box_reg_aux_schedule_epochs",
        "roi_box_reg_aux_schedule_values",
        "roi_box_reg_aux_loss_type",
        "roi_box_reg_kfiou_fun",
        "roi_box_reg_probiou_mode",
        "roi_box_reg_norm",
        "roi_batch_size_per_image",
        "roi_positive_iou_threshold",
        "roi_negative_iou_threshold",
        "roi_match_low_quality",
        "roi_inference_top_class_only",
        "rpn_pre_nms_top_n",
        "rpn_post_nms_top_n",
        "rpn_nms_threshold",
        "rpn_batch_size_per_image",
        "rpn_positive_iou_threshold",
        "rpn_negative_iou_threshold",
        "rpn_min_pos_iou",
        "rpn_match_low_quality",
        "use_hbb_for_matching",
        "add_gt_as_proposals",
    )
)
_MODEL_SAVE_DECODED_AUX = _model_keys(
    "roi_box_reg_aux_weight",
    "roi_box_reg_aux_schedule_epochs",
    "roi_box_reg_aux_schedule_values",
    "roi_box_reg_aux_loss_type",
    "roi_box_reg_kfiou_fun",
    "roi_box_reg_probiou_mode",
    "roi_box_reg_main_loss_type",
    "box_reg_weight",
    "roi_batch_size_per_image",
    "roi_norm_factor",
    "roi_edge_swap",
)

MODEL_SAVE_KEYS_BY_TYPE: Dict[str, frozenset[str]] = {
    "rotated_faster_rcnn": _MODEL_SAVE_TWO_STAGE
    | _model_keys("rpn_min_size", "roi_min_pos_iou", "roi_box_reg_main_loss_type"),
    "oriented_rcnn": _MODEL_SAVE_TWO_STAGE
    | _model_keys("roi_use_hbb_for_matching", "pretrained_backbone_path"),
    "rotated_retinanet": (
        _MODEL_SAVE_SHARED
        | _MODEL_SAVE_RESNET_FPN
        | _MODEL_SAVE_ANCHORS
        | _MODEL_SAVE_TARGETS
        | _MODEL_SAVE_ROI_CLS
        | _MODEL_SAVE_DECODED_AUX
        | _model_keys(
            "fpn_extra_level",
            "anchor_angles",
            "anchor_octave_base_scale",
            "anchor_scales_per_octave",
            "retinanet_stacked_convs",
            "box_reg_loss_type",
            "rpn_positive_iou_threshold",
            "rpn_negative_iou_threshold",
            "use_hbb_for_matching",
        )
    ),
    "rotated_fcos": (
        _MODEL_SAVE_SHARED
        | _MODEL_SAVE_RESNET_FPN
        | _MODEL_SAVE_ROI_CLS
        | _model_keys(
            "fpn_extra_level",
            "box_reg_loss_type",
            "box_reg_weight",
            "fcos_stacked_convs",
            "fcos_center_sampling",
            "fcos_center_sample_radius",
            "fcos_norm_on_bbox",
            "fcos_centerness_on_reg",
            "fcos_scale_angle",
            "fcos_regress_ranges",
            "fcos_angle_weight",
            "fcos_nms_pre",
            "aux_loss_type",
            "aux_loss_weight",
            "aux_angle_weight",
            "aux_angle_lambda",
        )
    ),
    "rotated_rtmdet": _MODEL_SAVE_SHARED
    | _model_keys(
        "box_reg_weight",
        "rtmdet_stacked_convs",
        "rtmdet_norm_on_bbox",
        "rtmdet_scale_angle",
        "rtmdet_exp_on_reg",
        "rtmdet_qfl_beta",
        "rtmdet_angle_weight",
        "rtmdet_assign_topk",
        "rtmdet_soft_center_radius",
        "rtmdet_assign_iou_weight",
        "rtmdet_nms_pre",
    ),
    "yolo_obb": _MODEL_SAVE_SHARED
    | _model_keys(
        "box_reg_weight",
        "yolo_obb_reg_max",
        "yolo_obb_tal_topk",
        "yolo_obb_tal_alpha",
        "yolo_obb_tal_beta",
        "yolo_obb_dfl_weight",
        "yolo_obb_angle_weight",
        "yolo_obb_force_horizontal",
        "box_reg_loss_type",
        "yolo_obb_stride_cls_prior",
        "yolo_obb_min_gt_side",
        "yolo_obb_cls_loss_type",
        "yolo_obb_assigner",
        "yolo_obb_nms_pre",
    ),
}


def filter_model_dict_for_save(model: Dict[str, Any], model_type: str) -> Dict[str, Any]:
    """Keep ``model`` keys that ``model_type`` reads.

    Unknown types keep every key. Load still accepts the full ``ModelConfig``,
    so older verbose run configs open unchanged.
    """
    if not isinstance(model, dict):
        return model
    allowed = MODEL_SAVE_KEYS_BY_TYPE.get((model_type or "").strip().lower())
    if allowed is None:
        return model
    return {key: value for key, value in model.items() if key in allowed}


@dataclass
class TrainingConfig:
    """Training hyperparameters. Keys ordered: scheduler switch first, then lr_*, then rest."""
    # LR scheduler: switch first, then all lr_* grouped
    lr_scheduler_type: Optional[str] = None  # None/"multistep"/"step" | "reduce_on_plateau" | "one_cycle" | "cosine_annealing" | "cosine_annealing_with_tail" | "cosine_annealing_late" | "linear"
    lr_scheduler_step_epochs: int = 8
    lr_scheduler_milestones: Optional[List[int]] = None
    # Scalar: same factor at every MultiStepLR/StepLR drop. List: one factor per milestone.
    lr_scheduler_gamma: Any = 0.1
    lr_scheduler_plateau_metric: str = "total_loss"
    lr_scheduler_plateau_factor: float = 0.1
    lr_scheduler_plateau_patience: int = 5
    lr_scheduler_one_cycle_pct_start: float = 0.3
    lr_scheduler_one_cycle_div_factor: float = 25.0
    lr_scheduler_one_cycle_final_div_factor: float = 1e4
    lr_scheduler_cosine_eta_min: float = 1e-6
    # Cosine phase length (epochs). If set with num_epochs > this value, remaining epochs use a
    # fixed LR tail (see lr_scheduler_cosine_tail_lr). Alternative: set lr_scheduler_cosine_tail_epochs only.
    # Legacy JSON key lr_scheduler_cosine_t_max is remapped onto this field on load.
    lr_scheduler_cosine_epochs: Optional[int] = None
    lr_scheduler_cosine_tail_epochs: int = 0
    lr_scheduler_cosine_tail_lr: Optional[float] = None  # default: lr_scheduler_cosine_eta_min
    # cosine_annealing_late: flat base LR until this epoch, then cosine to eta_min by num_epochs.
    # None → num_epochs // 2.
    lr_scheduler_cosine_start_epoch: Optional[int] = None
    # linear: final_lr = learning_rate * end_factor (Ultralytics lrf; default 0.01 → 1e-4 at lr 0.01).
    lr_scheduler_linear_end_factor: float = 0.01
    lr_warmup_steps: int = 500
    # Fraction of each group's base LR at warmup step 0. 0 ramps from 0.
    # MMRotate linear warmup uses 1/3.
    lr_warmup_start_factor: float = 0.0
    # None leaves SGD momentum unchanged. 0.8 ramps up to ``momentum`` over lr_warmup_steps.
    warmup_momentum: Optional[float] = None
    # Bias-group LR at warmup progress 0. None ramps every group from 0.
    warmup_bias_lr: Optional[float] = None
    lr_scaling_with_accumulation: str = "linear"
    lr_scale_with_world_size: bool = False
    use_lr_param_groups: bool = False
    lr_mult_backbone: float = 0.5
    lr_mult_rpn: float = 0.5
    lr_mult_roi: float = 2.0
    lr_mult_other: float = 1.0
    # When set: applies to RetinaNet ``head.*``; for two-stage models, the same value applies to
    # ``rpn_head.*`` and ``roi_head.*`` (overrides lr_mult_rpn / lr_mult_roi for those groups).
    # When null: ``head.*`` uses lr_mult_other; RPN/ROI use lr_mult_rpn / lr_mult_roi.
    lr_mult_head: Optional[float] = None
    # Other training
    num_epochs: int = 20
    learning_rate: float = 0.001
    # "sgd" (default) or "adamw". Recipes that set adamw also set adamw_betas.
    optimizer: str = "sgd"
    momentum: float = 0.9
    nesterov: bool = False
    weight_decay: float = 0.0001
    adamw_betas: Optional[List[float]] = None
    # 1 keeps every parameter at weight_decay. 0 drops decay on norm / bias.
    weight_decay_norm_mult: float = 1.0
    weight_decay_bias_mult: float = 1.0
    # False keeps BatchNorm biases in the norm group. True moves them to the
    # bias group (Ultralytics, MMYOLO), so warmup_bias_lr and bias_mult apply.
    norm_bias_in_bias_group: bool = False
    use_ema: bool = False
    ema_momentum: float = 0.0002
    ema_gamma: float = 2000.0
    use_amp: bool = True
    gradient_accumulation_steps: int = 2
    # Null disables clipping (MMYOLO rotated RTMDet does not clip).
    max_grad_norm: Optional[float] = 1.0
    loss_weights: Optional[Dict[str, float]] = None
    # Optional partial freeze (0-based training-loop epoch index ``epoch``; same as checkpoint epoch).
    # While ``epoch < N``, the corresponding module does not train (``requires_grad=False``). ROI head
    # always remains trainable. RPN freeze is ignored when the model has no ``rpn_head`` (e.g. RetinaNet).
    freeze_backbone_epochs: int = 0
    freeze_rpn_epochs: int = 0
    # Early stopping (optional). When early_stop_patience is set, stop if monitored metric does not improve.
    early_stop_patience: Optional[int] = None
    early_stop_metric: str = "mAP"
    early_stop_min_delta: float = 0.0
    early_stop_higher_is_better: Optional[bool] = None


@dataclass
class EvaluationConfig:
    """Evaluation configuration.

    ``val_*`` is the in-train monitor (higher score floor, checkpoint selection).
    ``make eval-val`` uses the shared 0.05 floor, not ``val_score_threshold``.
    ``test_*`` is the once-at-the-end pass and ``make eval-test`` (published floor).
    DOTA points ``dataset.test_tiles_dir`` at the leaky val tiles so ``test_map`` is that sweep.
    """
    # In-train val / best_mAP confidence floor (not deploy, not make eval-val).
    val_score_threshold: float = 0.3
    # Optional class_name -> min score for the val pass; classes not listed use val_score_threshold.
    val_per_class_score_threshold: Optional[Dict[str, float]] = None
    val_map_every_n_epochs: int = 0  # If >0, compute val mAP every N epochs (current model)
    # Val mAP matching uses exact CPU polygon IoU when True. When False, GPU sampling.
    # Does not affect detection NMS or production/deploy decode.
    val_exact_rotated_iou: bool = True
    # Expensive GT–IoU histograms on the val mAP schedule.
    val_extended_gt_metrics: bool = False
    # After training, reload the best checkpoint and score val once more. Almost unused;
    # the publishable number is test_map.
    val_map_at_end: bool = False
    # After training, score the configured test split once on the best checkpoint.
    # Does not choose the checkpoint. Requires a test split. DOTA's test tiles are the val tiles.
    test_map: bool = False
    # Score floor for test_map / make eval-test / dota-submit. Null → 0.05.
    # make eval-val is also 0.05 for every model (see resolve_preds_score_threshold).
    test_score_threshold: Optional[float] = None
    # IoU backend for test_map. Null uses val_exact_rotated_iou.
    test_exact_rotated_iou: Optional[bool] = None
    iou_threshold: float = 0.5  # IoU threshold for mAP calculation
    # When set, mAP is the mean of area-under-PR at these rotated-IoU thresholds
    # (IoU matrix once). Null keeps 11-point AP at iou_threshold. OSSDD recipes
    # set 0.10, 0.15, ..., 0.95. iou_threshold still drives GT-cover and accuracy.
    map_iou_thresholds: Optional[List[float]] = None
    # AP integral per IoU threshold when map_iou_thresholds is set. "all_point" is the
    # VOC 2010 area under the precision-recall curve (DOTA / OSSDD recipes). "coco101" is
    # pycocotools: precision envelope read at 101 recall points, at most 100 detections
    # per image and class, classes without ground truth left out of the mean. The COCO
    # recipe sets "coco101" so the logged mAP matches COCOeval.
    map_ap_interpolation: str = "all_point"
    # Final detection NMS IoU for ``odet preds`` / ``make eval-val`` / ``make eval-test``
    # (MMRotate test parity). When set, overrides ``production.final_nms_iou_threshold``
    # on that path. Deploy / image_demo still use ``production.*``. Training val uses ``model.*``.
    final_nms_iou_threshold: Optional[float] = None

    def __post_init__(self) -> None:
        if self.map_ap_interpolation not in ("all_point", "coco101"):
            raise ValueError(
                "evaluation.map_ap_interpolation must be 'all_point' or 'coco101', "
                f"got {self.map_ap_interpolation!r}"
            )
        if not self.map_iou_thresholds:
            self.map_iou_thresholds = None
            return
        cleaned: List[float] = []
        for raw in self.map_iou_thresholds:
            value = float(raw)
            if not 0.0 < value <= 1.0:
                raise ValueError(
                    "evaluation.map_iou_thresholds values must be in (0, 1], "
                    f"got {value}"
                )
            cleaned.append(value)
        self.map_iou_thresholds = cleaned


@dataclass
class ProductionConfig:
    """Production overrides (deploy, save_predictions, image_demo).

    ``None`` on a field means: use the same source as before this block existed
    (``evaluation`` / ``model`` / ``dataset``), or deploy defaults for canvas flags (see schema).

    ``final_nms_iou_threshold`` / ``final_nms_use_cpu`` mirror ``model.*`` when set here;
    decode patches apply only when ``apply_inference_config_to_model`` runs on a loaded checkpoint
    (not during ``tools/train.py``).
    """

    score_threshold: Optional[float] = None
    per_class_score_threshold: Optional[Dict[str, float]] = None
    # After NMS: keep only these class names (case-insensitive). None = keep all.
    # Use this to hide classes for a client without score-floor hacks (e.g. drop aircraft).
    output_classes: Optional[List[str]] = None
    final_nms_iou_threshold: Optional[float] = None
    final_nms_use_cpu: Optional[bool] = None
    inference_pre_nms_score_threshold: Optional[float] = None
    max_detections_per_image: Optional[int] = None
    nms_class_agnostic: Optional[bool] = None
    roi_inference_top_class_only: Optional[bool] = None
    rpn_pre_nms_top_n: Optional[int] = None
    rpn_post_nms_top_n: Optional[int] = None
    rpn_nms_threshold: Optional[float] = None
    # Sliding-window overlap along each axis (pixels). None = 200 (same default as oriented_det.runtime.inference).
    overlap_pixels: Optional[int] = None
    # Interior margin (px): drop detections whose centroid lies in the outer band. None = 0 (off).
    ignore_margin_pixels: Optional[float] = None
    # Deploy: expand square canvas from first image (fixed resize). None = false.
    use_first_image_canvas: Optional[bool] = None
    # Deploy: always use config target_size / sliding window. None = true.
    stick_to_model_canvas: Optional[bool] = None


def resolve_inference_sliding_window_overlap_pixels(config: "TrainingExperimentConfig") -> int:
    """Sliding-window overlap in pixels per axis for production inference (ratio-free).

    Returns:
        ``production.overlap_pixels`` when set (clamped to ``>= 0``), else **200** (same default as
        :func:`oriented_det.runtime.inference.run_inference_auto`).
    """
    inf = getattr(config, "production", None)
    if inf is not None and getattr(inf, "overlap_pixels", None) is not None:
        return max(0, int(inf.overlap_pixels))
    return 200


def resolve_ignore_margin_pixels(config: "TrainingExperimentConfig") -> float:
    """Full-image edge margin in pixels for deploy.

    ``production.ignore_margin_pixels`` when set. Otherwise **0** (keep every box).
    """
    inf = getattr(config, "production", None)
    if inf is not None and getattr(inf, "ignore_margin_pixels", None) is not None:
        return max(0.0, float(inf.ignore_margin_pixels))
    return 0.0


def resolve_inference_score_threshold(config: "TrainingExperimentConfig") -> float:
    if getattr(config, "production", None) is not None:
        v = getattr(config.production, "score_threshold", None)
        if v is not None:
            return float(v)
    return float(getattr(config.evaluation, "val_score_threshold", 0.3))


def resolve_preds_score_threshold(
    config: "TrainingExperimentConfig",
    *,
    data_split: str = "val",
    cli_score_threshold: Optional[float] = None,
) -> Tuple[float, str]:
    """Score floor for ``odet preds`` on one split.

    ``val`` and ``train`` use **0.05** for every model. ``evaluation.val_score_threshold``
    is only the in-train monitor. ``test`` uses ``evaluation.test_score_threshold``
    when set, else **0.05**.

    CLI ``--score-threshold`` wins for either split. Ignores
    ``production.score_threshold``. Deploy / ``image_demo`` keep
    :func:`resolve_inference_score_threshold`. ``evaluation.test_map`` uses the
    test branch with no CLI override.
    """
    if cli_score_threshold is not None:
        return float(cli_score_threshold), "CLI --score-threshold"
    ev = getattr(config, "evaluation", None)
    if (data_split or "val") == "test":
        if ev is not None and getattr(ev, "test_score_threshold", None) is not None:
            return (
                float(ev.test_score_threshold),
                "evaluation.test_score_threshold",
            )
        return 0.05, "default 0.05 (test)"
    return 0.05, "default 0.05 (eval-val)"


def resolve_preds_final_nms_iou_threshold(
    config: "TrainingExperimentConfig",
    *,
    cli_nms_threshold: Optional[float] = None,
    model_nms_threshold: Optional[float] = None,
) -> Tuple[float, str]:
    """Final detection NMS IoU for ``odet preds`` / ``make eval-val``.

    Priority:
    1. CLI ``--nms-threshold``
    2. ``evaluation.final_nms_iou_threshold`` (published MMRotate-parity protocol)
    3. ``model_nms_threshold`` (live model attr after ``production`` patch, if provided)
    4. ``production.final_nms_iou_threshold`` then ``model.final_nms_iou_threshold``
    5. ``0.5``

    Deploy / ``image_demo`` do not use this helper; they keep ``production.*`` via
    :func:`apply_inference_config_to_model`.
    """
    if cli_nms_threshold is not None:
        return float(cli_nms_threshold), "CLI --nms-threshold"
    ev = getattr(config, "evaluation", None)
    if ev is not None and getattr(ev, "final_nms_iou_threshold", None) is not None:
        return (
            float(ev.final_nms_iou_threshold),
            "evaluation.final_nms_iou_threshold (eval-val / odet preds)",
        )
    if model_nms_threshold is not None:
        inf = getattr(config, "production", None)
        if inf is not None and getattr(inf, "final_nms_iou_threshold", None) is not None:
            return (
                float(model_nms_threshold),
                "production.final_nms_iou_threshold (patched onto model)",
            )
        return float(model_nms_threshold), "model.final_nms_iou_threshold"
    inf = getattr(config, "production", None)
    if inf is not None and getattr(inf, "final_nms_iou_threshold", None) is not None:
        return float(inf.final_nms_iou_threshold), "production.final_nms_iou_threshold"
    m = getattr(config, "model", None)
    if m is not None and getattr(m, "final_nms_iou_threshold", None) is not None:
        return float(m.final_nms_iou_threshold), "model.final_nms_iou_threshold"
    return 0.5, "default 0.5"


def effective_eval_metric_thresholds(
    config: "TrainingExperimentConfig",
) -> Tuple[float, Optional[Dict[str, float]], float]:
    """Score / per-class / IoU thresholds for the **val** monitor.

    ``make eval-val`` does not use this score. It uses
    :func:`resolve_preds_score_threshold` (0.05 on val).

    Uses ``evaluation.val_*`` only. ``production.score_threshold`` is deploy /
    ``image_demo`` (see :func:`resolve_inference_score_threshold`); it must not
    select ``best_mAP``. The test pass uses :func:`resolve_preds_score_threshold`
    with ``data_split='test'``.
    """
    ev = config.evaluation
    sc = float(ev.val_score_threshold)
    pc: Optional[Dict[str, float]] = None
    if ev.val_per_class_score_threshold:
        pc = {str(k): float(v) for k, v in ev.val_per_class_score_threshold.items()}
    iou = float(ev.iou_threshold)
    return sc, pc, iou


def resolved_map_iou_thresholds(
    config: "TrainingExperimentConfig",
) -> Optional[List[float]]:
    """Rotated-IoU list for multi-threshold mAP, or None for single-threshold AP."""
    raw = getattr(config.evaluation, "map_iou_thresholds", None)
    if not raw:
        return None
    return [float(v) for v in raw]


def merge_per_class_score_thresholds(
    config: "TrainingExperimentConfig",
) -> Optional[Dict[str, float]]:
    """Per-class score floors for ``odet preds`` / deploy (not train-val mAP).

    Start from ``evaluation.val_per_class_score_threshold``, then apply
    ``production.per_class_score_threshold`` key overrides.
    """
    ev = config.evaluation
    pc: Optional[Dict[str, float]] = None
    if ev.val_per_class_score_threshold:
        pc = {str(k): float(v) for k, v in ev.val_per_class_score_threshold.items()}
    inf = getattr(config, "production", None)
    if inf is not None and inf.per_class_score_threshold is not None:
        merged: Dict[str, float] = dict(pc) if pc else {}
        merged.update({str(k): float(v) for k, v in inf.per_class_score_threshold.items()})
        return merged if merged else None
    return pc


def resolve_output_classes(
    config: "TrainingExperimentConfig",
) -> Optional[List[str]]:
    """Post-NMS class allowlist from ``production.output_classes`` (``None`` = all).

    Used by ``odet preds``, ``image_demo``, deploy/Docker, and ONNX export.
    Excluded classes still compete in NMS; only the client-facing list is trimmed.
    """
    inf = getattr(config, "production", None)
    if inf is None or getattr(inf, "output_classes", None) is None:
        return None
    cleaned = [str(c).strip() for c in inf.output_classes if str(c).strip()]
    return cleaned


def config_use_exact_rotated_iou_for_map(config: "TrainingExperimentConfig") -> bool:
    """Whether periodic val mAP and GT-cover matching use exact CPU polygon IoU.

    Reads ``evaluation.val_exact_rotated_iou`` only. Final detection NMS and
    ``production.*`` decode settings are unrelated.
    """
    evaluation = getattr(config, "evaluation", None)
    if evaluation is None:
        return True
    return bool(getattr(evaluation, "val_exact_rotated_iou", True))


def config_use_exact_rotated_iou_for_final_map(config: "TrainingExperimentConfig") -> bool:
    """Whether ``test_map`` uses exact CPU polygon IoU.

    Reads ``evaluation.test_exact_rotated_iou`` when set; otherwise
    ``evaluation.val_exact_rotated_iou``. Does not affect NMS or production decode.
    """
    evaluation = getattr(config, "evaluation", None)
    if evaluation is None:
        return True
    override = getattr(evaluation, "test_exact_rotated_iou", None)
    if override is not None:
        return bool(override)
    return config_use_exact_rotated_iou_for_map(config)


def apply_inference_config_to_model(model: Any, inf: Optional[ProductionConfig]) -> None:
    """Patch decode / NMS-related attributes on ``model`` from non-null ``production.*`` fields.

    Call only for **checkpoint-based inference** outside the training loop — e.g.
    ``tools/save_predictions.load_model_from_checkpoint`` (deploy, ``image_demo``, ``test_single_image``).
    **Not** used by ``tools/train.py``: during training the live module keeps ``model.*`` only so
    deploy-oriented RPN/NMS overrides cannot slow or alter the train forward pass.

    Attributes that do not exist on ``model`` (e.g. RPN keys on RetinaNet) are skipped.
    """
    if inf is None:
        return

    def _set(name: str, value: Any) -> None:
        if value is None:
            return
        if hasattr(model, name):
            setattr(model, name, value)

    _set("inference_pre_nms_score_threshold", inf.inference_pre_nms_score_threshold)
    if inf.inference_pre_nms_score_threshold is not None and not hasattr(
        model, "inference_pre_nms_score_threshold"
    ):
        _set("score_threshold", inf.inference_pre_nms_score_threshold)

    _set("final_nms_iou_threshold", inf.final_nms_iou_threshold)
    _set("final_nms_use_cpu", inf.final_nms_use_cpu)
    _set("max_detections_per_image", inf.max_detections_per_image)
    _set("nms_class_agnostic", inf.nms_class_agnostic)
    _set("roi_inference_top_class_only", inf.roi_inference_top_class_only)
    _set("rpn_pre_nms_top_n", inf.rpn_pre_nms_top_n)
    _set("rpn_post_nms_top_n", inf.rpn_post_nms_top_n)
    _set("rpn_nms_threshold", inf.rpn_nms_threshold)


@dataclass
class CheckpointConfig:
    """Checkpoint loading and best-model selection configuration."""
    load_from_checkpoint: Optional[Path] = None
    load_from_experiment: Optional[Path] = None
    # When True and load_from_experiment is still unset: use newest other run under runs/<model_type>/.
    # When False: never auto-fill experiment dir (null checkpoint + null experiment = no weights loaded).
    discover_previous_run: bool = False
    # True: prefer latest checkpoint_epoch_*.pth, restore optimizer/scheduler per load_* flags, continue epochs.
    # False: prefer best_* checkpoint, typically epoch 0 with fresh optimizer unless config says otherwise.
    resume_from_checkpoint_epoch: bool = True
    load_optimizer_state: bool = True
    # When True (default), restore LR scheduler from checkpoint on resume. Set False to rebuild
    # cosine rebuild on resume when load_scheduler_state=false (see tools/train.py).
    load_scheduler_state: bool = True
    load_include_prefixes: Optional[List[str]] = None  # Load only keys whose names start with these prefixes
    load_exclude_prefixes: Optional[List[str]] = None  # Drop keys whose names start with these prefixes
    start_epoch: int = 0
    # Best checkpoint: metric name used to decide which checkpoint to keep (e.g. "mAP" or "total_loss")
    best_metric: Optional[str] = None  # Default in train: "total_loss"; use "mAP" to save at best validation mAP
    higher_is_better: Optional[bool] = None  # True for mAP, False for total_loss; if None, inferred from best_metric


@dataclass
class LossConfig:
    """Experiment-level classification loss selection and optional class weighting.

    loss_type chooses the recipe applied by tools/train.py:
    - cross_entropy: plain ROI CE (MMRotate-style; two-stage only)
    - class_weighted: ROI CE with dataset-derived class weights (two-stage only)
    - focal: unweighted focal (ROI softmax focal, or FCOS/RetinaNet sigmoid focal)
    - focal_weighted: same focal as ``focal``, plus dataset-derived class weights
      (ROI heads, and per-class column scales on FCOS/RetinaNet sigmoid focal).
      ``background_weight`` applies to two-stage ROI only (no background class
      in one-stage one-hot focal).
    - none: legacy fallback to model.roi_loss_type
    """
    loss_type: str = "class_weighted"
    class_weight_method: str = "sqrt"
    class_weight_beta: float = 0.9999  # Used by effective_num weighting
    # Optional schedule to ramp class weights in over epochs (e.g. uniform -> inv_freq).
    class_weight_schedule_type: Optional[str] = None  # None | "linear_ramp"
    class_weight_schedule_start_epoch: int = 0
    class_weight_schedule_end_epoch: int = 0
    class_weight_schedule_power: float = 1.0  # 1.0 = linear; >1 eases in
    background_weight: Optional[float] = None
    focal_alpha: float = 1.0
    focal_gamma: float = 2.0
    class_weight_overrides: Optional[Dict[str, float]] = None  # e.g. {"truck": 0.25} to reduce dominant-class bias
    label_smoothing: float = 0.0  # Label smoothing for ROI classification (e.g. 0.1 to reduce overconfidence)
    # Coarse-to-fine ROI classifier curriculum (single-run alternative to multi-stage training).
    roi_grouped_ce_enabled: bool = False
    roi_grouped_ce_groups: Optional[Dict[str, List[str]]] = None  # e.g. {"plane": ["Bomber Aircraft", ...]}
    roi_grouped_ce_schedule_type: Optional[str] = None  # None | "step" | "linear_ramp"
    roi_grouped_ce_schedule_start_epoch: int = 0
    roi_grouped_ce_schedule_end_epoch: int = 8  # step: first fine epoch; ramp: last grouped-heavy epoch
    roi_grouped_ce_schedule_power: float = 1.0


@dataclass
class TensorboardConfig:
    """TensorBoard and validation logging options."""
    log_debug_anchors_proposals: bool = False  # Log val/debug_anchors and val/debug_proposals
    vis_score_threshold: Optional[float] = None  # Min score for boxes in TB prediction images; None = use evaluation.val_score_threshold


# Default normalization: MMDetection/MMRotate (on [0,1] scale). Inference must use same as training.
PREPROCESSING_DEFAULT_MEAN = [123.675 / 255.0, 116.28 / 255.0, 103.53 / 255.0]  # RGB
PREPROCESSING_DEFAULT_STD = [58.395 / 255.0, 57.12 / 255.0, 57.375 / 255.0]  # RGB


@dataclass
class PreprocessingConfig:
    """Preprocessing. Keys ordered: resize_mode (switch) first, then target_size, window_size, normalize_*, pad_*, enable_flip_*, flip_prob, enable_random_rotate_*.

    resize_mode: ``fixed`` (stretch to target_size), ``pad`` (scale by large edge + pad to
    target_size), ``keep_ratio`` (scale by large edge; then ``pad_size_divisor``, MMRotate
    style), or ``crop`` (native-res crop/pad to target_size).

    window_size: optional ``[H, W]`` source crop for ``fixed`` and ``crop``. The network
    still receives ``target_size``. Training takes a random crop of this size and
    bilinear-resizes it onto ``target_size``; validation uses the center crop.
    Inference slides the same window. Per-axis scale is ``target_size / window_size``
    (512 onto 1024 is 2×). Null keeps training on the whole image and does not
    resize inference crops. ``pad`` and ``keep_ratio`` ignore it.
    """
    resize_mode: str = "fixed"
    target_size: Any = field(default_factory=lambda: [1024, 1024])
    # Source-pixel crop. Null: training sees the whole image; inference slice is target_size.
    window_size: Optional[List[int]] = None
    normalize_mean: List[float] = field(default_factory=lambda: list(PREPROCESSING_DEFAULT_MEAN))
    normalize_std: List[float] = field(default_factory=lambda: list(PREPROCESSING_DEFAULT_STD))
    pad_size_divisor: int = 32
    enable_flip_horizontal: bool = True
    enable_flip_vertical: bool = True
    enable_flip_diagonal: bool = False
    # Independent probability of each enabled flip. H+V at 0.5 is 25% each of
    # none, horizontal, vertical, and both.
    flip_prob: float = 0.5
    enable_random_rotate: bool = False
    random_rotate_prob: float = 0.5
    random_rotate_angle_range: float = 180.0
    # Class names whose tiles rotate by 90/180/−90/−180 instead of a free angle.
    random_rotate_rect_labels: Optional[List[str]] = None
    enable_mosaic: bool = False
    mosaic_prob: float = 1.0
    mosaic_img_scale: Optional[List[int]] = None
    mosaic_center_ratio_range: Optional[List[float]] = None
    mosaic_pad_val: int = 114
    mosaic_max_cached_images: int = 40
    mosaic_ratio_range: Optional[List[float]] = None
    # Fraction of box area that must stay on the canvas. 0.2 drops a box once
    # more than 80% of it is outside. Scale and translate use the same fraction.
    mosaic_min_visibility: float = 0.2
    # Cut axis-aligned boxes to the canvas instead of keeping the full extent
    # (Ultralytics). Rotated boxes are never cut. Off for DOTA.
    mosaic_clip_boxes: bool = False
    mosaic_disable_last_n_epochs: int = 0
    # Train only. 0.5 draws a scale in [0.5, 1.5]; 0.1 shifts by up to 10% of the canvas.
    # 0 leaves the image alone. Validation does not read these.
    random_scale: float = 0.0
    random_translate: float = 0.0


def _window_size_pair(value: Any) -> Optional[Tuple[int, int]]:
    """Return ``window_size`` as ``(h, w)``, or None when unset."""
    if value is None:
        return None
    from oriented_det.data.preprocessing import parse_canvas_size

    return parse_canvas_size("fixed", value)


def get_preprocessing_params(config: Any) -> Dict[str, Any]:
    """Extract preprocessing params from an experiment config for use in inference.
    Returns dict with: resize_mode, target_size ((h, w) tuple), window_size ((h, w) or
    None), normalize_mean, normalize_std, pad_size_divisor, enable_flip_horizontal,
    enable_flip_vertical, enable_flip_diagonal.
    """
    prep = getattr(config, "preprocessing", None)
    if prep is None:
        return {
            "resize_mode": "fixed",
            "target_size": (1024, 1024),
            "window_size": None,
            "normalize_mean": list(PREPROCESSING_DEFAULT_MEAN),
            "normalize_std": list(PREPROCESSING_DEFAULT_STD),
            "pad_size_divisor": 32,
            "enable_flip_horizontal": True,
            "enable_flip_vertical": True,
            "enable_flip_diagonal": False,
        }
    from oriented_det.data.preprocessing import parse_canvas_size

    mode = getattr(prep, "resize_mode", "fixed")
    ts = getattr(prep, "target_size", [1024, 1024])
    target_size = parse_canvas_size(mode, ts)
    mean = list(getattr(prep, "normalize_mean", PREPROCESSING_DEFAULT_MEAN))
    std = list(getattr(prep, "normalize_std", PREPROCESSING_DEFAULT_STD))
    return {
        "resize_mode": mode,
        "target_size": target_size,
        "window_size": _window_size_pair(getattr(prep, "window_size", None)),
        "normalize_mean": mean if mean else list(PREPROCESSING_DEFAULT_MEAN),
        "normalize_std": std if std else list(PREPROCESSING_DEFAULT_STD),
        "pad_size_divisor": getattr(prep, "pad_size_divisor", 32),
        "enable_flip_horizontal": getattr(prep, "enable_flip_horizontal", True),
        "enable_flip_vertical": getattr(prep, "enable_flip_vertical", True),
        "enable_flip_diagonal": getattr(prep, "enable_flip_diagonal", False),
    }


@dataclass
class TrainingExperimentConfig:
    """Complete training experiment configuration."""
    # Experiment metadata
    model_type: str = "oriented_rcnn"
    experiment_timestamp: Optional[str] = None
    source_recipe: Optional[str] = None
    # Set at train start (not in hand-written recipes): framework git + package stamp
    source_code_root: Optional[str] = None
    git_commit: Optional[str] = None
    git_describe: Optional[str] = None
    git_dirty: Optional[bool] = None
    git_branch: Optional[str] = None
    git_commit_date: Optional[str] = None
    package_version: Optional[str] = None
    # Switches first
    enable_albumentation: bool = False
    enable_profiling: bool = False
    # Sub-configs (grouped by section)
    dataset: Optional[DatasetConfig] = None
    augmentation: AugmentationConfig = field(default_factory=AugmentationConfig)
    data_loader: DataLoaderConfig = field(default_factory=DataLoaderConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)
    production: ProductionConfig = field(default_factory=ProductionConfig)
    checkpoint: CheckpointConfig = field(default_factory=CheckpointConfig)
    loss: LossConfig = field(default_factory=LossConfig)
    tensorboard: TensorboardConfig = field(default_factory=TensorboardConfig)
    preprocessing: PreprocessingConfig = field(default_factory=PreprocessingConfig)
    # Class information (saved for inference)
    class_map: Optional[Dict[str, int]] = field(default=None, repr=False)
    class_names: Optional[List[str]] = field(default=None, repr=False)
    num_classes: Optional[int] = field(default=None, repr=False)  # Foreground classes only (model output = num_classes + 1 for background)

    def __post_init__(self) -> None:
        if self.evaluation.test_map and self.dataset is not None:
            if not self.dataset.has_test_split():
                raise ValueError(
                    "evaluation.test_map is true but the dataset has no test split. "
                    "Set dataset.test_tiles_dir, dataset.test_tiles_dirs, or dataset.test_split."
                )

    def to_dict(self) -> Dict[str, Any]:
        """Convert config to dictionary, including class information.

        The ``model`` section keeps only keys that ``model_type`` reads.
        """
        config_dict = asdict(self)
        _normalize_legacy_loss_type(config_dict)
        if isinstance(config_dict.get("model"), dict):
            config_dict["model"] = filter_model_dict_for_save(
                config_dict["model"],
                str(config_dict.get("model_type") or ""),
            )
        # Convert Path objects to strings
        return self._convert_paths_to_strings(config_dict)
    
    def _convert_paths_to_strings(self, obj: Any) -> Any:
        """Recursively convert Path objects to strings."""
        if isinstance(obj, Path):
            return str(obj)
        elif isinstance(obj, dict):
            return {k: self._convert_paths_to_strings(v) for k, v in obj.items()}
        elif isinstance(obj, (list, tuple)):
            return [self._convert_paths_to_strings(item) for item in obj]
        else:
            return obj
    
    def save(self, path: Path) -> None:
        """Save configuration to JSON file.
        
        Args:
            path: Path to save the configuration file
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        
        config_dict = self.to_dict()
        
        with path.open("w", encoding="utf-8") as f:
            json.dump(config_dict, f, indent=2, default=str)
    
    @classmethod
    def load(cls, path: Path) -> "TrainingExperimentConfig":
        """Load configuration from JSON file with support for _base_ inheritance.
        
        Supports MMRotate-style nested config inheritance. Base configs are loaded
        and merged before converting to dataclass instances.
        
        Args:
            path: Path to the configuration file (can use _base_ field)
            
        Returns:
            TrainingExperimentConfig instance
            
        Examples:
            >>> # Simple config
            >>> config = TrainingExperimentConfig.load(Path("config.json"))
            
            >>> # Config with base inheritance
            >>> # config.json: {"_base_": "../_base_/datasets/dota.json", ...}
            >>> config = TrainingExperimentConfig.load(Path("config.json"))
        """
        path = Path(path)
        
        # Use enhanced config loader that supports _base_ inheritance
        frozen_cfg = load_config(path)
        config_dict = frozen_cfg.to_dict()
        _normalize_legacy_loss_type(config_dict)
        _normalize_legacy_model_keys(config_dict)
        _normalize_legacy_roi_box_reg_keys(config_dict)
        _normalize_legacy_cosine_t_max(config_dict)
        _normalize_legacy_evaluation_keys(config_dict)

        # JSON `null` for a section should fall back to dataclass defaults, not be passed
        # as `None` into non-optional sub-configs.
        for _k in (
            "augmentation", "data_loader", "model", "training", "evaluation",
            "production", "checkpoint", "loss", "tensorboard", "preprocessing", "dataset",
        ):
            if _k in config_dict and config_dict[_k] is None:
                del config_dict[_k]

        valid_root = {f for f in cls.__dataclass_fields__}
        root_extra = set(config_dict) - valid_root
        if root_extra:
            raise ValueError(
                f"Unknown key(s) at config root: {sorted(root_extra)}. "
                f"Valid top-level keys: {sorted(valid_root)}"
            )

        # Convert nested dicts to dataclass instances (strict: no unknown keys per section)
        if "dataset" in config_dict and config_dict["dataset"] is not None:
            config_dict["dataset"] = DatasetConfig(
                **_strict_section(config_dict["dataset"], "dataset", DatasetConfig)
            )
        if "augmentation" in config_dict and config_dict["augmentation"] is not None:
            config_dict["augmentation"] = AugmentationConfig(
                **_strict_section(config_dict["augmentation"], "augmentation", AugmentationConfig)
            )
        if "data_loader" in config_dict and config_dict["data_loader"] is not None:
            config_dict["data_loader"] = DataLoaderConfig(
                **_strict_section(config_dict["data_loader"], "data_loader", DataLoaderConfig)
            )
        if "model" in config_dict and config_dict["model"] is not None:
            config_dict["model"] = ModelConfig(
                **_strict_section(config_dict["model"], "model", ModelConfig)
            )
        if "training" in config_dict and config_dict["training"] is not None:
            config_dict["training"] = TrainingConfig(
                **_strict_section(config_dict["training"], "training", TrainingConfig)
            )
        if "evaluation" in config_dict and config_dict["evaluation"] is not None:
            config_dict["evaluation"] = EvaluationConfig(
                **_strict_section(config_dict["evaluation"], "evaluation", EvaluationConfig)
            )
        if "production" in config_dict and config_dict["production"] is not None:
            config_dict["production"] = ProductionConfig(
                **_strict_section(config_dict["production"], "production", ProductionConfig)
            )
        if "checkpoint" in config_dict and config_dict["checkpoint"] is not None:
            config_dict["checkpoint"] = CheckpointConfig(
                **_strict_section(config_dict["checkpoint"], "checkpoint", CheckpointConfig)
            )
        if "loss" in config_dict and config_dict["loss"] is not None:
            config_dict["loss"] = LossConfig(
                **_strict_section(config_dict["loss"], "loss", LossConfig)
            )
        if "tensorboard" in config_dict and config_dict["tensorboard"] is not None:
            config_dict["tensorboard"] = TensorboardConfig(
                **_strict_section(config_dict["tensorboard"], "tensorboard", TensorboardConfig)
            )
        if "preprocessing" in config_dict and config_dict["preprocessing"] is not None:
            config_dict["preprocessing"] = PreprocessingConfig(
                **_strict_section(config_dict["preprocessing"], "preprocessing", PreprocessingConfig)
            )

        return cls(**config_dict)
    
    def print_summary(self) -> None:
        """Print a summary of the configuration."""
        print("Training Configuration Summary:")
        print("=" * 60)
        print(f"Model Type: {self.model_type}")
        if self.experiment_timestamp:
            print(f"Experiment Timestamp: {self.experiment_timestamp}")
        if self.git_commit:
            dirty = " dirty" if self.git_dirty else ""
            label = self.git_describe or self.git_commit[:12]
            print(f"Git: {label}{dirty}")
            if self.git_branch:
                print(f"Git branch: {self.git_branch}")
            if self.git_commit_date:
                print(f"Git commit date: {self.git_commit_date}")
        if self.package_version:
            print(f"Package: oriented-det {self.package_version}")
        print()
        
        if self.dataset:
            print("Dataset:")
            print(f"  Data Root: {self.dataset.data_root}")
            print(f"  Format: {self.dataset.format}")
            if self.dataset.format == "airbus_playground":
                print(f"  Annotations File: {self.dataset.annotations_file}")
                print(f"  Split File: {self.dataset.split_file}")
                print(f"  Val Split Id: {self.dataset.val_split_id}")
                if getattr(self.dataset, "train_includes_val", False):
                    print("  Train Includes Val: true (all folds in train; val fold for monitoring only)")
                print(f"  Ignore Labels: {self.dataset.ignore_labels}")
                print(f"  Map Labels: {self.dataset.map_labels}")
                if getattr(self.dataset, "difficult_tags", None):
                    print(f"  Difficult Tags: {self.dataset.difficult_tags}")
            elif self.dataset.format == "hrsc2016":
                print(f"  Train Split (ImageSets): {self.dataset.train_split or 'trainval'}")
                print(f"  Val Split (ImageSets): {self.dataset.val_split or 'test'}")
                if self.dataset.test_split:
                    print(f"  Test Split (ImageSets): {self.dataset.test_split}")
            elif self.dataset.format == "fair1m":
                print(f"  Train Split: {self.dataset.train_split or 'train'}")
                print(f"  Val Split: {self.dataset.val_split or 'val'}")
                if self.dataset.map_labels:
                    print(f"  Map Labels: {len(self.dataset.map_labels)} key(s)")
            elif self.dataset.format == "ssdd":
                print(f"  Train Split: {self.dataset.train_split or 'train'}")
                print(f"  Val Split: {self.dataset.val_split or 'test'}")
            elif self.dataset.format == "hrsid":
                print(f"  Train Split: {self.dataset.train_split or 'train'}")
                print(f"  Val Split: {self.dataset.val_split or 'test'}")
            elif self.dataset.format == "yolo_obb":
                print(f"  Train Split: {self.dataset.train_split or 'train'}")
                print(f"  Val Split: {self.dataset.val_split or 'val'}")
            else:
                if self.dataset.train_tiles_dirs:
                    print(f"  Train Tiles: {self.dataset.train_tiles_dirs}")
                else:
                    print(f"  Train Tiles: {self.dataset.train_tiles_dir}")
                if self.dataset.val_tiles_dirs:
                    print(f"  Val Tiles: {self.dataset.val_tiles_dirs}")
                else:
                    print(f"  Val Tiles: {self.dataset.val_tiles_dir}")
                if self.dataset.test_tiles_dirs:
                    print(f"  Test Tiles: {self.dataset.test_tiles_dirs}")
                elif self.dataset.test_tiles_dir is not None:
                    print(f"  Test Tiles: {self.dataset.test_tiles_dir}")
                if getattr(self.dataset, "same_folder", False):
                    print(f"  Same folder: images and labels in train/val tiles dirs")
            if self.dataset.test_split and self.dataset.format != "hrsc2016":
                print(f"  Test Split: {self.dataset.test_split}")
            if getattr(self.dataset, "lookalike_labels", None):
                print(f"  Lookalike Labels (aliases): {self.dataset.lookalike_labels}")
            print(
                "  Lookalike: reserved name 'lookalike' is always a hard-negative "
                "routing token (excluded from class_map)."
            )
            print(f"  difficult_strategy: {getattr(self.dataset, 'difficult_strategy', 'drop')}")
            if getattr(self.dataset, "difficult_max_length_m", None) is not None:
                print(
                    "  Difficult when length <= "
                    f"{self.dataset.difficult_max_length_m} m "
                    f"(gsd {self.dataset.gsd_m} m/px)"
                )
            print(f"  filter_empty_gt: {getattr(self.dataset, 'filter_empty_gt', False)}")
            print(f"  drop_easy_empty_tiles: {getattr(self.dataset, 'drop_easy_empty_tiles', False)}")
            print(
                f"  class_tile_oversample_classes: "
                f"{getattr(self.dataset, 'class_tile_oversample_classes', None)}"
            )
            print(
                f"  class_tile_oversample_factor: "
                f"{getattr(self.dataset, 'class_tile_oversample_factor', 1.0)}"
            )
            print(
                f"  class_tile_oversample_min_count: "
                f"{getattr(self.dataset, 'class_tile_oversample_min_count', 1)}"
            )
            print(f"  Tile overlap (px): {getattr(self.dataset, 'overlap', 16)}")
            print()
        
        print("DataLoader:")
        print(f"  Batch Size: {self.data_loader.batch_size}")
        print(f"  Num Workers: {self.data_loader.num_workers}")
        print(f"  Shuffle: {self.data_loader.shuffle}")
        print()
        
        print("Model:")
        print(f"  Backbone: {self.model.backbone}")
        print(f"  Pretrained: {self.model.pretrained_backbone}")
        print(f"  Anchor Scales: {self.model.anchor_scales}")
        print(f"  Anchor Ratios: {self.model.anchor_ratios}")
        print(f"  Inference Pre-NMS Score Threshold: {self.model.inference_pre_nms_score_threshold}")
        print()
        
        print("Training:")
        print(f"  Epochs: {self.training.num_epochs}")
        print(f"  Learning Rate: {self.training.learning_rate}")
        print(f"  Use LR Param Groups: {self.training.use_lr_param_groups}")
        if self.training.use_lr_param_groups:
            lh = getattr(self.training, "lr_mult_head", None)
            head_note = f", head(optional)={lh}" if lh is not None else ""
            print(
                "  LR Multipliers "
                f"(backbone/rpn/roi/other{head_note}): "
                f"{self.training.lr_mult_backbone}/"
                f"{self.training.lr_mult_rpn}/"
                f"{self.training.lr_mult_roi}/"
                f"{self.training.lr_mult_other}"
            )
        print(f"  Batch Size: {self.data_loader.batch_size}")
        print(f"  Gradient Accumulation: {self.training.gradient_accumulation_steps}")
        print(f"  Effective Batch Size: {self.data_loader.batch_size * self.training.gradient_accumulation_steps}")
        print(f"  Mixed Precision: {self.training.use_amp}")
        print()
        
        print("Evaluation:")
        print(f"  val_score_threshold: {self.evaluation.val_score_threshold}")
        _vis = self.tensorboard.vis_score_threshold
        if _vis is None:
            print(
                "  TensorBoard vis_score_threshold: "
                f"{self.evaluation.val_score_threshold} (evaluation.val_score_threshold)"
            )
        else:
            print(f"  TensorBoard vis_score_threshold: {_vis}")
        print(
            f"  test_score_threshold (test_map / eval-test): "
            f"{self.evaluation.test_score_threshold!r}"
        )
        if self.evaluation.val_per_class_score_threshold:
            print(f"  Val per-class score thresholds: {self.evaluation.val_per_class_score_threshold}")
        print(f"  Val extended GT metrics: {self.evaluation.val_extended_gt_metrics}")
        print(f"  IoU Threshold: {self.evaluation.iou_threshold}")
        if self.evaluation.map_iou_thresholds:
            from oriented_det.data.evaluation import format_map_iou_span

            integral = (
                "101-point AP, pycocotools"
                if self.evaluation.map_ap_interpolation == "coco101"
                else "area-under-PR"
            )
            print(
                "  mAP IoU thresholds: "
                f"{format_map_iou_span(self.evaluation.map_iou_thresholds)} "
                f"(mean of {integral}; rotated boxes)"
            )
        print(
            f"  final_nms_iou_threshold (odet preds / eval-val): "
            f"{self.evaluation.final_nms_iou_threshold!r}"
        )
        print(f"  Val mAP at end (best model): {self.evaluation.val_map_at_end}")
        print(f"  Test mAP (best model): {self.evaluation.test_map}")
        print(f"  Val mAP every N epochs: {self.evaluation.val_map_every_n_epochs}")
        print(f"  Val exact rotated IoU: {self.evaluation.val_exact_rotated_iou}")
        _test_iou = self.evaluation.test_exact_rotated_iou
        if _test_iou is not None:
            print(f"  Test exact rotated IoU: {_test_iou}")
        print()

        print("Production (overrides; null = use evaluation/model/dataset):")
        inf = self.production
        ow_px = resolve_inference_sliding_window_overlap_pixels(self)
        _, _train_pc, _train_iou = effective_eval_metric_thresholds(self)
        _deploy_sc = resolve_inference_score_threshold(self)
        _preds_pc = merge_per_class_score_thresholds(self)
        _preds_nms, _preds_nms_src = resolve_preds_final_nms_iou_threshold(self)
        _val_sc, _val_sc_src = resolve_preds_score_threshold(self, data_split="val")
        _test_sc, _test_sc_src = resolve_preds_score_threshold(self, data_split="test")
        print(f"  score_threshold: {inf.score_threshold!r} → deploy {_deploy_sc}")
        print(
            f"  eval-val score → {_val_sc} via {_val_sc_src}"
        )
        print(f"  test mAP / eval-test score → {_test_sc} via {_test_sc_src}")
        print(f"  per_class_score_threshold: {inf.per_class_score_threshold!r}")
        print(f"  → train-val {_train_pc!r}; preds/deploy {_preds_pc!r}")
        print(f"  output_classes: {inf.output_classes!r}")
        _map_ious = resolved_map_iou_thresholds(self)
        if _map_ious:
            from oriented_det.data.evaluation import format_map_iou_span

            print(
                "  (mAP: mean of area-under-PR over "
                f"{format_map_iou_span(_map_ious)}; "
                f"GT-cover IoU {_train_iou})"
            )
        else:
            print(f"  (mAP IoU from evaluation.iou_threshold: {_train_iou})")
        print(
            f"  final_nms_iou_threshold: {inf.final_nms_iou_threshold!r} "
            f"(deploy/image_demo); odet preds → {_preds_nms} via {_preds_nms_src}"
        )
        print(f"  final_nms_use_cpu: {inf.final_nms_use_cpu!r}")
        print(f"  inference_pre_nms_score_threshold: {inf.inference_pre_nms_score_threshold!r}")
        print(f"  max_detections_per_image: {inf.max_detections_per_image!r}")
        print(f"  nms_class_agnostic: {inf.nms_class_agnostic!r}")
        print(f"  roi_inference_top_class_only: {inf.roi_inference_top_class_only!r}")
        print(f"  rpn_pre_nms_top_n: {inf.rpn_pre_nms_top_n!r}")
        print(f"  rpn_post_nms_top_n: {inf.rpn_post_nms_top_n!r}")
        print(f"  rpn_nms_threshold: {inf.rpn_nms_threshold!r}")
        print(f"  sliding overlap (px): config={inf.overlap_pixels!r} → effective {ow_px}")
        print(f"  ignore_margin_pixels: {inf.ignore_margin_pixels!r}")
        print(f"  use_first_image_canvas: {inf.use_first_image_canvas!r}")
        print(f"  stick_to_model_canvas: {inf.stick_to_model_canvas!r}")
        print()

        print("Checkpoint:")
        print(f"  Discover previous run: {getattr(self.checkpoint, 'discover_previous_run', False)}")
        print(f"  Resume from checkpoint epoch: {self.checkpoint.resume_from_checkpoint_epoch}")
        print(f"  Load Optimizer State: {self.checkpoint.load_optimizer_state}")
        print(f"  Include Prefixes: {self.checkpoint.load_include_prefixes}")
        print(f"  Exclude Prefixes: {self.checkpoint.load_exclude_prefixes}")
        print()

        print("Loss:")
        print(f"  Type: {self.loss.loss_type}")
        print(f"  Class Weight Method: {self.loss.class_weight_method}")
        print(f"  Background Weight: {self.loss.background_weight}")
        print()
        
        if self.num_classes is not None:
            print("Classes:")
            print(f"  Number of classes (foreground): {self.num_classes}")
            if self.class_names:
                print(f"  Class names ({len(self.class_names)}): {', '.join(self.class_names)}")
            if self.class_map:
                print(f"  Class map: {self.class_map}")

