"""ONNX-friendly ``nn.Module`` wrappers around oriented-det PyTorch models.

Export targets **tensor-in / tensor-out** subgraphs. Input is NCHW RGB
mean/std-normalized (same as training). Decode+NMS stay in Python
(``export.preprocess`` / ``export.postprocess``).
"""

from __future__ import annotations

from typing import List, Sequence, Tuple

import torch
import torch.nn.functional as F
from torch import nn

from oriented_det.models.faster_rcnn_inference import faster_rcnn_inference_pre_nms_padded
from oriented_det.models.oriented_rcnn import OrientedRCNN, RotatedFasterRCNN
from oriented_det.models.oriented_rcnn_inference import oriented_rcnn_inference_pre_nms_padded
from oriented_det.models.oriented_rpn import generate_oriented_anchors
from oriented_det.models.rotated_fcos import RotatedFCOS, rotated_fcos_inference_pre_nms_padded
from oriented_det.models.rotated_retinanet import RotatedRetinaNet
from oriented_det.models.rotated_rtmdet import (
    RotatedRTMDet,
    rotated_rtmdet_inference_pre_nms_padded,
)
from oriented_det.models.yolo_obb import YoloOBB, yolo_obb_inference_pre_nms_padded
from oriented_det.models.utils import derive_fpn_strides_from_grid, extract_backbone_features


def _ordered_fpn_values(features: object) -> Tuple[torch.Tensor, ...]:
    """Turn backbone output into a tuple of tensors in a stable order."""
    if isinstance(features, dict):
        keys = []
        for k in sorted(features.keys(), key=lambda x: str(x)):
            ks = str(k)
            if ks.isdigit() or ks.startswith("fpn"):
                keys.append(k)
        if not keys:
            keys = list(features.keys())
        return tuple(features[k] for k in keys)
    if isinstance(features, (list, tuple)):
        return tuple(features)
    return (features,)  # type: ignore[return-value]


class BackboneExportWrapper(nn.Module):
    """Exports ``backbone(images)`` as a flat tuple of FPN tensors.

    Works for any model that exposes a ``backbone`` attribute (ResNet+FPN).

    Args:
        backbone: Module accepting ``[B, 3, H, W]`` float tensor.
    """

    def __init__(self, backbone: nn.Module) -> None:
        super().__init__()
        self.backbone = backbone

    def forward(self, images: torch.Tensor) -> Tuple[torch.Tensor, ...]:
        feats = self.backbone(images)
        return _ordered_fpn_values(feats)


class RetinaNetBackboneHeadExportWrapper(nn.Module):
    """Exports Rotated RetinaNet **backbone + classification/regression head** only.

    ONNX names (from ``export_onnx``) alternate per FPN level:
    ``level{i}_cls_logits``, ``level{i}_bbox_pred``.
    Classification tensors are sigmoid logits ``[B, A*K, H, W]``; bbox tensors are
    ``[B, A*5, H, W]`` in model order. Decoding, anchor generation, thresholding,
    and oriented NMS are **not** included (run in PyTorch inference or ``export.postprocess``).
    """

    def __init__(self, model: RotatedRetinaNet) -> None:
        super().__init__()
        self.backbone = model.backbone
        self.fpn_extra_level = model.fpn_extra_level
        self.head = model.head

    def forward(self, images: torch.Tensor) -> Tuple[torch.Tensor, ...]:
        # List of (C, H, W) — use unbind so batch size stays symbolic for ONNX.
        img_list: Sequence[torch.Tensor] = torch.unbind(images, dim=0)
        feat_list = extract_backbone_features(
            self.backbone,
            img_list,
            use_checkpoint=False,
            training=False,
            include_pool_level=not self.fpn_extra_level,
        )
        cls_list, bbox_list = self.head(feat_list)
        out: List[torch.Tensor] = []
        for c, b in zip(cls_list, bbox_list):
            out.append(c)
            out.append(b)
        return tuple(out)


class RotatedFasterRCNNPreNmsExportWrapper(nn.Module):
    """Rotated Faster R-CNN through ROI decode; outputs padded pre-NMS tensors.

    Input: ``images`` ``[1, 3, H, W]`` float32 RGB, mean/std-normalized.
    Outputs: ``pre_nms_boxes``, ``pre_nms_scores``, ``pre_nms_labels``, ``pre_nms_count``.
    Final rotated NMS and production score filters run in ``export.postprocess``.
    """

    def __init__(
        self,
        model: RotatedFasterRCNN,
        height: int,
        width: int,
        max_candidates: int | None = None,
    ) -> None:
        super().__init__()
        self.model = model
        self.height = int(height)
        self.width = int(width)
        self.max_candidates = int(max_candidates or model.rpn_post_nms_top_n)

        with torch.no_grad():
            dummy = torch.zeros(1, 3, self.height, self.width, dtype=torch.float32)
            feat_list = extract_backbone_features(
                model.backbone,
                [dummy[0]],
                use_checkpoint=False,
                training=False,
                include_pool_level=True,  # P6 for the RPN, matching RotatedFasterRCNN.forward
            )
            feature_map_sizes = [(f.shape[2], f.shape[3]) for f in feat_list]
            fpn_strides_live = derive_fpn_strides_from_grid(
                (self.height, self.width),
                feature_map_sizes,
                configured=model.fpn_strides,
            )
            anchors = generate_oriented_anchors(
                image_size=(self.height, self.width),
                feature_map_sizes=feature_map_sizes,
                anchor_scales=model.anchor_scales,
                anchor_ratios=model.anchor_ratios,
                anchor_angles=model.anchor_angles,
                stride_per_level=fpn_strides_live,
            )

        self._num_anchor_levels = len(anchors)
        for i, anchor_tensor in enumerate(anchors):
            self.register_buffer(f"_anchor_{i}", anchor_tensor)
        self._fpn_strides_list = [int(s) for s in fpn_strides_live]

    def _anchor_list(self) -> List[torch.Tensor]:
        return [getattr(self, f"_anchor_{i}") for i in range(self._num_anchor_levels)]

    def forward(
        self, images: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        return faster_rcnn_inference_pre_nms_padded(
            self.model,
            images,
            self.max_candidates,
            anchors=self._anchor_list(),
            fpn_strides_live=self._fpn_strides_list,
            deterministic_rpn=True,
        )


class OrientedRCNNPreNmsExportWrapper(nn.Module):
    """Oriented R-CNN through ROI decode; outputs padded pre-NMS tensors.

    Input: ``images`` ``[1, 3, H, W]`` float32 RGB, mean/std-normalized.
    Outputs: ``pre_nms_boxes``, ``pre_nms_scores``, ``pre_nms_labels``, ``pre_nms_count``.
    Final rotated NMS and production score filters run in ``export.postprocess``.
    """

    def __init__(
        self,
        model: OrientedRCNN,
        height: int,
        width: int,
        max_candidates: int | None = None,
    ) -> None:
        super().__init__()
        self.model = model
        self.height = int(height)
        self.width = int(width)
        self.max_candidates = int(max_candidates or model.rpn_post_nms_top_n)

        with torch.no_grad():
            dummy = torch.zeros(1, 3, self.height, self.width, dtype=torch.float32)
            feat_list = extract_backbone_features(
                model.backbone,
                [dummy[0]],
                use_checkpoint=False,
                training=False,
                include_pool_level=True,  # P6 for the RPN, matching OrientedRCNN.forward
            )
            feature_map_sizes = [(f.shape[2], f.shape[3]) for f in feat_list]
            fpn_strides_live = derive_fpn_strides_from_grid(
                (self.height, self.width),
                feature_map_sizes,
                configured=model.fpn_strides,
            )
            anchors = generate_oriented_anchors(
                image_size=(self.height, self.width),
                feature_map_sizes=feature_map_sizes,
                anchor_scales=model.anchor_scales,
                anchor_ratios=model.anchor_ratios,
                anchor_angles=model.anchor_angles,
                stride_per_level=fpn_strides_live,
            )

        self._num_anchor_levels = len(anchors)
        for i, anchor_tensor in enumerate(anchors):
            self.register_buffer(f"_anchor_{i}", anchor_tensor)
        self._fpn_strides_list = [int(s) for s in fpn_strides_live]

    def _anchor_list(self) -> List[torch.Tensor]:
        return [getattr(self, f"_anchor_{i}") for i in range(self._num_anchor_levels)]

    def forward(
        self, images: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        return oriented_rcnn_inference_pre_nms_padded(
            self.model,
            images,
            self.max_candidates,
            anchors=self._anchor_list(),
            fpn_strides_live=self._fpn_strides_list,
            deterministic_rpn=True,
        )


class RotatedFCOSHeadsExportWrapper(nn.Module):
    """Rotated FCOS backbone + head maps (no decode / NMS).

    Prefer ``RotatedFCOSPreNmsExportWrapper`` for delivery. This wrapper stops
    at per-level ``cls``, ``bbox``, ``angle``, ``centerness`` maps.

    Input: ``images`` ``[1, 3, H, W]`` float32 RGB, already mean/std-normalized.
    """

    def __init__(self, model: RotatedFCOS, height: int, width: int) -> None:
        super().__init__()
        self.model = model
        self.height = int(height)
        self.width = int(width)

    def forward(self, images: torch.Tensor) -> Tuple[torch.Tensor, ...]:
        if images.dim() != 4 or images.shape[0] != 1:
            raise ValueError("RotatedFCOSHeadsExportWrapper expects images [1, 3, H, W].")
        feature_list = extract_backbone_features(
            self.model.backbone,
            [images[0]],
            use_checkpoint=False,
            training=False,
            include_pool_level=not self.model.fpn_extra_level,
        )
        feature_map_sizes = [(f.shape[2], f.shape[3]) for f in feature_list]
        fpn_strides_live = derive_fpn_strides_from_grid(
            (self.height, self.width),
            feature_map_sizes,
            configured=self.model.fpn_strides,
        )
        cls_scores, bbox_preds, angle_preds, centernesses = self.model.head(
            feature_list, strides=fpn_strides_live
        )
        out: List[torch.Tensor] = []
        for cls_t, box_t, ang_t, ctr_t in zip(
            cls_scores, bbox_preds, angle_preds, centernesses
        ):
            out.extend([cls_t, box_t, ang_t, ctr_t])
        return tuple(out)


class RotatedFCOSPreNmsExportWrapper(nn.Module):
    """Rotated FCOS through decode; outputs padded pre-NMS tensors.

    Input: ``images`` ``[1, 3, H, W]`` float32 RGB, mean/std-normalized.
    Outputs: ``pre_nms_boxes``, ``pre_nms_scores``, ``pre_nms_labels``, ``pre_nms_count``.
    Final rotated NMS and production score filters run in ``export.postprocess``.
    """

    def __init__(
        self,
        model: RotatedFCOS,
        height: int,
        width: int,
        max_candidates: int | None = None,
    ) -> None:
        super().__init__()
        self.model = model
        self.height = int(height)
        self.width = int(width)
        n_levels = max(1, len(model.fpn_strides))
        self.max_candidates = int(max_candidates or (int(model.nms_pre) * n_levels))

    def forward(
        self, images: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        return rotated_fcos_inference_pre_nms_padded(
            self.model, images, self.max_candidates
        )


class RotatedRTMDetPreNmsExportWrapper(nn.Module):
    """Rotated RTMDet through decode; outputs padded pre-NMS tensors.

    Input: ``images`` ``[1, 3, H, W]`` float32 RGB, mean/std-normalized.
    Outputs: ``pre_nms_boxes``, ``pre_nms_scores``, ``pre_nms_labels``, ``pre_nms_count``.
    Final rotated NMS and production score filters run in ``export.postprocess``.
    """

    def __init__(
        self,
        model: RotatedRTMDet,
        height: int,
        width: int,
        max_candidates: int | None = None,
    ) -> None:
        super().__init__()
        self.model = model
        self.height = int(height)
        self.width = int(width)
        n_levels = max(1, len(model.fpn_strides))
        self.max_candidates = int(max_candidates or (int(model.nms_pre) * n_levels))

    def forward(
        self, images: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        return rotated_rtmdet_inference_pre_nms_padded(
            self.model, images, self.max_candidates
        )


class YoloOBBPreNmsExportWrapper(nn.Module):
    """YOLO-OBB through DFL decode; outputs padded pre-NMS tensors.

    Input: ``images`` ``[1, 3, H, W]`` float32 RGB, mean/std-normalized.
    Outputs: ``pre_nms_boxes``, ``pre_nms_scores``, ``pre_nms_labels``, ``pre_nms_count``.
    Final rotated NMS and production score filters run in ``export.postprocess``.
    """

    def __init__(
        self,
        model: YoloOBB,
        height: int,
        width: int,
        max_candidates: int | None = None,
    ) -> None:
        super().__init__()
        self.model = model
        self.height = int(height)
        self.width = int(width)
        n_levels = max(1, len(model.fpn_strides))
        self.max_candidates = int(max_candidates or (int(model.nms_pre) * n_levels))

    def forward(
        self, images: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        return yolo_obb_inference_pre_nms_padded(
            self.model, images, self.max_candidates
        )


__all__ = [
    "BackboneExportWrapper",
    "RetinaNetBackboneHeadExportWrapper",
    "RotatedFasterRCNNPreNmsExportWrapper",
    "OrientedRCNNPreNmsExportWrapper",
    "RotatedFCOSHeadsExportWrapper",
    "RotatedFCOSPreNmsExportWrapper",
    "RotatedRTMDetPreNmsExportWrapper",
    "YoloOBBPreNmsExportWrapper",
    "_ordered_fpn_values",
]
