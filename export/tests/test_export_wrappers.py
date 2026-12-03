"""Tests for export wrappers (no ONNX/TF required)."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from export import wrappers as _wrappers  # noqa: E402
from oriented_det import OrientedRCNN, RotatedFasterRCNN, RotatedFCOS  # noqa: E402
from oriented_det.models.rotated_retinanet import RotatedRetinaNet  # noqa: E402
from oriented_det.models.rotated_rtmdet import RotatedRTMDet  # noqa: E402
from oriented_det.models.yolo_obb import YoloOBB  # noqa: E402

BackboneExportWrapper = _wrappers.BackboneExportWrapper
RetinaNetBackboneHeadExportWrapper = _wrappers.RetinaNetBackboneHeadExportWrapper
RotatedFasterRCNNPreNmsExportWrapper = _wrappers.RotatedFasterRCNNPreNmsExportWrapper
OrientedRCNNPreNmsExportWrapper = _wrappers.OrientedRCNNPreNmsExportWrapper
RotatedFCOSHeadsExportWrapper = _wrappers.RotatedFCOSHeadsExportWrapper
RotatedFCOSPreNmsExportWrapper = _wrappers.RotatedFCOSPreNmsExportWrapper
RotatedRTMDetPreNmsExportWrapper = _wrappers.RotatedRTMDetPreNmsExportWrapper
YoloOBBPreNmsExportWrapper = _wrappers.YoloOBBPreNmsExportWrapper


@pytest.fixture
def tiny_retinanet() -> RotatedRetinaNet:
    return RotatedRetinaNet(
        num_classes=3,
        backbone_name="resnet18",
        pretrained_backbone=False,
        trainable_layers=5,
    )


def test_backbone_wrapper_shapes(tiny_retinanet: RotatedRetinaNet) -> None:
    w = BackboneExportWrapper(tiny_retinanet.backbone)
    w.eval()
    x = torch.randn(2, 3, 128, 128, dtype=torch.float32)
    with torch.no_grad():
        outs = w(x)
    assert isinstance(outs, tuple)
    assert len(outs) >= 1
    for t in outs:
        assert t.dim() == 4
        assert t.shape[0] == 2


def test_retinanet_heads_wrapper_shapes(tiny_retinanet: RotatedRetinaNet) -> None:
    w = RetinaNetBackboneHeadExportWrapper(tiny_retinanet)
    w.eval()
    x = torch.randn(1, 3, 128, 128, dtype=torch.float32)
    with torch.no_grad():
        outs = w(x)
    assert len(outs) % 2 == 0
    for i in range(0, len(outs), 2):
        cls_t, box_t = outs[i], outs[i + 1]
        assert cls_t.shape[0] == 1 and box_t.shape[0] == 1
        assert cls_t.shape[1] > 0 and box_t.shape[1] % 5 == 0


def test_retinanet_heads_batch_unbind_matches_stack(tiny_retinanet: RotatedRetinaNet) -> None:
    """B>1 path uses torch.unbind inside extract_backbone_features input list."""
    w = RetinaNetBackboneHeadExportWrapper(tiny_retinanet)
    w.eval()
    x2 = torch.randn(2, 3, 128, 128, dtype=torch.float32)
    with torch.no_grad():
        a = w(x2)
    x1 = torch.stack([x2[0], x2[1]], dim=0)
    assert torch.allclose(x1, x2)
    with torch.no_grad():
        b0 = w(x2[0:1])
        b1 = w(x2[1:2])
    assert len(a) == len(b0) == len(b1)
    for i in range(len(a)):
        assert a[i].shape[0] == 2
        assert torch.allclose(a[i][0], b0[i][0], rtol=1e-4, atol=1e-5)
        assert torch.allclose(a[i][1], b1[i][0], rtol=1e-4, atol=1e-5)


@pytest.fixture
def tiny_faster_rcnn() -> RotatedFasterRCNN:
    return RotatedFasterRCNN(
        num_classes=3,
        backbone_name="resnet18",
        pretrained_backbone=False,
        trainable_layers=5,
        rpn_post_nms_top_n=64,
        rpn_pre_nms_top_n=64,
    )


def test_faster_rcnn_pre_nms_wrapper_shapes(tiny_faster_rcnn: RotatedFasterRCNN) -> None:
    h, w = 128, 128
    wwrap = RotatedFasterRCNNPreNmsExportWrapper(tiny_faster_rcnn, height=h, width=w, max_candidates=32)
    wwrap.eval()
    x = torch.randn(1, 3, h, w, dtype=torch.float32)
    with torch.no_grad():
        boxes, scores, labels, count = wwrap(x)
    assert boxes.shape == (32, 5)
    assert scores.shape == (32,)
    assert labels.shape == (32,)
    assert count.ndim == 0
    assert int(count.item()) <= 32


@pytest.fixture
def tiny_oriented_rcnn() -> OrientedRCNN:
    return OrientedRCNN(
        num_classes=3,
        backbone_name="resnet18",
        pretrained_backbone=False,
        trainable_layers=5,
        rpn_post_nms_top_n=64,
        rpn_pre_nms_top_n=64,
    )


def test_oriented_rcnn_pre_nms_wrapper_shapes(tiny_oriented_rcnn: OrientedRCNN) -> None:
    h, w = 128, 128
    wwrap = OrientedRCNNPreNmsExportWrapper(
        tiny_oriented_rcnn, height=h, width=w, max_candidates=32
    )
    wwrap.eval()
    x = torch.randn(1, 3, h, w, dtype=torch.float32)
    with torch.no_grad():
        boxes, scores, labels, count = wwrap(x)
    assert boxes.shape == (32, 5)
    assert scores.shape == (32,)
    assert labels.shape == (32,)
    assert count.ndim == 0
    assert int(count.item()) <= 32


@pytest.fixture
def tiny_fcos() -> RotatedFCOS:
    return RotatedFCOS(
        num_classes=3,
        backbone_name="resnet18",
        pretrained_backbone=False,
        trainable_layers=5,
        returned_layers=[2, 3, 4],
        fpn_extra_level=True,
        fpn_strides=[8, 16, 32, 64, 128],
        nms_pre=32,
        score_threshold=0.0,
        max_detections_per_image=64,
    )


def test_fcos_heads_wrapper_shapes(tiny_fcos: RotatedFCOS) -> None:
    h, w = 128, 128
    wrap = RotatedFCOSHeadsExportWrapper(tiny_fcos, height=h, width=w)
    wrap.eval()
    x = torch.randn(1, 3, h, w, dtype=torch.float32)
    with torch.no_grad():
        outs = wrap(x)
    assert len(outs) == 4 * len(tiny_fcos.fpn_strides)
    for i in range(0, len(outs), 4):
        cls_t, box_t, ang_t, ctr_t = outs[i : i + 4]
        assert cls_t.shape[0] == 1 and cls_t.shape[1] == tiny_fcos.num_classes
        assert box_t.shape[1] == 4
        assert ang_t.shape[1] == 1
        assert ctr_t.shape[1] == 1


def test_fcos_pre_nms_wrapper_shapes(tiny_fcos: RotatedFCOS) -> None:
    h, w = 128, 128
    wwrap = RotatedFCOSPreNmsExportWrapper(tiny_fcos, height=h, width=w, max_candidates=32)
    wwrap.eval()
    x = torch.randn(1, 3, h, w, dtype=torch.float32)
    with torch.no_grad():
        boxes, scores, labels, count = wwrap(x)
    assert boxes.shape == (32, 5)
    assert scores.shape == (32,)
    assert labels.shape == (32,)
    assert count.ndim == 0
    assert int(count.item()) <= 32


def test_rtmdet_pre_nms_wrapper_shapes() -> None:
    model = RotatedRTMDet(
        num_classes=3,
        backbone_name="cspnext_tiny",
        pretrained_backbone=False,
        nms_pre=32,
    )
    model.eval()
    h, w = 128, 128
    wrap = RotatedRTMDetPreNmsExportWrapper(model, height=h, width=w, max_candidates=48)
    wrap.eval()
    x = torch.randn(1, 3, h, w, dtype=torch.float32)
    with torch.no_grad():
        boxes, scores, labels, count = wrap(x)
    assert boxes.shape == (48, 5)
    assert scores.shape == (48,)
    assert labels.shape == (48,)
    assert count.ndim == 0
    assert int(count.item()) <= 48


def test_yolo_obb_pre_nms_wrapper_shapes() -> None:
    model = YoloOBB(
        num_classes=3,
        backbone_name="yolo_obb_n",
        pretrained_backbone=False,
        nms_pre=32,
    )
    model.eval()
    h, w = 128, 128
    wrap = YoloOBBPreNmsExportWrapper(model, height=h, width=w, max_candidates=48)
    wrap.eval()
    x = torch.randn(1, 3, h, w, dtype=torch.float32)
    with torch.no_grad():
        boxes, scores, labels, count = wrap(x)
    assert boxes.shape == (48, 5)
    assert scores.shape == (48,)
    assert labels.shape == (48,)
    assert count.ndim == 0
    assert int(count.item()) <= 48
