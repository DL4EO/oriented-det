"""Tests for spatial preprocessing (pad / keep_ratio / crop / fixed)."""

from pathlib import Path

from PIL import Image

from oriented_det.data.dota import DOTAAnnotation, DOTASample
from oriented_det.data.preprocessing import (
    apply_crop_mode,
    apply_keep_ratio_mode,
    apply_pad_mode,
    apply_window_upsample,
    build_spatial_meta_from_dims,
    parse_canvas_size,
    remap_detections_to_original,
)
from oriented_det.runtime.collate import create_collate_fn
from oriented_det.geometry.rbox import RBox


def test_parse_canvas_size_square():
    assert parse_canvas_size("pad", [1024]) == (1024, 1024)
    assert parse_canvas_size("crop", [800, 600]) == (800, 600)


def test_pad_preserves_aspect_ratio():
    image = Image.new("RGB", (2000, 1000), color=(128, 64, 32))
    rb = RBox(1000, 500, 100, 50, 0.0)
    result = apply_pad_mode(image, [rb], [1024, 1024])
    out_w, out_h = result.image.size
    assert (out_w, out_h) == (1024, 1024)
    # Longer edge scaled to 1024 → content is 1024×512, centered vertically.
    assert result.meta.content_size == (512, 1024)
    assert abs(result.meta.scale - 1024 / 2000) < 1e-5
    assert result.image.getpixel((0, 0)) == (114, 114, 114)


def test_crop_keeps_native_resolution():
    image = Image.new("RGB", (1500, 1200), color=(10, 20, 30))
    rb = RBox(800, 600, 40, 20, 0.1)
    result = apply_crop_mode(image, [rb], [1024, 1024], random_crop=False)
    assert result.image.size == (1024, 1024)
    assert result.meta.scale_x == 1.0 and result.meta.scale_y == 1.0
    # Center crop: offset (238, 88)
    assert result.meta.crop_left == (1500 - 1024) // 2
    assert result.meta.crop_top == (1200 - 1024) // 2


def test_crop_pads_when_smaller_than_target():
    image = Image.new("RGB", (800, 600), color=(1, 2, 3))
    result = apply_crop_mode(image, [], [1024, 1024], random_crop=False)
    assert result.image.size == (1024, 1024)


def test_pad_preserves_pixel_aspect_ratio():
    """Uniform scale: scaled_w / scaled_h == orig_w / orig_h."""
    image = Image.new("RGB", (1600, 900), color=(1, 1, 1))
    result = apply_pad_mode(image, [], [1024, 768])
    sh, sw = result.meta.content_size
    assert abs((sw / sh) - (1600 / 900)) < 0.02


def test_crop_never_resizes_pixels():
    """Crop only pads/crops; no bilinear resize → scale stays 1."""
    image = Image.new("RGB", (2000, 1500), color=(1, 1, 1))
    result = apply_crop_mode(image, [], [1024, 1024], random_crop=False)
    assert result.meta.scale_x == 1.0
    assert result.meta.scale_y == 1.0
    # Content aspect matches original where visible (center 1024×1024 window).
    assert result.meta.crop_left == (2000 - 1024) // 2
    assert result.meta.crop_top == (1500 - 1024) // 2


def test_remap_pad_detections_roundtrip():
    meta = build_spatial_meta_from_dims("pad", 2000, 1000, [1024, 1024])
    # Box at scaled-image center (512, 256) with pad_top=256 → maps to original center.
    dets = [{"rbox": RBox(512, 512, 10, 5, 0.0), "score": 0.9, "label": 1}]
    remapped = remap_detections_to_original(dets, meta)
    r = remapped[0]["rbox"]
    assert abs(r.cx - 1000) < 2
    assert abs(r.cy - 500) < 2


def test_keep_ratio_scales_without_square_pad():
    image = Image.new("RGB", (1166, 753), color=(128, 64, 32))
    rb = RBox(583, 376, 200, 40, 0.0)
    result = apply_keep_ratio_mode(image, [rb], [800, 800])
    out_w, out_h = result.image.size
    assert out_w == 800
    assert out_h == int(round(753 * (800 / 1166)))
    assert result.meta.mode == "keep_ratio"
    assert result.meta.pad_left == 0 and result.meta.pad_top == 0
    assert abs(result.meta.scale - 800 / 1166) < 1e-5


def test_remap_keep_ratio_detections_roundtrip():
    meta = build_spatial_meta_from_dims("keep_ratio", 1166, 753, [800, 800])
    scale = 800 / 1166
    dets = [{"rbox": RBox(583 * scale, 376 * scale, 10, 5, 0.0), "score": 0.9, "label": 1}]
    remapped = remap_detections_to_original(dets, meta)
    r = remapped[0]["rbox"]
    assert abs(r.cx - 583) < 2
    assert abs(r.cy - 376) < 2


def test_pad_image_tensors_to_batch_hw_keep_ratio_shapes():
    import torch
    from oriented_det.runtime.collate import pad_image_tensors_to_batch_hw

    short = torch.ones(3, 480, 800)
    tall = torch.ones(3, 576, 800) * 2
    out = pad_image_tensors_to_batch_hw([short, tall])
    assert out[0].shape == (3, 576, 800)
    assert out[1].shape == (3, 576, 800)
    assert torch.equal(out[0][:, :480, :], short)
    assert torch.count_nonzero(out[0][:, 480:, :]) == 0
    assert torch.equal(out[1], tall)
    assert pad_image_tensors_to_batch_hw([short])[0].shape == (3, 480, 800)


def test_window_upsample_center_doubles_box():
    """512 source crop onto 1024 is 2×. A centered box stays centered and doubles."""
    image = Image.new("RGB", (1024, 1024), color=(10, 20, 30))
    rb = RBox(512, 512, 20, 10, 0.2)
    result = apply_window_upsample(image, [rb], [512, 512], [1024, 1024], random_crop=False)
    assert result.image.size == (1024, 1024)
    assert result.meta.crop_left == 256
    assert result.meta.crop_top == 256
    assert abs(result.meta.scale_x - 2.0) < 1e-6
    assert abs(result.meta.scale_y - 2.0) < 1e-6
    out = result.rboxes[0]
    assert abs(out.cx - 512) < 1e-4
    assert abs(out.cy - 512) < 1e-4
    assert abs(out.width - 40) < 1e-4
    assert abs(out.height - 20) < 1e-4
    assert abs(out.angle - 0.2) < 1e-6
    remapped = remap_detections_to_original([{"rbox": out}], result.meta)[0]["rbox"]
    assert abs(remapped.cx - 512) < 1e-3
    assert abs(remapped.width - 20) < 1e-3


def test_window_upsample_random_origin_stays_inside():
    image = Image.new("RGB", (1024, 1024), color=(1, 1, 1))
    rb = RBox(512, 512, 20, 10, 0.0)
    origins = set()
    for _ in range(30):
        result = apply_window_upsample(image, [rb], [512, 512], [1024, 1024], random_crop=True)
        assert result.image.size == (1024, 1024)
        assert 0 <= result.meta.crop_left <= 512
        assert 0 <= result.meta.crop_top <= 512
        # Center sits on the window edge when an origin is 0 or 512, and is dropped.
        inside = (
            0 < result.meta.crop_left < 512 and 0 < result.meta.crop_top < 512
        )
        if inside:
            assert result.kept_indices == [0]
            assert abs(result.rboxes[0].width - 40) < 1e-4
        else:
            assert result.rboxes == []
            assert result.kept_indices == []
        origins.add(result.meta.crop_left)
    assert len(origins) > 1


def test_window_upsample_drops_boxes_outside_the_window():
    """A center 512 crop of a 1024 tile keeps the middle box and drops the corner."""
    image = Image.new("RGB", (1024, 1024), color=(10, 20, 30))
    inside = RBox(512, 512, 20, 10, 0.0)
    outside = RBox(50, 50, 30, 12, 0.1)
    result = apply_window_upsample(
        image, [outside, inside], [512, 512], [1024, 1024], random_crop=False
    )
    assert result.meta.crop_left == 256
    assert result.kept_indices == [1]
    assert len(result.rboxes) == 1
    assert abs(result.rboxes[0].cx - 512) < 1e-4
    assert abs(result.rboxes[0].width - 40) < 1e-4


def _ship_sample(path: Path, width: int, height: int, rbox: RBox) -> DOTASample:
    return DOTASample(
        image_path=path,
        width=width,
        height=height,
        annotations=(
            DOTAAnnotation(
                class_name="ship",
                difficult=0,
                polygon=rbox.to_polygon(),
                rbox=rbox,
            ),
        ),
    )


def test_collate_window_crop_doubles_and_pad_ignores_it(tmp_path: Path):
    tile = tmp_path / "tile.png"
    Image.new("RGB", (1024, 1024), color=(8, 8, 8)).save(tile)
    collate = create_collate_fn(
        {"ship": 1},
        normalize=False,
        resize_mode="fixed",
        resize_to=(1024, 1024),
        pad_size_divisor=1,
        window_size=(512, 512),
        random_crop=False,
        enable_flip_horizontal=False,
        enable_flip_vertical=False,
        enable_random_rotate=False,
    )
    images, targets = collate([_ship_sample(tile, 1024, 1024, RBox(512, 512, 20, 10, 0.0))])
    assert images[0].shape == (3, 1024, 1024)
    box = targets[0]["rboxes"][0]
    assert abs(float(box[0]) - 512) < 1e-3
    assert abs(float(box[2]) - 40) < 1e-3


def test_collate_window_crop_drops_gt_outside_the_window(tmp_path: Path):
    tile = tmp_path / "tile.png"
    Image.new("RGB", (1024, 1024), color=(8, 8, 8)).save(tile)
    inside = RBox(512, 512, 20, 10, 0.0)
    outside = RBox(40, 40, 16, 8, 0.0)
    sample = DOTASample(
        image_path=tile,
        width=1024,
        height=1024,
        annotations=(
            DOTAAnnotation(class_name="ship", difficult=0, polygon=outside.to_polygon(), rbox=outside),
            DOTAAnnotation(class_name="ship", difficult=1, polygon=outside.to_polygon(), rbox=outside),
            DOTAAnnotation(class_name="ship", difficult=0, polygon=inside.to_polygon(), rbox=inside),
        ),
    )
    collate = create_collate_fn(
        {"ship": 1},
        normalize=False,
        resize_mode="fixed",
        resize_to=(1024, 1024),
        pad_size_divisor=1,
        window_size=(512, 512),
        random_crop=False,
        enable_flip_horizontal=False,
        enable_flip_vertical=False,
        enable_random_rotate=False,
        difficult_strategy="ignore",
    )
    _, targets = collate([sample])
    assert targets[0]["rboxes"].shape[0] == 1
    assert abs(float(targets[0]["rboxes"][0][0]) - 512) < 1e-3
    assert int(targets[0]["labels"][0]) == 1
    assert targets[0]["rboxes_ignore"].shape[0] == 0


def test_collate_native_crop_drops_gt_outside_the_window(tmp_path: Path):
    tile = tmp_path / "tile.png"
    Image.new("RGB", (200, 200), color=(8, 8, 8)).save(tile)
    inside = RBox(100, 100, 10, 8, 0.0)
    outside = RBox(10, 10, 8, 6, 0.0)
    sample = DOTASample(
        image_path=tile,
        width=200,
        height=200,
        annotations=(
            DOTAAnnotation(class_name="ship", difficult=0, polygon=outside.to_polygon(), rbox=outside),
            DOTAAnnotation(class_name="ship", difficult=0, polygon=inside.to_polygon(), rbox=inside),
        ),
    )
    collate = create_collate_fn(
        {"ship": 1},
        normalize=False,
        resize_mode="crop",
        resize_to=(100, 100),
        pad_size_divisor=1,
        random_crop=False,
        enable_flip_horizontal=False,
        enable_flip_vertical=False,
        enable_random_rotate=False,
    )
    _, targets = collate([sample])
    assert targets[0]["rboxes"].shape[0] == 1
    # Center crop origin is 50, so the box at (100, 100) lands at (50, 50).
    assert abs(float(targets[0]["rboxes"][0][0]) - 50) < 1e-3
    assert abs(float(targets[0]["rboxes"][0][1]) - 50) < 1e-3

    small = tmp_path / "small.png"
    Image.new("RGB", (200, 100), color=(1, 2, 3)).save(small)
    pad_collate = create_collate_fn(
        {"ship": 1},
        normalize=False,
        resize_mode="pad",
        resize_to=(100, 100),
        pad_size_divisor=1,
        window_size=(50, 50),
        random_crop=False,
        enable_flip_horizontal=False,
        enable_flip_vertical=False,
        enable_random_rotate=False,
    )
    _, pad_targets = pad_collate([_ship_sample(small, 200, 100, RBox(100, 50, 40, 10, 0.0))])
    # Long edge 200 → 100, so width 40 becomes 20. A 50 crop resized to 100 would be 80.
    assert abs(float(pad_targets[0]["rboxes"][0][2]) - 20) < 0.6
