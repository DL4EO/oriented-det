"""Helper functions for training notebooks."""

from pathlib import Path
from typing import Any, Optional, Callable
import random
from PIL import Image
import torch
from torchvision import transforms as T
from torch.nn import functional as F
from oriented_det.data import create_albumentations_augmentation
from oriented_det.data.flips import apply_random_train_flips
from oriented_det.data.lookalike import resolve_lookalike_label_set
from oriented_det.data.mosaic import (
    MosaicCache,
    MosaicSample,
    affine_mosaic_to_canvas,
    apply_cached_mosaic,
    center_pad,
    resize_long_side,
)
from oriented_det.data.rotates import apply_random_train_rotate
from oriented_det.data.preprocessing import apply_spatial_preprocess, apply_window_upsample
from oriented_det.data.scale_translate import sample_scale_translate, warp_boxes, warp_image
from oriented_det.geometry.rbox import normalize_le90

# ImageNet normalization constants (for pretrained models)
IMAGENET_MEAN = [0.485, 0.456, 0.406]  # RGB
IMAGENET_STD = [0.229, 0.224, 0.225]   # RGB

# DOTA dataset normalization constants
# Computed from DOTA-v2.0 training tiles (02-EDA-DOTA-1024.ipynb)
# These are on [0, 1] scale (after ToTensor conversion)
DOTA_MEAN = [0.245, 0.248, 0.235]  # RGB
DOTA_STD = [0.22, 0.217, 0.208]   # RGB


def pad_image_tensors_to_batch_hw(images: list[torch.Tensor]) -> list[torch.Tensor]:
    """Bottom-right zero-pad to the max H×W in the batch (MMRotate stack pad).

    Per-image ``keep_ratio`` + ``pad_size_divisor`` can yield 480×800 and 576×800
    in one batch. The backbone ``torch.stack`` needs a shared canvas. Extra pad
    does not move GT; ``target["content_size"]`` stays the valid region so
    train-time val can clamp detections. Production ``odet preds`` is still
    one image + divisor pad (no batch pad).
    """
    if len(images) <= 1:
        return images
    max_h = max(int(t.shape[-2]) for t in images)
    max_w = max(int(t.shape[-1]) for t in images)
    out: list[torch.Tensor] = []
    for tensor in images:
        _, height, width = tensor.shape
        pad_h = max_h - height
        pad_w = max_w - width
        if pad_h or pad_w:
            tensor = F.pad(tensor, (0, pad_w, 0, pad_h), value=0.0)
        out.append(tensor)
    return out


# MMDetection/MMRotate normalization constants on [0, 1] scale
MMDET_MEAN = [123.675 / 255.0, 116.28 / 255.0, 103.53 / 255.0]  # RGB
MMDET_STD = [58.395 / 255.0, 57.12 / 255.0, 57.375 / 255.0]  # RGB


def _rect_label_ids(class_map: dict, names: Optional[list[str]]) -> list[int]:
    """Map rect-class names to class ids. Unknown names are ignored."""
    if not names:
        return []
    lowered = {str(key).lower(): int(value) for key, value in class_map.items()}
    ids: list[int] = []
    for name in names:
        key = str(name).lower()
        if key in lowered and lowered[key] > 0:
            ids.append(lowered[key])
            continue
        if name in class_map and int(class_map[name]) > 0:
            ids.append(int(class_map[name]))
    return ids


class _CollateFn:
    """Picklable collate callable for DataLoader (supports num_workers > 0 on macOS)."""

    def __init__(
        self,
        class_map: dict,
        augmentation: Optional[Any],
        normalize: bool,
        resize_mode: str,
        resize_to: tuple[int, int],
        pad_size_divisor: int,
        enable_train_flip: bool,
        enable_flip_horizontal: Optional[bool],
        enable_flip_vertical: Optional[bool],
        enable_flip_diagonal: Optional[bool],
        flip_prob: float,
        enable_random_rotate: bool,
        random_rotate_prob: float,
        random_rotate_angle_range: float,
        normalize_mean: Optional[list[float]],
        normalize_std: Optional[list[float]],
        difficult_strategy: str = "drop",
        lookalike_labels: Optional[list[str]] = None,
        random_crop: bool = True,
        random_rotate_rect_labels: Optional[list[str]] = None,
        enable_mosaic: bool = False,
        mosaic_prob: float = 1.0,
        mosaic_img_scale: Optional[tuple[int, int]] = None,
        mosaic_center_ratio_range: tuple[float, float] = (0.5, 1.5),
        mosaic_pad_val: int = 114,
        mosaic_max_cached_images: int = 40,
        mosaic_ratio_range: tuple[float, float] = (0.5, 1.5),
        mosaic_min_visibility: float = 0.2,
        mosaic_clip_boxes: bool = False,
        mosaic_disable_last_n_epochs: int = 0,
        mosaic_total_epochs: int = 0,
        random_scale: float = 0.0,
        random_translate: float = 0.0,
        window_size: Optional[tuple[int, int]] = None,
    ):
        self.class_map = class_map
        self.augmentation = augmentation
        self.normalize = normalize
        self.resize_mode = (resize_mode or "fixed").strip().lower()
        self.resize_to = resize_to
        self.pad_size_divisor = pad_size_divisor
        self.enable_train_flip = enable_train_flip
        self.enable_flip_horizontal = enable_flip_horizontal
        self.enable_flip_vertical = enable_flip_vertical
        self.enable_flip_diagonal = enable_flip_diagonal
        self.flip_prob = float(flip_prob)
        self.enable_random_rotate = enable_random_rotate
        self.random_rotate_prob = random_rotate_prob
        self.random_rotate_angle_range = random_rotate_angle_range
        self._rect_label_ids = _rect_label_ids(class_map, random_rotate_rect_labels)
        self.enable_mosaic = bool(enable_mosaic)
        self.mosaic_prob = float(mosaic_prob)
        self.mosaic_img_scale = mosaic_img_scale
        self.mosaic_center_ratio_range = (
            float(mosaic_center_ratio_range[0]),
            float(mosaic_center_ratio_range[1]),
        )
        self.mosaic_pad_val = int(mosaic_pad_val)
        self.mosaic_ratio_range = (float(mosaic_ratio_range[0]), float(mosaic_ratio_range[1]))
        self.mosaic_min_visibility = float(mosaic_min_visibility)
        self.mosaic_clip_boxes = bool(mosaic_clip_boxes)
        self.mosaic_disable_last_n_epochs = int(mosaic_disable_last_n_epochs)
        self.mosaic_total_epochs = int(mosaic_total_epochs)
        self.random_scale = float(random_scale)
        self.random_translate = float(random_translate)
        self._mosaic_runtime_enabled = self.enable_mosaic
        self._mosaic_cache = (
            MosaicCache(max_cached_images=int(mosaic_max_cached_images))
            if self.enable_mosaic
            else None
        )
        mean = normalize_mean if normalize_mean is not None else MMDET_MEAN
        std = normalize_std if normalize_std is not None else MMDET_STD
        self.normalize_transform = T.Normalize(mean=mean, std=std) if normalize else None
        self._to_tensor = T.ToTensor()
        ds = (difficult_strategy or "drop").strip().lower()
        if ds not in {"drop", "ignore", "keep"}:
            raise ValueError(f"Invalid difficult_strategy={difficult_strategy!r}; expected 'drop', 'ignore', or 'keep'.")
        self.difficult_strategy = ds
        self.lookalike_labels = resolve_lookalike_label_set(lookalike_labels)
        self.random_crop = random_crop
        self.window_size = None
        if window_size is not None and self.resize_mode in {"fixed", "crop"}:
            window_h, window_w = int(window_size[0]), int(window_size[1])
            if window_h > 0 and window_w > 0:
                self.window_size = (window_h, window_w)

    def mosaic_is_enabled(self) -> bool:
        return bool(self.enable_mosaic and self._mosaic_runtime_enabled)

    def set_mosaic_enabled(self, enabled: bool) -> None:
        self._mosaic_runtime_enabled = bool(enabled)

    def update_mosaic_for_epoch(self, epoch: int) -> bool:
        """Turn mosaic off for the last ``mosaic_disable_last_n_epochs`` of the run."""
        if not self.enable_mosaic:
            self._mosaic_runtime_enabled = False
            return False
        last_n = self.mosaic_disable_last_n_epochs
        total = self.mosaic_total_epochs
        if last_n > 0 and total > 0 and int(epoch) >= total - last_n:
            self._mosaic_runtime_enabled = False
        else:
            self._mosaic_runtime_enabled = True
        return self._mosaic_runtime_enabled

    def __call__(self, batch):
        """Collate batch: converts DOTASample to model input (images, targets)."""
        images = []
        targets = []
        for sample in batch:
            image_path = sample.image_path
            try:
                pil_image = Image.open(image_path).convert("RGB")
                if self.augmentation is not None:
                    pil_image = self.augmentation(pil_image)
                target_h, target_w = self.resize_to
                raw_rboxes = [ann.rbox for ann in sample.annotations]
                # Mosaic tiles keep their aspect ratio. Letterbox is the
                # non-mosaic path (validation and the last epochs).
                use_long_side = self.mosaic_is_enabled() and self._mosaic_cache is not None
                spatial = None
                if use_long_side:
                    pil_image, scaled_rbox_list = resize_long_side(
                        pil_image,
                        raw_rboxes,
                        max(int(target_h), int(target_w)),
                    )
                else:
                    if self.window_size is not None:
                        spatial = apply_window_upsample(
                            pil_image,
                            raw_rboxes,
                            self.window_size,
                            self.resize_to,
                            random_crop=self.random_crop,
                        )
                    else:
                        spatial = apply_spatial_preprocess(
                            pil_image,
                            raw_rboxes,
                            self.resize_mode,
                            self.resize_to,
                            random_crop=self.random_crop and self.resize_mode == "crop",
                        )
                    pil_image = spatial.image
                    scaled_rbox_list = spatial.rboxes

                annotations = list(sample.annotations)
                if spatial is not None and spatial.kept_indices is not None:
                    annotations = [annotations[index] for index in spatial.kept_indices]
                elif (not use_long_side) and self.resize_mode == "crop":
                    # Native crop shifts every box and used to keep the ones
                    # whose center left the window. Drop those, same as the
                    # window-upsample path.
                    canvas_w, canvas_h = pil_image.size
                    paired = [
                        (ann, rb)
                        for ann, rb in zip(annotations, scaled_rbox_list)
                        if 0.0 < rb.cx < canvas_w and 0.0 < rb.cy < canvas_h
                    ]
                    annotations = [ann for ann, _ in paired]
                    scaled_rbox_list = [rb for _, rb in paired]

                rboxes = []
                labels = []
                rboxes_ignore = []
                labels_ignore = []
                rboxes_lookalike = []
                for ann, scaled_rbox in zip(annotations, scaled_rbox_list):
                    nrb = normalize_le90(scaled_rbox)
                    if ann.class_name in self.lookalike_labels:
                        rboxes_lookalike.append(nrb)
                        continue
                    class_id = self.class_map.get(ann.class_name, 0)
                    if class_id <= 0:
                        continue
                    is_diff = int(getattr(ann, "difficult", 0)) == 1
                    if self.difficult_strategy == "ignore" and is_diff:
                        rboxes_ignore.append(nrb)
                        labels_ignore.append(class_id)
                    else:
                        # "drop": difficult annotations should already be removed by the dataset reader.
                        # "keep": treat difficult as normal GT.
                        rboxes.append(nrb)
                        labels.append(class_id)

                flip_h = self.enable_flip_horizontal if self.enable_flip_horizontal is not None else self.enable_train_flip
                flip_v = self.enable_flip_vertical if self.enable_flip_vertical is not None else self.enable_train_flip
                flip_d = self.enable_flip_diagonal if self.enable_flip_diagonal is not None else False
                n_real = len(rboxes)
                n_ign = len(rboxes_ignore)
                # Apply the same geometric transform to real / ignore / lookalike boxes.
                all_rboxes = rboxes + rboxes_ignore + rboxes_lookalike
                if flip_h or flip_v or flip_d:
                    # Use the post-preprocess canvas (keep_ratio is not always target_size).
                    flip_w, flip_h_px = pil_image.size
                    pil_image, all_rboxes = apply_random_train_flips(
                        pil_image,
                        all_rboxes,
                        image_width=float(flip_w),
                        image_height=float(flip_h_px),
                        enable_horizontal=bool(flip_h),
                        enable_vertical=bool(flip_v),
                        enable_diagonal=bool(flip_d),
                        flip_prob=self.flip_prob,
                    )
                    # Mosaic caches this sample. Keep the three box groups on the flipped image.
                    rboxes = all_rboxes[:n_real]
                    rboxes_ignore = all_rboxes[n_real : n_real + n_ign]
                    rboxes_lookalike = all_rboxes[n_real + n_ign :]

                mosaic_applied = False
                if self.mosaic_is_enabled() and self._mosaic_cache is not None:
                    cell = self.mosaic_img_scale or (int(target_h), int(target_w))
                    current = MosaicSample(
                        image=pil_image,
                        rboxes=list(rboxes),
                        labels=list(labels),
                        rboxes_ignore=list(rboxes_ignore),
                        labels_ignore=list(labels_ignore),
                        rboxes_lookalike=list(rboxes_lookalike),
                    )
                    mixed = apply_cached_mosaic(
                        current,
                        self._mosaic_cache,
                        img_scale=(int(cell[0]), int(cell[1])),
                        prob=self.mosaic_prob,
                        center_ratio_range=self.mosaic_center_ratio_range,
                        pad_val=self.mosaic_pad_val,
                        rotate_prob=float(self.random_rotate_prob) if self.enable_random_rotate else 0.0,
                        rotate_angle_range=float(self.random_rotate_angle_range),
                        rotate_rect_label_ids=self._rect_label_ids or None,
                        min_visible=self.mosaic_min_visibility,
                        clip_boxes=self.mosaic_clip_boxes,
                    )
                    mosaic_applied = mixed is not current
                    if mosaic_applied:
                        mixed = affine_mosaic_to_canvas(
                            mixed,
                            (int(target_h), int(target_w)),
                            scale_gain=self.random_scale,
                            translate_gain=self.random_translate,
                            pad_val=self.mosaic_pad_val,
                            min_visible=self.mosaic_min_visibility,
                            clip_boxes=self.mosaic_clip_boxes,
                        )
                        pil_image = mixed.image
                        rboxes = list(mixed.rboxes)
                        labels = list(mixed.labels)
                        rboxes_ignore = list(mixed.rboxes_ignore)
                        labels_ignore = list(mixed.labels_ignore)
                        rboxes_lookalike = list(mixed.rboxes_lookalike)
                        n_real = len(rboxes)
                        n_ign = len(rboxes_ignore)
                        all_rboxes = rboxes + rboxes_ignore + rboxes_lookalike

                if use_long_side and not mosaic_applied:
                    pil_image, all_rboxes = center_pad(
                        pil_image,
                        all_rboxes,
                        int(target_w),
                        int(target_h),
                        self.mosaic_pad_val,
                    )

                if self.enable_random_rotate and not mosaic_applied:
                    rot_w, rot_h_px = pil_image.size
                    rotated_image, rotated_rboxes = apply_random_train_rotate(
                        pil_image,
                        all_rboxes,
                        image_width=float(rot_w),
                        image_height=float(rot_h_px),
                        prob=float(self.random_rotate_prob),
                        angle_range_deg=float(self.random_rotate_angle_range),
                        labels=list(labels) + list(labels_ignore),
                        rect_label_ids=self._rect_label_ids or None,
                    )
                    # The same image object comes back when no rotate was drawn.
                    if rotated_image is not pil_image:
                        # MMRotate PolyRandomRotate.filter_border: drop boxes whose
                        # center left the canvas.
                        keep = [
                            0.0 < rb.cx < rot_w and 0.0 < rb.cy < rot_h_px
                            for rb in rotated_rboxes
                        ]
                        # Keep the un-rotated tile when no real box would remain.
                        if n_real == 0 or any(keep[:n_real]):
                            pil_image = rotated_image
                            all_rboxes = [rb for rb, k in zip(rotated_rboxes, keep) if k]
                            labels = [lb for lb, k in zip(labels, keep[:n_real]) if k]
                            labels_ignore = [
                                lb
                                for lb, k in zip(labels_ignore, keep[n_real : n_real + n_ign])
                                if k
                            ]
                            n_real = len(labels)
                            n_ign = len(labels_ignore)

                rboxes = all_rboxes[:n_real]
                rboxes_ignore = all_rboxes[n_real : n_real + n_ign]
                rboxes_lookalike = all_rboxes[n_real + n_ign :]

                if (self.random_scale > 0.0 or self.random_translate > 0.0) and not mosaic_applied:
                    canvas_w, canvas_h = pil_image.size
                    scale, dx, dy = sample_scale_translate(
                        canvas_w,
                        canvas_h,
                        self.random_scale,
                        self.random_translate,
                    )
                    pil_image = warp_image(
                        pil_image, scale, dx, dy, pad_val=self.mosaic_pad_val
                    )
                    rboxes, labels = warp_boxes(
                        rboxes,
                        canvas_w,
                        canvas_h,
                        scale,
                        dx,
                        dy,
                        self.mosaic_min_visibility,
                        labels,
                        clip_axis_aligned=self.mosaic_clip_boxes,
                    )
                    rboxes_ignore, labels_ignore = warp_boxes(
                        rboxes_ignore,
                        canvas_w,
                        canvas_h,
                        scale,
                        dx,
                        dy,
                        self.mosaic_min_visibility,
                        labels_ignore,
                        clip_axis_aligned=self.mosaic_clip_boxes,
                    )
                    rboxes_lookalike, _ = warp_boxes(
                        rboxes_lookalike,
                        canvas_w,
                        canvas_h,
                        scale,
                        dx,
                        dy,
                        self.mosaic_min_visibility,
                        None,
                        clip_axis_aligned=self.mosaic_clip_boxes,
                    )

                image_tensor = self._to_tensor(pil_image)
                if spatial is None:
                    content_size = (int(target_h), int(target_w))
                else:
                    content_size = spatial.meta.content_size
                if self.pad_size_divisor > 1:
                    _, img_h, img_w = image_tensor.shape
                    pad_h = (self.pad_size_divisor - (img_h % self.pad_size_divisor)) % self.pad_size_divisor
                    pad_w = (self.pad_size_divisor - (img_w % self.pad_size_divisor)) % self.pad_size_divisor
                    if pad_h or pad_w:
                        image_tensor = F.pad(image_tensor, (0, pad_w, 0, pad_h), value=0.0)
                        # Square pad mode: content fills target_size. keep_ratio: keep scaled size.
                        if self.resize_mode != "keep_ratio":
                            content_size = (target_h, target_w)
                # Normalize after the shared batch canvas so extra pad is black, then ImageNet-scaled.
                images.append(image_tensor)
            except Exception as e:
                raise RuntimeError(f"Failed to load image from {image_path}: {e}") from e

            if rboxes:
                rboxes_tensor = torch.tensor(
                    [[rb.cx, rb.cy, rb.width, rb.height, rb.angle] for rb in rboxes],
                    dtype=torch.float32,
                )
            else:
                rboxes_tensor = torch.zeros((0, 5), dtype=torch.float32)
            labels_tensor = torch.tensor(labels, dtype=torch.int64) if labels else torch.tensor([], dtype=torch.int64)
            target = {
                "rboxes": rboxes_tensor,
                "labels": labels_tensor,
                "image_id": sample.image_path.stem,
                "image_filename": Path(sample.image_path).name,
            }
            if self.difficult_strategy == "ignore":
                if rboxes_ignore:
                    target["rboxes_ignore"] = torch.tensor(
                        [[rb.cx, rb.cy, rb.width, rb.height, rb.angle] for rb in rboxes_ignore],
                        dtype=torch.float32,
                    )
                    target["labels_ignore"] = torch.tensor(labels_ignore, dtype=torch.int64)
                else:
                    target["rboxes_ignore"] = torch.zeros((0, 5), dtype=torch.float32)
                    target["labels_ignore"] = torch.tensor([], dtype=torch.int64)
            if rboxes_lookalike:
                target["rboxes_lookalike"] = torch.tensor(
                    [[rb.cx, rb.cy, rb.width, rb.height, rb.angle] for rb in rboxes_lookalike],
                    dtype=torch.float32,
                )
            else:
                target["rboxes_lookalike"] = torch.zeros((0, 5), dtype=torch.float32)
            if content_size is not None:
                target["content_size"] = content_size
            targets.append(target)
        images = pad_image_tensors_to_batch_hw(images)
        if self.normalize_transform is not None:
            images = [self.normalize_transform(tensor) for tensor in images]
        return images, targets


def create_collate_fn(
    class_map: dict,
    augmentation: Optional[Any] = None,
    normalize: bool = True,
    resize_mode: str = "fixed",
    resize_to: tuple[int, int] = (1024, 1024),
    pad_size_divisor: int = 32,
    enable_train_flip: bool = False,
    enable_flip_horizontal: Optional[bool] = None,
    enable_flip_vertical: Optional[bool] = None,
    enable_flip_diagonal: Optional[bool] = None,
    flip_prob: float = 0.5,
    enable_random_rotate: bool = False,
    random_rotate_prob: float = 0.5,
    random_rotate_angle_range: float = 180.0,
    normalize_mean: Optional[list[float]] = None,
    normalize_std: Optional[list[float]] = None,
    difficult_strategy: str = "drop",
    lookalike_labels: Optional[list[str]] = None,
    random_crop: bool = True,
    random_rotate_rect_labels: Optional[list[str]] = None,
    enable_mosaic: bool = False,
    mosaic_prob: float = 1.0,
    mosaic_img_scale: Optional[tuple[int, int]] = None,
    mosaic_center_ratio_range: tuple[float, float] = (0.5, 1.5),
    mosaic_pad_val: int = 114,
    mosaic_max_cached_images: int = 40,
    mosaic_ratio_range: tuple[float, float] = (0.5, 1.5),
    mosaic_min_visibility: float = 0.2,
    mosaic_clip_boxes: bool = False,
    mosaic_disable_last_n_epochs: int = 0,
    mosaic_total_epochs: int = 0,
    random_scale: float = 0.0,
    random_translate: float = 0.0,
    window_size: Optional[tuple[int, int]] = None,
) -> Callable:
    """Create a collate function with consistent class mapping and optional augmentation.
    
    This function preserves oriented boxes (RBoxes) with their angles for the complete
    OrientedRCNN model.
    
    Args:
        class_map: Dictionary mapping class names to class IDs
        augmentation: Optional albumentations transform to apply to training images.
            Should be None for validation (no augmentation).
        normalize: If True, apply MMDetection/MMRotate normalization.
        resize_mode: ``fixed`` (stretch), ``pad`` (uniform scale by large edge + pad),
            ``keep_ratio`` (uniform scale, no square pad; then ``pad_size_divisor``), or
            ``crop`` (native-res crop/pad to canvas).
        resize_to: Target canvas (height, width). MMRotate DOTA baseline uses 1024x1024.
        window_size: Optional source crop (height, width) for ``fixed`` and ``crop``.
            A crop of this size is bilinear-resized onto ``resize_to``. ``random_crop``
            picks the origin (validation passes False for a center crop). A box whose
            center falls outside the window is dropped. ``pad`` and ``keep_ratio`` ignore it.
        pad_size_divisor: Per-image pad to a multiple of this divisor, then
            bottom-right pad the batch to a shared H×W (needed for ``keep_ratio``).
        enable_train_flip: If True, apply random train flips (deprecated: use enable_flip_horizontal/vertical).
        enable_flip_horizontal: If True, allow random horizontal flip (training). None = use enable_train_flip.
        enable_flip_vertical: If True, allow random vertical flip (training). None = use enable_train_flip.
        enable_flip_diagonal: If True, allow random diagonal flip (MMRotate ``RRandomFlip``). Default False.
        flip_prob: Independent probability of each enabled flip (default 0.5).
            Horizontal and vertical at 0.5 are 25% none, horizontal, vertical, and both.
        enable_random_rotate: If True, apply MMRotate-style ``PolyRandomRotate`` after flips.
        random_rotate_prob: Probability of applying a random rotate (default 0.5).
        random_rotate_angle_range: Half-range in degrees; angle is uniform in
            ``[-range, +range]`` (default 180).
        lookalike_labels: Optional extra aliases for hard-negative lookalike boxes
            (reserved ``lookalike`` is always included).
    
    Returns:
        Collate function that can be used with DataLoader (picklable for multiprocessing).
    """
    return _CollateFn(
        class_map=class_map,
        augmentation=augmentation,
        normalize=normalize,
        resize_mode=resize_mode,
        resize_to=resize_to,
        pad_size_divisor=pad_size_divisor,
        enable_train_flip=enable_train_flip,
        enable_flip_horizontal=enable_flip_horizontal,
        enable_flip_vertical=enable_flip_vertical,
        enable_flip_diagonal=enable_flip_diagonal,
        flip_prob=flip_prob,
        enable_random_rotate=enable_random_rotate,
        random_rotate_prob=random_rotate_prob,
        random_rotate_angle_range=random_rotate_angle_range,
        normalize_mean=normalize_mean,
        normalize_std=normalize_std,
        difficult_strategy=difficult_strategy,
        lookalike_labels=lookalike_labels,
        random_crop=random_crop,
        random_rotate_rect_labels=random_rotate_rect_labels,
        enable_mosaic=enable_mosaic,
        mosaic_prob=mosaic_prob,
        mosaic_img_scale=mosaic_img_scale,
        mosaic_center_ratio_range=mosaic_center_ratio_range,
        mosaic_pad_val=mosaic_pad_val,
        mosaic_max_cached_images=mosaic_max_cached_images,
        mosaic_ratio_range=mosaic_ratio_range,
        mosaic_min_visibility=mosaic_min_visibility,
        mosaic_clip_boxes=mosaic_clip_boxes,
        mosaic_disable_last_n_epochs=mosaic_disable_last_n_epochs,
        mosaic_total_epochs=mosaic_total_epochs,
        random_scale=random_scale,
        random_translate=random_translate,
        window_size=window_size,
    )


def create_train_augmentation(
    brightness_limit: float = 0.2,
    contrast_limit: float = 0.2,
    gamma_limit: tuple[int, int] = (80, 120),
    gauss_noise_var_limit: tuple[float, float] = (10.0, 50.0),
    blur_limit: int = 3,
    clahe_clip_limit: float = 4.0,
    p_brightness_contrast: float = 0.5,
    p_gamma: float = 0.3,
    p_noise: float = 0.2,
    p_blur: float = 0.2,
    p_clahe: float = 0.3,
    hsv_h: float = 0.015,
    hsv_s: float = 0.7,
    hsv_v: float = 0.4,
    p_hsv: float = 0.0,
) -> Any:
    """Create albumentations augmentation for training (non-geometric only).
    
    Note: We only use non-geometric augmentations because albumentations doesn't 
    support oriented bounding boxes.
    
    Args:
        brightness_limit: Brightness adjustment limit
        contrast_limit: Contrast adjustment limit
        gamma_limit: Gamma correction range
        gauss_noise_var_limit: Gaussian noise variance range
        blur_limit: Blur kernel size limit
        clahe_clip_limit: CLAHE clip limit
        p_brightness_contrast: Probability of applying brightness/contrast
        p_gamma: Probability of applying gamma correction
        p_noise: Probability of applying noise
        p_blur: Probability of applying blur
        p_clahe: Probability of applying CLAHE
    
    Returns:
        Albumentations transform
    """
    return create_albumentations_augmentation(
        brightness_limit=brightness_limit,
        contrast_limit=contrast_limit,
        gamma_limit=gamma_limit,
        gauss_noise_var_limit=gauss_noise_var_limit,
        blur_limit=blur_limit,
        clahe_clip_limit=clahe_clip_limit,
        p_brightness_contrast=p_brightness_contrast,
        p_gamma=p_gamma,
        p_noise=p_noise,
        p_blur=p_blur,
        p_clahe=p_clahe,
        hsv_h=hsv_h,
        hsv_s=hsv_s,
        hsv_v=hsv_v,
        p_hsv=p_hsv,
    )


def normalize_image(image_tensor: torch.Tensor) -> torch.Tensor:
    """Apply MMRotate-compatible normalization to an image tensor.
    
    Args:
        image_tensor: Image tensor of shape (C, H, W) or (B, C, H, W) in [0, 1] range.
    
    Returns:
        Normalized image tensor with same shape.
    """
    normalize = T.Normalize(mean=MMDET_MEAN, std=MMDET_STD)
    if image_tensor.dim() == 3:
        return normalize(image_tensor)
    elif image_tensor.dim() == 4:
        return torch.stack([normalize(img) for img in image_tensor])
    else:
        raise ValueError(f"Expected 3D or 4D tensor, got {image_tensor.dim()}D")


def denormalize_image(image_tensor: torch.Tensor) -> torch.Tensor:
    """Reverse MMRotate-compatible normalization for visualization.
    
    Args:
        image_tensor: Normalized image tensor of shape (C, H, W) or (B, C, H, W).
    
    Returns:
        Denormalized image tensor in [0, 1] range.
    """
    mean = torch.tensor(MMDET_MEAN).view(3, 1, 1)
    std = torch.tensor(MMDET_STD).view(3, 1, 1)
    
    if image_tensor.dim() == 3:
        device = image_tensor.device
        mean = mean.to(device)
        std = std.to(device)
        return (image_tensor * std + mean).clamp(0, 1)
    elif image_tensor.dim() == 4:
        device = image_tensor.device
        mean = mean.to(device).unsqueeze(0)
        std = std.to(device).unsqueeze(0)
        return (image_tensor * std + mean).clamp(0, 1)
    else:
        raise ValueError(f"Expected 3D or 4D tensor, got {image_tensor.dim()}D")


def check_directories(train_tiles_dir, val_tiles_dir):
    """Check if dataset directories exist and print status.

    Args:
        train_tiles_dir: Path or list of paths to training tile directories
        val_tiles_dir: Path or list of paths to validation tile directories
    """
    from pathlib import Path

    def _as_roots(value):
        if value is None:
            return []
        if isinstance(value, (list, tuple)):
            return [Path(p) for p in value]
        return [Path(value)]

    train_roots = _as_roots(train_tiles_dir)
    val_roots = _as_roots(val_tiles_dir)

    for label, roots in ("Train", train_roots), ("Val", val_roots):
        if not roots:
            print(f"{label} tiles: (not configured)")
            continue
        print(f"{label} tiles ({len(roots)} root(s)):")
        for root in roots:
            print(f"  {root}")
            print(f"    Images exist: {(root / 'images').exists()}")
            print(f"    Labels exist: {(root / 'labels').exists()}")
        print()

