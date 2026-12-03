# ONNX export

The export tool writes an **ONNX** graph plus sidecar metadata so a consumer can run the same **preprocess** and **postprocess** as training/eval.

**Consumers do not need oriented-det or PyTorch.** Infer and demo need numpy, Pillow, and ONNX Runtime:

```bash
pip install -r export/requirements-runtime.txt
python -m export demo
python -m export infer --onnx ./artifacts/onnx/model.onnx --images ./tiles --output ./artifacts/onnx/predictions
```

Exporting a new graph from a checkpoint still needs oriented-det (and `onnx` / `onnxruntime` / `onnxscript` via `.[export]`). Producer export uses the TorchScript ONNX path (`dynamo=False`). From the repo root:

```bash
uv pip install -e ".[export]"
odet export onnx \
  --config runs/rotated_rtmdet/<ts>/config.json \
  --checkpoint runs/rotated_rtmdet/<ts>/checkpoints/checkpoint_best.pth \
  --output ./artifacts/onnx/model.onnx
```

`python -m export` is the same CLI. Default mode is `rotated_rtmdet_pre_nms`. Artifacts land in [`../artifacts/onnx/`](../artifacts/onnx/README.md). TensorFlow / SavedModel are not supported.

Makefile wrappers (same defaults: RTMDet-S DOTA 3× Hub weights):

```bash
make export-onnx            # pretrained/rotated_rtmdet_cspnext_s_dota_le90_3x → artifacts/onnx/model.onnx
make export-onnx EXPERIMENT=runs/rotated_rtmdet/<timestamp>
make export-onnx EXPERIMENT=runs/rotated_fcos/<timestamp> EXPORT_MODE=rotated_fcos_pre_nms
make export-onnx EXPERIMENT=runs/oriented_rcnn/<timestamp> EXPORT_MODE=oriented_rcnn_pre_nms
make export-onnx EXPERIMENT=runs/rotated_faster_rcnn/<timestamp> EXPORT_MODE=faster_rcnn_pre_nms
make export-onnx EXPERIMENT=runs/yolo_obb/<timestamp> EXPORT_MODE=yolo_obb_pre_nms
make export-demo            # plane image + NMS assertions → artifacts/onnx/demo/
make export-zip             # zip artifacts/onnx/ (no __pycache__) → artifacts/onnx.zip
```

Download Hub weights first if you use the default checkpoint: `odet pretrained download rotated_rtmdet_dota_le90_3x`.

## Deliverable

| File | Role |
|------|------|
| `model.onnx` | Backbone + head + box decode. Outputs padded pre-NMS tensors. |
| `model.export_meta.json` | Input spec, `normalize_mean` / `std`, class names, NMS / score thresholds. |

Python (this package; **no oriented-det**). The same files are copied into `artifacts/onnx/` at export:

| Module | Role |
|--------|------|
| [preprocess.py](preprocess.py) | RGB image → NCHW float32 `(x/255 - mean) / std` |
| [nms.py](nms.py) | Rotated IoU + greedy NMS (class-aware or class-agnostic) |
| [postprocess.py](postprocess.py) | Score floor + NMS via `nms` |
| [runtime.py](runtime.py) | `detect_image(...)` glue (ORT) |
| [ort_runtime.py](ort_runtime.py) | ONNX Runtime session / device |

ONNX input: NCHW **RGB**, already mean/std-normalized, shape `[1, 3, 1024, 1024]`.  
ONNX outputs: `pre_nms_boxes`, `pre_nms_scores`, `pre_nms_labels`, `pre_nms_count`.

```python
from PIL import Image
from export.runtime import detect_image

dets = detect_image(Image.open("tile.jpg"), "artifacts/onnx/model.onnx")
# each det: cx, cy, w, h, angle_rad, score, label, class_name  (original image pixels)
```

## Large images

`detect_image` tiles when `resize_mode` is `fixed` or `crop` and the image is larger than the slice. The slice is `preprocess.window_size` in source pixels when the sidecar sets it, and `target_size` otherwise. Each window is bilinear-resized onto the ONNX canvas (`target_size`). Overlap is `preprocess.overlap_pixels` (default 200, from `production.overlap_pixels` at export). The last window on each axis flushes to the image edge. Boxes are mapped back to source pixels, centroids in the zero-pad band are dropped, and a second rotated NMS merges overlap copies.

An image that fits in the slice is one forward: the whole image is resized to `target_size`. `pad` and `keep_ratio` always use that single resize.

Re-export so the sidecar picks up `window_size` and `overlap_pixels`. `odet export preds` also reads those fields from the experiment config.

From the bundle directory (`artifacts/onnx` in this repo; `onnx/` after unzipping `artifacts/onnx.zip`):

```bash
pip install -r requirements-runtime.txt
python demo.py
python infer_onnx.py --onnx model.onnx --smoke
```

```python
from runtime import detect_image
dets = detect_image("tile.jpg", "model.onnx")
```

## Final NMS (class-aware vs class-agnostic)

Rotated NMS runs in Python after the ONNX graph (`export/nms.py`). Both modes are supported; the sidecar flag `nms_class_agnostic` (under `postprocess` / `production`) chooses which:

| Flag | Behavior |
|------|----------|
| `true` (export default when unset) | **Class-agnostic**: one NMS over all classes (overlapping car/truck etc.) |
| `false` | **Class-aware**: suppress only within the same label |

At export: `production.nms_class_agnostic` when set, else `model.nms_class_agnostic`, else **class-agnostic**. Re-export after changing the config so the sidecar picks it up. `odet export preds` also overlays the experiment config onto the loaded meta.

## Output class allowlist (post-NMS)

To hide classes for a client without score-floor hacks, set `production.output_classes`. The same field is honored by **PyTorch** (`odet preds`, `image_demo`, deploy/Docker) and **ONNX export** (sidecar / `odet export preds`). After score floors + NMS, only listed names are kept (case-insensitive). Excluded classes still compete in NMS, so a strong aircraft box can suppress a weaker overlapping drone before aircraft is dropped from the output.

```json
"production": {
  "output_classes": ["drone", "shahed"]
}
```

`null` / omitted keeps every class. Prefer this over `per_class_score_threshold` values like `1.1`.

## Inference score overrides

The graph is pre-NMS only. It bakes `pre_nms_score_threshold` (0.05 on the current RTMDet export) and has no threshold input. Scores below that floor are already gone; a caller cannot recover them.

`production.score_threshold` and `production.per_class_score_threshold` from the sidecar are applied in Python (`postprocess.py`) before rotated NMS. Class names match case-insensitively.

`--score-threshold` and `detect_image(..., score_threshold=...)` replace only the global floor. They do not clear the per-class map, so a sidecar entry such as `aircraft=1.1` still applies to that class.

`--per-class-score-threshold CLASS=FLOAT` is repeatable. It updates the sidecar map for this call, key by key. Omitted classes keep their sidecar floors. A passed name that matches an existing key case-insensitively replaces that entry and keeps the sidecar spelling (`Drone` updates `drone` instead of adding a second key). The same argument is `per_class_score_threshold` on `detect_image` / `detect_array`. Infer prints the effective map on the `thr` line. `odet export preds` does not take this override.

```bash
odet export infer --onnx model.onnx --images ./tiles \
  --per-class-score-threshold drone=0.45 \
  --per-class-score-threshold shahed=0.35 \
  --per-class-score-threshold aircraft=1.1 \
  --per-class-score-threshold helicopter=1.1
```

```python
dets = detect_image(
    "tile.jpg",
    "model.onnx",
    per_class_score_threshold={"drone": 0.45},
)
```

## Modes

| `--mode` | Models | Notes |
|----------|--------|--------|
| `rotated_rtmdet_pre_nms` | Rotated RTMDet | Default. Decode in ONNX; NMS in Python. |
| `yolo_obb_pre_nms` | YOLO-OBB | DFL decode in ONNX; NMS in Python. |
| `rotated_fcos_pre_nms` | Rotated FCOS | Decode in ONNX; NMS in Python. |
| `oriented_rcnn_pre_nms` | Oriented R-CNN | ROI decode in ONNX; NMS in Python. |
| `faster_rcnn_pre_nms` | Rotated Faster R-CNN | ROI decode in ONNX; NMS in Python. |
| `rotated_fcos_heads` / `retinanet_heads` / `backbone` | Tensor-only subgraphs | Full detections need decode + NMS elsewhere. |

User-facing walkthrough: [docs/examples/export.md](../docs/examples/export.md). Parity: [PARITY.md](PARITY.md).

## Layout

| Path | Purpose |
|------|---------|
| [contract.json](contract.json) | ONNX I/O + preprocess / postprocess contract |
| [wrappers.py](wrappers.py) | PyTorch modules traced to ONNX (producer) |
| [preprocess.py](preprocess.py) | Image → ONNX tensor |
| [nms.py](nms.py) | Rotated IoU / NMS (source; copied to `artifacts/onnx/` on export) |
| [postprocess.py](postprocess.py) | Pre-NMS tensors → detections |
| [runtime.py](runtime.py) | ORT inference helper |
| [ort_runtime.py](ort_runtime.py) | ORT session cache / device |
| [cli.py](cli.py) | `odet export` / `python -m export` (`onnx`, `infer`, `demo`, `preds`) |
| [scripts/](scripts/README.md) | CLI implementations |
| [demo/](demo/README.md) | Bundled plane image for `python -m export demo` |
| [`../artifacts/onnx/`](../artifacts/onnx/README.md) | ONNX artifacts + copies of the consumer Python stack |
| [requirements-runtime.txt](requirements-runtime.txt) | Infer/demo deps (no oriented-det) |
| [requirements-export.txt](requirements-export.txt) | Checkpoint → ONNX deps |
| [tests/](tests/README.md) | Pytest |
| [PARITY.md](PARITY.md) | What matches PyTorch inference |
