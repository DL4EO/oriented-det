# Pretrained Hub (library)

Manifest-driven downloads from [Hugging Face Hub](https://huggingface.co/docs/hub/models-downloading).

- **Manifest:** `manifest.json` — `repo_id`, `revision`, and registered assets (slug → hashed filename + metadata).
- **Default repo:** `dl4eo/oriented-det-pretrained` (override with `ORIENTED_DET_HF_REPO_ID`).
- **Local cache directory:** `<oriented-det-install>/pretrained/` (framework root, **not** the product repo). Override with `ORIENTED_DET_PRETRAINED_DIR`.

## Asset ids (slugs)

Use manifest **slugs** (not mAP numbers) with `hf://` and the CLI:

- `oriented_rcnn_dota_le90_1x`
- `oriented_rcnn_swin_t_dota_le90_1x`
- `oriented_rcnn_swin_s_dota_le90_1x`
- `oriented_rcnn_pkinet_v2_s_dota_le90_1x`
- `oriented_rcnn_pkinet_v2_s_dota_le90_3x`
- `oriented_rcnn_dota_le90_3x`
- `oriented_rcnn_hrsc2016_le90_3x`
- `rotated_faster_rcnn_dota_le90_1x`
- `rotated_faster_rcnn_dota_le90_3x`
- `rotated_faster_rcnn_hrsc2016_le90_3x`
- `rotated_retinanet_dota_le90_1x`
- `rotated_retinanet_dota_le90_3x`
- `rotated_retinanet_dota_le90_1x_hbb`
- `rotated_retinanet_dota_le90_3x_hbb`
- `rotated_fcos_dota_le90_1x`
- `rotated_fcos_dota_le90_3x`
- `rotated_fcos_hrsc2016_le90_3x`
- `rotated_rtmdet_dota_le90_3x`
- `rotated_rtmdet_dota_le90_3x_ms`
- `yolo_obb_coco_300e`
- `yolo_obb_dota_le90_12x`
- `yolo_obb_dota_le90_12x_ms`

On-disk / Hub filenames include a **SHA-256[:8]** suffix (see `tools/publish_checkpoint.py`).
Each published weight can have sidecar artifacts beside it in `pretrained/`: `<weight-stem>.json` for the exact final run config and `<weight-stem>.log` for the training log. DOTA Hub sidecars set `production.score_threshold` to eval-val F1 − **0.05** (Oriented R-CNN **0.55**, Faster R-CNN **0.6**, RetinaNet OBB **0.25** / HBB **0.35**, FCOS **0.2**, RTMDet **0.45**, YOLO-OBB **0.45**). HRSC sidecars use the same rule (Oriented R-CNN / Faster R-CNN **0.85**, FCOS **0.2**). Recipes and Hub sidecars use **`production.final_nms_iou_threshold: 0.1`**.

## Usage

```python
from oriented_det.pretrained import ensure_checkpoint

path = ensure_checkpoint("hf://oriented_rcnn_dota_le90_3x")
```

```bash
odet pretrained download oriented_rcnn_dota_le90_3x
odet pretrained list
odet dota-submit --checkpoint hf://oriented_rcnn_dota_le90_3x \
  --test-dir /path/to/data/DOTA-v1.0/test --output-dir work_dirs/Task1
```

Training (`tools/train.py`) and inference call `ensure_checkpoint` when `checkpoint.load_from_checkpoint` points at a registered asset that is missing locally.
Simple inference (`odet image-demo`, `odet preds`, deploy paths through `oriented_det.runtime.checkpoint`) prefers the sidecar JSON only when the provided config is that checkpoint's manifest `source_recipe`. A different user-provided config is kept as-is.

## Publishing weights

1. `python tools/publish_checkpoint.py <run_ckpt> pretrained/<basename_without_hash>`
2. Copy `<experiment>/config.json` and `train.log` to `pretrained/<weight-stem>.json` and `.log`
3. Update `manifest.json` (`filename`, `sha256`, `source_recipe`, `eval_map50`, `eval_task1_map50` when DOTA Task 1 exists, …). **`eval_map50`** is `make eval-val` mAP50 (`odet preds` on the recipe val split): **leaky val tiles for DOTA**, **held-out ImageSets test for HRSC**. It is not official Task 1. `rotated_rtmdet_dota_le90_3x_ms` stores the in-train score ≥ 0.3 number there, and the zoo table says so. `oriented_rcnn_swin_t_dota_le90_1x` is `make eval-val` at score ≥ 0.05. `oriented_rcnn_pkinet_v2_s_dota_le90_1x` and `oriented_rcnn_pkinet_v2_s_dota_le90_3x` have Task 1 and no `eval_map50`: the 1× score-0.05 eval-val was not run, and the published 3× weights are the final epoch, which was not scored with `make eval-val`. See [pretrained/README.md](../../pretrained/README.md).
4. Upload: `make upload-pretrained` (`.pth` plus sidecar `.json` / `.log` when present)

See also [pretrained/README.md](../../pretrained/README.md) at the repository root.
