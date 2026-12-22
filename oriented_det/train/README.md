# Training engine

Training loop, evaluation, checkpointing, and **`TrainingExperimentConfig`**. Full JSON reference: [Configuration](../../docs/user-guide/configuration.md). User guide: [Training](../../docs/user-guide/training.md).

## Source provenance (`git_commit`, …)

When training starts, rank 0 stamps the saved `config.json` and prints to `train.log`:

- **`git_commit`** — full hash of the framework source tree (the installed `oriented_det` package root, not `ORIENTED_DET_PROJECT_ROOT`)
- **`git_describe`** — `git describe --dirty --always --tags`
- **`git_dirty`** — uncommitted changes at launch
- **`git_branch`**, **`git_commit_date`**, **`package_version`**, **`source_code_root`**

Use these fields to compare runs when the recipe JSON is unchanged but code moved forward (e.g. architecture parity commits). Recipe files do not set these keys; they are runtime-only like `experiment_timestamp` and `source_recipe`.

## Saved `model` section

`TrainingExperimentConfig.to_dict()` writes only the `model` keys that `model_type` reads (`MODEL_SAVE_KEYS_BY_TYPE` in `config.py`). A YOLO-OBB run keeps `yolo_obb_*`, backbone, FPN strides, and the shared NMS fields. It leaves out `fcos_*`, `rtmdet_*`, anchors, and ROI/RPN knobs. A key stays when that detector reads it, including when the value matches today's default.

Load still accepts every `ModelConfig` field. Older verbose `runs/.../config.json` files open unchanged. An unknown `model_type` saves the full model section.

To reconstruct provenance for an old run without stamps, align `train.log` start time with `git rev-list -1 --before='<started_at>' HEAD` on the framework repo.

## RPN / RetinaNet anchor angles

Anchor-based detectors default to **horizontal priors** (`theta = 0`). Rotated RetinaNet accepts **`model.anchor_angles`** in **degrees** (e.g. `[-45, 0, 45]`); `train.py` and checkpoint load convert to radians. `null` or omitted keeps `[0]`. Two-stage recipes do not use this key.

Rotated RetinaNet assignment is **`retinanet_assign.match_retinanet_anchors_to_gt`** (not the shared two-stage matcher). That path is required for dense 27-anchor P3 grids.

`RotatedFCOS` is anchor-free (`model_type: rotated_fcos`) and does not use RPN anchors.

## Class-weighted sigmoid focal (`loss.focal_weighted`)

`loss.class_weight_*` is shared. `focal` is unweighted. `focal_weighted` applies the same dataset-derived weights to two-stage ROI focal and to FCOS/RetinaNet sigmoid-focal class columns (positives and negatives). `background_weight` is ROI-only. Optional `class_weight_schedule_type: linear_ramp` uses the existing epoch hook (`set_class_weights_tensor`); one-stage models drop the background slot.

## FCOS box regression (`model.box_reg_loss_type`, `model.aux_loss_type`)

- **`box_reg_loss_type`**: `l1` (default), `kfiou`, or `riou` (decoded differentiable polygon IoU). DOTA Hub FCOS is 1× rIoU ([`dota_le90_1x.json`](../../configs/rotated_fcos/dota_le90_1x.json), lr **2.5e-3**).
- **`aux_loss_type`** / **`aux_loss_weight`**: decoded `kfiou` or `probiou` on positives (centerness-weighted). Weight **0** disables. Typical **0.1**. Aux `riou` is rejected. Logged as `loss_box_reg_aux`. Aux is Gaussian overlap plus an aspect-gated heading term (`ω sin²(2Δθ)`); **`aux_angle_weight`** (default **1.0**, **0** disables the heading term) and **`aux_angle_lambda`** (default **1.0**) control it.

Recipes: [`configs/rotated_fcos/dota_le90_1x.json`](../../configs/rotated_fcos/dota_le90_1x.json), [`dota_le90_1x_l1_kfiou_aux.json`](../../configs/rotated_fcos/dota_le90_1x_l1_kfiou_aux.json).

## Debug mode (`--debug`)

When training with `--debug` (or `make train DEBUG=1`), extra logs are printed and written to TensorBoard to help diagnose training/eval issues (data, losses, matching, mAP):

- **Config summary**: Dataset sizes, eval score/iou thresholds, classes, mAP frequency.
- **First batch**: GT counts per image (min/max/mean) and per-class counts to spot data/annotation issues.
- **Each epoch**: Full loss breakdown (all `loss_*` components) and current learning rate.
- **TensorBoard**: RPN/ROI metrics (e.g. `roi_num_pos`, `roi_match_rate`; for Rotated Faster R-CNN these reflect **RPN-only** proposals, not the training pool after GT append) and RetinaNet assignment counts (`retinanet_num_pos` / `retinanet_num_neg` / `retinanet_num_ignore`, Python floats, not part of `total_loss`). Anchor/proposal visualizations when `log_debug_anchors_proposals` is enabled. Validation prediction images (`val/predictions`) overlay the source **filename** (basename with extension) at the top-left when the dataloader provides `image_filename` (DOTA train script collate does).
- **After mAP**: Per-class AP, detections per class, ground truths per class, GT cover rates (pre/post score threshold), detection score stats, and optionally **GT–IoU diagnostics** when `evaluation.val_extended_gt_metrics` is true (mean/median of each GT’s best IoU against all raw detections vs same-class dets only, **per-class mean best IoU table**, counts of GTs with **0% best IoU** (no overlap with any raw det), high IoU but wrong class vs no box above the eval IoU threshold, histograms of best IoU into `[0,0.25)`, `[0.25,0.5)`, `[0.5,0.75)`, `[0.75,1]`, and **class-agnostic duplicate rate** on score-thresholded boxes: sort by score, greedy “keep”; a box is duplicate if its IoU with any kept higher-score box is ≥ the eval IoU threshold—reports micro and macro duplicate rates). Leave `extended_gt_metrics` false (default) for faster validation.

**Score thresholds:** `evaluation.val_score_threshold` is the floor for periodic val mAP, `best_mAP`, and `val_map_at_end` (legacy aliases: `score_threshold`, `train_val_score_threshold`). Optional `evaluation.val_per_class_score_threshold` maps class names to per-class floors on that pass. `make eval-val` uses **0.05** for every model. `evaluation.test_score_threshold` (null → **0.05**) is the floor for `test_map`, `make eval-test`, and `dota-submit`. See [Configuration — evaluation vs production](../../docs/user-guide/configuration.md#evaluation-vs-production).

**Rotated IoU for mAP / GT cover:** `evaluation.val_exact_rotated_iou` (default `true`) selects exact CPU polygon IoU vs GPU sampling IoU for periodic val mAP and GT-cover. It does **not** change detection NMS or `production.*` decode. For a fast val monitor and an exact test number, set `val_exact_rotated_iou: false` and `test_exact_rotated_iou: true` with `test_map: true`. The GPU path is exact anyway when every box is horizontal (angle a multiple of 90°), so COCO-style runs lose nothing with `false`. **AP integral:** `evaluation.map_ap_interpolation` (`"all_point"` default, VOC area under PR; `"coco101"` pycocotools 101-point with the 100-per-image-and-class cap) applies when `map_iou_thresholds` is set; the COCO recipe uses `coco101` so the logged mAP matches `COCOeval`.

**Letterbox frame:** detections and ground truth are both in the padded canvas frame (`preprocessing` translates boxes by the pad offset), so validation applies no coordinate correction. An earlier clamp of detection centers to `[0, content_w] × [0, content_h]` assumed top-left content; with `resize_mode: pad` the content is centered, and on COCO that clamp cost about 2.5 mAP points (0.213 scored as 0.188).

## Production section (`production`)

**Legacy experiment configs:** obsolete `model.gpu_oriented_iou_samples` (removed June 2026; sample count is now env-driven via `ORIENTED_DET_GPU_*` in `ops/README.md`) is stripped on load so older runs under `runs/` still work with `odet preds` / checkpoint reload.

Optional root section **`production`** holds overrides for:

- **Val mAP** — **`evaluation.val_score_threshold`** (often 0.3), **`val_per_class_score_threshold`**, **`iou_threshold`**. **`production.score_threshold`** does **not** override this or `best_mAP`. Training forward NMS uses **`model.final_nms_iou_threshold`**. **`evaluation.val_exact_rotated_iou`** controls val matching IoU only. **`make eval-val`** uses **0.05** for every model, not this floor.

- **Test mAP / `make eval-test`** — **`evaluation.test_score_threshold`** when set, else **0.05**. **`test_exact_rotated_iou`** when set, else the val IoU backend. Ignores **`production.score_threshold`**. **`dota-submit`** uses this score floor on the unlabeled official test (`--test-dir`), not `dataset.test_tiles_dir`.

- **Final detection NMS** — Recipes ship **`model.final_nms_iou_threshold: 0.1`** (train val / MMRotate-style), **`production.final_nms_iou_threshold: 0.1`** (deploy / `image_demo`), and **`evaluation.final_nms_iou_threshold: 0.1`** for **`odet preds` / `make eval-val`**. Resolver: **`resolve_preds_final_nms_iou_threshold`** (CLI → `evaluation` → production-patched model).

- **Decode / NMS on the loaded checkpoint model** — Non-null **`production.inference_pre_nms_score_threshold`**, **`final_nms_iou_threshold`**, **`final_nms_use_cpu`**, **`max_detections_per_image`**, **`nms_class_agnostic`**, **`roi_inference_top_class_only`**, **`rpn_pre_nms_top_n`**, **`rpn_post_nms_top_n`**, **`rpn_nms_threshold`** are applied by **`apply_inference_config_to_model`** in **`tools/save_predictions.load_model_from_checkpoint`** (deploy, **`image_demo`**, **`test_single_image`**, and as a base before eval-val may override NMS). **`tools/train.py` does not call this**.

- **Deploy / `image_demo`** — Global score uses **`resolve_inference_score_threshold`** (**`production.score_threshold`** else **`evaluation.val_score_threshold`**). Per-class floors use **`merge_per_class_score_thresholds`** (**`evaluation`** then **`production`**). Sliding-window overlap defaults to **200 px** per axis unless **`production.overlap_pixels`** is set (**`resolve_inference_sliding_window_overlap_pixels`**). Per-window stitch margin default **0** (keep overlap copies, then NMS); `--ignore-margin-pixels` / `production.ignore_margin_pixels` are opt-in. Deploy’s **full-image** edge filter uses **`production.ignore_margin_pixels`** (default **0**). Canvas: **`production.stick_to_model_canvas`** (default **true** when null), **`production.use_first_image_canvas`** (default **false** when null).

- **`odet preds` per-class floors** — same **`merge_per_class_score_thresholds`** as deploy (not train-val).

Any field **`null`** or omitted keeps the usual **`evaluation`** / **`model`** / env source.

Use these logs to compare schedule (epochs, LR), loss balance, and proposal/ROI behavior with MMRotate or other baselines.

## Epoch timing, ETA, and mAP duration

After each epoch (rank 0), the engine prints **wall-clock** time for that epoch, a **rolling average** over completed epochs, and an **ETA** until the scheduled end of training. Durations of **24 hours or more** are shown as ``Xd Yh Zm`` (days, hours, minutes) instead of only hours. The ETA uses the rolling average and includes an extra one-epoch allowance when **`evaluation.val_map_at_end`** or **`evaluation.test_map`** is enabled. The same line summarizes **config-derived context**: training/validation batch counts, **`gradient_accumulation_steps`**, current epoch index, and **`mAP every N epochs`** when `val_map_every_n_epochs > 0`.

When mAP is computed inside `evaluate()`, the log line **`mAP computation completed in …`** reports only the **oriented mAP / AP** phase (`compute_oriented_map`), not the full validation forward pass.

## Start/end timestamps and final timing summary

At the beginning of `train()`, rank 0 prints **`Training started at: …`** (wall-clock ISO 8601 in the local timezone). After the full run—including optional **final mAP** on the best checkpoint—rank 0 prints a **Training timing summary** block: start and finish times, **total wall time**, and **per-epoch** mean / min / max when epoch timings exist. The returned `history` dict includes a **`timing`** entry with the same structured fields (`started_at`, `finished_at`, `total_wall_seconds`, and when applicable `epoch_wall_times_seconds`, `epochs_completed`, `mean_epoch_seconds`, `min_epoch_seconds`, `max_epoch_seconds`) for scripts or downstream logging.

## TensorBoard `train/learning_rate`

When optimizer **per-module param groups** are enabled (`training.use_lr_param_groups`), the first group is usually the backbone with a reduced LR. The scalar `train/learning_rate` is the **config-scale reference LR** (same scale as `training.learning_rate` after batch/DDP scaling), not the backbone group’s LR alone.

**Per-milestone drops:** `training.lr_scheduler_gamma` is a number (same factor every drop) or a list of the same length as `lr_scheduler_milestones`. Oriented R-CNN HRSC 3× uses `[0.1, 0.5]`.

**Cosine phase:** `training.lr_scheduler_cosine_epochs` is PyTorch `T_max` (else `num_epochs`). Legacy `lr_scheduler_cosine_t_max` still loads with a deprecation warning.

**Late cosine** (`lr_scheduler_type: cosine_annealing_late`): after the usual linear warmup, the base LR stays flat until `lr_scheduler_cosine_start_epoch` (null means `num_epochs // 2`), then cosine to `lr_scheduler_cosine_eta_min` by the last epoch. The cosine is stepped once per epoch, same as `cosine_annealing`.

**Linear** (`lr_scheduler_type: linear`): after warmup, LR decays from `learning_rate` to `learning_rate * lr_scheduler_linear_end_factor` (default `0.01`). Warmup still ramps from 0 to `learning_rate`; the decay epoch index keeps moving during those steps, so a 500-epoch run with end factor `0.01` finishes at `1e-4`. **`training.nesterov`** enables SGD Nesterov momentum (default off; SGD only, momentum must be greater than 0). **`warmup_momentum`** (default null) ramps SGD momentum from that value to `momentum` across `lr_warmup_steps`. **`lr_warmup_start_factor`** (default `0`) is the fraction of each group's base LR at the first warmup step, so `0` still ramps from 0 and MMRotate's linear warmup is `1/3`. **`warmup_bias_lr`** (default null) is the learning rate of the bias group at the first warmup step. That group ramps from `warmup_bias_lr` to its own base LR over `lr_warmup_steps`. Decay and norm groups still ramp from `lr_warmup_start_factor` times their base LR. The end-of-warmup hand-off is unchanged. Setting `warmup_bias_lr` splits parameters into named groups even when both weight-decay multipliers are 1.

**EMA** (`use_ema`, default off): after every optimizer step, floating parameters and floating buffers are mixed with `(1 - ema_momentum) * exp(-(1 + t) / ema_gamma) + ema_momentum` (defaults `0.0002` and `2000`). Validation swaps in those weights and restores the training weights afterward. `best_mAP_*.pth` stores the EMA model. `checkpoint_epoch_*.pth` stores the raw weights, optimizer, scheduler, and `ema_state_dict` for resume.

**Weight decay groups:** `weight_decay_norm_mult` and `weight_decay_bias_mult` default to 1 (every parameter uses `weight_decay`). Set either below 1 to give BatchNorm/GroupNorm parameters and other biases `weight_decay * mult`. Conv weights keep `weight_decay`. Each split group is tagged `name` `decay`, `norm`, or `bias`. By default the bias group is conv and head biases, and BatchNorm biases sit in the norm group. Ultralytics and MMYOLO both put BatchNorm biases in the bias group and keep only norm weights in the norm group; `norm_bias_in_bias_group: true` (default false) reproduces that, so `warmup_bias_lr` and `weight_decay_bias_mult` then apply to BatchNorm biases as well. On YOLO-OBB-s that moves the bias group from 9 head-output tensors to 72. The head final-layer biases that carry the classifier prior are in the bias group either way. `optimizer: adamw` builds AdamW (`adamw_betas`, default 0.9 / 0.999); the default optimizer is SGD.

**LR multipliers:** `lr_mult_backbone` applies to `backbone.*`. **`lr_mult_head`** (optional): when set, it applies to RetinaNet `head.*` and, for two-stage models, to both `rpn_head.*` and `roi_head.*` (same value for RPN and ROI, overriding `lr_mult_rpn` / `lr_mult_roi` for those tensors). When `lr_mult_head` is unset (`null`), `head.*` uses `lr_mult_other`, and RPN/ROI use `lr_mult_rpn` / `lr_mult_roi`. Any other trainable parameter uses `lr_mult_other`.

## Product repo layout (`ORIENTED_DET_PROJECT_ROOT`)

Optional: set **`ORIENTED_DET_PROJECT_ROOT`** to an external project directory when invoking `odet train` / `make train`. Training then writes **`runs/<model_type>/<timestamp>/`** there instead of under the oriented-det install tree.

**Pretrained Hub weights** (`pretrained/*.pth` in configs) are resolved under the **oriented-det install** (`<install>/pretrained/`), not under the product repo. Use **`ORIENTED_DET_PRETRAINED_DIR`** to override the cache location. See [oriented_det/pretrained/README.md](../pretrained/README.md).

## ROI grouped CE curriculum (`loss.roi_grouped_ce_*`)

Single-run alternative to multi-stage training (e.g. DOTA → `plane` → 6 classes): keep the full classifier head, but for early epochs optimize **coarse groups** instead of fine subtype labels.

- **`loss.roi_grouped_ce_enabled`**: turn on grouped cross-entropy for ROI classification (requires `loss_type` `cross_entropy` or `class_weighted`).
- **`loss.roi_grouped_ce_groups`**: map group name → list of class names, e.g. `{"plane": ["Bomber Aircraft", "Fighter Aircraft", ...]}`. Each class may appear in at most one group; unlisted classes always use fine CE.
- **`loss.roi_grouped_ce_schedule_type`**: `step` (default) — fully grouped until `schedule_end_epoch`, then fine CE; `linear_ramp` — blend grouped→fine between `schedule_start_epoch` and `schedule_end_epoch` (`schedule_power` controls easing).
- Background (label 0) always uses standard cross-entropy.

The training loop calls `set_grouped_ce_alpha_for_epoch(epoch)` each epoch (same hook point as class-weight schedules). Focal loss ignores grouped CE (use CE / class_weighted).


## ROI angle weight schedule (`model.roi_box_reg_angle_schedule_*`)

`model.roi_box_reg_angle_weight` scales the angle (5th encoded dim) SmoothL1 term in ROI box regression. An optional piecewise schedule ramps that weight by 0-based epoch (same convention as `roi_box_reg_aux_schedule_*`).

- **`model.roi_box_reg_angle_schedule_epochs`**: epoch boundaries.
- **`model.roi_box_reg_angle_schedule_values`**: weight per segment; length = `len(epochs) + 1`. When either field is null, `roi_box_reg_angle_weight` stays constant.

Each training epoch, the engine calls `set_roi_box_reg_angle_weight_for_epoch(epoch)` on two-stage models.

## ROI auxiliary box-reg weight schedule (`model.roi_box_reg_aux_schedule_*`)

When `model.roi_box_reg_aux_weight` > 0, an optional piecewise schedule can change the auxiliary term during training (decoded rIoU/KFIoU/ProbIoU when main is Smooth L1; encoded Smooth L1 when main is decoded).

- **`model.roi_box_reg_aux_schedule_epochs`**: 0-based epoch boundaries (same convention as `freeze_backbone_epochs` and `final_nms_iou_schedule_epochs`).
- **`model.roi_box_reg_aux_schedule_values`**: weight per segment; length = `len(epochs) + 1`. When either schedule field is null, `roi_box_reg_aux_weight` stays constant.

Each training epoch, the engine calls `set_roi_box_reg_aux_weight_for_epoch(epoch)` on two-stage models (or `set_box_reg_aux_weight_for_epoch` on RetinaNet).

## ROI main regression loss (`model.roi_box_reg_main_loss_type`, Rotated Faster R-CNN)

- **`smooth_l1`** (default): encoded Smooth L1 primary; optional decoded aux via `roi_box_reg_aux_weight` / `roi_box_reg_aux_loss_type`.
- **`probiou` / `riou` / `kfiou`**: decoded primary on positive RoIs; optional encoded Smooth L1 aux via `roi_box_reg_aux_weight` with `roi_box_reg_aux_loss_type: smooth_l1`.
- **`roi_box_reg_norm`**: `sampled_all` (MMRotate avg_factor) or `positives_only` (per-dim mean over positives). Default `sampled_all` preserves existing DOTA recipes.

Example (ProbIoU main + Smooth L1 aux, see [`dota_le90_1x.json`](../../configs/rotated_faster_rcnn/dota_le90_1x.json)):

```json
"model": {
  "roi_box_reg_main_loss_type": "probiou",
  "roi_box_reg_probiou_mode": "l1",
  "roi_box_reg_aux_weight": 0.1,
  "roi_box_reg_aux_loss_type": "smooth_l1",
  "roi_box_reg_norm": "positives_only"
}
```

Example (piecewise ROI IoU aux weight):

```json
"model": {
  "roi_box_reg_aux_weight": 0.1,
  "roi_box_reg_aux_schedule_epochs": [24, 28],
  "roi_box_reg_aux_schedule_values": [0.1, 0.05, 0.0]
}
```

Epochs 0–23 → **0.1**, 24–27 → **0.05**, 28+ → **0.0** (display epochs 1–24 / 25–28 / 29+).

## Partial freeze: backbone vs RPN (`training.freeze_backbone_epochs`, `training.freeze_rpn_epochs`)

Two independent thresholds (0-based loop epoch, same as checkpoint `epoch`): `freeze_backbone_epochs` freezes `backbone.*`; `freeze_rpn_epochs` freezes `rpn_head.*` on two-stage models. The ROI head always trains. Helpers: `set_backbone_requires_grad`, `set_rpn_requires_grad`, `model_has_rpn_head` in `oriented_det/train/utils.py`. With `use_lr_param_groups: true` and either threshold \(>0\), `tools/train.py` builds optimizer param groups with `include_frozen_parameters=True` so frozen weights stay in the optimizer until unfrozen.

**DDP:** Multi-GPU training wraps the model with `find_unused_parameters=True` whenever either freeze threshold is \(>0\) (frozen parameters skip the loss graph; `False` would break the reducer). That wrap is kept for the rest of training: rebuilding with `find_unused_parameters=False` after unfreeze deadlocks the NCCL reducer when a batch skips a head (empty / lookalike-only). Leftover hangs die when `TORCH_DIST_TIMEOUT_SECONDS` elapses (default 24h; `make train-multi-gpu` sets 30 min).

## Capping train/val size

`max_train_samples` / `max_val_samples` default to the **first N** samples in dataset order (often many tiles from the same source image). Set **`dataset.max_samples_shuffle_seed`** to an integer (e.g. `42`) to instead take **N indices from a deterministic shuffle** of the full split (same cap, spread across the listing; train and val each use the same seed with independent permutations).

When **`dataset.tile_metrics_csv`** is set, **`dataset.drop_easy_empty_tiles: true`** removes vacuous train tiles (`tp=fp=fn=0`) **before** this cap, so `max_train_samples` counts remaining tiles (including empty tiles with false positives). Hard-tile oversampling and optional class-tile oversampling (`dataset.class_tile_oversample_classes`) run after the cap and share one sampler (weights multiply when both are on).

## Checkpoint and Resume Behavior

- Standard checkpoints store model, optimizer, and LR scheduler state.
- **Checkpoint loading is config-only** (`checkpoint.*` in JSON). There are no `--resume` / `--from-scratch` / `--from-last-experiment` flags on `tools/train.py`.
- **`checkpoint.load_from_checkpoint`**: optional path to a `.pth` file (highest precedence when the file exists).
- **`checkpoint.load_from_experiment`**: optional directory under `runs/<model_type>/…` whose `checkpoints/` folder is used.
- **`checkpoint.discover_previous_run`** (default **false**): when **true**, if neither an existing checkpoint file nor `load_from_experiment` is set, training sets `load_from_experiment` to the **newest other** run directory (same ordering as before). When **false**, `null` paths mean **no weights loaded** from runs (backbone still follows `model.pretrained_backbone`).
- **`checkpoint.resume_from_checkpoint_epoch`**: when loading from an experiment directory, **true** prefers **latest** `checkpoint_epoch_*.pth` and continues epochs with optimizer/scheduler per **`load_optimizer_state`** / **`load_scheduler_state`**; **false** prefers **best** `best_*` checkpoint and typically fine-tunes from epoch 0 unless your config says otherwise.
- **`checkpoint.load_scheduler_state`** (default **true** when resuming): set **`false`** with **`lr_warmup_steps: 0`** to **rebuild** the LR schedule after load (see `tools/train.py`). Use **`lr_scheduler_type: cosine_annealing`** for PyTorch `CosineAnnealingLR` (restarts if `num_epochs` > `T_max`), **`cosine_annealing_with_tail`** for cosine + fixed `tail_lr` (`cosine_epochs` + `tail_epochs` = `num_epochs`), or **`linear`** for a linear decay to `lr_scheduler_linear_end_factor`.
- **Class-count mismatch on load:** Tensors with shape mismatch (e.g. `fc_cls` or `head.rtm_cls` when changing class count) are skipped. The load log lists those under shape mismatch, separate from keys the checkpoint does not contain. Use `checkpoint.load_include_prefixes` / `load_exclude_prefixes` to control partial loads.
- Gradient accumulation flushes any final partial window at epoch end, so tail microbatches are no longer dropped when the number of batches is not divisible by `gradient_accumulation_steps`.

## Test mAP on the best checkpoint (`evaluation.test_map`)

`evaluation.test_map` (default false; the 1× schedule leaves it off) loads **`checkpoint_manager`’s best checkpoint** and runs mAP on the configured test split (`dataset.test_tiles_dir(s)` or `dataset.test_split`). The test score does not choose the checkpoint. The floor is `evaluation.test_score_threshold` (null → **0.05**). The flag is an error when no test split is set. Test chips are not dropped for empty ground truth. DOTA and FAIR1M point `test_tiles_dir` at the val tiles, so this number is the leaky val sweep. OSSDD, SSDD, and HRSID use their real test split. HRSC sets `test_split` to the same ImageSets test used as val. `make dota-submit` does not read that field: it requires `--test-dir` or `--data-root` and runs the unlabeled official test. Older run configs that still say `compute_map_final`, `compute_map_test`, or `preds_score_threshold` are remapped on load.

`evaluation.val_map_at_end` (default **false**) rescores val at `val_score_threshold` instead. COCO pretrain is the recipe that still sets it.

## Multi-GPU validation (`evaluate` + DDP)

With DDP, every rank runs the validation forward pass (same `DistributedSampler` shard as training). After the loop, detections and ground truths are merged on rank 0 with `torch.distributed.gather_object`.

That collective uses a **Gloo** process group (CPU) instead of the default **NCCL** group. NCCL can raise `RuntimeError: NCCL Error 1: unhandled cuda error` when gathering large pickled payloads or when a latent async CUDA error surfaces at the next collective. `torch.cuda.synchronize()` and `dist.barrier()` run immediately before the gather so GPU work is finished and ranks are aligned.

If `gather_object` still fails, training logs a warning and falls back to **per-rank shard** metrics on rank 0 (mAP is then incomplete vs. the full validation set).

After merge and mAP on rank 0, **all ranks** synchronize on the same Gloo group before leaving `evaluate()`. That avoids the previous failure mode where non-zero ranks blocked on `train()`’s barrier while rank 0 was still inside `evaluate()` for longer than Gloo’s default **30 minute** collective timeout (`Timed out waiting 1800000ms`).

Timeouts: the Gloo gather group is created with a **24 hour** default; `tools/train.py` uses **`TORCH_DIST_TIMEOUT_SECONDS`** (default `86400`) for `init_process_group` so NCCL/Gloo defaults are not stuck at 30 minutes on long periodic mAP.

## Training run health checklist (tmux-friendly)

Use this quick checklist while a long multi-GPU run is active in `tmux`.

### 1) Process is alive and log is moving

- `tmux ls` shows your training session.
- `tail -f runs/<model>/<timestamp>/train.log` continues printing batch/epoch lines.
- If the log is frozen for much longer than one normal epoch, check GPU/process state before assuming convergence.

### 2) Core learning signals look sane

- **Train loss** trends down over epochs (small oscillations are normal).
- **ROI hints** show rising positive matches / match-rate over early epochs.
- No repeated `RuntimeError`, `CUDA out of memory`, or distributed collectives failures.

### 3) Validation recall does not collapse

- Track `GT cover rate pre-eval-threshold` and `GT cover rate post-eval-threshold`.
- These matching metrics (and `Accuracy` / `Correct Predictions`) follow the **mAP schedule** (`val_map_every_n_epochs`): on other epochs the log prints `Accuracy / GT cover: (skipped — computed on mAP epochs)` instead of misleading zeros.
- Healthy early behavior is usually upward or stable after warmup; a sustained drop across several epochs is a warning.
- `GT lost by eval-threshold filtering` should not continuously grow; that often means thresholds are too strict or confidence is collapsing.

### 4) mAP checkpoints (periodic)

- Compare only epochs where mAP is computed (`val_map_every_n_epochs`). Logged mAP deltas use the **last computed** mAP (skipped epochs do not reset the baseline to `-1`).
- Expect some noise, but the medium-term trend should improve or stabilize.
- If mAP plateaus early while loss still falls, inspect class imbalance, score thresholds, and duplicate suppression.

### 5) Precision/duplication sanity

- Watch `Avg Detections per Image` and duplicate metrics when `val_extended_gt_metrics` is enabled.
- Very high detections/image with low matched accuracy often indicates too many low-quality boxes (proposal/NMS/score-threshold issue).
- Rising "wrong-class overlap" with good IoU suggests classification confusion rather than localization failure.

### 6) Decision checkpoints (practical triage)

- **Continue** when loss decreases and mAP/GT coverage improve at each eval checkpoint.
- **Tune thresholds / NMS** when recall is good but precision is poor (many duplicates, many low-score false positives).
- **Tune assignment/anchors/loss** when GT coverage stays low (many missed GTs at IoU threshold).
- **Stop and debug** on repeated runtime/distributed errors, NaN/Inf losses, or hard metric collapse for multiple eval cycles.
