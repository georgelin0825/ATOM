# SimWAM NAVSIM FlowGRPO

FlowGRPO for the action expert of [SimWAM](https://github.com/H-EmbodVis/SimWAM) on NAVSIM, on 4× AMD Instinct MI350X, with Lumen kernels and a faster training loop. SimWAM is a pinned, unmodified checkout. Everything here is a runtime patch with its own switch, declared in `configs/optimizations.yaml`:

- `options.py` reads the switches (`OPT_CONFIG`).
- `plugin.py` applies the Lumen flags after `configure_grpo` and holds most of the training-loop patches.
- `manual_dp.py` holds multi-GPU training without DeepSpeed.
- `train_graphs.py` holds the CUDA graphs of the grad-enabled forward and backward.

Ported from [Lumen-RL#51](https://github.com/ZhangDanyang-AMD/Lumen-RL/pull/51) at its bit-identical round (`f3f3ca5`), which built on Lumen-RL `dev/world-model-rl` (`d0ada15`). See [Differences from Lumen-RL](#differences-from-lumen-rl).

## What you need

| Piece | Where |
|---|---|
| GPU | 4× MI350X (gfx950). |
| Image | The AtomRL release image (`rocm/atom-dev:atomrl-dapo-gfx950-rocm7.2.3-261119`); `launch_container.sh` mounts this checkout over the copy inside. |
| SimWAM | `$WORK/src/SimWAM` at `1433ee7`, with its `navsim` devkit; `setup_env.sh` clones it. |
| Weights | Under `$WORK/src/SimWAM`, as SimWAM's README describes: <ul><li>`Wan-AI/Wan2.2-TI2V-5B` (including `Wan2.2_VAE.pth`);</li><li>the Wan2.1 tokenizer from `Wan-AI/Wan2.1-T2V-1.3B`;</li><li>the ActionDiT checkpoint `checkpoints/ActionDiT_linear_interp_Wan22_alphascale_1024hdim_3outdim.pt`;</li><li>the imitation-learning warm start `weights/SimWAM.pt`.</li></ul> |
| NAVSIM | nuPlan maps, navtrain logs, sensor blobs and the navtrain metric cache. The paths are the `NUPLAN_*` / `NAVSIM_*` variables in `run_grpo.sh`, by default under `$SIMWAM_ROOT/data`. |

## Setup

```bash
# host
WORK=/path/to/work CUDA_VISIBLE_DEVICES=4,5,6,7 bash atomrl/examples/SimWAM_NAVSIM/launch_container.sh
# container
cd /opt/atomrl/ATOM/atomrl/examples/SimWAM_NAVSIM
bash setup_env.sh
SIMWAM_ROOT=$WORK/src/SimWAM NAVSIM_LOG_PATH=... NAVSIM_SENSOR_BLOBS_PATH=... NAVSIM_METRIC_CACHE_PATH=... \
  python3 tools/make_scene_filter.py --out $WORK/navtrain_pdm_score_below0p9_complete.yaml
```

Data and weights may live outside `$WORK`; a symlink from `$WORK` to them does not resolve inside the container, so list their host directories in `EXTRA_MOUNTS` (space-separated) and `launch_container.sh` mounts each read-only at the same path.

`setup_env.sh` installs SimWAM and the trainer packages without touching the image's torch, triton or aiter. It pins DeepSpeed to the 0.19.8 the reference runs used; DeepSpeed is only needed with `manual_dp: false`.

About the scene filter:
- SimWAM's published hard filter (`navtrain_pdm_score_below0p9`, 17389 tokens) lists frames whose camera image is not in the OpenScene tarballs. The scene loader reads every CAM_F0 frame of the 14-frame window, so the first missing file aborts startup.
- `tools/make_scene_filter.py` keeps the tokens whose CAM_F0 frames all exist and that have a metric cache.
- With the full data this is the 2784-token list the reference runs used. The script reports whether its output matches it, by token count and SHA-256.

## Training

```bash
NPROC=4 bash run_grpo.sh data.train.scene_filter=$WORK/navtrain_pdm_score_below0p9_complete.yaml
```

- `OPT_CONFIG` picks the switches (see below); `run.sh` has `simwam-navsim-grpo` (default) and `simwam-navsim-grpo-bitexact`.
- `configs/simwam_navsim_grpo.yaml` is passed as Hydra overrides: `task`, `max_steps=20000`, `save_every=1000`, `num_workers=4`, `grpo.eval.num_batches=8`. Extra overrides go after the script.
- Defaults: bf16, LoRA r=16 on the action expert's q/k/v/o, group size 8, 10 denoising steps of which 3 are stochastic.
- The task is `navsim_grpo_action_pdm_384x672_flowgrpo_lora`: front camera at 384×672.
- The first run in a fresh container JIT-compiles AITER's attention forward (`mha_fwd`, about 5 minutes on MI350X); later runs in the same container reuse it.
- Checkpoints land in `$SIMWAM_ROOT/runs/grpo/.../<RUN_ID>/checkpoints/weights/`, LoRA-merged. Each 1000 steps add about 12 GB of weights plus optimizer state, so put `runs/` on a data disk.

## Switches: `OPT_CONFIG`

Every optimization is a key in `configs/optimizations.yaml`, the default, read by `options.py`. `OPT_CONFIG=<file>` picks another file, which lists only the keys it changes; `configs/optimizations_bitexact.yaml` is the bit-identical mode. Two overrides apply after the file, for quick experiments: `SIMWAM_GRPO_<KEY>=<value>` sets `simwam.<key>`, and `LUMEN_ENABLE=<flags>` (comma-separated) sets the Lumen patches. The resolved switches are logged at startup.

### `lumen`: Lumen kernels

`LumenConfig` flags, each applied on its own after `configure_grpo`.

| Key | Default | What it changes |
|---|---|---|
| `hf_attn_patch` | on | SDPA goes through Lumen attention. SimWAM passes a bool mask on every call. Turning it off sends everything to torch SDPA, which changes the log-probs. |
| `hf_attn_mask_fallback` | on | With `hf_attn_patch`: the bool keep-mask becomes an additive bias, and masked calls that need a gradient stay on torch, because Lumen's backward does not apply the bias. Without it every step logs `gnorm=inf`. |
| `aiter_conv` | on | `nn.Conv2d` / `nn.Conv3d` through AITER's Triton convolutions, which covers the Wan2.2 VAE. Not bit-identical. |

`lumen_linear` is not accepted here. LumenConfig binds its GEMM on each `nn.Linear`, which bypasses the per-step GEMM split of `install_batched_logprobs`. The tuned GEMM also has no entry for these shapes.

### `simwam`: training-loop patches, bit-identical

With `optimizations_bitexact.yaml`, a run is bit-identical to the same run with every patch off: the LoRA init, every rollout tensor and reward, every log-prob, every LoRA weight after every step, and loss, KL and grad norm. Lumen-RL#51 checked this against its base example over 8 steps on 4 GPUs.

| Key (default) | Patch | What it does |
|---|---|---|
| `lora_seed` (`42`; `off`) | `plugin.install_lora_init_seed` | Seeds all RNGs (plus rank) right before `configure_grpo`. On this path SimWAM seeds only in the trainer, after LoRA A is drawn. |
| `ref_cache` (on) | `plugin.install_ref_logprob_cache` | Reference log-probs once per rollout instead of once per inner epoch. |
| `lean_attn` (on) | `plugin.install_lean_lumen_attention` | With `hf_attn_patch`: inside `action_velocity` the masks are all True (checked once per condition), so one Triton launch with a resident, broadcast zero bias replaces one launch per sample. `lean_attn_verify` compares every uncaptured call with `hf_attn_patch`. |
| `cuda_graph` (on) | `plugin.install_action_velocity_graphs` | No-grad `action_velocity` (rollout denoising, old and reference log-probs) replays one CUDA graph per input shape. `cuda_graph_verify` compares every replay with eager. |
| `kv_slot` (on) | `plugin.install_action_velocity_graphs` | Inside the no-grad graphs the per-layer `cat` of the cached video K/V and the action K/V writes only the action rows behind the video rows of a static buffer (denoising -5.8%). |
| `batched_logp` (on) | `plugin.install_batched_logprobs` | The grad-enabled log-probs of the 3 stochastic steps run in one `action_velocity` call. Every GEMM still runs once per step on its slice, with the original shapes and strides. |
| `shared_kv` (on) | `plugin.install_batched_logprobs` | The condition repeated over the batched steps is kept in one set of buffers per shape that the CUDA graphs read in place (peak allocated -8.8 GB per rank in training on 2 GPUs). |
| `kv_slot_train` (on) | `train_graphs.install_train_graphs` | The `kv_slot` write inside the captured training forward, on the shared buffers (training forward -7.4%, -2.1 GB). |
| `xattn_grouped` (`nograd`; `off`) | `plugin.install_cross_attn_kv` | With `xattn_kv`, a batched no-grad call attends each step group to one copy of the context K/V instead of repeating it. |
| `pdm_workers` (`8`; `0`) | `plugin.install_parallel_pdm_reward` | PDM rewards are scored in a pool of spawned workers. |
| `overlap_reward` (on) | `plugin.install_overlap_reward_logprobs` | PDM scoring runs while the rollout's old and reference log-probs are computed. |
| `pdm_prefetch` (on; `rollout`; off) | `plugin.install_overlap_reward_logprobs` | The next batch is fetched one call early and every PDM worker loads its metric caches while the current batch trains (4 GPUs, 1000 steps: mean cycle 425 vs 509 ms with `rollout`). |
| `fused_lora` (on) | `plugin.install_fused_lora_add` | The LoRA output is added with one `torch.add(out, lora, alpha=scaling)`. |
| `manual_dp` (on; off uses DeepSpeed ZeRO-1) | `manual_dp.install_manual_data_parallel` | Multi-GPU training without DeepSpeed. One flat bf16 gradient buffer is all-reduced, and `MasterAdamW` steps an fp32 master; this is bit-identical to ZeRO-1 (`manual_dp_grad_avg: fp32` keeps the averaged gradient in fp32, which is not). `SimWAMGRPOTrainer.__init__` is rebuilt from its source without its DeepSpeed check, and Accelerate's model wrapping and autocast are bypassed; nothing is installed if that check is not found exactly once. Checkpoints are not interchangeable with DeepSpeed's. |
| `train_graph` (on) | `train_graphs.install_train_graphs` | Needs `manual_dp`; capture segfaults under DeepSpeed. The grad-enabled `action_velocity` forward and backward replay from CUDA graphs per input shape, and the LoRA gradients leave the graph as outputs. `train_graph_verify` compares every replay with eager. |
| `train_grad_flat` (on) | `train_graphs.install_train_graphs` | The training graphs' backward writes the LoRA gradients straight into `MasterAdamW`'s flat buffer (backward -3 ms, optimizer -3 ms). |

Also bit-identical, but off by default because they add shared state for a small gain; measured on Lumen-RL#51:

| Key | Patch | What it does |
|---|---|---|
| `kv_slot_shared_nograd` | `plugin.install_action_velocity_graphs` | The batched no-grad log-probs also write only the action rows, into the training graphs' buffers (rollout log-probs -4 to -5 ms). |
| `kv_slot_step_shared` | `plugin.install_action_velocity_graphs` | The per-step denoising graphs read the video K/V in place from the shared buffers instead of copying them per condition (-1.8 to -6 ms, -1.45 GB). |
| `expand_view` | `plugin.install_expand_view` | For a one-sample condition the group's video K/V is an `expand` view instead of `repeat_interleave` copies (-716 MB). |
| `vis_background` | `plugin.install_background_visualize` | Rank 0 draws the periodic rollout figures in a background thread (4 GPUs: about -26 ms per cycle). Same figures byte for byte. |
| `eval_empty_cache` | `plugin.install_eval_empty_cache` | `torch.cuda.empty_cache()` after each eval (-6.4 GB in use afterwards). |

### `simwam`: faster, not bit-identical

On in `optimizations.yaml`, off in `optimizations_bitexact.yaml`. With them on, the rollout's log-probs equal the first inner update's bit for bit (the importance ratio is exactly 1 before the first optimizer step); with the first three off they differ by about 1e-3 on average.

| Key | Patch | What it does |
|---|---|---|
| `drop_masks` | `plugin.install_drop_true_masks` | Calls SDPA without the attention masks when they are all True, which they are here (checked once per condition and per prefill). Torch then takes its flash path (AITER's CK forward) for rollout and training alike. |
| `batched_gemm` | `plugin.install_batched_logprobs` | In the batched log-prob call each GEMM runs once over all steps instead of once per step. |
| `batched_logp_nograd` | `plugin.install_batched_logprobs` | The rollout's old and reference log-probs are batched the same way, so the rollout scores a chain with the same kernels as the training. Keep it with `batched_gemm`. |
| `aiter_rmsnorm` | `plugin.install_aiter_rmsnorm` | SimWAM's `RMSNorm` on AITER's CK `rms_norm`; the backward computes the input gradient from the RMSNorm formula in fp32. |
| `aiter_attn_bwd` | `plugin.install_drop_true_masks` | Grad-enabled maskless calls keep torch's flash forward and run the backward with AITER's flash-attention backward, deterministic by default (`aiter_attn_bwd_deterministic`). |
| `prefill_graph` | `plugin.install_prefill_graph` | The video prefill (frozen expert, fixed shapes) replays a CUDA graph. |
| `xattn_kv` | `plugin.install_cross_attn_kv` | The action expert's cross-attention K/V of the text context is computed once per condition (and on one copy of the context in a batched call) into buffers the CUDA graphs read (+0.76 GB per rank). |
| `aiter_layernorm` | `plugin.install_aiter_layernorm` | Affine `nn.LayerNorm` (the cross-attention input norm) on AITER's Triton `layer_norm`, forward and backward. |

On Lumen-RL (4× MI350X, 60 steps, `hf_attn_patch` only), each step adding one switch: all four off 810 ms; masks dropped 748 ms; one GEMM over the steps 625.5 ms; no-grad calls batched 606 ms; AITER RMSNorm 563.5 ms. On 2 GPUs, prefill graph -4.2%, AITER attention backward -8.5%, cross-attention K/V -8.9% of the GPU phases.

## Reference numbers (Lumen-RL, not yet re-measured on this image)

These were measured on cv350 (4× MI350X, GPUs 4–7) with Lumen-RL's container and its aiter, rank 0, median of the 11 cycles from step 16 of 60-step runs. One cycle is one rollout plus four optimizer steps.

| Code | Cycle |
|---|---:|
| Base example (`d0ada15`, DeepSpeed, `hf_attn_patch,lumen_linear`) | 6076 ms (one run) |
| `f3f3ca5` with `SIMWAM_GRPO_MANUAL_DP=0` (DeepSpeed) | 1316.5 ms |
| `f3f3ca5` defaults (manual data parallel and training CUDA graphs) | 812.5 ms |

A 20000-step run of `f3f3ca5` with `hf_attn_patch` only averaged 1054.1 ms per cycle (87.8 min first to last cycle, eval included). Its step-20000 checkpoint scored PDMS 91.13 on the full navtest (12146 tokens).

## navtest

```bash
CKPT=/path/to/step_020000.pt bash run_navtest_eval.sh
```

The script applies `patches/eval_navsim_lumen.patch` to the SimWAM checkout once. That patch drops `model.checkpoint_path`, because the merged weights come from `ckpt=`, and applies the `lumen` flags of `OPT_CONFIG` inside SimWAM's eval.

Inference is action-only on the current frame, 384×672, 10 steps. `NAVSIM_SCENE_FILTER=<filter.yaml>` restricts it to a subset of navtest. The navtest metric cache (`NAVSIM_METRIC_CACHE_PATH`) is needed only for scoring:

```bash
python3 tools/score_pdms.py --pred-dir $OUT/pred_actions --out $OUT/pdms.json \
  --metric-cache /path/to/metric_cache_navtest [--scene-filter <filter.yaml> ...]
```

It scores each `pred_actions/<token>.npy` with NAVSIM v1's `pdm_score` at the reported weights (progress 5, TTC 5, comfort 2), not the training reward weights (10, 5, 2). It prints the PDMS and the sub-metric means, and writes the per-token results for paired comparisons.

## Differences from Lumen-RL

- **Layout:** the example lives in `atomrl/examples/SimWAM_NAVSIM`, with SimWAM pinned and cloned by `setup_env.sh` (the FlowGRPO pattern) instead of nested in the repository. Lumen is the in-tree `atomrl.lumen`, and the image is the AtomRL release image.
- **Lumen fixes:** the two `dev/world-model-rl` Lumen fixes this example needs are in `atomrl.lumen`: the bool-mask handling and masked-backward fallback of `hf_attn_patch` (behind `hf_attn_mask_fallback`, off by default in `LumenConfig`), and capture-safe unit scales in the attention dispatcher. Without the fallback every step logs `gnorm=inf`.
- **Switches:** declared in YAML instead of about 40 environment variables. Dropped, all off by default or diagnostic in Lumen-RL#51: `AITER_FMHA_GRAD`, `COMPILE_RMSNORM`, `FUSED_MODULATE`, `LORA_ADDMM`, `NUMA_AFFINITY`, `PREFILL_NOCOPY`, `CAPTURE_OPLOG`, `BATCHED_LOGP_VERIFY`, `BATCHED_CHUNK`, the `loop` mode of `LEAN_ATTN`, `XATTN_GROUPED=1`, and `TRAIN_GRAPH_WARMUP` (fixed at 3).
- **Scene filter:** the 2784-token list is generated by `tools/make_scene_filter.py` instead of being committed.
- **`lumen_linear`:** not accepted, and its LoRA GEMM hook is gone (see above).
- **DeepSpeed patch removed:** `install_foreach_grad_checks`, which patched DeepSpeed's per-gradient overflow check under `manual_dp: false`, is not ported.
- **Module split:** manual data parallel and the training graphs are their own modules (`manual_dp.py`, `train_graphs.py`).
- **Not in this example yet:** the switches that need this example's own Triton kernels (Triton RMSNorm backward, Triton RoPE, fused LayerNorm + modulate, `[W; A]` LoRA, exact gate), AITER's tuned GEMM table, and the FlyDSL VAE convolutions; they come as separate changes.

## Files

| File | Role |
|---|---|
| `launch_container.sh` | Start the release image with this checkout and `$WORK` mounted. |
| `setup_env.sh` | Pinned SimWAM and the trainer packages. |
| `tools/make_scene_filter.py` | The loadable hard-subset scene filter. |
| `run_grpo.sh`, `train_grpo.py`, `configs/simwam_navsim_grpo.yaml` | Training. |
| `options.py`, `configs/optimizations*.yaml` | The switches. |
| `plugin.py` | `enable_lumen` and the training-loop patches. |
| `manual_dp.py`, `train_graphs.py` | Manual data parallel; training CUDA graphs. |
| `run_navtest_eval.sh`, `patches/eval_navsim_lumen.patch` | navtest inference. |
| `tools/score_pdms.py` | NAVSIM v1 PDMS of the saved trajectories. |
| `examples.yaml` | `run.sh` entries `simwam-navsim-grpo` and `simwam-navsim-grpo-bitexact`. |
