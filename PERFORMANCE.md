# NablaPO Performance Guide (JAX / XLA / Learner)

How to configure and profile the JAX/XLA learner side of NablaPO, what landed on `main`, what failed, and what remains open. `Trainer.run()` automatically writes a sanitized, path-free `provenance.json` into every run output directory (and logs a one-line summary at startup; standalone scripts can call `nablapo.core.provenance.collect()`). Quote that tuple in every benchmark table here in git — not in harness-private memory.

Related layer docs:
- JAX / XLA / Optax / multi-GPU learner (this file): `NablaPO/PERFORMANCE.md`
- Engine CUDA / FFI / `DK_*` / profiler usage: `NablaEngine/PERFORMANCE.md`
- Task E2E baselines & physics presets: `SuperPlay/PERFORMANCE.md`

---

## Recommended Runtime Settings (GH200)

```bash
export XLA_FLAGS="--xla_gpu_enable_command_buffer=+WHILE,+CUSTOM_CALL --xla_gpu_command_buffer_scheduling_mode=CONCURRENT --xla_gpu_graph_min_graph_size=1"
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export NABLAPO_HOST_AHEAD=1
```

Key learner knobs:
- `learner.optim.muon_precision`: default `"tf32"` (runs TF32 Newton-Schulz on Tensor Cores). `"bf16"` runs real `BF16_BF16_F32` (slightly faster, changes digits; legacy `"bfloat16"` also mapped to TF32 in JAX).
- `learner.window.remat`: measure it. `false` is fine for Play2Perfect with one hand; the G1 with two hands took 1,009 instead of 391 ms/update with `false`, at only 26 GB (older learner copy, 28 Dec 2026; reason not looked into). When `true`, ensure any step outputs read by reward gradients (e.g. contact table in `NablaEngine m39+`) are named for `remat_policy` so the forward does not run twice.
- `learner.window.unroll`: **keep at `1`** when `CONCURRENT` command buffers are enabled. `unroll=2 + CONCURRENT` deadlocks (GPU sits at 0% right after `compiled the update`) on both JAX `0.12.0.1` and `0.12.2` (3/3 from-scratch runs hung within 17 s on `m33`), and dropping `CONCURRENT` costs `+8 ms/update`.

---

## What Landed on `main` (25 Dec 2026)

Six bit-identical changes landed in `cc5bc9b` (`NablaPO`) + `df282a2` (`SuperPlay`), followed by `muon_precision="tf32"`/`"bf16"`, native `jax.pmap` multi-GPU, and CPU safety guards (`jax_transfer_guard_device_to_host`, `jax_debug_key_reuse`, max trace count for `critic.fit`).

Measured on GH200 (JAX `0.12.0.1`, P2P tools, `ms/update`, bit-identical logs and 184/184 checkpoint arrays):

| Case | Before | After | Change |
|---|---:|---:|---:|
| 1× GH200, 1,024 worlds (trained policy) | 113.0 | 96.6 | -14.5% |
| 1× GH200, 2,048 worlds | 154.3 | 137.6 | -10.8% |
| 1× GH200, 4,096 worlds | 276.7 | 256.2 | -7.4% |
| 1× GH200, G1 two hands (1,024 worlds) | 473.8 | 438.8 | -7.4% |
| 4× GH200, 4×1,024 worlds | 145.3 | 105.7 | -27.2% |
| 4× GH200, 4×2,048 worlds | 187.5 | 146.8 | -21.7% |
| 4× GH200, G1 two hands (4×1,024 worlds) | 515.7 | 445.8 | -13.6% |

Breakdown of the six changes:
1. **Concurrent CUDA graphs (`CONCURRENT`):** ~9 ms/update on 1 GPU.
2. **`jax.lax.optimization_barrier` before small scalar reductions:** ~5 ms (1k) / ~6 ms (2k).
3. **Save `late_draws` and `curriculum` for backward:** ~2 ms (1 GPU) / ~12 ms (4 GPUs).
4. **Static logging flag in `j_post` (`core/trainer.py`):** 1–2 ms (eliminates host sync on non-log updates).
5. **Single batched host copy for log row (`to_host` in `core/tree.py`):** 0.6 ms (1 GPU) / ~14 ms (4 GPUs).
6. **Two packed arrays per step across GPUs (`_gpu_max`, `_gpu_sum`):** ~13 ms on 4 GPUs.

---

G1 with two hands on `main` with `learner.critic.multi_head` (28 Dec 2026, 1× GH200, 1,024 worlds, engine `feat/surface-pairs` plus the changes of m39, `remat=true`; the same trained policies go on, mean ms/update over the same 110 updates):

| Hands | Older copy (FP32 Muon, before `cc5bc9b`) | `main` | Change |
|---|---:|---:|---:|
| Dex5-S | 388 | 356 | -8% |
| Sharpa W01 | 387 | 348 | -10% |
| Sharpa W02 | 333 | 303 | -9% |
| Dex5-1 | 330 | 300 | -9% |

About 20 of the 30 ms are Muon in TF32 (Dex5-S from scratch: 389, `main` with `muon_precision="fp32"` 379, with `"tf32"` 359).

---

## Traps & Measurement Rules

- **Do not use `update_s` from `log.jsonl` for timing:** JAX returns asynchronously before GPU work finishes, while logging updates wait for queued updates (can read 2× too high). Always divide `wall_s` deltas between log rows by the update delta.
- **Bitwise verification requires fixed matmul autotuning:** use `--xla_gpu_autotune_level=0` (slow, for bit checks only) or share a single `JAX_COMPILATION_CACHE_DIR` across arms; otherwise XLA picks cuBLAS kernels by timing and last bits differ.
- **Small reductions fuse per-world work onto 1 SM block:** wrap inputs in `jax.lax.optimization_barrier` before reducing across worlds.
- **Multi-GPU (`pmap`) graph splits:** passing several scalars to an all-reduce hits NCCL and breaks CUDA graph capture on every step; pack scalars into one array so XLA uses its in-graph reduction. Avoid `a[0]` on sharded arrays (triggers an all-gather per value); use `addressable_data(0)`.
- **Never keep long-lived out-of-tree forks:** the G1 with two hands trained on an older copy because `main` had no `learner.critic.multi_head`, and so missed TF32 Muon and the changes of `cc5bc9b` (30–38 ms/update). Merge task extensions opt-in onto `NablaPO main`.
- **CUDA-graph hang recovery:** if a run hangs at 0% GPU right after `compiled the update`, drop `--xla_gpu_command_buffer_scheduling_mode=CONCURRENT` first (or scope it via per-function AOT compile options).

---

## Tried Without Success

GH200, P2P tools, 1,024 worlds (JAX `0.12.0.1` on top of `CONCURRENT` = `106.6 ms`, unless noted):

| Idea | ms/update | Same digits? |
|---|---:|---|
| Input buffer donation | 106.3 | yes |
| Compiler effort `-O3` | 106.1 | yes |
| XLA's own rematerialization off | 106.3 | yes |
| Double-buffered loops | 107.4 | yes |
| Single-kernel RNG | 132.0 | yes |
| `prevent_cse=False` (merge recomputed code) | 104.9 | no |
| Saving matrix products | 105.9 | no |
| Static slices for joint indices | 106.7 | no |
| Fusing kernels of equal shape | 110.0 | no |
| Small sums written out by hand | 110.1 | no |
| `jax_remat3` | 138.1 | no |
| Critic fit on a second stream via `jax.executor` (JAX `0.12.2`, vs `96.2`) | 98.8 | no |
| Dropping linear bias before LayerNorm (JAX `0.12.2`, vs `91.4`) | no gain | no |
| Closed-form gradient of a hidden layer (bias, `ln1p`, SiLU) as one `custom_vjp`; also with a barrier so that both passes compute the cotangent themselves (one policy step of the G1, compiled only) | not timed: XLA reads 1,389 and 1,390 MB instead of 1,088 and writes 433 and 837 instead of 434 | no |
| 4 GPUs: latency-hiding scheduler (vs `105.9`) | 105.0 | yes |
| 4 GPUs: no curriculum exchange (vs `105.9`) | 105.0 | no |
| G1 with two hands: `--xla_gpu_enable_triton_gemm=false` (XLA splits Muon's 512 × 512 products into 4 partial sums and adds them in a kernel of their own) | ±0: 1.3% slower on Dex5-S, 0.1% slower on Sharpa W02 | changes |
| `--xla_gpu_enable_split_k_autotuning=false` for the same | refused by this XLA (`Unknown flag`), although the name is in the library | — |
| 4 GPUs: NCCL inside CUDA graphs | fails | — |

---

## Open Leads

| Lead | Expected saving | Digits | Notes |
|---|---:|---|---|
| Upgrade to **JAX 0.12.2** and plan **CUDA 13** wheel migration | -27 ms at 4,096w (`256.2 → 229.1`); -0.4 ms at 1,024w | may change | `0.12.2` is the **last** JAX release whose CUDA 12 wheels run on GH200; next JAX releases require CUDA 13 + NablaEngine rebuild |
| True `bf16` Muon (`learner.optim.muon_precision="bf16"`) | ~0.7 ms (P2P), larger on bigger nets | change | Needs seed-matched learning check before changing `"tf32"` default |
| `perf/mirror-one-pass` (branch, tested, not merged): `learner.targets.mirror_loss` applies the policy once to the rows and their mirror images instead of twice; XLA joined and split the two passes at every layer | 1.7 ms (Dex5-S) and 1.9 ms (Sharpa W02) of 354 and 302 ms per update on the G1 with two hands, 1,024w; policy and critic fits 2 to 3 ms shorter in the trace | change (other order of sums; 1e-7 after 3 steps of a small test) | Same formula; faster in all four pairs measured |
| Replace `jax.pmap` with `jax.shard_map` in `core/trainer.py` | ~0 ms | same | Compile-time sharding checks, multi-node path, gradient accumulation without extra collectives |
| Fused LayerNorm backward kernel (Pallas / CuTe DSL) | ~2 ms est. (of ~6 ms norm grad sums) | change | GPU-specific maintenance; only if policy/critic fit dominates |
| Move step obs/reward/goal into CUDA (`jax.executor` in JAX `0.12.2+`) | ~6 ms est. (of ~13 ms P2P rollout+bwd XLA) | change | Wait until task rewards settle |
| Multi-update compiled loop (PureJaxRL style) | ≤1.7 ms | same | Ceiling is between-program idle; loses flexible logging/checkpointing — leave off |
