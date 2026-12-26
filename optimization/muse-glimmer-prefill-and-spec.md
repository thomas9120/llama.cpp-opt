# Muse Glimmer 1.5 30B Prefill, Speculative Verify, and UMA Ring Evaluation

Strix Halo Windows HIP optimization passes 4-5 and architecture evaluations | 2026-12-26 | Final qualified commit `f79639ed1`

## Setup

- Hardware: Ryzen AI Max+ 395, Radeon 8060S (`gfx1151`, 40 CUs, RDNA3.5), 128 GB unified memory (96 GB VRAM), Windows 11 Pro 26300, AMD driver `32.0.32031.5009`, Balanced power plan on AC.
- Toolchain: TheRock `10.4.0a20261225`, Clang 24, Release, OpenSSL 3.5.10 LTS, HIP graphs on, VMM off, Vulkan off. Staged DLLs loaded from `build-hip/bin` with global ROCm/HIP paths stripped.
- Model: `Muse-Glimmer-1.5-30B-UD-Q6_K_XL.gguf` (56.74% `Q8_0`, 42.95% `Q6_K`, 0.29% `Q5_K`, 0% `Q4_K`), plus `dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf` (`block_size=16`, 5 `Q4_K` layers + `BF16` dynamic conv/selector, shared `Q6_K` `output.weight`).
- All candidates were tested one change at a time with bracketed controls (`ctrl1 -> cand -> ctrl2`) and verified with `test-backend-ops` and 16K 3-needle retrieval.

## Pass 4: `Q8_0` hipBLAS Prefill Path Above `n=512` (`03c918d82`)

In `ggml/src/ggml-cuda/mmq.cu`, `ggml_cuda_should_use_mmq` on `RDNA3_5` routed `Q6_K` to `dequant + hipBLAS` FP16 WMMA above `ne11 = 256`, while keeping `Q8_0` (56.74% of Muse's weights) on MMQ at all batch widths.

A probe across `PP 256 / 512 / 1024 / 2048` showed `Q8_0` MMQ still wins at `n <= 512` (`441.75` vs `429.90 tok/s`), while `Q8_0` `hipBLAS` pulls ahead at `n = 1024` (`508.40` vs `484.16 tok/s`, +5.0%) and strongly leads at `n = 2048`. Setting `case GGML_TYPE_Q8_0: return !GGML_CUDA_CC_IS_RDNA3_5(cc) || ne11 <= 512;` delivered a clean bracketed win with zero regression at `n <= 512` and zero VRAM penalty:

| Test (`-b 2048 -ub 2048 -fa 1 -t 8`, 7 reps) | `ctrl1` | `q8_hipblas512` | `ctrl2` | Delta vs controls | Peak VRAM |
| --- | ---: | ---: | ---: | ---: | ---: |
| PP 512 (`d=0`) | 439.28 | 441.38 | 443.00 | +0.05% | 27.76 GiB |
| PP 2048 (`d=0`) | 500.68 | **546.34** | 498.74 | **+9.33%** | 27.76 GiB |
| PP 512 (`d=30,000`) | 370.23 | 372.20 | 368.62 | +0.75% | 28.45 GiB |
| PP 2048 (`d=30,000`) | 427.68 | **466.04** | 428.27 | **+8.89%** | 28.45 GiB |

Verification: `test-backend-ops` passed `2/2` on `MUL_MAT`, `MUL_MAT_ID`, and `MUL_MAT_FUSION` for `q8_0`. On the 16,384-token 3-needle server test, `q8_hipblas512` matched `base` bit-for-bit on all 48 generated tokens (`3/3` needles found) while raising real-world 16K server prefill from `468.25` to `508.40 tok/s` (+8.57%).

## Pass 5: DFlash2 Profiling and `M=6..16` Verify Tuning (`f79639ed1`)

Per-round `GGML_CUDA_GRAPH_DEBUG=1` tracing and per-op HIP event profiling on steady-state DFlash2 (`cap 15, p_min 0.35`, `M=16`) showed:
- Target verify (`M=16`, HIP graph reused): `143.6 ms` (`85.8%` of round)
- DFlash2 `draft()` (`M=16`, `2.86 GB` of draft + shared `output.weight` weights): `19.0-19.6 ms` (`11.5%`, vs `12.5 ms` weight-BW floor at `228 GB/s`)
- Target logits D2H + CPU greedy argmax (`16 x 202,048`): `3.8 ms` (`2.3%`)
- DFlash2 `process()` feature inject: `0.8 ms` (`0.5%`)
- Inside `draft()`: `output.weight` (`Q6_K`, `6656x202048`) took `7.1 ms`, 5 `Q4_K` layers took `9.1 ms`, 10 `BF16` conv projections took `1.74 ms`, and `TOP_K` took only `0.34 ms`.

The largest actionable bottlenecks were inside the target verify pass at speculative widths `M=6..16`:
1. `Q8_0` `J=16` MMQ had `stream_k = false` on `RDNA3_5`, causing all 96 `attn_k/v` (`[6656x256]x16`) projections to launch only 4 workgroups on a 40-CU GPU (`6.90 ms`, `25 GB/s`, more than double `M=8`'s `3.34 ms`). Enabling `stream_k = true` for `Q8_0` `J=16` in `ggml/src/ggml-cuda/mmq-config-rdna3-5.cuh` and adding `GGML_CUDA_CC_IS_RDNA3_5(cc)` to `multi_block_cu` in `ggml/src/ggml-cuda/mmq.cuh` kept large matrices on zero-overhead regular tiling while splitting narrow-row matrices across all 40 CUs.
2. `Q6_K` `mmq_few_wmma` (`half=true`) at `M=6..8` trailed our tuned `Q6_K` `MMVQ` (`nwarps=4`) by up to `5.9 ms` (`+4.6%`), while `mmq_few_wmma` (`half=false`) beat `MMQ` by `+5.0%` to `+5.7%` at `M=12..16`. Updating `mmq_few_wmma_ncols_range(GGML_TYPE_Q6_K)` on `RDNA3_5` in `ggml/src/ggml-cuda/mmq-few.cu` from `(6, 16)` to `(9, 16)` combined the best kernel across every verify width.

Bracketed `llama-bench` (`base2 -> spec_opt -> base2`, 7 reps):

| Verify width (`-p M -n 0`) | `ctrl1` | `spec_opt` | `ctrl2` | Delta vs controls | Latency saved |
| --- | ---: | ---: | ---: | ---: | ---: |
| `M=6` | 133.63 ms (44.90 t/s) | **125.59 ms (47.77 t/s)** | 134.68 ms (44.55 t/s) | **+6.81%** | **-8.56 ms** |
| `M=7` | 134.52 ms (52.04 t/s) | **129.06 ms (54.24 t/s)** | 135.45 ms (51.68 t/s) | **+4.59%** | **-5.93 ms** |
| `M=8` | 137.41 ms (58.22 t/s) | **133.27 ms (60.03 t/s)** | 140.62 ms (56.89 t/s) | **+4.30%** | **-5.74 ms** |
| `M=12` | 140.26 ms (85.56 t/s) | **139.63 ms (85.94 t/s)** | 143.19 ms (83.80 t/s) | **+1.49%** | **-2.09 ms** |
| `M=16` | 140.98 ms (113.49 t/s) | **139.89 ms (114.38 t/s)** | 143.08 ms (111.83 t/s) | **+1.53%** | **-2.14 ms** |

End-to-end bracketed 6-prompt DFlash2 server panel (`cap 15, p_min 0.35`, 128 tok/prompt): `22.84 tok/s` (`31.66 s` wall) vs controls `22.51 / 22.52 tok/s` (`32.12 / 32.11 s`, **+1.43%**), with code prompt 3 rising from `69.28` to `81.43 tok/s`. `test-backend-ops` passed `2/2` on `MUL_MAT`, `MUL_MAT_ID`, and `MUL_MAT_FUSION` for `q8_0`, `q6_K`, and `q4_K`.

## Rejected and Deferred Experiments

1. **Rejected - `Q6_K` MMQ across all batch widths on `RDNA3_5`**: Despite winning +49.2% on isolated `test-backend-ops` (`4096x14336 n=512`), full-model bracketed `llama-bench` regressed `-15.27%` on `PP 512` (`374.16` vs `443.06/440.12`), `-25.95%` on `PP 2048` (`371.02` vs `502.97/499.07`), `-15.01%` on `PP 512 d=30K`, and `-22.97%` on `PP 2048 d=30K`. Reverted.
2. **Rejected - `F32` output/accumulator for `F16` hipBLAS on `RDNA3_5`** (`ggml_cuda_cublas_preferred_type` in `mm.cu`): Stalled in rocBLAS/Tensile (>150s vs ~35s for `F16 -> F16 + cast`). Reverted.
3. **Deferred - Rulith sliding-window Flash Attention bounds (`glim_mask_bounds`)**: Muse's default compact ISWA cache (`llama-kv-cache-iswa.cpp`) already sizes the 39 SWA layers to a 4,096-cell ring (`GGML_PAD(2048 + 2048, 256)`). At `PP 2048 d=30,000`, the total depth delta vs `d=0` is `0.645 s`, ~77% of which is the 13 full-attention layers (`32K` KV), leaving ~2.3% max theoretical ceiling on masked SWA cells. Moreover, wrapped SWA ring buffers split valid keys across `[0..a]` and `[b..4096]`, collapsing a contiguous `[KV_min, KV_max]` bound to `[0, 4096]`.
4. **Deferred - Halo Box 18-file UMA input ring + `GGML_CUDA_INTEGRATED`**: Our newer upstream base already includes `#30685` (`fast_async_host_input`, commit `62d6c8cb3`), which batches all host input uploads per split into one `hipStreamSynchronize` rather than syncing per input. Direct instrumentation of `ggml_backend_sched_compute_splits` measured total batched host-input copy + sync overhead of:
   - `PP 2048 (d=0)`: `2.74 ms` / `3,750 ms` (`0.07%` ceiling)
   - `PP 2048 (d=30,000)`: `~7.8 ms` copy / `4,394 ms` (`0.18%` ceiling)
   - `TG 128 (d=0)`: `0.45 ms` / `113.8 ms` (`0.39%` ceiling)
   - `DFlash2 (M=16)`: `~2.1 ms` across 3 splits / `167 ms` (`1.25%` ceiling)
   Deferring until upstream lands `#27311` cleanly on top of `#34202` (draft compute-buffer sharing) and `#34398` (in-place scheduler growth) avoids a 94 KB scheduler fork for `<1.25%` ceiling.

## Final Qualified Results (`f79639ed1`)

All five default targets rebuilt cleanly from commit `f79639ed1`; `MUL_MAT`, `MUL_MAT_ID`, and `MUL_MAT_FUSION` passed `2/2` for `q8_0`, `q6_K`, and `q4_K`.

| Benchmark | First baseline (`e12762fe6`, `-ub 512`) | Final qualified (`f79639ed1`, `-ub 2048`) | Gain vs baseline | Peak VRAM |
| --- | ---: | ---: | ---: | ---: |
| `llama-bench` PP 512 (`d=0`) | 447.79 tok/s | 439.14 tok/s (432.6-446.8) | -1.9% (within run band) | 27.99 GiB |
| `llama-bench` PP 2048 (`d=0`) | 433.70 tok/s | **547.51 tok/s** (546.5-548.8) | **+26.2%** | 27.99 GiB |
| `llama-bench` TG 128 (`d=0`) | 8.185 tok/s | **8.692 tok/s** (8.41-8.79) | **+6.2%** | 27.99 GiB |
| `llama-bench` PP 512 (`d=30,000`) | 370.13 tok/s | 370.76 tok/s (360.9-376.6) | +0.2% | 28.51 GiB |
| `llama-bench` PP 2048 (`d=30,000`) | 376.20 tok/s (`-ub 512`) | **467.00 tok/s** (461.4-467.5) | **+24.1%** | 28.51 GiB |
| `llama-bench` TG 128 (`d=30,000`) | 7.988 tok/s | **8.615 tok/s** (8.59-8.64) | **+7.8%** | 28.51 GiB |
| Server 6-prompt 128t panel (ordinary) | 8.15 tok/s | **8.65 tok/s** (83.63 s) | **+6.1%** | 26.81 GiB |
| Server 6-prompt 128t panel (DFlash2 `cap 15, p_min 0.35`) | 8.15 tok/s (ordinary) | **22.91 tok/s** (31.56 s; code up to **81.55 tok/s**) | **2.81x** | 30.85 GiB |
| Server 16K 3-needle prefill (ordinary / DFlash2) | 414.8 tok/s (`-ub 512`) | **507.07 / 499.53 tok/s** | **+22.2% / +20.4%** | 26.81 / 30.86 GiB |
| Server 16K 3-needle gen (DFlash2 `p_min 0.35` / `0.50`) | 8.50 tok/s (ordinary), 3/3 | **37.68 / 38.51 tok/s**, **3/3 needles** (`40/41` acc at `0.50`) | **4.43x / 4.53x** | 30.85 / 30.86 GiB |
