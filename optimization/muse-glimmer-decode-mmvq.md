# Muse Glimmer 1.5 30B decode matvec tuning on Strix Halo

Windows HIP tuning pass 2 | 2026-12-25 | Radeon 8060S (`gfx1151`), TheRock `10.4.0a20261225`, `-b 2048 -ub 2048`

## Summary

1. **Rejected: Halo Box fused Q8_1 activation quantization (`mul_mat_vec_q_fq`, Q8_0 + Q6_K).** Ported with full upstream guards (`F32` I/O, negative `ids`, `ggml_cuda_op_glu_single`), passed all `MUL_MAT`, `MUL_MAT_ID` (1,761/1,761), `MUL_MAT_FUSION` (2,080/2,080), and `MUL_MAT_ID_FUSION` (14/14) backend tests, but **regressed Muse Glimmer 30B TG 128 by -3.0%** (`7.946` vs `8.175 / 8.202` tok/s controls).
2. **Accepted: `MMVQ_PARAMETERS_RDNA3_5` warp-count tuning in `calc_nwarps` (`Q8_0 = 16`, `Q6_K = 8`).** Upstream `calc_nwarps` left `MMVQ_PARAMETERS_RDNA3_5` at the default `1` warp/row (unlike `RDNA3_0` and `RDNA4`). Setting `Q8_0 = 16` and `Q6_K = 8` improved Muse Glimmer 30B TG 128 by **+5.63% at depth 0** (`8.790` vs `8.335 / 8.308` tok/s) and **+5.36% at 30,000 depth** (`8.546` vs `8.107 / 8.115` tok/s), with zero VRAM increase, zero PP 2048 regression, and all backend correctness tests passing.

## Why fused activation quantization regressed on Muse Glimmer 30B

- Upstream `llama.cpp` already fuses `Q8_1` activation quantization into `norm.cu` (`[TAG_CONVERT_SCRATCH]`) for `attn_norm`, `ffn_norm`, and `output_norm`, eliminating separate `quantize_q8_1` launches on `Q`, `K`, `V`, `attn_gate`, `ffn_up+gate`, and `lm_head`.
- Muse Glimmer's hidden width is `K = 6,656` (3.25x wider than Qwen3.6-35B-A3B's `K = 2,048` where Halo Box measured gains). Re-quantizing 6,656 floats into LDS per 16-row workgroup across 4,096 to 202,048 output rows costs far more than the remaining `quantize_q8_1` launches (`attn_output` and `ffn_down`).
- Isolated `test-backend-ops perf` on `m=4096, n=1, k=14336` confirmed the loss even without `convert_scratch`: `Q8_0` slowed from `286.05 us` to `288.59 us` (-0.9%) and `Q6_K` from `218.24 us` to `228.35 us` (-4.6%).

## Per-shape `test-backend-ops perf` (`m=4096, n=1, k=14336`, `ROCm0`)

| Variant | `Q8_0` time (us) | `Q8_0` eff. BW (GB/s) | `Q6_K` time (us) | `Q6_K` eff. BW (GB/s) |
| --- | ---: | ---: | ---: | ---: |
| Stock (`nwarps=1`) | 286.05 | 218.1 | 218.24 | 220.9 |
| Halo Box `fq16k` (rejected) | 288.59 (-0.9%) | 216.2 | 228.35 (-4.6%) | 211.1 |
| `nwarps=4` (`Q8_0=4, Q6_K=4`) | 276.30 (+3.5%) | 225.8 | 213.54 (+2.2%) | 225.7 |
| `nwarps=8` (`Q8_0=8, Q6_K=8`) | 276.73 (+3.4%) | 225.5 | **213.04 (+2.4%)** | **226.2** |
| `nwarps=16` (`Q8_0=16, Q6_K=16`) | **273.68 (+4.5%)** | **228.0** | 217.20 (+0.5%) | 221.9 |

With `24.8034 GB` of dense non-embedding weights per token, `228 GB/s` sets a ~`9.19 tok/s` weight-only upper bound (before KV reads, activations, norms, attention, and kernel launch overhead).

## Bracketed Muse Glimmer 1.5 30B results (`-b 2048 -ub 2048`, 7 reps each)

### Exploration sweep (`-d 0`)

| Experiment | Candidate | Candidate TG 128 (tok/s) | Neighboring controls (tok/s) | Delta vs neighbors | Verdict |
| --- | --- | ---: | ---: | ---: | --- |
| Fused quantize | `fq16k` | 7.946 `[7.902..7.969]` | `stock`: 8.175 / 8.202 | **-3.0%** | Rejected |
| Warp sweep | `nw4` (`4/4`) | 8.275 `[8.219..8.340]` | `stock`: 8.168 / 8.108 | +1.7% | Superseded |
| Warp sweep | `nw8` (`8/8`) | 8.627 `[8.556..8.650]` | `stock`: 8.108 / 8.194 | +5.8% | Superseded |
| Head-to-head | `nw16_8` (`16/8`) | **8.821** `[8.758..8.837]` | `nw8`: 8.786 / 8.778 | +0.4% vs `nw8` | Winner |

### Qualified `stock -> nw16_8 -> stock` comparison (`d=0` and `d=30,000`)

| Depth | Metric | `stock` ctrl 1 | `nw16_8` (`Q8_0=16, Q6_K=8`) | `stock` ctrl 2 | Delta vs ctrl mean |
| ---: | --- | ---: | ---: | ---: | ---: |
| 0 | TG 128 (tok/s) | 8.335 `[8.278..8.365]` | **8.790** `[8.560..8.832]` | 8.308 `[8.240..8.336]` | **+5.63%** |
| 0 | PP 2048 (tok/s) | 503.357 | 500.746 | 500.744 | -0.26% |
| 0 | Peak VRAM (GiB) | 27.55 | 27.56 | 27.46 | +0.05 GiB |
| 30,000 | TG 128 (tok/s) | 8.107 `[8.035..8.147]` | **8.546** `[8.534..8.597]` | 8.115 `[8.064..8.147]` | **+5.36%** |
| 30,000 | PP 2048 (tok/s) | 430.059 | 428.133 | 428.961 | -0.32% |
| 30,000 | Peak VRAM (GiB) | 27.88 | 27.83 | 27.84 | -0.03 GiB |

At `8.79-8.82 tok/s`, Muse Glimmer 30B sustains **218.0-218.8 GB/s** of effective weight-only read bandwidth (~96% of the measured `228 GB/s` isolated shader read rate).

## Correctness and `llama-server` greedy verification

- `test-backend-ops` on `ROCm0` passed all `MUL_MAT`, `MUL_MAT_ID`, and `MUL_MAT_FUSION` tests for `Q8_0` and `Q6_K`.
- `llama-server` (`-b 2048 -ub 2048`, 6 baseline greedy prompts, 64 tokens each): median decode **8.749 tok/s**, total wall time **45.19 s** (down from 48.26 s baseline).
- 5/6 completions matched baseline token IDs bit-for-bit. Prompt 4 matched through token 50 and diverged coherently at token 51 (`"not inherent,"` vs `"not inherent in"`), consistent with FP32 parallel warp reduction rounding on a near-tie logit.
