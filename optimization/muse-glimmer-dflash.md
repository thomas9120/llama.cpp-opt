# Muse Glimmer 1.5 30B DFlash2 speculative decoding on Strix Halo

Windows HIP tuning pass 3 | 2026-12-26 | Radeon 8060S (`gfx1151`), TheRock `10.4.0a20261225`, `-b 2048 -ub 2048`

## Summary

1. **Prompt 4 greedy divergence diagnosed (no DFlash bug).** Top-5 logit inspection showed razor-thin top-2 margins at the exact divergence tokens (`tok[20]`: `' fall'` `-1.3288` vs `' right'` `-1.4072`, 0.078 nat gap; `tok[21]`: `' less'` `-1.5567` vs `' further'` `-1.6030`, 0.046 nat gap). Different accumulation paths (`M=1` MMVQ vs `M=k` MMQ/WMMA) can flip a ~0.05 nat tie. On the `nw16_8` build, DFlash cap 7 matched ordinary generation on prompt 4.
2. **DFlash2 full block size (`--spec-draft-n-max 15`) with confidence early-stopping (`--spec-draft-p-min 0.35` to `0.50`) outperforms `n_max=7` across short and 16K contexts.**
   - 64-token 6-prompt panel: wall time dropped from **44.92 s** (ordinary) and **20.07 s** (`cap 7`) to **18.16 s** (`cap 15, p_min 0.50`, **2.47x** vs tuned ordinary, up to **91.8 tok/s** on Python merge and **74.4 tok/s** on C binary search).
   - 128-token 6-prompt panel (723 identical total tokens): aggregate throughput rose from **8.84 tok/s** (ordinary) and **20.50 tok/s** (`cap 7`) to **22.69 tok/s** (`cap 15, p_min 0.35`, **2.57x**, median **27.25 tok/s**, code median **65.53 tok/s**).
   - 16,384-token 3-needle retrieval: all 3 needles found exactly (**3/3**) across all modes; generation rose from **8.60 tok/s** (ordinary) and **28.88 tok/s** (`cap 7`) to **37.46 tok/s** (`cap 15, p_min 0.50`, **4.36x**, 74.8% acceptance), with prompt processing at 458.5 vs 467.4 tok/s (-1.9%) and peak dedicated VRAM at **30.82 GiB** (+4.05 GiB vs ordinary).
3. **Accepted kernel change: multi-column `MMVQ_PARAMETERS_RDNA3_5` tuning in [mmvq.cu](../ggml/src/ggml-cuda/mmvq.cu).**
   - Extended `Q8_0` MMVQ on `RDNA3_5` from `ne11 <= 6` to `ne11 <= 8` (`MMVQ_MAX_BATCH_SIZE`), and tuned `calc_nwarps` for `ncols_dst = 2..8`: `Q8_0` uses `8` warps (`n=2..5`) and `4` warps (`n=6..8`); `Q6_K` uses `4` warps (`n=2..5`). `Q4_K` stayed at `1` warp (`nwarps=8` regressed `Q4_K` `n=1` by -7.2%).
   - Cut `M=8` target verify latency (`llama-bench -p 8`) from **144.5 ms** to **137.4 ms (+5.2%)**, and sped up isolated `4096 x 14336` `Q8_0` by **+4.1% to +8.7%** (`n=2..8`) and `Q6_K` by **+2.8% to +3.9%** (`n=2..5`).
   - Passed all `test-backend-ops` `MUL_MAT`, `MUL_MAT_ID`, and `MUL_MAT_FUSION` tests for `Q8_0` and `Q6_K`.
4. **Rejected kernel change: shape-keyed HIP graph caching (`ggml_cuda_graph_get_key`).** Tested bracketed on both `cap 15, p_min 0.50` (`18.09 s` vs `18.09 / 18.06 s`, -0.08%) and `cap 15, p_min 0.0` (`18.50 s` vs `18.47 / 18.50 s`, -0.08%), 6/6 exact. Reverted cleanly.

## Target verify vs draft round breakdown

| Verify batch `M` (`n_max`) | Target verify (`base`, ms) | Target verify (`mnw_opt`, ms) | DFlash total round (`base`, ms) | Est. draft + overhead (ms) |
| --- | ---: | ---: | ---: | ---: |
| `M = 4` (`n_max = 3`) | 121.7 | **121.0** (+0.6%) | 146.7 | 25.0 |
| `M = 6` (`n_max = 5`) | 135.3 | **134.2** (+0.8%) | 162.4 | 27.1 |
| `M = 8` (`n_max = 7`) | 144.5 | **137.4** (**+5.2%**) | 173.1 | 28.6 |
| `M = 12` (`n_max = 11`) | 140.4 | 140.5 | 180.0 | 39.6 |
| `M = 16` (`n_max = 15`) | 141.1 | 141.3 | 186.8 | 45.7 |

## Isolated multi-column `test-backend-ops perf` (`m=4096, k=14336`, `ROCm0`)

| Type | `n` | Before (`base`, us) | `mnw_opt` (us) | Speedup |
| --- | ---: | ---: | ---: | ---: |
| `Q8_0` | 1 | 273.03 (`nw=16`) | 267.14 (`nw=16`) | - |
| `Q8_0` | 2 | 292.12 (`nw=1`) | **270.90** (`nw=8`) | **+7.8%** |
| `Q8_0` | 3 | 287.02 (`nw=1`) | **272.00** (`nw=8`) | **+5.5%** |
| `Q8_0` | 4 | 287.45 (`nw=1`) | **273.68** (`nw=8`) | **+5.0%** |
| `Q8_0` | 5 | 290.44 (`nw=1`) | **276.21** (`nw=8`) | **+5.1%** |
| `Q8_0` | 8 | 311.75 (MMQ) | **286.67** (MMVQ `nw=4`) | **+8.7%** |
| `Q6_K` | 2 | 220.24 (`nw=1`) | **211.93** (`nw=4`) | **+3.9%** |
| `Q6_K` | 3 | 221.22 (`nw=1`) | **214.46** (`nw=4`) | **+3.2%** |
| `Q6_K` | 4 | 226.15 (`nw=1`) | **217.00** (`nw=4`) | **+4.2%** |
| `Q6_K` | 5 | 235.03 (`nw=1`) | **227.27** (`nw=4`) | **+3.4%** |

## DFlash2 sweeps (`-b 2048 -ub 2048`, `-c 32768`, `-np 1`)

### 64-token 6-prompt sweep (before `mnw_opt`)

| Mode | Wall (s) | Median tok/s | Code median | Prose median | Draft accepted | Peak VRAM (GiB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Ordinary (`ctrl1` / `ctrl2`) | 44.92 / 44.95 | 8.80 / 8.81 | 8.80 | 8.80 | - | 26.29 |
| `cap 3, p_min 0.00` | 21.77 | 20.43 | 26.43 | 15.47 | 240/405 (59.3%) | 30.28 |
| `cap 5, p_min 0.00` | 20.94 | 22.47 | 36.20 | 15.93 | 257/583 (44.1%) | 30.28 |
| `cap 7, p_min 0.00` (a / b) | 20.07 / 20.13 | 23.89 / 23.74 | 46.77 / 46.20 | 15.29 / 15.26 | 268/733 (36.6%) | 30.28 |
| `cap 11, p_min 0.00` | 18.51 | 28.11 | 63.55 | 16.70 | 276/1012 (27.3%) | 30.27 |
| `cap 15, p_min 0.00` | 18.56 | 26.96 | 74.29 | 15.83 | 278/1333 (20.9%) | 30.28 |
| `cap 15, p_min 0.25` | 18.80 | 27.48 | 74.38 | 13.11 | 274/1028 (26.7%) | 30.27 |
| **`cap 15, p_min 0.50`** | **18.16** | 26.22 | 74.15 | 15.84 | 269/388 (69.3%) | 30.27 |

### 128-token 6-prompt qualification (`mnw_opt`, 723 tokens except `cap 11` which hit EOS early at 658 tokens)

| Mode | Total tokens | Aggregate tok/s | Median tok/s | Code median | Prose median | Draft accepted |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Ordinary | 723 | 8.84 | 8.77 | 8.81 | 8.75 | - |
| `cap 7, p_min 0.00` | 723 | 20.50 | 24.27 | 39.74 | 13.56 | 498/1496 (33.3%) |
| `cap 11, p_min 0.00` | 658 | 21.18 | 22.49 | 50.94 | 14.71 | 463/2011 (23.0%) |
| `cap 15, p_min 0.00` | 723 | 22.45 | 26.48 | 63.21 | 14.73 | 523/2797 (18.7%) |
| **`cap 15, p_min 0.35`** | **723** | **22.69** | 27.25 | **65.53** | 14.58 | 513/1361 (37.7%) |
| `cap 15, p_min 0.50` | 723 | 21.69 | 25.81 | 61.38 | 13.33 | 495/846 (58.5%) |
| `cap 15, p_min 0.65` | 723 | 22.31 | **29.07** | 47.55 | **15.24** | 493/650 (75.8%) |

### 16,384-token 3-needle retrieval qualification (`mnw_opt`, 128 generated tokens)

| Mode | Prompt processing (tok/s) | Generation (tok/s) | Speedup vs ordinary | Draft accepted | Needles found | Peak VRAM (GiB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Ordinary | 467.4 | 8.60 | 1.00x | - | 3/3 | 26.77 |
| `cap 7, p_min 0.00` | 458.7 | 28.88 | 3.36x | 101/178 (56.7%) | 3/3 | 30.82 |
| `cap 15, p_min 0.00` | 459.9 | 36.03 | 4.19x | 107/291 (36.8%) | 3/3 | 30.82 |
| **`cap 15, p_min 0.50`** | 458.5 | **37.46** | **4.36x** | 107/143 (74.8%) | **3/3** | 30.82 |
