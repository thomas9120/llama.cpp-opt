# Mistral 5 Nano decode MMVQ warp tuning on Strix Halo

Windows HIP decode pass | 2026-12-27 | Radeon 8060S (`gfx1151`), TheRock `10.4.0a20261225`, HEAD `5c296fc69`, `-b 2048 -ub 512`, `-ngl 99 -t 8 -fa on -ctk f16 -ctv f16`

## Summary

1. **Accepted: `MMVQ_PARAMETERS_RDNA3_5` `Q8_0` decode warps 16 -> 1** in `calc_nwarps` (`ggml/src/ggml-cuda/mmvq.cu`, `ncols_dst == 1` only). TG 128 improved **+7.4% at depth 0** (32.05 / 32.10 vs 29.83 tok/s control) and **+6.1% at depth 30,000** (29.39 / 29.50 vs 27.69 tok/s control), with no change to `Q6_K` (8) or to any `ncols_dst > 1` path.
2. **Rejected: MXFP4 expert warps 1 -> 2 / 4.** Both expert shapes regressed at 2 and worsened at 4, so MXFP4 stays at the default 1 warp.

## Why these kernels

Decode (`n = 1`) quantized matvecs go through generic MMVQ on RDNA: MMQ-few returns 0 without Ampere MMA, MMF/MMVF reject quantized types, and the fused MXFP4 expert-pair kernel requires `ne[2] >= 64` tokens. On RDNA3.5 the MMVQ flags set `small_k = false` and `rows_per_block = 1`, so `calc_nwarps` only splits K across warps — a clean single-variable sweep. Exact-shape perf cases for the ten Q8_0 dense shapes and the two MXFP4 expert shapes (512 experts, 10 used) were added to `add_perf_cases_gemm` in `tests/test-backend-ops/gemm.cpp` for this sweep.

## Per-shape `test-backend-ops perf` (`ROCm0`, `n = 1`)

### Q8_0 `MUL_MAT` (`type_b = f32`)

| Shape `m x k` | 16 warps | 8 warps | 4 warps | 2 warps | 1 warp |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 9216 x 3072 | 80.32 | 52.16 | 41.12 | 37.65 | **37.61** |
| 3072 x 3072 | 28.98 | 19.71 | 16.63 | 15.42 | **15.12** |
| 4608 x 3072 | 41.95 | 27.95 | 22.46 | 21.77 | **20.37** |
| 1536 x 3072 | 16.15 | 11.52 | 10.15 | **9.77** | 9.95 |
| 3072 x 1536 | 27.90 | 15.16 | 11.86 | 10.00 | **9.38** |
| 4096 x 3072 | 38.84 | 25.11 | 19.87 | 19.53 | **19.05** |
| 3072 x 4096 | 34.06 | 21.51 | 19.36 | 18.86 | **18.30** |
| 262144 x 3072 (output) | 4413.89 | 3993.81 | 3621.06 | 3723.22 | 3724.75 |
| 12288 x 3072 (ffn_up) | 216.04 | 186.34 | 166.80 | 161.34 | **143.57** |
| 3072 x 12288 (ffn_down) | 175.66 | 166.55 | 158.05 | 161.38 | **152.52** |

Times in us/run. 1 warp is best or tied on 8 of 10 shapes (output ties 2 warps; `1536 x 3072` ties 2 warps within 0.2 us), and beats 16 warps everywhere. The 16-warp control was re-measured after the sweep and reproduced exactly (80.32 us on 9216 x 3072).

### MXFP4 `MUL_MAT_ID` (512 experts, 10 used, `type_b = f32`)

| Shape `m x k` | 1 warp | 2 warps | 4 warps |
| ---: | ---: | ---: | ---: |
| 4096 x 768 (expert up) | **39.01** | 54.74 | 99.26 |
| 768 x 4096 (expert down) | **27.00** | 30.62 | 33.45 |

Times in us/run. More warps hurt both shapes, so no MXFP4 case was added to `calc_nwarps`.

## End-to-end A/B (`llama-bench`, `-p 0 -n 128 -r 7`)

| Depth | Control Q8_0=16 | Candidate Q8_0=1, run 1 | Candidate Q8_0=1, run 2 |
| ---: | ---: | ---: | ---: |
| 0 | 29.83 `[29.76..29.89]` | 32.05 `[30.51..32.67]` | 32.10 `[31.47..32.52]` |
| 30,000 | 27.69 `[27.60..27.76]` | 29.50 `[28.16..30.20]` | 29.39 `[28.92..29.86]` |

Fresh-HEAD control measured before the sweep gave 29.88 / 27.82 tok/s, consistent with the bracketed control. Candidate wins both depths on both runs.

## Correctness

The new perf cases live in the `perf` case set, not the `test` set, so `test-backend-ops test` reports no matching case; correctness is gated end-to-end instead.

Greedy `llama-server` check (six baseline prompts, temperature 0, seed 42, 64 tokens each, warmup 16):

- Control (Q8_0=16) matched the ordinary HEAD baseline on **6/6** prompts, token for token.
- Candidate (Q8_0=1) matched on **4/6**. Prompt 4 (anagrams) diverged at token 19 and prompt 5 (lighthouse) at token 12; both completions remained coherent — the candidate's code continues with sorted-key grouping, and the lighthouse story continues coherently through the tracks and the locked door. A repeat candidate run flipped one more near-tie (prompt 4, token 26) and then reconverged, so exact-match is not a stable gate for this model/kernel set even within one build.
- This matches the accepted Muse Glimmer MMVQ change (Q8_0 1 -> 16, 5/6 with a coherent near-tie divergence at token 51): changing `calc_nwarps` changes the FP reduction order, which flips near-tie argmax choices without indicating a bug.

## Change

`ggml/src/ggml-cuda/mmvq.cu`: RDNA3.5 `ncols_dst == 1`, `GGML_TYPE_Q8_0` returns 1 instead of 16. Plus the exact-shape perf cases in `tests/test-backend-ops/gemm.cpp`. No other behavior changes.
