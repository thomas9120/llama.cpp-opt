# Mistral 5 Nano three-stream HC_POST

Phase 1 is the control at `ebce75d69`. Its generic HC_POST gives each thread one destination stream. The three-stream variant gives each thread all three destinations, reusing the layer update and three residual values in registers. It computes the update product first and accumulates the three source products with explicit FMAs in the same order as the generic kernel.

The candidate enables the scalar kernel on RDNA 3.5 HIP for F32, contiguous activations, three streams, static broadcast weights and the transposed mix layout from phase 1. Batches below 128 tokens use the generic kernel so that decode and small batches keep their existing launch configuration.

## Results

Same two UD-Q4_K_XL shards and Windows ROCm setup as [phase 1](mistral-5-nano-hc-results.md). The screening binary accepted a temporary switch for generic, scalar and four-wide vector modes. Throughput runs used HIP graphs and one process at a time.

| PP 2048 variant | Run medians (tokens/s) | Median of run medians (tokens/s) | HC_POST ms/graph |
| --- | --- | ---: | ---: |
| Generic | 1227.73, 1210.75, 1213.91 | 1213.91 | 82.21 |
| Scalar | 1243.31, 1242.05 | 1242.68 | 61.62 |
| Vectorized | 1240.94, 1238.04 | 1239.49 | 62.91 |

PP 2048 used five timed samples per run. The order was generic, scalar, vectorized, generic, then vectorized, scalar, generic. Both scalar runs beat the fastest control. The median gain was 2.37%, or 1.22% over the fastest control. The separate hipEvent profiles disabled graphs and measured 72 HC_POST calls per graph across two timed graphs. Scalar reduced that bucket by 25.0%. Both timings and throughput slightly favored scalar, so the final dispatch uses it.

The final build measured 62.00 ms per graph for those same 72 HC_POST calls and 1243.61 tokens/s at PP 2048 in one confirmation run. Its throughput samples were 1239.1, 1245.42, 1242.57, 1245.82, 1243.61 tokens/s.

A single PP 512 screening pair measured 1021.65 versus 1041.76 tokens/s (+1.97%). TG 128 measured 29.72 versus 29.81 tokens/s. These runs used seven samples per build. The screening binary could run the specialization during decode. The final dispatch only uses it for prefill-sized batches.

<details>
<summary>Timed throughput samples in run order</summary>

```text
A-main-1 PP 2048 1222.53 1229.34 1228.2 1226.67 1227.73
S-main-1 PP 2048 1238.84 1246.8 1242.91 1243.31 1245.77
V-main-1 PP 2048 1236.54 1243.18 1240.94 1242.31 1240.71
A-main-2 PP 2048 1203.63 1203.17 1210.75 1218.66 1226.68
V-main-2 PP 2048 1235.53 1243.26 1233.24 1238.04 1240.25
S-main-2 PP 2048 1235 1240.24 1244.66 1243.34 1242.05
A-main-3 PP 2048 1224.96 1224.65 1213.91 1211.28 1213.69
S-short-1 PP 512 1012.61 1047.33 1041.76 1049.62 1041.29 1035.65 1062.72
S-short-1 TG 128 29.7393 29.6975 29.8304 29.8172 29.9037 29.8056 29.7688
A-short-1 PP 512 997.552 1034.96 1021.65 1021.56 1023.3 1010.37 1028.91
A-short-1 TG 128 29.6388 29.6992 29.7318 29.7073 29.7379 29.7189 29.8036
```

</details>

## Validation

The first unrolled kernel changed FMA contraction and failed the randomized bit comparison. With explicit FMAs in source order, both screening variants and the final scalar build matched all eight generic ROCm hashes. The check used asymmetric mixing, widths 3071 and 3072, and token counts 1, 7, 512 and 2048. The final binary passed all 30 HC_POST backend cases with ROCm0 against the CPU reference, including the new case at 128 tokens.

The scalar and generic screening modes returned the same 384 token IDs, text and probability objects on the six greedy completion prompts used in phase 1.

## Reproduce

Use [phase 1's commands](mistral-5-nano-hc-results.md#reproduce) at `ebce75d69` and with the scalar patch. The case of interest is `-b 2048 -ub 2048 -p 2048 -n 0 -r 5`. For HC_POST timing, use [the existing profiler](mistral-5-nano-kernel-profile.md#reproduce) and sum all `DSV4_HC_POST` entries in each run before dividing by the number of timed graphs. Build `test-backend-ops` with the Windows HIP script and run `test-backend-ops.exe test -o DSV4_HC_POST` for the broadcast-stride case and existing HC_POST coverage.
