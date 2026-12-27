# Mistral 5 Nano F32 router GEMM on RDNA 3.5

The control is `641269bb9` with the fused HC read enabled. On the same Windows gfx1151 machine and Unsloth UD-Q4_K_XL shards, the F16 compute type for large F32 GEMMs improved PP 2048 by 4.1% across alternating runs. The median rose from 1253.97 to 1306.13 tokens/s.

The 3072 x 512 F32 router GEMM ran as an SGEMM at 2.4 TF/s, while every dense Q8_0 shape on the same hipBLAS handle runs as an F16 GEMM at 20-25 TF/s. The profile at the control put this one node at 74.3 ms per PP 2048 graph, 4.5% of the graph. It is the only F32 `MUL_MAT` in the prefill graph.

The change sets the cuBLAS compute type to F16 for F32 weights when the device is RDNA 3.5, the batch has at least 128 columns, the matrices are not batched and the destination is contiguous. An explicit `GGML_PREC_F32` request still wins, and the destination stays F32 through the existing temporary-tensor route.

## Measurements

The screening build used a temporary switch with two variants. Variant 1 is the shipped route: F16 inputs, F16 accumulation, F16 output converted to F32. Variant 2 kept F32 accumulation and an F32 output. Each throughput run used five timed samples after warmup, with HIP graphs enabled and one GPU job at a time.

| Test | Control medians (tok/s) | Candidate medians (tok/s) | Change | Runs per path |
| --- | --- | --- | ---: | --- |
| PP 2048, ubatch 2048 | 1241.75, 1254.78, 1256.77, 1253.16, 1258.26, 1251.42 | 1302.42, 1292.66, 1306.13, 1310.02, 1306.68 | +4.1% | 6 / 5 |
| PP 512, ubatch 512 | 1058.55 | 1080.74, 1088.46 | +2.5% | 1 / 2 |
| PP 4096, ubatch 4096 | 1206.88 | 1249.61, 1250.03 | +3.6% | 1 / 2 |
| PP 512, depth 30000 | 746.27 | 759.98, 763.96 | +2.1% | 1 / 2 |
| TG 128 | 29.858 | 29.861, 29.717 | -0.2% | 1 / 2 |

Every candidate PP 2048 run beat every control run. PP 512, PP 4096 and the depth case are one or two pairs each; the depth case is the noisiest measurement in this project. Decode is unaffected because single-token batches never reach the cuBLAS route.

In a separate PP 2048 hipEvent profile, the router bucket fell from 74.27 to 11.90 ms per graph and no other bucket moved by more than run spread. The graph total fell from 1654.8 to 1557.0 ms. The profiler disabled graphs, skipped the first pass and measured two steady passes.

## Variant comparison

Both variants round the GEMM inputs to F16, so both change the router logits slightly.

| | Variant 1 (F16 accumulation) | Variant 2 (F32 accumulation) |
| --- | ---: | ---: |
| PP 2048 median | 1302.42 tok/s | 1279.17 tok/s |
| Router bucket per graph | 11.90 ms | 38.94 ms |
| Same top token on identical input | 97.994% | 98.532% |
| Perplexity | 4.0476 | 4.0505 |

Variant 1 was kept. It is 1.8 points faster and costs 0.5 points of top-token agreement, and it matches how every dense Q8_0 GEMM in this model already runs on this build. The F32 accumulation route is also slow on this hardware: rocBLAS has no tuned kernel for F16 inputs with an F32 destination, so it gives up most of the gain.

## Correctness

The final build passed all 3,686 `MUL_MAT` backend cases, including 520 F32 x F32 cases and the ones with 128 or more columns that take the new route.

Perplexity on the fixed 8,192-token sample moved from 4.0480 to 4.0476, a 0.01% difference. The KL run against the control logits reported 97.994% of positions with the same top token and an RMS probability change of 1.164%.

Greedy outputs change at close calls. Two of the six [baseline prompts](muse-glimmer-baseline.md#reproduce) produced all 64 tokens identically; the other four diverged where the top two choices swapped, for example `low` against `lo` in the binary search prompt. 169 of 384 generated tokens matched. Each prompt was prefixed with `("A bronze clock ticks on the library wall. " * 60) + "\n"` to reach 564-574 input tokens, so every request took the new route for its 512-token ubatch.

## Reproduce

Use the [phase 1 build and benchmark commands](mistral-5-nano-hc-results.md#reproduce) for PP 2048 and PP 4096 on the control commit and with this change. The PP 512 and TG 128 pair uses `-b 2048 -ub 512 -p 512 -n 128 -r 7`, and the depth run adds `-d 30000 -r 3`. Run the [PP 2048 profile](mistral-5-nano-kernel-profile.md#reproduce) separately. Build `test-backend-ops` and run `test-backend-ops.exe test -o MUL_MAT`.

For the perplexity and KL checks, use `-b 1024 -ub 1024 -c 1024 --chunks 8 -f build-hip/hc/corpus.txt`, which is `docs/build.md` at `1a79bbd53`. Run the control with `--kl-divergence-base <file>` first, then the candidate with `--kl-divergence-base <file> --kl-divergence`.
