# Mistral 5 Nano: fused MXFP4 expert up-pack on gfx1151

## What changed

The MXFP4 routed expert pair now keeps the activations between the up and down projections packed for the whole path. On RDNA3.5 HIP, the up projection runs the existing MMQ tile kernel into shared memory, applies the tanh cap and squared ReLU there, and quantizes each live 128-column output row directly to MMQ Q8_1 in shared memory. The packed rows are stored in a compact expert-sorted buffer for the down projection. The F32 up output is never written or read, and the separate quantization kernel is removed.

The path reuses the existing expert route map, tile descriptors, adaptive 16/32/48/64-column narrowing and shared route sort. It runs only for paired MXFP4 up/down projections with a broadcast F32 up input, Q8_1 activations, no fallback, contiguous weights, a mean expert load of 2 to 64 rows, and output rows divisible by 128 on both projections. Other cases keep the previous two-step path, so decode and small batches are unchanged. `mul_mat_q_process_tile` gains an optional `relu_sqr` epilogue for the fused up tile.

The down projection uses the same `ggml_cuda_launch_mm_ids_helper` route map and reads the packed rows directly. Skipped route slots are cleared in the down output by the route helper. The new path is gated to RDNA3.5 and falls back to the old pair path everywhere else.

## PP 2048

Windows 11, Radeon 8060S (gfx1151), Ryzen AI Max+ 395, 96 GB GPU allocation, TheRock 10.4.0a20261225. Same two Unsloth shards, F16 KV, Flash Attention, 8 threads and full GPU offload. The control is the saved binary of the previous adaptive-tile commit `ff39834fe`. The candidate adds the fused up-pack. Depth zero, median tokens/s of seven timed samples, one fresh process per row, alternating control and candidate.

| Run | Microbatch | Control | Fused up-pack | Change |
| --- | ---: | ---: | ---: | ---: |
| 1 | 512 | 991.786 | 1019.430 | +2.8% |
| 1 | 2048 | 1107.520 | 1146.240 | +3.5% |
| 2 | 512 | 954.006 | 1025.220 | +7.5% |
| 2 | 2048 | 1088.790 | 1148.720 | +5.5% |

The second control row at microbatch 512 had a wide sample spread around an unstable low median; the candidate rows were steadier at 1019 and 1025 tok/s. At microbatch 2048 the two rounds agree on about 1146-1149 tok/s for the candidate. Against the original baseline of 886.515 tok/s, the candidate is about 29.4% faster at microbatch 2048.

<details>
<summary>All PP 2048 samples in run order (tokens/s)</summary>

```text
Run 1 control   512    995.55 994.62 991.79 996.38 971.02 963.67 963.76
Run 1 candidate 512   1019.43 1031.03 1022.49 1027.82 1003.91 1001.06 1005.05
Run 1 control  2048   1113.52 1107.52 1104.80 1109.19 1104.85 1109.61 1103.64
Run 1 candidate 2048  1136.21 1140.18 1146.24 1155.07 1150.71 1152.68 1145.87
Run 2 control   512    991.16 991.13 936.42 989.40 946.53 953.43 954.01
Run 2 candidate 512   1028.07 1032.54 1025.22 1026.12 997.95 1001.67 999.73
Run 2 control  2048   1093.51 1096.14 1091.27 1088.79 1065.27 1055.83 1077.23
Run 2 candidate 2048  1152.41 1146.02 1148.84 1148.72 1147.15 1148.87 1142.58
```

</details>

## Decode

Ordinary generation is unchanged, as expected because the fused path requires paired prompt-sized expert loads. TG 128 at depth zero measured 29.745 tok/s on the control and 29.747 tok/s on the candidate.

## Verification

All 12 selected ROCm0 tests passed against the CPU reference. The new `MXFP4_ROUTES(ne=[512,10,96,1],skip=1,same_ids=1)` case covers skipped expert slots through the fused route path; existing cases cover widths 16, 32, 48 and 64, a split expert, and non-shared IDs.

The candidate reproduced all 832 token IDs from the saved route-reuse reference across the [13 greedy requests](mistral-5-nano-mxfp4.md#correctness-and-reproduction). The requests include prompts of 63, 64, 65, 129, 512, 2048 and 2215 tokens. MTP was off.

## Reproduce

Use the [baseline PowerShell environment and model path](mistral-5-nano-baseline.md#reproduce), and build the previous commit and this revision separately.

```powershell
.\scripts\build-strix-halo.ps1 -Jobs 10 -Targets llama-bench,llama-server,test-backend-ops
.\build-hip\bin\test-backend-ops.exe test -b ROCm0 -o 'SOFTCAP,SOFTCAP_MXFP4,MXFP4_ROUTES,MXFP4_WIDTHS'
$base = @('-m', $model, '-ngl', '99', '-t', '8', '-fa', 'on', '-ctk', 'f16', '-ctv', 'f16', '-b', '2048')
.\build-hip\bin\llama-bench.exe @base -ub '512,2048' -p 2048 -n 0 -r 7 -o jsonl --progress
.\build-hip\bin\llama-bench.exe @base -ub 512 -p 0 -n 128 -r 5 -o jsonl --progress
```
