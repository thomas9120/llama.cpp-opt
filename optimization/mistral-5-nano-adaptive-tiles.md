# Mistral 5 Nano: adaptive MXFP4 expert tile widths

## What changed

MXFP4 expert projections with average loads up to 64 rows per expert now use a 64-column MMQ tile envelope on RDNA3.5 instead of the narrowest width that fits the average. The kernel picks 16, 32, 48 or 64 columns for each tile from the live route count in its tile descriptor. The x loader and 8 warps stay tied to the envelope config, so short tiles keep the 128-row weight tile and only skip the unused y rows and MMA columns. For example, a 64-column envelope with 40 live rows runs a 48-column tile, and a split expert with 96 routes computes 64 plus 32 columns instead of 64 plus 64. The adaptive checks require MXFP4, Q8_1 activations, no fallback and no gate/GLU fusion; other cases keep the old tile width. Ordinary decode and small verification batches still select the 16-column config.

The host rule applies when the average expert load is 2 to 64 rows. Larger averages keep the previous selection. The shape checks also keep the shared route map valid between the up and down projections because both choose the same envelope. No packing, route-reuse, quantization or activation rules changed.

## PP 2048

Windows 11, Radeon 8060S (gfx1151), Ryzen AI Max+ 395, 96 GB GPU allocation, TheRock 10.4.0a20261225. Same two Unsloth shards, F16 KV, Flash Attention, 8 threads and full GPU offload. The control is the saved [route-reuse build](mistral-5-nano-route-reuse.md) from `1a3679ebd`. The candidate adds adaptive tile widths. Depth zero, median tokens/s of seven timed samples, one fresh process per row, alternating control and candidate.

| Run | Microbatch | Control | Adaptive tiles | Change |
| --- | ---: | ---: | ---: | ---: |
| 1 | 512 | 956.096 | 988.920 | +3.4% |
| 1 | 2048 | 1049.860 | 1107.120 | +5.5% |
| 2 | 512 | 951.990 | 981.751 | +3.1% |
| 2 | 2048 | 1063.520 | 1106.590 | +4.1% |

Against the initial [baseline](mistral-5-nano-baseline.md) of 886.515 tok/s, PP 2048 is now 11.6% faster at microbatch 512 and 24.9% faster at microbatch 2048.

<details>
<summary>All PP 2048 samples in run order (tokens/s)</summary>

```text
Run 1 control    512    965.10 964.84 964.24 956.10 940.00 944.86 942.40
Run 1 candidate  512    988.92 992.87 989.44 993.78 969.04 968.39 967.56
Run 1 control   2048   1039.62 1039.38 1045.88 1049.86 1069.07 1065.31 1061.48
Run 1 candidate 2048   1110.13 1113.58 1108.32 1106.51 1096.28 1096.44 1107.12
Run 2 control    512    959.78 958.36 956.52 951.99 937.73 937.29 943.45
Run 2 candidate  512    986.74 981.75 986.22 982.53 959.65 962.98 963.60
Run 2 control   2048   1065.25 1068.02 1063.22 1062.78 1063.52 1063.58 1061.38
Run 2 candidate 2048   1103.81 1108.02 1107.16 1106.59 1108.29 1104.95 1104.56
```

</details>

## -b 4096 experiment

Raising the logical batch size with `-b 4096` gave no gain. With `-p 2048` the prompt already fits in one `llama_decode` call at `-b 2048`, so the two settings did the same work.

| Test | Build | ubatch 512 | ubatch 2048 | ubatch 4096 |
| --- | --- | ---: | ---: | ---: |
| PP 2048, `-b 4096` | control | 953.135 | 1063.970 | not run |
| PP 2048, `-b 4096` | candidate | 974.675 | 1107.870 | not run |
| PP 4096, `-b 4096` | control | 931.856 | 1046.780 | 1056.220 |
| PP 4096, `-b 4096` | candidate | 955.632 | 1084.470 | 1084.670 |
| PP 4096, `-b 2048` | control | not run | 1058.920 | not run |
| PP 4096, `-b 2048` | candidate | not run | 1096.980 | not run |

The PP 2048 rows use seven samples; PP 4096 rows use five. At PP 4096, `-b 4096` was about 1% slower than `-b 2048` for both builds. A 4096-token microbatch gave no further gain over 2048 for the candidate. Treat the small differences as close to run-to-run spread; the main result is that neither setting moves prefill materially.

## Decode

Ordinary generation is unchanged. TG 128 at depth zero measured 29.677 tok/s on the control and 29.673 tok/s on the candidate when the candidate ran first. An earlier control-first pair showed a small spread around 29.6 tok/s. No MTP throughput measurement was made.

## Verification

All 11 selected ROCm0 tests passed against the CPU reference. The new `MXFP4_WIDTHS` case uses fixed expert loads of 96 (split into 64 and 32), 48, 16 and 32 rows so every narrow width runs.

The candidate reproduced all 832 token IDs from the saved route-reuse build across the [13 greedy requests](mistral-5-nano-mxfp4.md#correctness-and-reproduction). The requests include prompts of 63, 64, 65, 129, 512, 2048 and 2215 tokens. MTP was off.

## Reproduce

Use the [route-reuse setup and model path](mistral-5-nano-route-reuse.md#reproduce) and build each revision separately. Run the backend tests on the candidate and the benchmark in control, candidate, control, candidate order, one process at a time.

```powershell
.\scripts\build-strix-halo.ps1 -Jobs 10 -Targets llama-bench,llama-server,test-backend-ops
.\build-hip\bin\test-backend-ops.exe test -b ROCm0 -o 'SOFTCAP,SOFTCAP_MXFP4,MXFP4_ROUTES,MXFP4_WIDTHS'
$base = @('-m', $model, '-ngl', '99', '-t', '8', '-fa', 'on', '-ctk', 'f16', '-ctv', 'f16', '-b', '2048')
.\build-hip\bin\llama-bench.exe @base -ub '512,2048' -p 2048 -n 0 -r 7 -o jsonl --progress
```

For the batch-size check, replace `-b 2048` with `-b 4096`, use `-p 2048` or `-p 4096`, and add `4096` to the `-ub` list as needed.
