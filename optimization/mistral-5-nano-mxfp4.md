# Mistral 5 Nano: MXFP4 expert input packing on gfx1151

The down projection now applies the capped squared ReLU while packing routed rows into Q8_1 for the MXFP4 matrix multiply. This removes a separate activation launch and an F32 store and reload. With 4096 channels, 10 selected experts and 2048 tokens, that is 640 MiB of logical traffic per routed layer. Actual DRAM savings depend on caching.

The path requires RDNA3.5 HIP, at least 64 tokens, a cap of 16, dense F32 activations and an eligible unscaled MXFP4 down projection. It keeps the existing expert sorting, Q8_1 scale calculation and matrix tiles. Small batches, including ordinary decode and short MTP verification, keep the previous dispatch. This adapts the packing idea from [Rulith's Nano implementation](https://github.com/rulith-dev/llama.cpp/commit/e8eeddc5b4a2e6b818de507dff57c6f5bf88966b) to the local quantizer. Sharing the sort between up and down projections remains separate work. The routing helper also clears skipped destination rows, so any shared route implementation must preserve that behavior for both projections.

## PP 2048

Windows 11, Ryzen AI Max+ 395, Radeon 8060S, 96 GB GPU allocation, TheRock 10.4.0a20261225. Same Unsloth shards and HIP configuration as the [baseline](mistral-5-nano-baseline.md). The control was the saved [softcap fusion build](mistral-5-nano-rulith.md) from 9cd0be6d7 with the changes committed as b6518df89. The candidate adds expert packing to b6518df89. Medians of seven timed samples per row, depth zero, one process at a time.

| Microbatch | Control tokens/s | Packed tokens/s | Change |
| ---: | ---: | ---: | ---: |
| 512 | 919.075 | 947.832 | +3.1% |
| 2048 | 1012.480 | 1048.540 | +3.6% |

<details>
<summary>Samples in run order (tokens/s)</summary>

The first candidate logged the first fused dispatch during warmup. The final build removes that diagnostic. The table uses the final run.

```text
Diagnostic  512   965.364 966.514 963.537 959.704 941.499 946.593 946.411
Diagnostic 2048   1049.76 1039.63 1026.88 1038.46 1056.78 1052.22 1049.95
Control     512   919.517 921.544 921.084 919.075 905.920 906.634 904.902
Control    2048   1013.45 1012.48 1018.58 1014.68 1007.98 1005.02 1003.78
Packed      512   966.044 965.639 962.211 947.832 941.839 940.168 941.807
Packed     2048   1032.40 1033.75 1036.45 1053.93 1051.33 1052.56 1048.54
```

</details>

## Correctness and reproduction

The ROCm0 backend passed all seven selected CPU comparisons. The new cases cover 63, 64 and 129 tokens and skipped routes at 129. Temporary diagnostics confirmed the fused dispatch at 64 tokens in the backend test and with 4096 channels and 10 selected experts in the model.

Use the [baseline PowerShell environment and model path](mistral-5-nano-baseline.md#reproduce) in each build. Run the expanded backend test selection on the candidate.

```powershell
.\scripts\build-strix-halo.ps1 -Jobs 10 -Targets llama-bench,llama-server,test-backend-ops
.\build-hip\bin\test-backend-ops.exe test -b ROCm0 -o 'SOFTCAP,SOFTCAP_MXFP4'
$base = @('-m', $model, '-ngl', '99', '-t', '8', '-fa', 'on', '-ctk', 'f16', '-ctv', 'f16', '-b', '2048')
.\build-hip\bin\llama-bench.exe @base -ub '512,2048' -p 2048 -n 0 -r 7 -o jsonl --progress
.\build-hip\bin\llama-server.exe @base -ub 2048 -tb 8 -np 1 -c 32768 --cache-ram 0 --host 127.0.0.1 --port 8080
```

Run the [six greedy requests and the 2215-token probe](mistral-5-nano-rulith.md#generation) with MTP off. Append the following six prompts, each with the same uncached 64-token completion settings. The tokenizer adds one token to each input.

```python
[" ".join(["blue"] * n) for n in (62, 63, 64, 128, 511, 2047)]
```

Both candidate builds matched the control on all 832 generated token IDs across the 13 requests. This checks the sampled greedy outputs only. No MTP or long-context throughput measurement was made for this change.
