# Mistral 5 Nano: reusing MXFP4 expert routes

## What changed

The up projection already sorts token slots by expert. When the down projection reads that contiguous output, its source row numbers are the same as the up projection's destination row numbers. The two matrix multiplies now share that map and its tile descriptors. The up projection's inverse map is still used only for the broadcast input. The shared buffers live for one pair on one stream.

The RDNA3.5 matcher requires the [packed activation path](mistral-5-nano-mxfp4.md), the same ID tensor, equal expert counts, compatible row alignment, and non-overlapping contiguous outputs. Other cases retain separate dispatch. The original sort clears skipped up rows. A separate kernel checks the IDs and clears skipped down rows, so the second sort is replaced by a smaller launch. No tile widths or quantization rules changed.

## Results

Windows 11, Radeon 8060S (gfx1151), Ryzen AI Max+ 395, 96 GB GPU allocation, TheRock 10.4.0a20261225. The control is the saved [packing build](mistral-5-nano-mxfp4.md) committed as `e74364770`. It reports `b6518df89` because it was built before the commit. The candidate adds route reuse. Both use the same two Unsloth shards, F16 KV, Flash Attention, 8 threads and full GPU offload.

PP 2048 at depth zero, median tokens/s of seven timed samples after warmup. Each row compares two fresh processes at the same microbatch size.

| Run | Microbatch | Packing only | Route reuse | Change |
| --- | ---: | ---: | ---: | ---: |
| 1 | 512 | 945.478 | 954.961 | +1.0% |
| 1 | 2048 | 1054.250 | 1059.710 | +0.5% |
| 2 | 512 | 938.928 | 951.247 | +1.3% |
| 2 | 2048 | 1037.830 | 1058.370 | +2.0% |

Both comparisons favored reuse. At microbatch 2048 the control slowed by 16.42 tokens/s between runs while the candidate slowed by 1.34. The sample ranges overlap in the first comparison. Treat the gain as small and workload-dependent. No decode or MTP speedup was measured.

<details>
<summary>All PP 2048 samples in run order (tokens/s)</summary>

The preliminary build logged its first matching pair at 4096 channels, 10 selected experts and 512 tokens. It used one block per slot for clearing skipped rows. The final build uses one block per token and removes the diagnostic. Only the final build is included in the comparison above.

```text
pairTrace 512  967.047 967.818 965.205 961.203 940.929 948.681 941.787
pairTrace 2048  1060.24 1064.51 1063.25 1060.99 1064.82 1044.13 1042.93
pairBase 512  945.655 959.363 961.988 945.478 943.379 940.512 934.96
pairBase 2048  1056.69 1054.8 1054.25 1055.89 1051.52 1051.25 1050.78
pairFinal 512  964.699 966.493 963.414 954.961 939.422 939.043 937.733
pairFinal 2048  1042.76 1046.67 1064.21 1060.12 1059.93 1059.71 1058.17
pairRepeat 512  956.646 954.478 930.935 925.326 939.392 938.928 935.099
pairRepeat 2048  1047.19 1048.98 1040.09 1033.04 1037.83 1033.04 1029.6
pairCheck 512  963.564 964.831 962.848 951.247 940.955 943.719 940.288
pairCheck 2048  1058.94 1051.49 1056.52 1060.15 1058.51 1058.37 1045.45
```

</details>

## Verification

All 10 selected ROCm0 tests passed against the CPU reference. The new tests use a strided view of 10 out of 16 expert IDs. They cover a shared ID tensor at 64 tokens, skipped slots at 129 tokens, and two different ID tensors at 129 tokens.

The final candidate reproduced all 832 token IDs from the saved packing control across the [13 greedy requests](mistral-5-nano-mxfp4.md#correctness-and-reproduction). These include prompts of 63, 64, 65, 129, 512, 2048 and 2215 tokens. MTP was off.

## Reproduce

Use the [packing test setup and model path](mistral-5-nano-mxfp4.md#correctness-and-reproduction) and build each revision separately. Run the backend tests on the candidate. Run the benchmark in control, candidate, control, candidate order, one process at a time. The server check ran between the first candidate and second control.

```powershell
.\scripts\build-strix-halo.ps1 -Jobs 10 -Targets llama-bench,llama-server,test-backend-ops
.\build-hip\bin\test-backend-ops.exe test -b ROCm0 -o 'SOFTCAP,SOFTCAP_MXFP4,MXFP4_ROUTES'
.\build-hip\bin\llama-bench.exe @base -ub '512,2048' -p 2048 -n 0 -r 7 -o jsonl --progress
```
