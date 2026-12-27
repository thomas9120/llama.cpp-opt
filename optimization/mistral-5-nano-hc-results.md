# Mistral 5 Nano hyper-connections on Strix Halo

The graph conversion cleared the [phase 1 target](mistral-5-nano-hc.md) of roughly 3% at PP 2048. Median throughput increased by 4.55%, from 1173.77 to 1227.15 tokens/s. Every candidate run at this size exceeded every control. Three of six greedy continuations changed, so callers that rely on exact generated text should recheck it.

## Throughput

Windows 11, Ryzen AI Max+ 395, Radeon 8060S (gfx1151, wave size 32), driver 32.0.32031.5009, TheRock 10.4.0a20261225, Balanced power plan, HIP graphs enabled. Both builds used the same two Unsloth NemoChonk-Nano-95B-A7B-Preview UD-Q4_K_XL shards, without the MTP draft or vision projector.

| Test | Control tok/s | HC tok/s | Change | Control run medians | HC run medians |
| --- | ---: | ---: | ---: | --- | --- |
| PP 512 | 999.132 | 1024.885 | +2.58% | 999.813, 998.452 | 1032.09, 1017.68 |
| PP 2048 | 1173.770 | 1227.150 | +4.55% | 1169.38, 1176.31, 1173.77 | 1227.15, 1228.68, 1208.96 |
| PP 4096 | 1128.515 | 1171.555 | +3.81% | 1130.49, 1126.54 | 1175.47, 1167.64 |
| PP 512, depth 30000 | 715.882 | 728.777 | +1.80% | 714.61, 717.155 | 739.605, 717.949 |
| TG 128 | 29.608 | 29.846 | +0.80% | 29.6156, 29.5996 | 29.8466, 29.845 |

Each throughput figure is the median of independent run medians after warmup. With A for control and B for HC, the PP 2048 runs followed ABA then BAB. The other cases followed ABBA. PP 2048 and PP 4096 used five samples per run, PP 512 and TG 128 used seven, and the depth test used three. Each process ran alone. An interrupted launch produced no samples and was excluded.

The two HC depth runs differed by 21.66 tok/s, more than the 12.89 tok/s difference between builds. Treat that result as noisy. Decode moved by just 0.24 tok/s.

## What changed

[NemoChonk's trunk](../src/models/nemochonk.cpp) now keeps residuals in `[embedding, stream, token]` order when both HC operations are available and no LoRA is active. A zero token stride broadcasts each weight vector and mix matrix across the batch. The mix view is transposed because the first index selects the source in the original matrix multiply and the destination in HC_POST. There is no copy. RMS normalization, the MTP graph and the backend kernels are unchanged.

Each layer registers the fused nodes with the existing device checks. The final head read has no layer index and uses the resolved pre flag without registering a probe. If either operation is unavailable or LoRA is active, the entire trunk keeps the previous layout and matrix multiplies. This avoids a layout conversion between operations and preserves the adapter path.

## PP 2048 profile

Separate hipEvent runs with graphs disabled, first graph skipped, two timed graphs per build. Timings are per graph. The profile on the control includes 32 HC adds without the `l_out` label in addition to the 40 labeled adds in the [original estimate](mistral-5-nano-hc.md).

| Operation | Control calls | HC calls | Control ms | HC ms |
| --- | ---: | ---: | ---: | ---: |
| Read (3x1 or HC_PRE) | 101 | 101 | 48.63 | 47.51 |
| Mix (3x3) | 72 | 0 | 47.47 | 0 |
| Update (1x3) | 72 | 0 | 33.15 | 0 |
| ADD named `l_out` | 40 | 0 | 44.29 | 0 |
| All unnamed ADDs, including unrelated work | 92 | 60 | 46.19 | 10.43 |
| HC_POST, including 40 named `l_out` | 0 | 72 | 0 | 82.66 |
| All nodes | | | 1757.08 | 1667.64 |

The write path accounts for most of the savings. Read time fell by only 1.12 ms. The remaining HC_POST cost is about 5% of the candidate graph, an upper bound on time recoverable from that operation alone.

## Output checks

- The two Unsloth UD-Q4_K_XL shards have 245 F32 HC tensors, including 72 diagonal mixes. An additional local check used distinct streams, an asymmetric 3x3 matrix with rows (1,2,3), (4,5,6), (7,8,9), and weights (-0.5,0.25,1.75). All read and write elements matched the scalar formula on CPU and ROCm0 for 3072 features and 1, 7, 512 and 2048 tokens. The real diagonal mixes alone cannot detect swapped source and destination strides.
- CPU-only model smoke passed for an eight-token prompt and one decode step. The log showed 0/41 layers offloaded and both HC operations enabled.
- A synthetic rank-one LoRA with a zero delta on `blk.0.hc_attn_mix.weight` selected the matrix fallback. With the profiler enabled, all 409 graphs used the original mix multiplies and no HC_PRE or HC_POST operations. All 384 generated token IDs matched the control.
- Direct perplexity was 4.0517 +/- 0.1454 on the control and 4.0480 +/- 0.1451 with HC (-0.09%). The regression screen used a 1% relative tolerance on eight 1024-token chunks of the same file. This small sample does not establish a quality improvement.
- With identical input histories, `llama-perplexity --kl-divergence` reported 98.459% top-token agreement (4025/4088), mean KL divergence 0.001588 and RMS probability difference 1.080 percentage points. The reference file stores clipped 16-bit log probabilities, so the direct runs above are used for perplexity.
- With the [six raw completion prompts](muse-glimmer-baseline.md#reproduce) and 64 greedy tokens each, three completions were identical. The other three swapped their top two candidates at the first difference. The changed accumulation order can affect subsequent text.

| Prompt | Matching prefix | First different token, control / HC |
| --- | ---: | --- |
| Python merge | 64 | - |
| Sky color | 64 | - |
| C binary search | 1 | ` low` / ` lo` |
| Bicycle balance | 7 | ` to` / `.` |
| Python anagrams | 29 | ` in` / ` of` |
| Lighthouse | 64 | - |

## Reproduce

Use the [Windows HIP build](../scripts/build-strix-halo.ps1) for both the clean control at `1a79bbd53` and the same revision with the graph change. The [baseline](mistral-5-nano-baseline.md#reproduce) gives the environment and model path. Use its first shard as `$model`. Keep profiling off for all throughput measurements.

```powershell
.\scripts\build-strix-halo.ps1 -Targets llama-bench,llama-perplexity,llama-server
$opts = @('-m', $model, '-ngl', '99', '-t', '8', '-fa', 'on', '-ctk', 'f16', '-ctv', 'f16')
$bench = '.\build-hip\bin\llama-bench.exe'
& $bench @opts -b 2048 -ub 2048 -p 2048 -n 0 -r 5 -o jsonl
& $bench @opts -b 2048 -ub 512 -p 512 -n 128 -r 7 -o jsonl
& $bench @opts -b 4096 -ub 4096 -p 4096 -n 0 -r 5 -o jsonl
& $bench @opts -b 2048 -ub 512 -p 512 -n 0 -d 30000 -r 3 -o jsonl
& $bench -m $model -ngl 0 -dev none -nopo 1 -nkvo 1 --repack 0 -t 8 -fa on -b 128 -ub 128 -p 8 -n 1 -r 1 --no-warmup -v -o jsonl
python -c "import pathlib,subprocess; pathlib.Path('build-hip/corpus.txt').write_bytes(subprocess.check_output(['git','show','1a79bbd53:docs/build.md']))"
.\build-hip\bin\llama-perplexity.exe @opts -b 1024 -ub 1024 -c 1024 --chunks 8 -f build-hip/corpus.txt
```

For the KL comparison, repeat the perplexity command with `--kl-divergence-base <file>` on the control, then `--kl-divergence-base <file> --kl-divergence` on the candidate. For greedy comparisons, run [the baseline server protocol](mistral-5-nano-baseline.md#reproduce) once per build with `n_probs=5` to capture alternatives. For the profile, use the [PP 2048 profiler command](mistral-5-nano-kernel-profile.md#reproduce) in a separate shell per build.
