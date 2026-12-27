# Mistral 5 Nano three-stream HC_PRE and RMS normalization

The control is `282c6fc9b` with [HC_POST](mistral-5-nano-hc-post-3.md) enabled. On the same Windows gfx1151 machine and Unsloth UD-Q4_K_XL shards, the fused read improved PP 2048 by 1.14% across alternating runs. The median rose from 1242.87 to 1257.03 tokens/s.

The HIP kernel combines the three weighted streams in registers, reduces their squared sum, then applies RMS scaling and the learned gamma. It uses the same float4 groups and 1024-thread reduction as the existing F32 RMS kernel at width 3072. It avoids writing and rereading a 24 MiB intermediate 101 times per PP 2048 graph.

The matcher requires adjacent HC_PRE, RMS_NORM and MUL nodes with single-use intermediates and safe memory ranges. Dispatch targets RDNA 3.5, at least 128 tokens, 3072 features, three contiguous F32 streams, zero token stride on the read weights and a single gamma vector.

## Measurements

The screening build used a temporary switch. Each throughput run used five timed samples after warmup, with HIP graphs enabled and one GPU job at a time. PP 2048 ran in control, fused, control, fused, control order. PP 4096 ran fused then control.

| Test | Control medians (tok/s) | Fused medians (tok/s) | Change |
| --- | --- | --- | ---: |
| PP 2048 | 1244.95, 1242.87, 1218.63 | 1256.35, 1257.71 | +1.14% |
| PP 4096 | 1172.28 | 1203.01 | +2.62% |

The slower third control illustrates the run spread. Both fused medians beat the fastest control. The PP 4096 pair is a single observation per build.

In a separate PP 2048 hipEvent profile, standalone RMS_NORM calls fell from 225 to 124. All 101 HC_PRE calls now include normalization and gamma. The combined HC_PRE and RMS_NORM buckets, including unrelated RMS operations, fell from 98.37 to 83.51 ms per graph. The profiler disabled graphs, skipped the first pass and measured two steady passes.

An initial guard rejected any MUL with a conversion scratch buffer and fused only one read. The scheduler reserves these buffers even for large batches. Their eight-row capacity puts them outside the kernel's 128-token minimum. The throughput table excludes this partial fusion.

After removing the temporary switch, a separate PP 2048 run reached 1254.51 tokens/s. The final profile confirmed 101 fused reads and 124 standalone RMS calls, taking 48.54 and 36.98 ms per graph respectively.

<details>
<summary>Throughput samples in tokens/s</summary>

A is the control and B uses fusion. Main runs use PP 2048 and long runs use PP 4096. B-main-4 is the final build confirmation.

```text
A-main-3 1241.75 1245.66 1244.95 1246.87 1243.67
B-main-2 1246.51 1257 1255.29 1256.35 1258.01
A-main-4 1238.6 1242.87 1243.88 1241.04 1243.14
B-main-3 1250.5 1260.76 1260.04 1257.71 1237.12
A-main-5 1194.47 1175.39 1233.79 1218.63 1225.23
B-long-1 1182.42 1203.01 1204.04 1203.77 1201.6
A-long-1 1158.36 1168.08 1172.28 1186.95 1189.07
B-main-4 1254.51 1258.7 1256.77 1248.12 1230.43
```

</details>

## Correctness and reproduction

The final ROCm build passed all 23 HC_PRE backend cases against CPU, including normalized reads at 127, 128 and 129 tokens. Randomized ROCm output hashes matched the generic path for both widths 3071 and 3072 at 1, 127, 128, 129, 512, 2048 and 4096 tokens. Profiling showed fusion only in the five eligible cases.

All 384 generated token IDs, text and top-five probability objects matched the control. Each [baseline prompt](muse-glimmer-baseline.md#reproduce) was prefixed with `("A bronze clock ticks on the library wall. " * 60) + "\n"` to reach 564-574 input tokens. The tests used raw greedy completions with prompt caching off and 64 generated tokens per request.

Use the [phase 1 build and benchmark commands](mistral-5-nano-hc-results.md#reproduce) for PP 2048 and 4096 on the control commit and with this patch. Run the [PP 2048 profile](mistral-5-nano-kernel-profile.md#reproduce) separately. Build `test-backend-ops` and run `test-backend-ops.exe test -o DSV4_HC_PRE` for the backend comparisons.
