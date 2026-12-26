# Mistral 5 Nano on gfx1151: Rulith comparison

## What was compared

[Rulith Inference 0.10.0](https://github.com/rulith-dev/rulith-inference/blob/4b745dfd5561c013fd9359bc6f1fa624a79342cf/docs/results.md#mistral-5-nano-preview-and-muse-glimmer-15-30b-0100) reports 1,412-1,432 tokens/s for PP 2048 and 33.5 for TG 128 without a draft. Its server reached 49 with MTP. The [Nano profile](https://github.com/rulith-dev/rulith-inference/blob/4b745dfd5561c013fd9359bc6f1fa624a79342cf/tools/manager.py#L952-L956) defaults to two draft tokens. Their machine had a 64 GB GPU allocation and a 140 W power setting. They used a four-part MXFP4-Q8_0 model with its own head. Their server prompt is unspecified.

Here we used the [original baseline](mistral-5-nano-baseline.md) machine, runtime and two Unsloth shards, with a separate Q8_0 draft head for MTP only. The control is build 13737 (`f79639ed1`). The candidate is `9cd0be6d7` plus the HIP fusion in this change. Only documentation and a Muse Glimmer settings file changed between those commits. All local results below are for one sequence, Windows HIP, GPU offload, Flash Attention and F16 KV. No vision projector. The cross-project numbers are context, not a controlled speedup.

## Prompt processing

The original PP 2048 median was 886.515 tokens/s. Changing just the microbatch from 512 to 2048 raised this to 976.625 (+10.2%) with ordinary TG 128 at 29.213. These runs preceded the code change.

Matched PP 2048 rerun, seven timed samples after warmup, candidate then control. The soft cap fusion improved both microbatch sizes. Using both changes raised throughput 15.3% over the original 886.515 baseline. The difference from Rulith remains substantial.

| Microbatch | Control median tokens/s | Fused median tokens/s | Change |
| ---: | ---: | ---: | ---: |
| 512 | 886.113 | 923.873 | +4.3% |
| 2048 | 983.733 | 1022.350 | +3.9% |

<details>
<summary>All synthetic samples in run order (tokens/s)</summary>

```text
Initial control, ub 2048
PP2048   962.796 962.582 976.625 982.796 973.965 981.882 979.093
TG128    29.4769 29.3291 29.3871 29.2125 29.1534 28.7412 28.1595

PP2048 rerun
Fused    ub  512   925.574 925.926 923.873 926.319 914.049 913.092 907.465
Fused    ub 2048   1020.85 1022.35 1025.66 1025.24 1025.85 1021.30 1007.01
Control  ub  512   886.113 889.794 888.498 894.019 875.398 878.055 881.044
Control  ub 2048   981.121 983.889 984.612 983.733 984.265 980.824 978.691
```

</details>

## Generation

The six [raw prompts](muse-glimmer-baseline.md#reproduce) include three code completions and three prose completions. Each server warmed up once, then handled six uncached greedy requests of 64 tokens. Wall time sums client request times. Matches compare all 64 token IDs on each prompt.

| Build and mode | Median tokens/s | Wall s | Accepted/drafted | Matches vs ordinary control |
| --- | ---: | ---: | ---: | ---: |
| Control ordinary | 29.258 | 14.46 | - | 6/6 |
| Fused ordinary | 29.312 | 14.44 | - | 6/6 |
| Control MTP 1, ub 512 | 38.517 | 11.66 | 154/221 | 1/6 |
| Control MTP 2 | 40.707 | 11.32 | 201/345 | 3/6 |
| Fused MTP 2 | 40.502 | 11.18 | 201/345 | 3/6 |
| Fused MTP 3 | 40.544 | 11.34 | 222/452 | 2/6 |

All rows except the initial depth-one probe use microbatch 2048. The fusion reproduced all six outputs at fixed settings, both ordinary and MTP 2. Decode differences between builds were small. The speedup comes from enabling MTP. With MTP 2, the sky, bicycle and anagram outputs first differ from ordinary generation at tokens 21, 8 and 30 respectively on both builds. This test does not establish why they differ. Keep ordinary generation for exact comparisons.

For a separate check after the six requests, the following Python expression generated a 2,215-token prompt. The four matched runs (ordinary and MTP 2 on each build) returned identical 64-token continuations. On this repetitive prompt MTP 2 reached 49.686 tokens/s on the candidate, accepting 41/42 drafts. That rate is specific to this prompt.

```python
"".join(f"Record {i}: the lighthouse is on the western shore.\n" for i in range(170)) + "Record 170:"
```

<details>
<summary>Generation rates by prompt in the baseline order (tokens/s)</summary>

```text
Control ordinary  29.278  29.251  29.266  29.091  29.291  29.036
Fused ordinary    29.225  29.430  29.300  29.325  29.331  29.243
Control MTP 1     40.727  39.026  42.128  36.154  38.008  31.288
Control MTP 2     45.578  43.498  49.940  37.916  37.726  29.704
Fused MTP 2       46.240  43.392  49.630  37.525  37.612  29.646
Fused MTP 3       49.378  42.157  47.500  37.818  38.930  26.486
```

</details>

## What transferred

The [Rulith HIP implementation](https://github.com/rulith-dev/llama.cpp/commit/e8eeddc5b4a2e6b818de507dff57c6f5bf88966b) combines the tanh soft cap with squared ReLU. The local graph builds this sequence in both shared and routed feed-forward layers. The RDNA3.5 path extends the existing three-operation fusion to write the squared positive result directly, saving two kernel launches and two reads and writes per element. It keeps the existing checks for unbiased scales and dense F32 input, checks the extended chain and output layout, and permits exact in-place reuse. Other paths retain the existing soft cap.

Rulith also packs activated MXFP4 expert outputs for the next matrix multiply, reuses sorted expert routes and varies tile width with live routes. Those changes depend on its own MMQ layout. Our backend already chooses a tile from the average route count and limits unrolling at widths of 32 and above. The next isolated experiment would be a packed expert intermediate, with the existing quantization and routing as a correctness reference. Rulith's recurrent snapshots and packed attention projections are separate changes. None of these additional paths were ported here.

The soft cap fusion adapts work by Victor Shaw, Copyright (c) 2026 Victor Shaw (Rulith Inference), under the [MIT license](../LICENSE).

## Reproduce

Start with the PowerShell model path and environment from the [baseline](mistral-5-nano-baseline.md#reproduce). Build the control and candidate separately. Run each benchmark with its own adjacent DLLs. Use one server at a time and stop it between cases.

```powershell
.\scripts\build-strix-halo.ps1 -Jobs 10 -Targets llama-bench,llama-server,test-backend-ops
.\build-hip\bin\test-backend-ops.exe test -b ROCm0 -o SOFTCAP
$draft = Join-Path $models 'mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf'
$base = @('-m', $model, '-ngl', '99', '-t', '8', '-fa', 'on', '-ctk', 'f16', '-ctv', 'f16', '-b', '2048')
.\build-hip\bin\llama-bench.exe @base -ub 2048 -p 2048 -n 128 -r 7 -o jsonl --progress
.\build-hip\bin\llama-bench.exe @base -ub '512,2048' -p 2048 -n 0 -r 7 -o jsonl --progress
$serverArgs = @('-tb', '8', '-np', '1', '-c', '32768', '--cache-ram', '0', '--host', '127.0.0.1', '--port', '8080')
.\build-hip\bin\llama-server.exe @base @serverArgs -ub 2048
# For a separate MTP run, use the command below. The initial depth-one test used -ub 512 and --spec-draft-n-max 1.
.\build-hip\bin\llama-server.exe @base @serverArgs -ub 2048 --spec-type draft-mtp --spec-draft-model $draft --spec-draft-ngl 99 --spec-draft-n-max 2
```

Use the [request sequence](muse-glimmer-baseline.md#reproduce) once per server. For depth three change only `--spec-draft-n-max` to 3. The draft SHA-256 was `634a6f417421b99bc16e02e1844e55b352406de3adbbd84e4df6fbb536ba69ce`.

All three ROCm0 SOFTCAP cases passed against the CPU reference, including the 4096 x 10 expert activations at 1 and 129 tokens.
