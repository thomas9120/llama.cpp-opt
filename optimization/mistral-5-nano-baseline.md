# Mistral 5 Nano on Strix Halo

Windows HIP baseline, 2026-12-26. The [project brief](project-brief.md) points to Unsloth's NemoChonk-Nano-95B-A7B-Preview. This run measures ordinary text inference with the two UD-Q4_K_XL shards. No MTP draft, vision projector or tuning changes.

## Throughput

`llama-bench` measures prompt processing (PP) and generation (TG) separately with synthetic tokens. Each row has seven timed runs after warmup. Depth counts tokens already cached. Building or restoring that prefix is outside the timer.

| Test | Cached tokens | Median tokens/s | Min to max |
| --- | ---: | ---: | ---: |
| PP 512 | 0 | 886.352 | 867.430 to 888.753 |
| PP 2048 | 0 | 886.515 | 865.925 to 894.919 |
| TG 128 | 0 | 29.266 | 28.573 to 29.488 |
| PP 512 | 30,000 | 650.482 | 644.853 to 661.259 |
| TG 128 | 30,000 | 27.429 | 27.373 to 27.537 |

At 30,000 cached tokens, median PP 512 throughput fell by 26.6% and TG 128 throughput fell by 6.3% relative to depth zero.

<details>
<summary>Timed samples in order (tokens/s)</summary>

```text
PP 512 d0        867.43  888.753  885.695  886.352  884.682  887.883  886.646
PP 2048 d0       894.919  893.993  892.591  886.515  883.12  883.112  865.925
TG 128 d0        29.1179  29.2663  29.0781  28.5727  29.4191  29.4719  29.4884
PP 512 d30000    661.259  644.853  656.27  659.459  649.451  650.482  650.302
TG 128 d30000    27.4723  27.5367  27.4224  27.4345  27.373  27.4294  27.4254
```

</details>

## Greedy completions

The server was ready after 32.65 s. Both passes returned 64 tokens per request and matched token for token on all six prompts. The median server-reported generation rate across the 12 requests was 29.048 tokens/s. This checks repeatability on these prompts only.

| Prompt | Input tokens | Pass 1 tokens/s | Pass 2 tokens/s |
| --- | ---: | ---: | ---: |
| Python merge | 24 | 28.950 | 29.354 |
| Sky color | 24 | 29.043 | 29.274 |
| C binary search | 33 | 29.140 | 29.343 |
| Bicycle balance | 30 | 29.103 | 29.053 |
| Python anagrams | 23 | 27.210 | 27.079 |
| Lighthouse | 31 | 29.036 | 25.625 |
| Median | | 29.039 | 29.164 |

The six sequential requests took 14.74 s in pass 1 and 14.84 s in pass 2. These client times include prompt processing and reading responses, excluding startup and warmup.

## Setup

- Fork HEAD `3ceb7d2b4db05c27e54697176729935a4fa681d8`. Reused Release build 13737 from `f79639ed1a2ae64ec95d9bdb7676e6fc8e832364`. The diff to HEAD contains only documentation and a Muse Glimmer settings file.
- Windows 11 Pro build 26300, Ryzen AI Max+ 395, Radeon 8060S (gfx1151), driver 32.0.32031.5009, Balanced power plan. The brief lists 128 GB unified memory, 96 GB assigned to graphics.
- TheRock 10.4.0a20261225, Clang 24, native CPU, OpenMP off, HIP graphs on, VMM and Vulkan off. Verified the benchmark loaded HIP, hipBLAS and rocBLAS from the build's bin directory.
- The loader identifies `nemochonk`, 95,192,439,439 parameters, 10 of 512 experts selected. Despite the filename, it reports MXFP4 MoE with 56 MXFP4, 394 Q8_0 and 598 F32 tensors. All 41/41 layers offloaded. Model buffers were 50,075.51 MiB on ROCm0 and 816 MiB on ROCm_Host. These exclude context and scratch space.

## Reproduce

Run from the fork root in PowerShell with the [Windows HIP preset](../scripts/build-strix-halo.ps1). The environment changes apply to the current shell.

```powershell
.\scripts\build-strix-halo.ps1 -Targets llama-bench,llama-server
$env:Path = ($env:Path.Split(';') | Where-Object { $_ -notmatch 'TheRock|ROCm' }) -join ';'
Remove-Item Env:HIP_PATH,Env:ROCM_PATH,Env:HIP_LAUNCH_BLOCKING -ErrorAction SilentlyContinue
$models = Join-Path $env:USERPROFILE 'Documents\Llama\LLama-GUI\models\unsloth_NemoChonk-Nano-95B-A7B-Preview-GGUF'
$model = Join-Path $models 'NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf'
$commonArgs = @('-m', $model, '-ngl', '99', '-t', '8', '-fa', 'on', '-ctk', 'f16', '-ctv', 'f16', '-b', '2048', '-ub', '512')
.\build-hip\bin\llama-bench.exe @commonArgs -p '512,2048' -n 128 -d 0 -r 7 -o jsonl -v --progress
.\build-hip\bin\llama-bench.exe @commonArgs -p 512 -n 128 -d 30000 -r 7 -o jsonl -v --progress
.\build-hip\bin\llama-server.exe @commonArgs -tb 8 -np 1 -c 32768 --cache-ram 0 --host 127.0.0.1 --port 8080
```

Use the [six raw prompts and request parameters](muse-glimmer-baseline.md#reproduce) in order. Warm up once with 16 tokens, then send the six requests twice to the same server. Use a free loopback port in place of 8080 if needed.

<details>
<summary>SHA-256 in shard order</summary>

```text
acaa1922b5c5ec587179a7781ae1d144a985b7929406e9a21c4d59dc0a594c8d
c874ab8b2eac25887ac94889ef1bf966f91945e35f107f020d1f1b84b94ff5c4
```

</details>
