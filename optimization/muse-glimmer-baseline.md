# Muse Glimmer 1.5 30B on Strix Halo

First Windows HIP baseline | 2026-12-25 | llama.cpp 1.2.0-dev build 13730, commit `e12762fe61372321bb159039f6adcf39620a0bbf`

## Setup

- Ryzen AI Max+ 395, integrated Radeon 8060S (gfx1151), 128 GB unified memory with 96 GB assigned to graphics. Windows 11 Pro 26300, AMD driver 32.0.32031.5009, Balanced power plan on AC.
- TheRock `10.4.0a20261225`, Clang 24, Release, native CPU, OpenMP off, HIP graphs enabled, VMM off. No Vulkan. Local HTTP only because CMake did not find OpenSSL. No changes to model or backend code.
- `Muse-Glimmer-1.5-30B-UD-Q6_K_XL.gguf`, 27,854,794,240 parameters. Mostly Q8_0 and Q6_K. The benchmark reported 53/53 layers offloaded, a 23,654 MiB ROCm model buffer and a 1,363 MiB ROCm host model buffer. Text only. No vision projector.
- Eight threads, batch 2048, microbatch 512, Flash Attention on, F16 keys and values, automatic load mode. Default asynchronous execution. HIP and ROCm installation paths were removed from the benchmark process environment. The loaded HIP, hipBLAS and rocBLAS DLLs came from `build-hip/bin`.

## Synthetic throughput

`llama-bench` measures prompt processing (PP) and single-token generation (TG) separately using random tokens. Each row reports seven timed samples after warmup. Depth is the number of cached tokens before the timed test. The cost of creating the prefix is excluded.

| Test | Cached tokens | Median tokens/s | Min to max |
| --- | ---: | ---: | ---: |
| PP 512 | 0 | 447.785 | 445.222 to 448.355 |
| PP 2048 | 0 | 433.700 | 430.689 to 434.531 |
| TG 128 | 0 | 8.185 | 8.117 to 8.214 |
| PP 512 | 30,000 | 370.128 | 361.975 to 372.280 |
| TG 128 | 30,000 | 7.988 | 7.926 to 8.014 |

At 30,000 cached tokens, processing a further 512 tokens slowed by 17.3%, while generation slowed by 2.4%. Windows reported peaks of 26.19 and 26.51 GiB of dedicated GPU memory in the short and deep runs respectively. These are system-wide samples taken every two seconds, including about 1.8 GiB already in use at idle.

A separate 512 MiB HIP device copy measured 204.95 GB/s counting reads and writes, the median of seven samples. Reading the non-embedding weights once per generated token would move about 24.80 GB/token. Dividing those figures gives 8.26 tokens/s, close to observed ordinary generation. This suggests memory bandwidth is worth investigating. Copy traffic differs from model reads and the estimate omits KV and temporary buffers, so treat it as a rough check.

<details>
<summary>All synthetic samples in run order (tokens/s)</summary>

```text
PP512 d0        445.222  448.355  447.915  447.945  446.977  447.785  447.468
PP2048 d0       430.689  432.709  434.531  434.518  433.7  433.961  433.643
TG128 d0        8.11721  8.2132  8.16532  8.21323  8.21448  8.18454  8.14235
PP512 d30000    370.884  361.975  370.164  370.128  363.555  370.042  372.28
TG128 d30000    7.99065  7.92873  8.0139  7.92598  7.97898  7.98816  7.99224
```

</details>

## Six greedy completions

Each server used one 32,768-token slot and one 16-token warmup. Six uncached requests each returned 64 tokens. DFlash used `dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf` and the log confirmed `draft-dflash2`. The rows follow run order, with a fresh ordinary server before and after each draft setting.

The median uses the six server-reported generation rates. Wall time sums the six client requests including prompt processing, excluding startup and warmup. Use wall time to compare the whole set because the code and prose rates differ considerably.

| Server | Ready (s) | Median tokens/s | Wall time (s) | Draft tokens accepted | Exact matches vs first run |
| --- | ---: | ---: | ---: | ---: | ---: |
| Ordinary 1 | 17.69 | 8.151 | 48.26 | - | Reference |
| DFlash cap 7 | 20.74 | 23.666 | 20.32 | 268/733 (36.6%) | 5/6 |
| Ordinary 2 | 18.42 | 8.162 | 48.29 | - | 6/6 |
| DFlash cap 3 | 21.36 | 20.491 | 21.96 | 240/405 (59.3%) | 5/6 |
| Ordinary 3 | 18.09 | 8.160 | 48.35 | - | 6/6 |

| Prompt | Ordinary 1 (tokens/s) | Cap 7 (tokens/s) | Cap 3 (tokens/s) |
| --- | ---: | ---: | ---: |
| 1. Python merge | 8.172 | 46.334 | 25.776 |
| 2. Sky color | 8.090 | 15.817 | 16.897 |
| 3. C binary search | 8.159 | 45.875 | 27.312 |
| 4. Bicycle balance | 8.126 | 14.865 | 15.866 |
| 5. Python anagrams | 8.191 | 31.514 | 24.085 |
| 6. Lighthouse | 8.144 | 11.496 | 12.888 |

Cap 7 reduced wall time by 58% relative to the first ordinary run (2.38x speedup). The largest gains came from code completion. Cap 3 was slightly faster on all three prose prompts. Peak system-wide dedicated GPU memory was 25.89 GiB across the ordinary runs and 28.50 GiB across the draft runs.

**Use ordinary generation as the reference.** All three ordinary runs returned identical token IDs. On prompt 4 the ordinary continuation said "fall less", cap 7 said "fall further" (first difference at generated token 21) and cap 3 said "right itself" (token 20). The other five completions matched exactly. This small sample establishes a difference in greedy output. It cannot establish the cause or how often it occurs.

A diagnostic run with `HIP_LAUNCH_BLOCKING=1` and cap 7 exited during the first warmup request with Windows status `0xC0000374`. It produced no measurements. Repeating cap 7 with default asynchronous launches took 20.38 s, accepted 268/733 drafts and reproduced every token of the first cap 7 run, including the divergence. Leave launch blocking unset for the baseline.

## Reproduce

From PowerShell in the worktree root, use the [build script](../scripts/build-strix-halo.ps1) and [SDK setup notes](../STRIX-HALO-RESEARCH.md#windows-setup-without-a-global-rocm-installation). The preset supplies Clang and the runtime. The machine still needs the AMD display driver.

```powershell
.\scripts\build-strix-halo.ps1
$models = Join-Path $env:USERPROFILE 'Documents\optimization\test-model-files'
$model = Join-Path $models 'Muse-Glimmer-1.5-30B-UD-Q6_K_XL.gguf'
$draft = Join-Path $models 'dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf'
$commonArgs = @('-m', $model, '-ngl', '99', '-t', '8', '-fa', 'on', '-ctk', 'f16', '-ctv', 'f16', '-b', '2048', '-ub', '512')
.\build-hip\bin\llama-bench.exe @commonArgs -p '512,2048' -n 128 -d 0 -r 7 -o jsonl -v --progress
.\build-hip\bin\llama-bench.exe @commonArgs -p 512 -n 128 -d 30000 -r 7 -o jsonl -v --progress
```

Start one local server at a time. The original runs used an available loopback port per process. The examples use 8080. Stop each server with Ctrl+C after all requests have finished.

```powershell
$serverArgs = @('-tb', '8', '-np', '1', '-c', '32768', '--cache-ram', '0', '--host', '127.0.0.1', '--port', '8080')
.\build-hip\bin\llama-server.exe @commonArgs @serverArgs
# For each draft run, replace the previous command with this one and set the cap to 7 or 3.
.\build-hip\bin\llama-server.exe @commonArgs @serverArgs --spec-type draft-dflash --spec-draft-model $draft --spec-draft-ngl 99 --spec-draft-n-max 7
```

<details>
<summary>Request sequence and exact GGUF checksums</summary>

Send each raw prompt sequentially to `POST /completion`, with `temperature=0`, `seed=42`, `cache_prompt=false` and `return_tokens=true`. No chat template. Warm up once with `n_predict=16` and the prompt `The three primary colors of visible light are`. Use `n_predict=64` for the six measured prompts below. Compare the returned token arrays and record `timings.predicted_per_second`. Wall time starts before each HTTP request and ends after its JSON body is read.

```json
[
  "def merge_sorted(left, right):\n    \"\"\"Merge two sorted lists in linear time and return a new sorted list.\"\"\"\n",
  "The reason the sky looks blue at midday and orange near sunset has to do with the path that sunlight takes through",
  "// Binary search a sorted array. Return the index of the target or -1.\nint binary_search(const int *a, int n, int target) {\n",
  "In order to understand how a bicycle stays upright, it helps to consider the role of the rider. When the bike leans to the left,",
  "def group_anagrams(words):\n    \"\"\"Group words that contain the same letters and return a list of lists.\"\"\"\n",
  "The first thing the lighthouse keeper noticed that winter morning was a set of footprints in the fresh snow. They began at the water's edge and"
]
```

SHA-256 of the target and assistant, respectively.

```text
0ebdc4f468f57a18a26afb9bb1d62cef9afb8d98d88c2dc669a6632412606bfc
06617fd223cfaaa9ced6eb06d926a63e28b91f3ddfe9601de39933203f0e4be9
```

</details>
