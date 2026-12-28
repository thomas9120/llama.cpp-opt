# Mistral 5 Nano settings verification

Verification of [model-settings/mistral-5-nano-Unsloth-UD-Q4_K_XL.txt](../model-settings/mistral-5-nano-Unsloth-UD-Q4_K_XL.txt) on this fork, 2026-12-27. The settings were taken from a different fork. This run checks each value on HEAD and sweeps the neighbours that could beat it. All results are Windows HIP, gfx1151, one sequence, all layers on ROCm0. Medians of seven timed runs after warmup (five for the depth-zero KV run). Depth is cached tokens before the timed test; building the prefix is outside the timer.

## Setup

- Fork HEAD `42a5e7435`, build 13768, Release, TheRock 10.4.0a20261225, Clang 24, HIP graphs on, VMM off. The `build-hip` in the repo root is this build.
- Ryzen AI Max+ 395, Radeon 8060S (gfx1151), 128 GB unified memory, 96 GB assigned to graphics.
- Hashes match the baseline: shard 1 `acaa1922...a594c8d`, shard 2 `c874ab8b...ff5c4`, draft `634a6f41...69ce`.
- `llama-bench` has no `-tb`, `-np`, `-c` or `--cache-ram`; those were tested only in the server runs. In `llama-bench`, `-t` sets both decode and batch threads.

## Settings as written

| Test | Median tokens/s |
| ---: | ---: |
| PP 512, depth 0 | 1131.960 |
| PP 2048, depth 0 | 1365.870 |
| TG 128, depth 0 | 32.035 |
| PP 512, depth 30000 | 780.262 |
| TG 128, depth 30000 | 29.816 |

The server with the same values (plus `-tb 8`, `-np 1`, `-c 32768`, `--cache-ram 0`) gave median 31.68 tokens/s and 13.552 s wall over the six 64-token greedy prompts from the Muse Glimmer baseline. The commented MTP block as written (`--spec-draft-n-max 2`, full head) gave median 40.99, wall 11.415 s, 200/347 drafts accepted, and differed from ordinary generation on 3/6 prompts. Both claims in the file reproduce.

HEAD is faster than the Dec 26 baseline (PP 886.5, TG 29.27) because of the decode and prefill work since then, not because of these settings.

## Sweeps

### Microbatch (`-b 4096` so `-ub 4096` is legal, `-t 8`)

| `-ub` | PP 512 | PP 2048 | TG 128 |
| ---: | ---: | ---: | ---: |
| 512 | 1138.220 | 1133.680 | 32.216 |
| 1024 | 1138.240 | 1241.360 | 32.332 |
| 2048 | 1139.690 | 1341.020 | 32.346 |
| 4096 | 1131.320 | 1346.710 | 32.386 |

PP 512 is flat (one chunk either way). PP 2048 needs `-ub` 2048; 4096 adds nothing. TG is flat. Keep `-b 2048 -ub 2048`.

### Threads (bench sets decode and batch threads together)

| `-t` | PP 512 | PP 2048 | TG 128 |
| ---: | ---: | ---: | ---: |
| 1 | 1136.210 | 1349.820 | 32.395 |
| 4 | 1137.420 | 1346.220 | 32.458 |
| 8 | 1131.820 | 1347.660 | 32.419 |
| 16 | 974.885 | 1328.010 | 32.370 |
| 32 | 736.250 | 1096.930 | 32.247 |

1, 4 and 8 are indistinguishable; 16 and 32 hurt prompt processing. Keep `-t 8 -tb 8`.

### Flash Attention at depth 30000

`-fa off` gave PP 578.328 and TG 23.169, about 26% and 23% below `-fa on`. Keep `-fa on`.

### KV cache type

At depth 0 all four combinations gave PP about 1133 and TG about 32.3. At depth 30000:

| `-ctk` / `-ctv` | PP 512 | TG 128 |
| --- | ---: | ---: |
| f16 / f16 | 784.022 | 30.046 |
| f16 / q8_0 | 780.725 | 28.146 |
| q8_0 / f16 | 777.394 | 29.090 |
| q8_0 / q8_0 | 775.212 | 30.530 |
| q4_0 / q4_0 | 789.323 | 29.735 |

Only q8_0/q8_0 helps TG at depth (+1.6%) and it costs PP (-1.1%). The quantized runs printed a KV state-restore error once, then rebuilt the prefix and timed the cached runs normally. A server run with q8_0/q8_0 matched ordinary speed (31.89 vs 31.68) but produced token-identical output on only 3/6 prompts. Keep `-ctk f16 -ctv f16`: the depth gain is small and the output changes.

### MTP (server, six greedy prompts)

| Case | Median tokens/s | Wall s | Accepted / generated | Matches |
| --- | ---: | ---: | ---: | --- |
| Ordinary | 31.68 | 13.552 | - | reference |
| MTP 2, full head (file as written) | 40.99 | 11.415 | 200/347 | 3/6 vs ordinary |
| MTP 3, full head | 41.15 | 11.568 | 217/467 | 4/6 vs ordinary |
| MTP 3, 65536 rows | 46.12 | 10.445 | 211/486 | 6/6 vs MTP 3 full, 4/6 vs ordinary |
| MTP 2, 65536 rows | 44.70 | 10.461 | 193/360 | 4/6 vs MTP 2 full |
| MTP 4, 65536 rows | 44.35 | 10.831 | 221/597 | 4/6 vs ordinary |

The 65536-row pruning sets `LLAMA_NEMOCHONK_MTP_ROWS=65536` before starting the server. MTP 3 with pruning is the fastest (wall and median) and reproduces the full-head MTP 3 output on these six prompts; MTP 2 with pruning ties it on wall time. This matches the earlier decision in [mistral-5-nano-decode-avenues.md](mistral-5-nano-decode-avenues.md), now re-measured on HEAD. Long context, sampled output and concurrent requests were not tested. MTP changes greedy output versus ordinary generation, so keep ordinary generation for exact comparisons.

## Not changed, not separately tested

`-ngl 99` offloads all layers. `-c 32768` only sizes the KV allocation; at fixed depth it does not change per-token work, and every server run here used it. `--cache-ram 0` and `-np 1` had no measurable effect with `cache_prompt=false` and one slot. Separate `-t` versus `-tb` in the server was not split-tested; the bench sets both and shows no gain above 8.

## Reproduce

From the fork root, clean the HIP environment as in the baseline, then run `llama-bench` with `-m` pointing at shard 1 of the model directory. Use `-p '512,2048' -n 128 -d 0 -r 7` for the first table and `-p 512 -n 128 -d 30000 -r 7` for the deep rows. For the server, add `-tb 8 -np 1 -c 32768 --cache-ram 0 --host 127.0.0.1 --port 8080`, warm up once with 16 tokens, then send the six prompts with `temperature=0`, `seed=42`, `cache_prompt=false`, `return_tokens=true`, `n_predict=64`. For MTP 3 with pruning, set `$env:LLAMA_NEMOCHONK_MTP_ROWS = '65536'` and add `--spec-type draft-mtp --spec-draft-model <draft> --spec-draft-ngl 99 --spec-draft-n-max 3`.
