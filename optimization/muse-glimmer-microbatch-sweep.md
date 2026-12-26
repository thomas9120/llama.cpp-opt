# Muse Glimmer 1.5 30B microbatch sweep on Strix Halo

Windows HIP tuning pass 1 | 2026-12-25 | llama.cpp 1.2.0-dev build 13731, commit `85f7cb7d4` + OpenSSL 3.5.10 LTS

## Summary

Increasing physical microbatch size from `-ub 512` to `-ub 2048` (with `-b 2048`) improves prompt processing on Muse Glimmer 1.5 30B UD-Q6_K_XL by **+14.3% to +16.5%** across short and 30,000-token contexts, with zero regression on `PP 512` or `TG 128`, bit-for-bit identical greedy server outputs, and +1.3 to +1.4 GiB peak dedicated VRAM (27.4-28.3 GiB out of 96 GiB).

Going further to `-b 4096 -ub 4096` adds only **+1.3%** on `PP 4096` over `-ub 2048` while adding another +1.78 GiB of dedicated VRAM (29.28 GiB), making **`-b 2048 -ub 2048`** the recommended default.

## OpenSSL 3.5.10 HTTPS build

Installed OpenSSL 3.5.10 LTS (Shining Light `Win64OpenSSL-3_5_10.msi`, SHA-256 `de2ed29c29fc2ad9ebfc2dc8cc76f1e4a4c413a265e49bec2532b49f21719042`) into `%LOCALAPPDATA%\Programs\OpenSSL-Win64` and set user `OPENSSL_ROOT_DIR`. Updated [strix-halo-rocm.cmake](../cmake/strix-halo-rocm.cmake) so Clang targeting Windows MSVC ABI locates `lib/VC/x64/MD/libcrypto.lib` and `libssl.lib`, and stages `libssl-3-x64.dll` and `libcrypto-3-x64.dll` into `build-hip/bin`.

Verified with `PATH` stripped to `System32` only:
- `llama-server.exe --help` exposes `--ssl-key-file` and `--ssl-cert-file`.
- `llama-server.exe` started on `https://localhost:<port>` with a self-signed certificate and served `/health` and all 10 `/completion` requests over HTTPS cleanly.

## Setup and noise controls

- Same hardware, driver, model, power plan (Balanced on AC), and clean environment (global ROCm removed from PATH) as [muse-glimmer-baseline.md](muse-glimmer-baseline.md).
- Every candidate was bracketed by `-ub 512` controls before and after (`ctrl -> cand -> ctrl`), seven timed samples after warmup per `llama-bench` run, serialized with `gpu.lock` and monitored every 2 s via Windows PDH counters. All runs stayed on AC power with 100% peak GPU utilization.

## Short-context microbatch sweep (`-d 0`, `-b 2048`, `PP 2048`)

| Run (in order) | `-ub` | Median tok/s | Min to max | vs neighboring `-ub 512` | Peak dedicated GiB | Peak commit % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ctrl 1 | 512 | 436.105 | 428.741 to 444.689 | baseline | 26.08 | 33.5 |
| cand 256 | 256 | 354.522 | 350.295 to 360.412 | -18.2% | 25.50 | 33.2 |
| ctrl 2 | 512 | 430.908 | 427.443 to 438.050 | baseline | 26.09 | 33.6 |
| cand 1024 | 1024 | 477.143 | 469.075 to 482.598 | +11.1% | 26.54 | 34.1 |
| ctrl 3 | 512 | 428.102 | 415.707 to 430.454 | baseline | 26.14 | 34.4 |
| cand 2048 | 2048 | 500.648 | 490.706 to 508.864 | +16.5% | 27.38 | 34.2 |
| ctrl 4 | 512 | 431.614 | 430.809 to 435.903 | baseline | 26.09 | 33.2 |

## Wider prompt check (`-d 0`, `-b 4096`, `PP 4096`)

| Run (in order) | `-ub` | Median tok/s | Min to max | vs neighboring `-ub 512` | Peak dedicated GiB | Peak commit % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ctrl 1 | 512 | 426.879 | 422.292 to 428.276 | baseline | 26.17 | 33.2 |
| cand 2048 | 2048 | 490.856 | 485.214 to 491.834 | +15.0% | 27.50 | 34.9 |
| ctrl 2 | 512 | 426.689 | 420.461 to 428.388 | baseline | 26.16 | 33.9 |
| cand 4096 | 4096 | 497.250 | 492.981 to 498.723 | +16.5% (+1.3% vs 2048) | 29.28 | 35.5 |
| ctrl 3 | 512 | 426.996 | 419.390 to 428.010 | baseline | 26.19 | 34.0 |

## Full and 30,000-token context verification (`-b 2048`, `PP 512,2048` + `TG 128`)

| Depth | Metric | `-ub 512` ctrl 1 | `-ub 2048` cand | `-ub 512` ctrl 2 | Delta vs ctrl mean |
| ---: | --- | ---: | ---: | ---: | ---: |
| 0 | PP 512 (tok/s) | 445.382 | 443.310 | 442.711 | -0.2% |
| 0 | PP 2048 (tok/s) | 430.956 | 497.441 | 429.918 | +15.6% |
| 0 | TG 128 (tok/s) | 8.151 | 8.161 | 8.183 | -0.1% |
| 0 | Peak VRAM (GiB) | 26.21 | 28.02 | 26.26 | +1.79 GiB |
| 30,000 | PP 512 (tok/s) | 376.258 | 376.466 | 371.459 | +0.7% |
| 30,000 | PP 2048 (tok/s) | 376.469 | 430.191 | 375.980 | +14.3% |
| 30,000 | TG 128 (tok/s) | 7.949 | 7.975 | 7.980 | +0.1% |
| 30,000 | Peak VRAM (GiB) | 26.92 | 28.29 | 26.91 | +1.37 GiB |

## End-to-end `llama-server` verification (HTTP `-ub 512` vs HTTPS `-ub 2048`)

Single slot (`-c 32768 -np 1 --cache-ram 0`), greedy decoding (`temperature=0, seed=42, cache_prompt=false`). Tested a 4,070-token structured prompt (3 repeats, forcing 8 microbatches at `-ub 512` vs 2 microbatches at `-ub 2048`) and all six baseline prompts (64 tokens each).

| Server | Transport | 4,070-tok prompt median (tok/s) | 4,070-tok prompt ms (median) | Base-6 gen median (tok/s) | Exact match vs baseline (6 prompts) | 4,070-tok exact match | Peak VRAM (GiB) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `-ub 512` | HTTP | 414.84 | 9,810.9 | 8.176 | 6/6 | Reference | 26.23 |
| `-ub 2048` | HTTPS (OpenSSL 3.5.10) | 469.72 (+13.2%) | 8,664.8 (-11.7%) | 8.201 | 6/6 | Exact | 26.86 |

## Recommended settings

Saved in [muse-glimmer-1_5-Unsloth-Q6_K_XL.txt](../model-settings/muse-glimmer-1_5-Unsloth-Q6_K_XL.txt).
