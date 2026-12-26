# Strix Halo HIP research for Muse Glimmer 1.5

Windows 11 first, Linux HIP compatibility required | Radeon 8060S, gfx1151 | 2026-12-25

**Start with the existing DFlash support and a prompt microbatch sweep.** For the first kernel experiment, test Halo Box's fused Q8_0 and Q6_K decode matvecs. For the first shared-memory experiment, port the graph input ring together with its synchronization safeguards. Rulith's published Muse prefill improvement depends on Q4_K weights. The local target has zero Q4_K tensors.

This review covers the two forks, local hardware and GGUF files. The throughput figures below come from the forks. See the [Muse Glimmer baseline](optimization/muse-glimmer-baseline.md), [microbatch sweep](optimization/muse-glimmer-microbatch-sweep.md), [decode MMVQ tuning](optimization/muse-glimmer-decode-mmvq.md), and [DFlash2 tuning](optimization/muse-glimmer-dflash.md) for measurements from the local Windows HIP build, and [muse-glimmer-1_5-Unsloth-Q6_K_XL.txt](model-settings/muse-glimmer-1_5-Unsloth-Q6_K_XL.txt) for pinned runtime settings.

## Evidence and target

| Snapshot | Why it matters |
| --- | --- |
| [This fork at 90cd279d2](https://github.com/thomas9120/llama.cpp-opt/tree/90cd279d2d7fc251e1ce82f7abf1c4fdc4daefc5) | Baseline for all local paths and comparisons. |
| [Rulith engine, branch rulith at e71cd5c66](https://github.com/rulith-dev/llama.cpp/tree/e71cd5c6621f51f473b5ebb1e2b0bc5daf2a7944) | Windows HIP implementation. Its [companion results](https://github.com/rulith-dev/rulith-inference/blob/4b745dfd5561c013fd9359bc6f1fa624a79342cf/docs/results.md#L57-L71) cover Muse directly. |
| [Halo Box, master at 0d74e79f9](https://github.com/halo-box/strix-llama.cpp/tree/0d74e79f9a7c06806e15ae029ca9e3b841b21031) | HIP kernels, scheduler changes and [gfx1151 measurements](https://github.com/halo-box/strix-llama.cpp/blob/0d74e79f9a7c06806e15ae029ca9e3b841b21031/.github/workflows/bench-gfx1151.yml#L420-L435). |

The machine has a Ryzen AI Max+ 395 and 128 GB of shared memory with 96 GB assigned to graphics. Windows 11 Pro build 26300 reports 31.65 GiB visible to the OS. Driver 32.0.32031.5009 reports an integrated Radeon 8060S through `hipInfo`, with `gfx1151`, host mapping support, wave size 32 and 64 KiB shared memory per block. HIP reports `totalGlobalMem: 107.87 GB`. Treat that as a runtime report, not a second pool to add to system RAM or a guarantee of residency. `hipconfig --version` returned `7.15.26333-6b0e43f341`. Check the DLLs actually loaded by the benchmark process.

### Local model inventory

Inspected the GGUF headers and tensor tables under `%USERPROFILE%\Documents\optimization\test-model-files`. The file name and `general.name` identify **Muse Glimmer 1.5 30B**. The GGUF size label is `28B`. The 1.5 in the name is the model version.

| File | GiB on disk | Role |
| --- | ---: | --- |
| `Muse-Glimmer-1.5-30B-UD-Q6_K_XL.gguf` | 24.44 | Dense text target, 52 layers, embedding width 6656, FFN width 19968 |
| `dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf` | 1.75 | Five-layer assistant with `selector_hidden.weight`, block size 16 and target layers 2, 14, 26, 38, 50 |
| `mmproj-Muse-Glimmer-1.5-30B-Q4_K_M.gguf` | 1.55 | Vision projector and encoder. Omit it from text benchmarks. |

Summing adjacent tensor offsets in the main file gives **56.74% Q8_0, 42.95% Q6_K, 0.29% Q5_K and 0.02% F32** by stored bytes, including any alignment padding. Of 52 layers, 48 have Q8_0 query, key and value weights. The other four use Q6_K. FFN gate and up each use Q8_0 in 24 layers and Q6_K in 28. The output head is Q6_K. See the local [model graph](src/models/muse-glimmer.cpp) and [type IDs](ggml/include/ggml.h).

Two estimates help interpret future results.

- **Single-token decode.** Subtracting the 1.43 GB input embedding table, which only needs a row per token, leaves about 24.80 GB of dense weights including the output head. For a first estimate of ordinary batch-one decode, divide measured sustained GPU read bandwidth in GB/s by 24.80 GB/token. This assumes one read per weight and excludes KV reads, activation traffic and launch costs. Speculative verification can amortize the reads across multiple accepted tokens.
- **KV memory.** The model has 32 query heads, two KV heads, head width 128, 39 sliding-window layers of 2048 tokens and 13 full-attention layers. F16 K and V cost `2 x 2 x 128 x 2 = 1024` bytes per layer per cached position. At 32768 context, one slot and 2048 microbatch, the [local cache sizing](src/llama-kv-cache-iswa.cpp) gives roughly `(13 x 32768 + 39 x 4096) x 1024 = 572 MiB` with compact windows. This excludes scratch, masks, draft state and allocator overhead. Start with F16 KV and full GPU offload. Measure pressure before changing KV precision or splitting weights across CPU and GPU.

## Which changes fit these files?

### 1. Use the draft model already on disk

Rulith [reports](https://github.com/rulith-dev/rulith-inference/blob/4b745dfd5561c013fd9359bc6f1fa624a79342cf/docs/results.md#L66-L71) 13.5 tokens/s in ordinary generation on its official 15.7 GB INT4-Q4_K Muse file. With its draft model it reports 36 on code, 45 on prose and 80 on a tool call. These are different workloads and weights. They motivate testing acceptance on real prompts, and give no reliable throughput target for this GGUF.

This checkout [detects the selector](src/models/dflash.cpp) and [routes the generic DFlash option to DFlash2](common/speculative.cpp). A block of 16 includes an anchor, leaving up to 15 proposals. Compare fixed caps 3, 7 and 15 with drafting disabled as the control. Count accepted tokens per target pass, time per pass and end-to-end generated tokens/s. Include both easy and low-acceptance prompts.

Halo Box's [adaptive draft length](https://github.com/halo-box/strix-llama.cpp/blob/0d74e79f9a7c06806e15ae029ca9e3b841b21031/common/speculative.cpp#L226-L273) estimates the accepted length per sequence and [chooses a common batch width](https://github.com/halo-box/strix-llama.cpp/blob/0d74e79f9a7c06806e15ae029ca9e3b841b21031/common/speculative.cpp#L1438-L1465). Evaluate that policy only after the fixed sweep and verify it reaches this checkout's DFlash2 path. `--spec-draft-adaptive` is absent here. Its [device checkpoints](https://github.com/halo-box/strix-llama.cpp/blob/0d74e79f9a7c06806e15ae029ca9e3b841b21031/tools/server/server-context.cpp#L4310-L4346) matter only if profiling shows actual rollback state transfers. A dense model may simply trim its KV cache.

### 2. Fuse activation quantization for ordinary decode

The [local MMVQ code](ggml/src/ggml-cuda/mmvq.cu) quantizes activations to Q8_1 before the quantized matrix-vector product. Halo Box [quantizes inside the matvec](https://github.com/halo-box/strix-llama.cpp/blob/0d74e79f9a7c06806e15ae029ca9e3b841b21031/ggml/src/ggml-cuda/mmvq.cu#L3628-L3665) and reuses those activations in shared memory. This removes a launch and temporary traffic. On Qwen3.6-35B-A3B, the authors report TG128 changing from [48.83 to 50.99 tokens/s for Q8_0](https://github.com/halo-box/strix-llama.cpp/commit/9b4944f0c0af0f5ae0d67dff1694e34b9b8dca3a) and [56.64 to 57.09 for UD-Q6_K_XL](https://github.com/halo-box/strix-llama.cpp/commit/d74a208957677d513c8fea7ea4bac488fb39a2e1). Neither result measures Muse.

For one aligned F32 input column, the kernel caps its Q8_1 scratch at 16384 bytes. Each [Q8_1 block](ggml/src/ggml-common.h) holds 32 values in 36 bytes.

| Muse input width | Scratch bytes | Consequence |
| ---: | ---: | --- |
| 4096 | 4608 | Attention output projection fits. |
| 6656 | 7488 | Q/K/V, FFN gate/up and output head fit the size check. The large Q6_K head has a separate kernel choice. |
| 19968 | 22464 | FFN down exceeds this limit. Preserve the fallback. |

Check type, alignment, strides, fusion and layout before dispatch. Then test [grouping adjacent Q8_0 projections](https://github.com/halo-box/strix-llama.cpp/blob/0d74e79f9a7c06806e15ae029ca9e3b841b21031/ggml/src/ggml-cuda/ggml-cuda.cu#L6449-L6489) that share an activation. Verify adjacency in the captured graph and preserve existing SwiGLU fusion. Local grouped MMVQ currently excludes HIP. A group saves launches but still reads each weight matrix.

### 3. Tune verification separately from prefill

- **5-8 columns.** Rulith [packs activations in lane order](https://github.com/rulith-dev/llama.cpp/blob/e71cd5c6621f51f473b5ebb1e2b0bc5daf2a7944/ggml/src/ggml-cuda/mmvq.cu#L1062-L1090) for Q8_0 and [Q6_K](https://github.com/rulith-dev/llama.cpp/blob/e71cd5c6621f51f473b5ebb1e2b0bc5daf2a7944/ggml/src/ggml-cuda/mmvq.cu#L1239-L1256). Halo Box [selects MMVQ or MMQ by shape](https://github.com/halo-box/strix-llama.cpp/blob/0d74e79f9a7c06806e15ae029ca9e3b841b21031/ggml/src/ggml-cuda/mmvq.cu#L413-L432). For Q8_0 at 7-8 columns it keeps 256-row K/V projections on the vector path and chooses matrix multiplication at 2048 output rows or more. [Local MMVQ](ggml/src/ggml-cuda/mmvq.cu) normally stops at six Q8_0 columns on RDNA 3.5.
- **9-32 columns.** Rulith [splits short matrices into chunks of up to eight columns](https://github.com/rulith-dev/llama.cpp/blob/e71cd5c6621f51f473b5ebb1e2b0bc5daf2a7944/ggml/src/ggml-cuda/ggml-cuda.cu#L2588-L2610). Test the 6656 by 256 K/V matrices. A handful of matrix tiles can leave the GPU idle. Re-reading larger weights can erase the gain. Check the full [local dispatch order](ggml/src/ggml-cuda/mm.cu) first. This base already gives [eligible Q6_K products at 6-16 columns](ggml/src/ggml-cuda/mmq-few.cu) a gfx1151-tuned WMMA kernel before normal MMVQ dispatch.
- **Above 256 columns.** [Local dense Q6_K](ggml/src/ggml-cuda/mmq.cu) normally switches from quantized matrix multiplication (MMQ) to dequantization and hipBLAS. [Rulith allows MMQ at all widths](https://github.com/rulith-dev/llama.cpp/blob/e71cd5c6621f51f473b5ebb1e2b0bc5daf2a7944/ggml/src/ggml-cuda/mmq.cu#L770-L779) to avoid first-use library stalls. Compare cold and repeated shapes at 256, 512, 1024 and 2048. Also measure a partial last batch. The local HIP build honors `-DGGML_CUDA_FORCE_MMQ=ON` as a broad diagnostic. Isolate Q6_K before attributing any improvement.
- **Q8_0 prefill.** Both forks have a custom matrix multiplication path called MMB. Halo Box [enables it for Muse from 512 rows](https://github.com/halo-box/strix-llama.cpp/blob/0d74e79f9a7c06806e15ae029ca9e3b841b21031/src/llama-context.cpp#L603-L619) for [supported dense weights](https://github.com/halo-box/strix-llama.cpp/blob/0d74e79f9a7c06806e15ae029ca9e3b841b21031/ggml/src/ggml-cuda/mmb-quant.cuh#L639-L651). Its [narrow projection path](https://github.com/halo-box/strix-llama.cpp/blob/0d74e79f9a7c06806e15ae029ca9e3b841b21031/ggml/src/ggml-cuda/mmb.cu#L2372-L2386) matches the local Q8_0 K/V dimensions. Test those shapes separately before considering the larger implementation. Changing activation precision or reduction order requires numerical checks.

### 4. Test sliding-window attention before porting Q4_K specializations

Rulith's [Muse graph](https://github.com/rulith-dev/llama.cpp/blob/e71cd5c6621f51f473b5ebb1e2b0bc5daf2a7944/src/models/muse-glimmer.cpp#L73-L78) labels the sliding-window mask. Its [Flash Attention kernel](https://github.com/rulith-dev/llama.cpp/blob/e71cd5c6621f51f473b5ebb1e2b0bc5daf2a7944/ggml/src/ggml-cuda/fattn-common.cuh#L1148-L1166) [finds both ends of the visible range](https://github.com/rulith-dev/llama.cpp/blob/e71cd5c6621f51f473b5ebb1e2b0bc5daf2a7944/ggml/src/ggml-cuda/fattn-common.cuh#L669-L696) per query tile and skips fully masked blocks. The text path needs stream-K, a single sequence, matching heads, at least 16 queries and more than 2048 aligned keys. These checks are independent of the model weight quantization. The [local kernel](ggml/src/ggml-cuda/fattn-common.cuh) already scans for an upper bound and the cache already limits sliding layers. Measure the incremental gain at long context and confirm dispatch. Test the 2048 boundary, partially filled tiles, cache wrap and context reuse against reference logits.

Rulith [measured](https://github.com/rulith-dev/rulith-inference/blob/4b745dfd5561c013fd9359bc6f1fa624a79342cf/docs/results.md#L66-L71) 463 to 597 prompt tokens/s at 2048 tokens on a quiet system and 338 to 407 at 119762 tokens with its wider BLAS path. The [graph labels only Q4_K text products](https://github.com/rulith-dev/llama.cpp/blob/e71cd5c6621f51f473b5ebb1e2b0bc5daf2a7944/src/llama-model.cpp#L3760-L3782) and the [backend checks again](https://github.com/rulith-dev/llama.cpp/blob/e71cd5c6621f51f473b5ebb1e2b0bc5daf2a7944/ggml/src/ggml-cuda/ggml-cuda.cu#L2418-L2455). The same restriction applies to [its specialized text fusions](https://github.com/rulith-dev/llama.cpp/blob/e71cd5c6621f51f473b5ebb1e2b0bc5daf2a7944/ggml/src/ggml-cuda/ggml-cuda.cu#L6624-L6659). Keep these as references for a future Q4_K comparison. The assistant's Q4_K weights belong to a different graph.

**Vision needs a separate correctness test.** The local projector contains 200 Q4_1 and 100 Q8_0 tensors alongside BF16 and F32. Rulith's [vision graph](https://github.com/rulith-dev/llama.cpp/blob/e71cd5c6621f51f473b5ebb1e2b0bc5daf2a7944/tools/mtmd/models/muse-glimmer.cpp#L124-L141) explicitly warns that `GLIM_PICTURE=1` produced incorrect image embeddings on gfx1151. Leave it unset. Compare encoder outputs and answers on identical images before accepting any vision change.

## Shared memory and Windows behavior

**Keep the scheduler and HIP changes together.** This checkout [identifies an iGPU but disables direct host-buffer compute](ggml/src/ggml-cuda/ggml-cuda.cu) and [uses one copy for nonparallel scheduling](ggml/src/ggml-backend.cpp). Both [Rulith](https://github.com/rulith-dev/llama.cpp/blob/e71cd5c6621f51f473b5ebb1e2b0bc5daf2a7944/ggml/src/ggml-cuda/ggml-cuda.cu#L376-L384) and [Halo Box](https://github.com/halo-box/strix-llama.cpp/blob/0d74e79f9a7c06806e15ae029ca9e3b841b21031/ggml/src/ggml-cuda/ggml-cuda.cu#L358-L374) honor HIP's integrated flag. When an asynchronous backend accepts the host buffer, it can read graph inputs in place. This saves copies and synchronization even on physically shared memory. It also lets the CPU overwrite masks or positions still in use.

1. Start from the [Halo Box scheduler design](https://github.com/halo-box/strix-llama.cpp/blob/0d74e79f9a7c06806e15ae029ca9e3b841b21031/docs/development/backend-scheduler.md#L59-L115) and [ring test](https://github.com/halo-box/strix-llama.cpp/blob/0d74e79f9a7c06806e15ae029ca9e3b841b21031/tests/test-backend-sched-ring.cpp). Rotate between two input slots when work remains in flight. Wait before recycling a slot and protect the underlying allocations of views read by other backends. Budget the extra mask memory.
2. Prepare inputs [on graph reuse](https://github.com/halo-box/strix-llama.cpp/blob/0d74e79f9a7c06806e15ae029ca9e3b841b21031/src/llama-context.cpp#L2179), update split graph IDs when pointers change and check HIP graph replay against the new addresses. Outputs have separate lifetimes. Test consecutive microbatches without a host wait, repeated prompts, concurrent slots and prompt-to-decode transitions. Changing the integrated flag alone risks silent errors.
3. Separate load speed from inference. Halo Box [stages explicit mmap loads through a 16 MiB host buffer](https://github.com/halo-box/strix-llama.cpp/commit/4a651ca579ba8f02eb97b2ce013a2d57be459e80). On its 78 GiB Qwen workload, mmap took over 400 s before staging and 48-52 s after, versus 43 s for its default direct I/O. Compare `-lm auto`, `-lm none` and `-lm mmap` on Windows before adding loader code. Keep cold and warm starts separate.
4. Monitor Windows system commit, process private bytes and GPU residency across changing prompt sizes. Rulith [adds 1/32 plus 16 MiB to compute chunks](https://github.com/rulith-dev/llama.cpp/blob/e71cd5c6621f51f473b5ebb1e2b0bc5daf2a7944/ggml/src/ggml-alloc.c#L432-L449) after seeing repeated reallocations consume commit. Try this only if the workload shows that pattern. Record peak memory as well as reallocation count. Guard Windows-specific changes and retain the standard Linux allocation path.

Skip Qwen-specific per-layer embedding streaming, sparse index caches, recurrent Gated DeltaNet kernels and expert routing for this dense Muse target. The CPU and GPU share bandwidth. CPU offload can add contention even when capacity is ample.

## Environment variables and defaults

These are defaults in the pinned source. A launcher can override them. Start a fresh process per variant since many reads are cached. Use tracing to confirm a path ran, then disable tracing for timings.

### Available on this checkout

| Variable | Meaning and use |
| --- | --- |
| `GGML_CUDA_DISABLE_GRAPHS` | [Presence disables graphs](ggml/src/ggml-cuda/graph.cuh), even with value `0`. Leave unset for baseline. Set `1` to isolate replay issues. |
| `GGML_CUDA_ENABLE_UNIFIED_MEMORY` | [Nonzero requests managed allocation](ggml/src/ggml-cuda/ggml-cuda.cu) with a coarse-grain hint on HIP and fallback on `hipErrorNotSupported`. Default off. This changes allocation policy independently of host-input sharing. Check warnings and committed memory. |
| `GGML_CUDA_NO_PINNED` | Nonzero disables pinned host allocations. Leave unset. Test separately if pinning fails or host pressure rises. |
| `HIP_LAUNCH_BLOCKING=1` | HIP diagnostic. Halo Box [reported incorrect batched results](https://github.com/halo-box/strix-llama.cpp/blob/0d74e79f9a7c06806e15ae029ca9e3b841b21031/README.md#L68-L71) and [deliberately omits blocking in throughput runs](https://github.com/halo-box/strix-llama.cpp/blob/0d74e79f9a7c06806e15ae029ca9e3b841b21031/.github/workflows/bench-gfx1151.yml#L421-L426). Compare logits and perplexity with blocking on and off. A failure only in asynchronous mode disqualifies that build until explained. The report does not establish a bug on this Windows driver. |

**Ignore `GGML_HIP_ENABLE_UNIFIED_MEMORY`.** Rulith [retracted its reported 4.2% gain](https://github.com/rulith-dev/rulith-inference/blob/4b745dfd5561c013fd9359bc6f1fa624a79342cf/docs/results.md#L238-L245) because the variable had no reader. The HIP build uses [shared CUDA-named code and options](ggml/src/ggml-hip/CMakeLists.txt).

### Fork-specific controls absent from this checkout

| Fork and source | Default or test value | What to test |
| --- | --- | --- |
| Halo Box [integrated override](https://github.com/halo-box/strix-llama.cpp/blob/0d74e79f9a7c06806e15ae029ca9e3b841b21031/ggml/src/ggml-cuda/ggml-cuda.cu#L358-L374) | `GGML_CUDA_INTEGRATED` unset follows HIP. `0` disables direct use. | Compare the complete input ring path with staged inputs. |
| Rulith [input ring](https://github.com/rulith-dev/llama.cpp/blob/e71cd5c6621f51f473b5ebb1e2b0bc5daf2a7944/ggml/src/ggml-backend.cpp#L2120-L2149) and [allocation lifetime](https://github.com/rulith-dev/llama.cpp/blob/e71cd5c6621f51f473b5ebb1e2b0bc5daf2a7944/ggml/src/ggml-backend.cpp#L1637-L1650) | `GGML_SCHED_UMA_RING=2` on eligible schedulers, `GGML_SCHED_PIN_ASYNC_READS=1` | Keep lifetime protection enabled. This protects allocator reuse, distinct from OS page pinning. |
| Rulith [graph cache](https://github.com/rulith-dev/llama.cpp/blob/e71cd5c6621f51f473b5ebb1e2b0bc5daf2a7944/ggml/src/ggml-cuda/ggml-cuda.cu#L4109-L4138) and [compute padding](https://github.com/rulith-dev/llama.cpp/blob/e71cd5c6621f51f473b5ebb1e2b0bc5daf2a7944/ggml/src/ggml-alloc.c#L432-L449) | `STRIX_GRAPH_KEY_SHAPE=1`, `GGML_ALLOC_COMPUTE_PAD=1` | Set one to `0` at a time. Count recaptures and memory growth while alternating draft and verification widths. The local graph key uses the first node. |
| Rulith [vector products](https://github.com/rulith-dev/llama.cpp/blob/e71cd5c6621f51f473b5ebb1e2b0bc5daf2a7944/ggml/src/ggml-cuda/mmvq.cu#L1062-L1077) and [chunking](https://github.com/rulith-dev/llama.cpp/blob/e71cd5c6621f51f473b5ebb1e2b0bc5daf2a7944/ggml/src/ggml-cuda/ggml-cuda.cu#L2588-L2609) | `STRIX_MMVQ_I8=5`, `STRIX_Q_VEC_CHUNK_MAX=32`, `STRIX_Q_VEC_CHUNK_ROWS=1024` | `0` for the first or second disables that path. Test non-fused 5-8 column products separately from narrow 9-32 column products. |
| Rulith [Q6_K dispatch](https://github.com/rulith-dev/llama.cpp/blob/e71cd5c6621f51f473b5ebb1e2b0bc5daf2a7944/ggml/src/ggml-cuda/mmq.cu#L770-L779) and [MMB](https://github.com/rulith-dev/llama.cpp/blob/e71cd5c6621f51f473b5ebb1e2b0bc5daf2a7944/ggml/src/ggml-cuda/mmb.cu#L1679-L1696) | `STRIX_MMQ_Q6K_ANY=1`, `LLAMA_MMB=0`, `LLAMA_MMB_MIN_T=512` | Try `STRIX_MMQ_Q6K_ANY=0` for the 256 cutoff. Separately test `LLAMA_MMB=1` on supported Q8_0 prefill shapes. |
| Rulith [Muse window](https://github.com/rulith-dev/llama.cpp/blob/e71cd5c6621f51f473b5ebb1e2b0bc5daf2a7944/ggml/src/ggml-cuda/fattn-common.cuh#L1152-L1166) and [wide prompt path](https://github.com/rulith-dev/llama.cpp/blob/e71cd5c6621f51f473b5ebb1e2b0bc5daf2a7944/src/llama-model.cpp#L3760-L3782) | `GLIM_WINDOW=1`. `GLIM_BLAS` unset starts at 512 rows, `1` lowers it to 256, `0` disables it. | `GLIM_TRACE=1` reveals hits. Unset it afterward. Only the window test applies directly to the main weights. |
| Rulith [text fusions](https://github.com/rulith-dev/llama.cpp/blob/e71cd5c6621f51f473b5ebb1e2b0bc5daf2a7944/ggml/src/ggml-cuda/ggml-cuda.cu#L6565-L6659) and [resident weights](https://github.com/rulith-dev/llama.cpp/blob/e71cd5c6621f51f473b5ebb1e2b0bc5daf2a7944/ggml/src/ggml-cuda/ggml-cuda.cu#L2317-L2353) | `GLIM_VERIFY` and `GLIM_QKV` default on, `GLIM_FFN` off above 16 rows. `GLIM_RESIDENT` defaults off. | These specialized text paths require Q4_K. `GLIM_CARVE_GIB=96` only adjusts the optional FP16 cache budget. It cannot change the BIOS split or make Q6_K weights eligible. |

One implementation detail deserves a check before budgeting memory. Rulith's `LLAMA_MMB_SHADOW=2` requests Q6_K-only BF16 copies with a default `LLAMA_MMB_SHADOW_MB` cap of 6144 MiB. The [preparation call](https://github.com/rulith-dev/llama.cpp/blob/e71cd5c6621f51f473b5ebb1e2b0bc5daf2a7944/ggml/src/ggml-cuda/ggml-cuda.cu#L8664-L8669) first checks [support](https://github.com/rulith-dev/llama.cpp/blob/e71cd5c6621f51f473b5ebb1e2b0bc5daf2a7944/ggml/src/ggml-cuda/mmb.cu#L1784-L1791), which already requires an entry in that cache. I found no other caller to populate it from empty. Confirm a [creation log](https://github.com/rulith-dev/llama.cpp/blob/e71cd5c6621f51f473b5ebb1e2b0bc5daf2a7944/ggml/src/ggml-cuda/mmb.cu#L2226-L2240) and a subsequent kernel hit before crediting the setting.

## Windows setup without a global ROCm installation

The [windows-gfx1151 preset](CMakePresets.json) uses AMD's Windows TheRock SDK `10.4.0a20261225`, the same nightly as [Lemonade b1418](https://github.com/lemonade-sdk/llamacpp-rocm/releases/tag/b1418). Lemonade [downloads a target-specific SDK](https://github.com/lemonade-sdk/llamacpp-rocm/blob/24834bb28d43da9f2803a1c8e1aa5e1a77157675/.github/workflows/build-llamacpp-rocm.yml#L228-L247) and [bundles the runtime](https://github.com/lemonade-sdk/llamacpp-rocm/blob/24834bb28d43da9f2803a1c8e1aa5e1a77157675/.github/workflows/build-llamacpp-rocm.yml#L326-L413). This fork uses that approach with its own sources.

To prepare dependencies only, run this from the worktree root with CMake 3.23 or newer.

```powershell
cmake -P cmake/strix-halo-rocm.cmake
```

The [setup script](cmake/strix-halo-rocm.cmake) downloads the [AMD gfx1151 archive](https://nightly.repo.amd.com/rocm/core/tarball/therock-dist-windows-gfx1151-10.4.0a20261225.tar.gz), checks a SHA-256 pinned from the AMD download and extracts it under `.cache/therock`. The archive, SDK and staged runtime together take about 10.3 GB. Both the cache and `build-hip` are ignored by Git. The script stages nine DLLs, both BLAS kernel directories and `.kpack` in `build-hip/bin`. If OpenSSL 3.x is installed (via `OPENSSL_ROOT_DIR`, `%LOCALAPPDATA%\Programs\OpenSSL-Win64`, or `C:\Program Files\OpenSSL-Win64`), it also points CMake at `lib/VC/x64/MD` for Clang MSVC-ABI linking and stages `libssl-3-x64.dll` and `libcrypto-3-x64.dll` into `build-hip/bin`. Keep that folder together when moving executables. The AMD graphics driver is still required.

**Local dependency check.** With ROCm removed from the test process's PATH and its HIP and ROCm path variables cleared, the staged runtime reported the Radeon 8060S as gfx1151. `hipblasCreate` succeeded and all nine loaded DLLs resolved to `build-hip/bin`. The running Muse Glimmer benchmark also loaded HIP, hipBLAS and rocBLAS from that directory and offloaded all 53 layers.

Install Visual Studio Build Tools with the x64 C++ workload and Windows SDK, CMake 3.23 or newer, and Ninja. Run the [build script](scripts/build-strix-halo.ps1) from PowerShell. It locates Visual Studio, activates the x64 tools in a child process and runs the configure and build presets. The presets select the cached Clang and HIP libraries without changing the machine's PATH.

```powershell
.\scripts\build-strix-halo.ps1
# For an incremental rebuild of just the benchmark and server
.\scripts\build-strix-halo.ps1 -Targets llama-bench,llama-server -Jobs 8
```

The default build includes the benchmark, server, CLI, perplexity tool and backend tests. It uses up to eight jobs to leave room for the OS in the 32 GB host partition. The equivalent commands in an x64 Visual Studio developer shell are below.

```powershell
cmake --preset windows-gfx1151
cmake --build --preset windows-gfx1151 --parallel 8 --target llama-bench llama-server llama-cli llama-perplexity test-backend-ops
```

To upgrade, change the SDK version in the preset and setup script together, pin the new archive hash, check the DLL imports and kernel directories, and start with a fresh build directory. If the extracted SDK is damaged, remove its `.ready-*` marker and rerun setup to re-extract from the verified archive.

## Reproducible first tests

Use a clean Release build with `-DGGML_HIP=ON -DGPU_TARGETS=gfx1151 -DGGML_CUDA=OFF -DGGML_VULKAN=OFF`. Keep [HIP graphs and HIP_NO_VMM at their current ON defaults](ggml/CMakeLists.txt). Follow the [Windows HIP build instructions](docs/build.md#hip) with ROCm Clang and Ninja. Check the compiler log for `gfx1151`. Verify the running executable and the paths and versions of HIP, hipBLAS and rocBLAS DLLs. [Rulith found different runtimes](https://github.com/rulith-dev/rulith-inference/blob/4b745dfd5561c013fd9359bc6f1fa624a79342cf/docs/measuring.md#which-hip-runtime-a-build-loads) for otherwise identical builds. For Linux, use the same target and [HIP compiler selection](https://github.com/halo-box/strix-llama.cpp/blob/0d74e79f9a7c06806e15ae029ca9e3b841b21031/.github/workflows/bench-gfx1151.yml#L176-L184). Keep OS and runtime results separate.

For a follow-up microbatch sweep, run PowerShell from the worktree root after building under `build-hip`. Each invocation measures prompt processing and ordinary token generation separately in a fresh process. Repeat at `-d 30000` after the short tests pass.

```powershell
$models = Join-Path $env:USERPROFILE 'Documents\optimization\test-model-files'
$model = Join-Path $models 'Muse-Glimmer-1.5-30B-UD-Q6_K_XL.gguf'
$draft = Join-Path $models 'dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf'
foreach ($ub in 256, 512, 1024, 2048) {
    .\build-hip\bin\llama-bench.exe -m $model -ngl 99 -fa on -ctk f16 -ctv f16 -b 2048 -ub $ub -p 2048 -n 128 -d 0 -r 7 -o jsonl
}
```

Use the same model paths for an end-to-end server comparison. Start with the base arguments alone. Stop the server between variants and run the second invocation with one draft cap at a time.

```powershell
$base = @('-m', $model, '-ngl', '99', '-fa', 'on', '-ctk', 'f16', '-ctv', 'f16', '-c', '32768', '-np', '1', '-b', '2048', '-ub', '512')
.\build-hip\bin\llama-server.exe @base
# After stopping the baseline, repeat with 3, 7 and 15.
.\build-hip\bin\llama-server.exe @base --spec-type draft-dflash --spec-draft-model $draft --spec-draft-ngl 99 --spec-draft-n-max 7
```

- Confirm device selection, offloaded layers, KV allocation and actual draft configuration in the logs. Use a fixed tokenized corpus, greedy sampling, identical generation limits and fresh prompts with prompt reuse disabled. Measure startup, time to first token, prompt and generation rates separately. Use the benchmark's `samples_ts` values for medians.
- Hold power profile, clocks, background load, context depth and runtime constant. Bracket each candidate with two baseline runs and repeat surprising wins. Record cold and warm numbers, spread, peak commit and GPU memory. Compare accepted tokens per second for drafting. An isolated kernel speedup can disappear in the full model.
- Require backend operation tests for affected shapes, fixed-prompt logits and greedy output, perplexity on the same text, and long-context retrieval across window boundaries. Repeat with graphs enabled and normal asynchronous execution. Recheck Linux HIP before adopting a Windows result. Test vision separately after text is stable.
- For a later CI pass, retain Windows HIP build and hardware checks, Linux gfx1151 HIP compatibility, scheduler and allocator tests, CPU reference comparisons and Muse text, DFlash and projector smoke tests. Keep unrelated backend jobs out of the target matrix. No CI or general documentation changes are part of this research pass.

## Measured optimization outcomes (Muse Glimmer 1.5 30B, Windows HIP)

All passes were bracketed against controls on the Radeon 8060S (`gfx1151`, TheRock `10.4.0a20261225`) and verified with `test-backend-ops` and 16K 3-needle retrieval. Detailed logs live in `optimization/` and pinned runtime settings in `model-settings/muse-glimmer-1_5-Unsloth-Q6_K_XL.txt`.

- **Accepted**:
  - `-b 2048 -ub 2048` microbatch sweep (`optimization/muse-glimmer-microbatch-sweep.md`): +14.3% to +16.5% PP 2048 with bit-for-bit greedy parity.
  - `251a8f65f` (`mmvq.cu`): RDNA3.5 single-token decode `calc_nwarps` (`Q8_0=16`, `Q6_K=8`), +5.4% to +5.6% TG 128 (`8.69-8.79 tok/s`, ~95-96% of isolated shader BW ceiling).
  - `bbefa098d` (`mmvq.cu`): RDNA3.5 multi-column MMVQ tuning (`Q8_0` up to `n<=8` with `8/4` warps, `Q6_K` `4` warps) + DFlash2 (`cap 15, p_min 0.35 / 0.50`), cutting `M=8` verify latency `144.5 -> 137.4 ms`.
  - `03c918d82` (`mmq.cu`): Route `Q8_0` above `n=512` to `dequant + hipBLAS` FP16 WMMA on `RDNA3_5`, +9.33% PP 2048 (`d=0`: `547.5 tok/s`), +8.89% PP 2048 (`d=30,000`: `467.0 tok/s`), +8.6% 16K server prefill (`507.1 tok/s`, bit-for-bit greedy match).
  - `f79639ed1` (`mmq-config-rdna3-5.cuh`, `mmq.cuh`, `mmq-few.cu`): `Q8_0` `J=16` Stream-K for narrow-row projections and `Q6_K` `mmq_few_wmma` range `(9, 16)` (keeping `Q6_K` on `MMVQ` through `n=8`), improving `M=6..16` target verify by +1.5% to +6.8% (`-8.6 ms` at `M=6`, `-5.7 ms` at `M=8`, `-2.1 ms` at `M=16`) and end-to-end 6-prompt DFlash2 to `22.91 tok/s` (`38.51 tok/s` on 16K 3-needle retrieval at `p_min 0.50`, `3/3` needles).
- **Rejected or deferred after measurement**:
  - Halo Box `mul_mat_vec_q_fq` fused decode kernel: -3.0% regression on Muse TG 128 (upstream `norm.cu` already fuses `Q8_1` scratch quantization).
  - Shape-keyed HIP graph cache: neutral (-0.08%) on DFlash2.
  - `Q6_K` MMQ above `n=256`: -15.3% to -26.0% prefill regression vs `hipBLAS`.
  - `F32`-output `hipBLAS` F16 GEMM on `RDNA3_5`: stalled in rocBLAS/Tensile.
  - Rulith `glim_mask_bounds` SWA scan: ~2.3% max ceiling on Muse's default compact 4,096-cell ISWA ring, and wrapped rings collapse contiguous `[KV_min, KV_max]` bounds.
  - Halo Box 18-file UMA input ring: upstream `#30685` (`fast_async_host_input`) already reduces host-input copy+sync overhead to `0.07%` (`PP 2048 d=0`), `0.18%` (`PP 2048 d=30K`), `0.39%` (`TG 128`), and `1.25%` (`DFlash2`); deferred until upstream `#27311` lands cleanly.
