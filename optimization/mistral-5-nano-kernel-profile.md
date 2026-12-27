# Mistral 5 Nano: local kernel profile (gfx1151, HEAD 2bcfd1b8e)

First local per-op profile for this fork. No external profiler is installed in
the TheRock SDK, so the profile worktree adds a temporary, env-gated
hipEvent bracket around every node dispatch in
`ggml/src/ggml-cuda/ggml-cuda.cu` (`GGML_CUDA_PROFILE=1`). It requires
`GGML_CUDA_DISABLE_GRAPHS=1` so nodes launch individually; fused groups are
timed as one span attributed to the first node. `GGML_CUDA_PROFILE_SKIP=<n>`
drops the first n graph calls (first-call hipBLAS heuristics are otherwise
~300 ms on one F32 shape). Aggregates are written by `profile-analysis.py`
from `build-hip/profile-*.txt`.

Model: the Unsloth UD-Q4_K_XL shards in
`C:/Users/pegas/Documents/Llama/LLama-GUI/models/unsloth_NemoChonk-Nano-95B-A7B-Preview-GGUF`.
SHA-256 of both shards and the MTP draft match the recorded baselines exactly.
GGUF metadata: 40 blocks, `embedding_length` 3072, `moe_latent_size` 768,
32 GDP layers, 8 MQA layers, 28 MoE layers, 4 dense-FFN layers, 512 experts
(10 used), indexer top_k 2048. Counts below come from the profile call
counts, not from the metadata pattern.

Setup: Windows 11, Ryzen AI Max+ 395, Radeon 8060S (gfx1151), 96 GB GPU
allocation, TheRock 10.4.0a20261225, `-ngl 99 -t 8 -fa on -ctk f16 -ctv f16`,
`--no-warmup`, first rep skipped, two steady graphs profiled per case.
Kernel-event totals match wall time (PP 2048: 1,733 ms/graph summed vs
1,761 ms llama-bench), so the shares are representative.

## PP 2048, ubatch 2048 (1,733 ms/graph, 1,163 tok/s steady)

| Category | ms/graph | Share | Note |
| --- | ---: | ---: | --- |
| Dense Q8_0 MUL_MAT (hipBLAS) | 638.2 | 36.8% | 20-27 TF/s on large shapes, 0.9 TF/s on 3072x24 alpha |
| MXFP4 expert pair (up+down fused) | 415.1 | 24.0% | one node, 7.42 ms/call, 34.8 TFLOPS int8 |
| F32 MUL_MAT (HC + router/indexer) | 198.1 | 11.4% | HC GEMMs 127.6 ms; F32 3072x512 at 2.6 TF/s |
| GDP conv/prologue glue | 152.6 | 8.8% | CONCAT 72.5, conv_input 46.4, PAD 33.2 |
| GDP recurrence (GATED_DELTA_NET) | 137.7 | 7.9% | 4.30 ms/layer, 2.10 us/token/layer |
| Other (norms, elementwise, copies) | 174.4 | 10.1% | includes RMS_NORM 35.0 + ADD 89.2 |
| Flash attention | 17.3 | 1.0% | depth 0 |

The `ffn_moe_up` span includes both expert projections:
`ggml_cuda_mxfp4_expert_pair` launches the packed up kernel and the down
kernel from one graph node, so the down projection has no separate entry.

## PP 4096, ubatch 4096 (3,615 ms/graph)

Dense Q8_0 33.9%, MXFP4 pair 24.9%, F32 MUL_MAT 11.2%, GDP recurrence 8.5%,
GDP glue 8.4%, other 10.0%, flash attention 1.6%, indexer 1.6%.
Recurrence is 9.60 ms/layer (2.34 us/token/layer) - roughly linear in tokens.

## PP 512, ubatch 512 (507 ms/graph)

MXFP4 pair 35.0% (avg 10 rows/expert, tile utilization dominates), dense
Q8_0 35.6%, F32 MUL_MAT 7.2%, GDP glue 7.0%, recurrence 6.4%,
flash attention 0.6%. The expert pair is the small-batch bottleneck.

## PP 512 at depth 30,000 (695 ms/graph)

Dense Q8_0 26.0%, MXFP4 pair 24.6%, flash attention 21.2% (147.6 ms),
indexer 7.6% (LIGHTNING_INDEXER 32.0 + TOP_K 18.4), other 5.5%,
F32 MUL_MAT 5.3%, GDP glue 5.1%, recurrence 4.7%. Depth cost is
attention + indexer, not GDP or experts.

## What this changes about the ranking

1. Hyper-connections move to the top. HC read/write/mix are plain F32
   GEMMs over 6.3M elements at 0.1-0.3 TF/s: 127.6 ms (7.4%) at PP 2048,
   plus 43.8 ms (2.5%) of `l_out` adds. The generic `DSV4_HC_PRE` /
   `DSV4_HC_POST` kernels already exist; switching the graph to them is
   graph-only work with a ~10% ceiling, larger than the completed GDP
   q-skip (+1.2%) and the entire GDP recurrence bucket (7.9%).
2. Dense Q8_0 stays the largest bucket (36.8%), but hipBLAS already runs
   20-27 TF/s on the big shapes, so a new WMMA kernel must beat that, not
   Gufo's 38.9 TF/s isolated number. The F32 router/indexer GEMM at
   2.6 TF/s (70.5 ms, 4.1%) is the cheapest dense win. The dense
   `12288x3072` down shape is pathological at T >= 2048 (11.4 TF/s vs
   21.0 at T=512) - worth a shape probe before a full WMMA port.
3. MXFP4 pair is 24-35% and compute-bound (34.8 TFLOPS, 88 MB of weights).
   Chunk-major repack remains a real but second-order lever (~5% ceiling
   by Gufo's numbers); its blast radius is unchanged.
4. GDP: recurrence is only 7.9% and glue is 8.8%. The prologue fusion
   (CONCAT/PAD/norms into one kernel writing padded layouts) has the
   bigger ceiling, but the earlier local attempt was neutral - re-attempt
   only with the layout writes included. Staged-LDS recurrence is a
   ~2% end-to-end lever at PP 4096 if Gufo's 22% transfers.
5. Long-context work (attention, indexer, TopK) matters only at depth:
   flash attention + indexer are 28.8% at depth 30,000 and 2.6% at
   depth 0. Keep last for PP 2048, first if depth throughput is a goal.

## Reproduce

Build the profile branch, then per case (skip the first graph):

```powershell
.\scripts\build-strix-halo.ps1 -Jobs 10 -Targets llama-bench
$env:GGML_CUDA_PROFILE=1; $env:GGML_CUDA_DISABLE_GRAPHS=1
$env:GGML_CUDA_PROFILE_SKIP=1   # 59 for the depth case
$env:GGML_CUDA_PROFILE_FILE="build-hip\profile-pp2048-ub2048.txt"
.\build-hip\bin\llama-bench.exe -m <shard1> -ngl 99 -t 8 -fa on -ctk f16 -ctv f16 -b 2048 -ub 2048 -p 2048 -n 0 -r 3 --no-warmup -o jsonl
python profile-analysis.py
```

Depth case: `-b 2048 -ub 512 -p 512 -d 30000 -r 2` with
`GGML_CUDA_PROFILE_SKIP=59` (59 depth-build graphs, then 2 timed graphs).
