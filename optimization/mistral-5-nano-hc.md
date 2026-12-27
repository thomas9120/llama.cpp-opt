# Mistral 5 Nano: hyper-connection conversion plan

Phase 1 is implemented. See [measurements and output checks](mistral-5-nano-hc-results.md) for the results and the differences from this plan. The mix view needs a transpose, and the original matrix path handles unsupported devices and LoRA.

Target: replace the per-layer F32 GEMMs and adds that read and write the
three residual streams in `src/models/nemochonk.cpp` with the existing
`ggml_dsv4_hc_pre` / `ggml_dsv4_hc_post` ops. Profile evidence (PP 2048,
ubatch 2048): HC GEMMs 127.6 ms/graph (7.4%) plus `l_out` adds 43.8 ms
(2.5%). Ceiling ~10% of the graph; realistic recovery 5-8% end to end.

## Facts that make this graph-only

- The CUDA kernels in `ggml/src/ggml-cuda/dsv4-hc.cu` loop over `hc` from
  the tensor shape. The `DSV4_HC = 4` hardcode exists only in the
  `dsv4_hc_comb` kernel (CUDA and CPU), which Nano never builds: Nano has
  no Sinkhorn mix, `comb` is the raw 3 x 3 `hc_*_mix` matrix.
- CPU dispatch for HC_PRE / HC_POST is generic in `hc`. No `ggml/`
  changes are needed.
- The MTP block (`build_mtp`) uses plain residual adds and is untouched.
- Current `read`/`write` semantics map exactly:
  - read: `sum_h streams[h] * read_weight[h]`, then RMS norm.
  - write: `new_stream[dst] = sum_src mix[dst, src] * streams[src]
    + write_weight[dst] * update`, which is `hc_post` with
    `post = write_weight` and `comb = transpose(mix)` in ggml dimension order.

## Traps

1. Layout. Current `streams` is `[3, n_embd*n_tokens, 1, 1]` (stream
   fastest). `hc_pre` wants `x [n_embd, hc, n_tokens]` and `hc_post`
   returns `[n_embd, hc, n_tokens]`. Rebuild the initial repeat as
   `ggml_repeat_4d` of `reshape_3d(x, n_embd, 1, n_tokens)` to target
   `[n_embd, n_stream, n_tokens, 1]`. The kernels take strides, so the
   fresh contiguous layout is fine.
2. Weight broadcasts. Nano weights are 1D `[3]` and 2D `[3, 3]`, while
   the ops want `[hc, n_tokens]` and `[hc, hc, n_tokens]`. Use
   `ggml_view_2d(ctx0, w, hc, n_tokens, 0, 0)` (zero token stride) and
   `ggml_transpose(ctx0, ggml_view_3d(ctx0, mix, hc, hc, n_tokens, mix->nb[1], 0, 0))`.
   A plain `reshape` would read out of bounds.
3. Not bit-exact. `hc_pre` sums the three streams in `ih` order; the
   hipBLAS GEMM reduction order is not guaranteed to match. Validate by
   token agreement and perplexity tolerance, not by hash equality.
   The GDP q-skip bar does not apply here.

## Implementation in `src/models/nemochonk.cpp`

1. Use the new stream layout when both `cparams.fused_dsv4_hc_pre` and `cparams.fused_dsv4_hc_post` are enabled and no LoRA is active. Otherwise keep the original layout and `build_lora_mm` path.
2. In `read()`, call `ggml_dsv4_hc_pre` with the broadcast weights and keep the existing `build_norm` call.
3. In `write()`, call `ggml_dsv4_hc_post` with the broadcast weights and transposed mix view. Keep `cb(streams, "l_out", il)`.
4. Register the fused layer nodes for the existing device probes. Leave `dsv4-hc.cu`, DeepSeek-V4 and the MTP graph unchanged.

## Validation and measurement

- Build with `scripts/build-strix-halo.ps1`.
- Compare greedy token IDs on fixed prompts, check `llama-perplexity` on a fixed file and run a CPU smoke test with `llama-bench -ngl 0 -dev none -nopo 1 -nkvo 1`. The `-d` flag sets the cached depth.
- Benchmarks (same protocol as the GDP table): PP 512 / 2048 / 4096,
  depth 30000, TG 128, median of run medians.
- Use the merged profiler to confirm the `3x1` / `3x3` / `1x3` F32 GEMM buckets and `l_out` adds are gone.
  Success gate: PP 2048 gain at or above ~3%; below that, the kernels
  are not the bottleneck and phase 2 is pointless.

## Phase 2 (only if phase 1 is short of the ceiling)

The [three-stream write experiment](mistral-5-nano-hc-post-3.md) compared scalar and vectorized kernels. The scalar kernel is the current candidate.

Fuse the RMS norm into `hc_pre` (Rulith `hc_pre_norm_3` style: stream
read + norm + gamma in one kernel) and vectorize `hc_post_3`. This is a
new kernel, not graph work, and should be a separate change after phase
1 is measured. F16 HC reads (Gufo +1.4% at 8K) are a later option.
