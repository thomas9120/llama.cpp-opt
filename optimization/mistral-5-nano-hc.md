# Mistral 5 Nano: hyper-connection conversion plan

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
    `post = write_weight` and `comb = mix`.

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
   `ggml_view_3d(ctx0, mix, hc, hc, n_tokens, mix->nb[1], 0, 0)`.
   A plain `reshape` would read out of bounds.
3. Not bit-exact. `hc_pre` sums the three streams in `ih` order; the
   hipBLAS GEMM reduction order is not guaranteed to match. Validate by
   token agreement and perplexity tolerance, not by hash equality.
   The GDP q-skip bar does not apply here.

## Implementation (one file: `src/models/nemochonk.cpp`)

1. Replace the `streams` repeat with the `[n_embd, n_stream, n_tokens]`
   form above.
2. `read()`: when `cparams.fused_dsv4_hc_pre`, call
   `ggml_dsv4_hc_pre(ctx0, streams, view_2d(weights, hc, n_tokens, 0, 0))`
   and keep the existing `build_norm` call. Otherwise fall back to the
   manual per-stream `view_2d` + `mul` + `add` sum (the DeepSeek-V4
   fallback pattern).
3. `write()`: when `cparams.fused_dsv4_hc_post`, assign
   `streams = ggml_dsv4_hc_post(ctx0, update, streams,
   view_2d(weights, hc, n_tokens, 0, 0),
   view_3d(mix, hc, hc, n_tokens, mix->nb[1], 0, 0))`.
   Otherwise keep a manual 3 x 3 mix + gated-add fallback. Keep
   `cb(streams, "l_out", il)`.
4. Gate on the existing `cparams.fused_dsv4_hc_pre` / `_post` flags so
   backends without the ops keep the manual path. Do not touch
   `dsv4-hc.cu`, DeepSeek-V4, or the MTP graph.

## Validation and measurement

- Build with `scripts/build-strix-halo.ps1`.
- Correctness: greedy `llama-cli` token comparison on several fixed
  prompts (expect agreement or only last-bit divergence), plus
  `llama-perplexity` on a fixed file within tolerance; CPU-backend smoke
  (`-d CPU`) to exercise the CPU kernels.
- Benchmarks (same protocol as the GDP table): PP 512 / 2048 / 4096,
  depth 30000, TG 128, median of run medians.
- Re-profile on the profile branch (cherry-pick the change) to confirm
  the `3x1` / `3x3` / `1x3` F32 GEMM buckets and `l_out` adds are gone.
  Success gate: PP 2048 gain at or above ~3%; below that, the kernels
  are not the bottleneck and phase 2 is pointless.

## Phase 2 (only if phase 1 is short of the ceiling)

Fuse the RMS norm into `hc_pre` (Rulith `hc_pre_norm_3` style: stream
read + norm + gamma in one kernel) and vectorize `hc_post_3`. This is a
new kernel, not graph work, and should be a separate change after phase
1 is measured. F16 HC reads (Gufo +1.4% at 8K) are a later option.
