# GFX1151 optimization inventory

This snapshot covers the Windows ROCm/HIP fork at `backup/gfx1151-2026-12-28` (`d52929ddf`). The incoming upstream commit is `4ce0974e7`. Both branches descend from `b65472f40`. See the [pre-merge measurements](optimization/sync-2026-12-28.md) for the comparison baseline.

## Resolve the kernel conflicts first

Paths in this section are relative to `ggml/src/ggml-cuda/`.

| File | Fork behavior to preserve | Upstream change and checks |
| --- | --- | --- |
| `mmvq.cu` | On RDNA 3.5, single-column decode uses 8 warps for Q6_K and 1 otherwise. MXFP4 uses 2 rows per block and other types use 1. For multiple columns, Q8_0 uses 8 warps through 5 columns and 4 above, Q6_K uses 4 and other types use 1. | Map these settings into the configuration refactor in `8899c4972`. Check decode and DFlash2 verification at 1, 2, 5 and 6 columns. See [Nano decode](optimization/mistral-5-nano-decode-mmvq.md) and [Muse decode](optimization/muse-glimmer-decode-mmvq.md). |
| `mmq.cu` | MXFP4 expert projections reuse routes, adapt tile width and can fuse the up projection, capped squared ReLU and Q8_1 packing for the down projection. Skipped routes must produce zero output. | Review the MoE pipeline in `5f7397193` alongside route lifetimes, tile layout and fallback dispatch. Compare sparse and dense expert loads, partial tiles and skipped routes. See [route reuse](optimization/mistral-5-nano-route-reuse.md), [tiles](optimization/mistral-5-nano-adaptive-tiles.md) and [packing](optimization/mistral-5-nano-mxfp4-up-pack.md). |

The third conflict is in `AGENTS.md`. Review fork instructions separately from kernel changes.

## Other paths to verify

| Area | Fork behavior and checks |
| --- | --- |
| Prefill dispatch | Check the RDNA 3.5 Q8_0 hipBLAS crossover above 512 in `mmq.cu`, J=16 stream-K in `mmq-config-rdna3-5.cuh` and Q6_K few-row range 9-16 in `mmq-few.cu`. Test just inside and outside each boundary. See [Muse prefill](optimization/muse-glimmer-prefill-and-spec.md). |
| F32 router | Review `mm.cu` and `mm.cuh` for F16 compute on eligible RDNA 3.5 F32 GEMMs with at least 128 columns. Check numerical error and routing around the threshold. See [router measurements](optimization/mistral-5-nano-f32-router-gemm.md). |
| Activation fusion | Check `fusion.cu`, `softcap.cu`, `quantize.cu` and their declarations against `mmq.cuh`. Compare fused and unfused capped squared ReLU outputs and packed scales. |
| Hyper-connections | Trace `src/models/nemochonk.cpp` through the DSV4 HC graph operations to `dsv4-hc.cu`. Check fused pre plus RMS norm and the three-stream post kernel against the fallback. See [HC results](optimization/mistral-5-nano-hc-results.md). |
| GDP | Preserve one convolution per projection in NemoChonk and skipped padded query loads in `gated_delta_net.cu`. Check prompt processing and subsequent decode. See [convolution split](optimization/mistral-5-nano-gdp-conv-split.md). |
| Draft head | `LLAMA_NEMOCHONK_MTP_ROWS` opts into a draft-only Q8_0 prefix in `src/models/nemochonk.cpp`. A valid prefix is a positive multiple of 1024 below vocabulary size, with no LoRA or scales. Check omitted logits stay at negative infinity, token IDs stay unchanged and the default uses the full head. Compare acceptance and throughput separately. |
| Profiling | `ggml-cuda.cu` supports per-node timing with `GGML_CUDA_PROFILE=1` and `GGML_CUDA_DISABLE_GRAPHS=1`. Keep both unset for normal performance comparisons. See [kernel profile](optimization/mistral-5-nano-kernel-profile.md). |

## Integration checklist

- [x] Record the GPU, driver, HIP runtime, build flags, model hashes and commands. For the integration build, use the [Strix Halo build script](scripts/build-strix-halo.ps1) in a separate worktree and match the recorded settings.
- [x] Measure [Mistral 5 Nano](optimization/mistral-5-nano-baseline.md) and [Muse-Glimmer](optimization/muse-glimmer-baseline.md) on the fork before merging. Record prompt and generation tokens/s, peak memory and speculative acceptance where applicable.
- [x] Inspect shared edits, including GPU code and `tests/test-backend-ops/{fusion,gemm,other}.cpp`. The sync keeps the fork's `AGENTS.md`, Strix Halo presets, ROCm configuration and workflows. The new ignore exception allows tuning data logs.
- [x] Build the integration branch and run HIP backend tests. See [integration results](optimization/sync-2026-12-28.md#integration-results) for output comparisons, repeat measurements and test limitations.

## Resolution in 0ed8e8289

The RDNA 3.5 launch settings now live in `ggml/src/ggml-cuda/mmvq-config-rdna3-5.cuh`. Q8_0 columns 7 and 8 are in the main table so dense and expert lookups can both use them. The expert lookup still limits Q6_K to four columns. The new upstream `mmvq.cu` reads the table for host and device dispatch.

In `mmq.cu`, the HIP MXFP4 tile override runs when no staged pipeline was selected. The incoming two-stage path requires Blackwell MMA. The RDNA 3.5 route reuse, packing, adaptive tile widths and skipped-route handling remain in place.
