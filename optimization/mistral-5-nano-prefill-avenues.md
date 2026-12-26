# Mistral 5 Nano: remaining prefill avenues

This note collects prefill work present in Rulith Inference 0.10.0 and Gufo that is not in this fork yet. The target model still has 359 Q8_0 tensors, 52 MXFP4 expert tensors and F32 small tensors. The current adaptive-tile build measures about 1,110-1,116 tok/s at PP 2048 with ubatch 2048.

## Quick Q8_0 probe

Upstream sends dense Q8_0 matrix multiplies to hipBLAS once the batch is above 512 on RDNA3.5. I temporarily changed that threshold to keep dense Q8_0 on the existing MMQ kernel at ubatch 2048. The probe measured 1,124.6 tok/s against 1,116.0 / 1,110.2 tok/s for the default build, about +0.8-1.3% and close to run spread. The change was reverted and the binaries were rebuilt. Changing the dispatch threshold is not the missing speedup; Rulith uses its own dequantizing WMMA kernel instead.

## 1. Finish the MXFP4 expert up-pack

The current expert packing still lets the up projection write its F32 output, then the down projection's quantizer reads it back while applying the cap and squared ReLU. At 2048 tokens, 10 selected experts and 4096 channels, that F32 output is 320 MiB per MoE layer. Writing it and reading it back is 640 MiB per layer, or about 16.3 GiB across the 26 MoE layers of a 2048-token pass.

Rulith's [mxfp4_up_pack](https://github.com/rulith-dev/rulith-inference/blob/4b745dfd5561c013fd9359bc6f1fa624a79342cf/patches/apply_ggml_cuda.py#L1762-L1946) computes the up tile into LDS, applies the capped squared ReLU there, and writes packed `block_q8_1_mmq` rows directly. The down projection reads those rows using the shared route map. The F32 up tensor is never written or read, and the separate quantize launch disappears. The compact routing, shared route map and adaptive widths that this needs are already in [mmq.cu](../ggml/src/ggml-cuda/mmq.cu) and [mmq.cuh](../ggml/src/ggml-cuda/mmq.cuh). This is the smallest remaining Rulith change with a clear traffic reduction.

## 2. Dense Q8_0 prefill WMMA and F32 router

Rulith runs with `LLAMA_MMB=1` and replaces dense Q8_0 GEMMs at 512 tokens and above with its [mmb.cu](https://github.com/rulith-dev/rulith-inference/blob/4b745dfd5561c013fd9359bc6f1fa624a79342cf/patches/files/ggml/src/ggml-cuda/mmb.cu). Each thread loads Q8_0 rows, dequantizes them to BF16 in registers/LDS, and runs BF16 WMMA against cached BF16 activations. The same infrastructure caches conversions across matrices that read the same activation, pads activation rows when their byte stride is a multiple of 4 KiB, and has a two-term BF16 split kernel for F32 matrices such as the 3072 x 512 router.

The current fork has no `mmb.cu`; all dense Q8_0 work at ubatch 2048 goes to hipBLAS. The dense Q8_0 set includes the GDP and MQA projections, dense FFN layers, shared expert up/down and latent up/down. Rulith's release reports 1,412-1,432 tok/s at PP 2048 on the same architecture and tensor-type mix (its model is a four-part MXFP4-Q8_0 conversion), with MMB enabled for all dense Q8_0 work. This is the largest remaining Rulith avenue.

Rulith's dead-ends file also rejects making persistent BF16 copies of the Q8_0 weights: that doubles weight reads and was 10% slower. The gain comes from dequantizing each weight tile on the fly, not from a persistent copy.

## 3. Hyper-connection graph and 3-stream kernels

The current [nemochonk.cpp](../src/models/nemochonk.cpp) reads and writes the three residual streams with small matrix multiplies and adds. Rulith's [nemochonk.cpp](https://github.com/rulith-dev/rulith-inference/blob/4b745dfd5561c013fd9359bc6f1fa624a79342cf/patches/files/src/models/nemochonk.cpp) builds `ggml_dsv4_hc_pre` / `ggml_dsv4_hc_post` instead, and adds three-stream specializations: `hc_pre_norm_3` fuses the stream read, RMS norm and gamma multiply, and `hc_post_3` keeps all three residual streams live while applying the 3 x 3 mix. This removes tiny GEMMs, broadcasts and elementwise launches in every layer. The base `DSV4_HC_PRE` / `DSV4_HC_POST` ops and generic kernels already exist in this fork's [dsv4-hc.cu](../ggml/src/ggml-cuda/dsv4-hc.cu); the model graph does not use them yet.

## 4. GDP prefill prologue

Upstream already fuses the state concat, convolution and SiLU into one `ssm_conv_state` kernel. What remains separate in prefill is the q/k L2 normalization and the padded layout required by the recurrent kernel. Rulith's [gdn-conv.cu](https://github.com/rulith-dev/rulith-inference/blob/4b745dfd5561c013fd9359bc6f1fa624a79342cf/patches/files/ggml/src/ggml-cuda/gdn-conv.cu) adds a GDP layout pass that computes convolution, SiLU and both q/k norms in one kernel and writes the padded q/k/v layouts directly. Rulith notes the two norms alone read and write about 67 MB each per layer at 8192 tokens, plus the copies and pads they replace. This is smaller than the expert and dense paths but affects all GDP layers.

Gufo goes one step further and folds the convolution into the GDP projection GEMM epilogue (`GemmQ8GdpConv`), so the projection output for conv channels is consumed from registers instead of written to memory first.

## 5. Gufo kernel directions

Gufo's [NemoChonk prefill source](https://github.com/gufo-org/gufo/blob/8f724e34bb57f170daa0015be6e82c20ebe87ba2/src/models/nemochonk_nano/hip/nemochonk_prefill.hip) and [experiment log](https://github.com/gufo-org/gufo/blob/8f724e34bb57f170daa0015be6e82c20ebe87ba2/docs/internal/models/nemochonk-nano/EXPERIMENTS.md) contain ideas beyond Rulith:

- F16 WMMA GEMMs with exact integer weights and block scales. Dense Q8_0 folds the block scale into F16 weights and keeps accumulators in F32; MXFP4 experts can fold each block's E8M0 scale into an F16 lookup table because every non-zero MXFP4 value times the scale is an exact F16 within the checked exponent range. Gufo measured dense Q8_0 shape gains of 8-32% after folding scales and dropping the per-block scale FMAs, with `gdp_proj` at 38.62 TF/s and `dense_up` at 38.94 TF/s. Their standalone test found scaled INT8 WMMA at only 24.2 TOPS against about 38.9 TF/s for the F16 WMMA kernel. This is the main alternative to the current Q8_1 MMQ int8 path for MXFP4 experts.
- Half-wave weight fragments and register-weight streaming. A WMMA computes even rows in lanes 0-15 and odd rows in lanes 16-31 from a shared weight fragment; the half-waves exchange results with `v_permlanex16`, so one weight decode serves two WMMAs. Gufo reports 2.3 vector instructions per WMMA in the dense loop against 4-5 before, and +3-5% end-to-end from the register/occupancy changes.
- Chunk-major MXFP4 weight repack at load. Each 128-value chunk of an expert's rows is stored contiguously, planes padded to 256 bytes, and negative zero is stored as positive zero. Gufo measured PP 2048 from 2,049 to 2,169 tok/s (+5.9%) and expert down from 8.2 to 6.4 ms per layer at 2048 tokens. This requires updating every MXFP4 reader, including decode, so it is a larger layout change.
- Activation row padding. Gufo pads activation rows by 64 floats when K is a multiple of 256. Their dense kernel went from 20 to 33 TF/s at K=4096, 19 to 26 at K=12288 and 24 to 29 at K=1536 by avoiding cache-set and DRAM-channel conflicts. Rulith applies the same idea in `mmb_pad_ld` for BF16 activation rows. This is cheap to include in a new dense WMMA kernel.
- F16 intermediates and fused epilogues. Gufo rounds activations to F16 once for GEMMs, writes the MoE hidden rows between up and down as F16, and fuses ReLU2 and F16 output stores into GEMM epilogues. It reports +1.4% at 8K from F16 HC reads, gated GDP norm, MoE latents and FFN hidden rows alone.
- GDP recurrence and attention prefill kernels. Gufo's staged LDS recurrence cut 97.8 to 76.5 ms per 4096-token pass; key/value prefetch, XOR-swizzled LDS and V transposition cut attention from 50.5 to 33.9 ms. These matter more as context grows.
- Long-context indexer and TopK. Gufo cut the 64K indexer from 1,268 to 608 ms with 32-token tiles, swapped A/B and contiguous 64-key tile order, and improved TopK with histogram/radix passes. Note that at PP 2048 the model skips the lightning indexer because `top_k` equals 2,048; these changes only pay on prompts longer than 2048.
- Side-stream overlap. Gufo runs latent down and the shared expert on a second stream beside the router and routed experts, reporting +2.1% at PP 2048 and +3.2% at PP 512. This needs multi-stream scheduling in the backend and is a larger integration risk.

## Suggested order

1. Fuse the MXFP4 up projection directly into the packed down input.
2. Port Rulith's dense Q8_0 BF16 WMMA path and the F32 router split kernel.
3. Move the NemoChonk graph to the existing DSV4 hyper-connection ops and add Rulith's three-stream pre+norm and post kernels.
4. Add the GDP prologue q/k norm and padded layout fusion.
5. If a larger jump is wanted after those, implement a Gufo-style F16 WMMA MXFP4 expert prefill path with folded scales, chunk-major layout and register-weight streaming.

## Sources

- Rulith Inference 0.10.0 commit `4b745dfd5561c013fd9359bc6f1fa624a79342cf`: `docs/engine.md`, `docs/results.md`, `docs/dead-ends.md`, `tools/manager.py`, and the files above.
- Local Gufo checkout commit `8f724e34bb57f170daa0015be6e82c20ebe87ba2`: `src/models/nemochonk_nano/hip/`, `docs/internal/models/nemochonk-nano/EXPERIMENTS.md`, `docs/internal/models/nemochonk-nano/README.md`.
