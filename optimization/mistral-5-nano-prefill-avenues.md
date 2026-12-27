# Mistral 5 Nano: remaining prefill avenues

This note collects prefill work present in Rulith Inference 0.10.0 and Gufo that is not in this fork yet. The target model still has 359 Q8_0 tensors, 52 MXFP4 expert tensors and F32 small tensors. The fused MXFP4 up-pack is implemented in commit `9bef24033`. The fresh pre-GDP control measured 1,158.980 tok/s at PP 2048 with ubatch 2048; the narrow GDP result is recorded below.

## Updated implementation ranking

This ranking supersedes the original catalog order below. It is based on the current source, the Nano GGUF metadata, the recorded Rulith/Gufo measurements, and the local kernel profile at HEAD `2bcfd1b8e` ([mistral-5-nano-kernel-profile.md](mistral-5-nano-kernel-profile.md)). It is not a new benchmark result. The numbered catalog retains its original research labels.

1. Completed the graph conversion to the existing DSV4 HC operations. [Matched HC measurements](mistral-5-nano-hc-results.md) put PP 2048 at 1,173.77 tok/s before and 1,227.15 tok/s after (+4.55%). Greedy outputs can change. Follow-up experiments measured the [three-stream write](mistral-5-nano-hc-post-3.md) and [fused read with RMS normalization](mistral-5-nano-hc-pre-norm-3.md) separately.
2. Prototype dense Q8_0 WMMA next. The F32 router GEMM is done: [the F16 compute type for large F32 GEMMs](mistral-5-nano-f32-router-gemm.md) put PP 2048 at 1,253.97 tok/s before and 1,306.13 tok/s after (+4.1%), and the router bucket fell from 74.3 to 11.9 ms per graph. Greedy outputs can change. Dense Q8_0 is still the largest bucket at 39.0% of PP 2048, but hipBLAS already runs 20-27 TF/s on the large shapes, so a new WMMA kernel must beat that and not just Gufo's isolated 38.9 TF/s. The cheapest remaining dense probe is the pathological `12288x3072` down shape: 11.4 TF/s at T >= 2048 against 21.0 TF/s at T = 512. The `4096x3072` shape is the second weak one at 16.9 TF/s against 24.2 TF/s for its `3072x4096` sibling.
3. Evaluate chunk-major MXFP4 weight repack as a separate layout project. The fused expert pair is 24.0% at PP 2048 and 35.0% at PP 512 and is compute-bound (34.8 TFLOPS, 88 MB of weights), so repack is a second-order lever. Gufo measured +5.9% at PP 2048, but this fork must update every MXFP4 reader and account for repack memory and the decode fallback.
4. GDP prefill prologue, then the 24-head recurrence. The channel concat is done: [the split convolution](mistral-5-nano-gdp-conv-split.md) removed the two `CONCAT` copies of the three projections, put PP 2048 at 1,306.13 tok/s before and 1,369.48 tok/s after (+4.9%) and is bit-exact. The remaining glue is the PAD and the q/k norms, 4.2% of PP 2048 against 8.8% for the recurrence. The earlier norm fusion was neutral and was reverted, so a re-attempt needs the padded-layout writes included. Staged-LDS recurrence is only about 2% end to end at PP 4096 if Gufo's 22% transfers. Rulith's R16 padded-query path is a smaller port, but its scaled-state arithmetic requires token and logit validation.
5. Add the remaining Gufo directions only after the paths above have measured results. Long-context work stays last for PP 2048: flash attention plus the indexer are 28.8% of the graph at depth 30000 against 2.6% at depth 0.

## Quick Q8_0 probe

Upstream sends dense Q8_0 matrix multiplies to hipBLAS once the batch is above 512 on RDNA3.5. I temporarily changed that threshold to keep dense Q8_0 on the existing MMQ kernel at ubatch 2048. The probe measured 1,124.6 tok/s against 1,116.0 / 1,110.2 tok/s for the default build, about +0.8-1.3% and close to run spread. The change was reverted and the binaries were rebuilt. Changing the dispatch threshold is not the missing speedup; Rulith uses its own dequantizing WMMA kernel instead.

## 1. Completed: MXFP4 expert up-pack

Implemented in commit `9bef24033` and documented in [mistral-5-nano-mxfp4-up-pack.md](mistral-5-nano-mxfp4-up-pack.md). On supported RDNA3.5 HIP paths, the up projection applies the cap and squared ReLU in shared memory and writes packed Q8_1 rows directly for the down projection. The F32 up output and separate quantization launch are eliminated; unsupported shapes retain the previous path.

This ports the idea from [Rulith's mxfp4_up_pack](https://github.com/rulith-dev/rulith-inference/blob/4b745dfd5561c013fd9359bc6f1fa624a79342cf/patches/apply_ggml_cuda.py#L1762-L1946), using our existing compact routing, shared route map and adaptive widths in [mmq.cu](../ggml/src/ggml-cuda/mmq.cu) and [mmq.cuh](../ggml/src/ggml-cuda/mmq.cuh). The original traffic estimate and matched measurements are in the up-pack report.

## 2. Dense Q8_0 prefill WMMA and F32 router

The F32 router part is implemented: [mistral-5-nano-f32-router-gemm.md](mistral-5-nano-f32-router-gemm.md). Large F32 GEMMs on RDNA 3.5 now use the F16 cuBLAS compute type instead of SGEMM. The dense Q8_0 WMMA work below is still open.

Rulith runs with `LLAMA_MMB=1` and replaces dense Q8_0 GEMMs at 512 tokens and above with its [mmb.cu](https://github.com/rulith-dev/rulith-inference/blob/4b745dfd5561c013fd9359bc6f1fa624a79342cf/patches/files/ggml/src/ggml-cuda/mmb.cu). Each thread loads Q8_0 rows, dequantizes them to BF16 in registers/LDS, and runs BF16 WMMA against cached BF16 activations. The same infrastructure caches conversions across matrices that read the same activation, pads activation rows when their byte stride is a multiple of 4 KiB, and has a two-term BF16 split kernel for F32 matrices such as the 3072 x 512 router.

The current fork has no `mmb.cu`; all dense Q8_0 work at ubatch 2048 goes to hipBLAS. The dense Q8_0 set includes the GDP and MQA projections, dense FFN layers, shared expert up/down and latent up/down. Rulith's release reports 1,412-1,432 tok/s at PP 2048 on the same architecture and tensor-type mix (its model is a four-part MXFP4-Q8_0 conversion), with MMB enabled for all dense Q8_0 work. This is the second implementation target, but its standalone gain is uncertain: Gufo's dense-shape gains did not produce a comparable whole-pass gain, and Rulith's release contains many other changes and uses a different GGUF and power configuration.

Rulith's dead-ends file also rejects making persistent BF16 copies of the Q8_0 weights: that doubles weight reads and was 10% slower. The gain comes from dequantizing each weight tile on the fly, not from a persistent copy.

## 3. Hyper-connection graph and 3-stream kernels

The [NemoChonk trunk](../src/models/nemochonk.cpp) now uses the existing [HC kernels](../ggml/src/ggml-cuda/dsv4-hc.cu) for the three residual streams. The [phase 1 profile](mistral-5-nano-hc-results.md) puts HC_PRE at 47.5 ms and HC_POST at 82.7 ms per PP 2048 graph. [Rulith's implementation](https://github.com/rulith-dev/rulith-inference/blob/4b745dfd5561c013fd9359bc6f1fa624a79342cf/patches/files/src/models/nemochonk.cpp) adds three-stream specializations. Its `hc_pre_norm_3` fuses the stream read, RMS norm and gamma multiply, and `hc_post_3` keeps all three streams live while applying the mix.

## 4. GDP prefill prologue and 24-head recurrence

This is the first implementation target in the updated ranking. The Nano GGUF has 32 GDP layers with 24 heads, 128-state width, 64 value rows per head and 3 Householder steps. Our [GDN MMA selector](../ggml/src/ggml-cuda/gated-delta-net-mma.cu) accepts only 16/32/48/64 heads, so these layers currently use the per-token fallback in [gated_delta_net.cu](../ggml/src/ggml-cuda/gated_delta_net.cu).

Upstream already fuses the state concat, convolution and SiLU into one `ssm_conv_state` kernel. The channel concat of the three projections is now gone as well, see [mistral-5-nano-gdp-conv-split.md](mistral-5-nano-gdp-conv-split.md). What remains separate in prefill is the q/k L2 normalization and the padded layout required by the recurrent kernel. Rulith's [gdn-conv.cu](https://github.com/rulith-dev/rulith-inference/blob/4b745dfd5561c013fd9359bc6f1fa624a79342cf/patches/files/ggml/src/ggml-cuda/gdn-conv.cu#L344-L408) has a matcher for the Nano's 16,896-channel, 24-head layout. It computes convolution, SiLU and both q/k norms in one kernel and writes the padded q/k/v layouts directly. Rulith notes the two norms alone read and write about 67 MB each per layer at 8192 tokens, plus the copies and pads they replace.

Rulith's [R16 dispatch](https://github.com/rulith-dev/rulith-inference/blob/4b745dfd5561c013fd9359bc6f1fa624a79342cf/patches/files/ggml/src/ggml-cuda/gated_delta_net.cu#L671-L715) also handles the Nano's padded queries. Its scaled-state arithmetic is not assumed to be bit-identical, so it needs token and logit comparisons. Gufo's [staged-LDS recurrence](https://github.com/gufo-org/gufo/blob/8f724e34bb57f170daa0015be6e82c20ebe87ba2/src/models/nemochonk_nano/hip/nemochonk_gdp_prefill.hip) targets the same 24-head, 128-key, 64-value, 3-step shape, preserves the reference arithmetic and measured 97.8 to 76.5 ms per 4096-token pass.

Gufo also folds the convolution into the GDP projection GEMM epilogue (`GemmQ8GdpConv`), so the projection output for conv channels is consumed from registers instead of written to memory first. That is a later option after the prologue and recurrence have independent measurements.

### Narrow exact q-load specialization

The current uncommitted change reuses the existing per-token recurrence for the exact Nano F32 layout on RDNA3.5 with wave size 32. Its only device-code change is to skip q loads on the two steps per three that the matched PAD chain proves are zero. The k loads, state updates, reduction order, attention output and final-state store are unchanged. Decode below 48 recurrent steps, replay, snapshots, BF16, multiple sequences and unsupported layouts keep the existing path.

During same-binary A/B validation, the focused cases at 15/16 and 63/64/65 original tokens had identical q, k, v, attention and complete GDN-output hashes, including the final state. The final suite adds 127/128/129 tokens and all eight cases pass the backend comparison. The cleaned real-model binary matched all 832 generated token IDs, all text and every returned probability object against the saved path-off run; the original control token IDs also match. The earlier prologue fusion was neutral and was reverted. The multi-column and tiled-LDS recurrence experiments were also reverted because they were slower or changed last-bit results.

<details>
<summary>Matched benchmarks on Ryzen AI Max+ 395, Radeon 8060S, ROCm gfx1151, wave size 32</summary>

Each value is the median of independent run medians. PP runs used 5 samples, except depth 30000 used 3. The temporary A/B switch was removed after validation.

| Case | Existing path | GDP q-skip | Change | Runs per path |
| --- | ---: | ---: | ---: | ---: |
| PP 512, ubatch 512 | 1,010.000 tok/s | 1,007.550 tok/s | -0.24% | 4 |
| PP 2048, ubatch 2048 | 1,162.260 tok/s | 1,175.705 tok/s | +1.16% | 6 |
| PP 4096, ubatch 4096 | 1,087.390 tok/s | 1,124.185 tok/s | +3.38% | 4 |
| PP 512, depth 30000 | 714.000 tok/s | 722.988 tok/s | +1.26% | 4 |
| TG 128 | 29.724 tok/s | 29.551 tok/s | -0.58% | 2 |

PP 512 is neutral within run spread. The depth run is noisy: its GDP medians range from 696.385 to 729.701 tok/s. TG ranges from 29.364 to 29.738 tok/s with GDP and 29.722 to 29.726 without it; the reverse-order pair was 29.738 versus 29.722 tok/s, so there is no consistent decode change.

The PP 2048 command was:

```sh
llama-bench.exe -m <model> -ngl 99 -t 8 -fa on -ctk f16 -ctv f16 -b 2048 -ub 2048 -p 2048 -n 0 -r 5 -o jsonl
```

PP 4096 used `-b 4096 -ub 4096 -p 4096`. PP 512 used `-b 2048 -ub 512 -p 512`. TG used `-b 2048 -ub 512 -p 0 -n 128`. Depth runs added `-d 30000 -r 3`. Identical commands were alternated on the same binary with no concurrent GPU jobs.

</details>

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

## Sources

- Nano GGUF metadata inspected for this update: 32 recurrent layers, `ssm.group_count = 24`, `ssm.state_size = 128`, `ssm.inner_size = 1536`, and 3 Householder steps. The current GDN selector and fallback are in `ggml/src/ggml-cuda/gated-delta-net-mma.cu` and `ggml/src/ggml-cuda/gated_delta_net.cu`.
- Rulith Inference 0.10.0 commit `4b745dfd5561c013fd9359bc6f1fa624a79342cf`: `docs/engine.md`, `docs/results.md`, `docs/dead-ends.md`, `tools/manager.py`, `gdn-conv.cu`, `gated_delta_net.cu`, and the other files above.
- Local Gufo checkout commit `8f724e34bb57f170daa0015be6e82c20ebe87ba2`: `src/models/nemochonk_nano/hip/`, including `nemochonk_gdp_prefill.hip` and `nemochonk_kernels_common.hpp`, plus `docs/internal/models/nemochonk-nano/EXPERIMENTS.md` and `README.md`.
