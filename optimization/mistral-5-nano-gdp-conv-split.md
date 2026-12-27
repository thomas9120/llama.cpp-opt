# Mistral 5 Nano GDP convolution split

The control is `aa003f749` with the F16 router GEMM. On the same Windows gfx1151 machine and Unsloth UD-Q4_K_XL shards, the split improved PP 2048 by 4.9% across alternating runs. The median rose from 1306.13 to 1369.48 tokens/s.

The GDP layers built the three projections into one tensor with two `CONCAT` nodes and ran one convolution over all 16,896 channels. Those two copies moved 138 MB per layer, 276 MB with the read, and cost 71.8 ms per PP 2048 graph in the profile. The convolution itself was already fused with its state window and SiLU, so it read the concatenated tensor that the copies had just written.

The three projections now each run their own convolution over their own channel range. The graph keeps the same state cache, the same convolution weights and the same channel order, it only stops merging the three outputs into one buffer. The rollback and replay paths (`n_rs_seq > 0`) keep the old graph, because they read and write the state of all channels at once.

## Measurements

Each throughput run used five timed samples after warmup, with HIP graphs enabled and one GPU job at a time.

| Test | Control medians (tok/s) | Candidate medians (tok/s) | Change | Runs per path |
| --- | --- | --- | ---: | --- |
| PP 2048, ubatch 2048 | 1292.66, 1302.42, 1306.13, 1306.68, 1310.02 | 1346.95, 1369.55, 1370.49, 1369.41 | +4.9% | 5 / 4 |
| PP 512, ubatch 512 | 1080.74, 1088.46 | 1140.27, 1146.43 | +5.4% | 2 / 2 |
| PP 4096, ubatch 4096 | 1249.61, 1250.03 | 1311.14, 1303.37 | +4.6% | 2 / 2 |
| PP 512, depth 30000 | 759.98, 763.96 | 783.60, 776.43 | +2.4% | 2 / 2 |
| TG 128 | 29.861, 29.717 | 29.863, 29.766 | +0.1% | 2 / 2 |

Every candidate PP 2048 run beat every control run. Two of the four candidate runs predate the final `n_rs_seq` gate, which does not change the measured path. Decode is unaffected because single-token batches keep the generic convolution.

In a separate PP 2048 hipEvent profile, the `CONCAT` bucket fell from 117.69 to 48.30 ms per graph and the graph total from 1557.0 to 1499.8 ms. All three convolutions are fused with their state window and SiLU, the profile has no separate `SSM_CONV` node. The three fused spans cost 8.58, 26.02 and 13.70 ms against 45.91 ms for the single fused span of the control, so the split costs about 2 ms of extra launch work.

## Correctness

The change removes copies and changes no arithmetic, and the measurements agree:

- All six [baseline prompts](muse-glimmer-baseline.md#reproduce) produced the same 64 tokens and the same top-five probability objects as the control, 384 of 384 token IDs.
- The perplexity line on the fixed 8,192-token sample is identical to the control, chunk by chunk.
- A CPU-only run of the model completes.

Each prompt was prefixed with `("A bronze clock ticks on the library wall. " * 60) + "\n"` to reach 564-574 input tokens, so the prompt and the 64 decode steps cross about 66 ubatch boundaries and exercise the state store and reload on every one of them.

## What did not work

The first version was 46 ms per graph slower than the control. Building the three chains one after the other left the convolution nodes of the first two chains far from their `CONCAT`, and the CUDA graph optimizer only moves a chain next to its SiLU when no node in between writes the same state cache. The third chain of each layer fused, the first two fell back to a real copy of a transposed source. Expanding the weight view and the SiLU inside the per-part builder keeps the fused node pattern adjacent, which fixed it.

## Reproduce

Use the [phase 1 build and benchmark commands](mistral-5-nano-hc-results.md#reproduce) for PP 2048 and PP 4096 on the control commit and with this change. The PP 512 and TG 128 pair uses `-b 2048 -ub 512 -p 512 -n 128 -r 7`, and the depth run adds `-d 30000 -r 3`. Run the [PP 2048 profile](mistral-5-nano-kernel-profile.md#reproduce) separately and look at the `CONCAT` bucket and the `conv_input_q`, `conv_input_k` and `conv_input_v` spans.
