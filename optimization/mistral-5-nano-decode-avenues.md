# Mistral 5 Nano: remaining decode avenues

This note ranks decode speedups not yet tried for the Unsloth UD-Q4_K_XL shards
on Windows HIP / Radeon 8060S (`gfx1151`), after the Q8_0 warp change in
[mistral-5-nano-decode-mmvq.md](mistral-5-nano-decode-mmvq.md)
(TG 128: 32.10 tok/s at depth 0, 29.39 at depth 30,000). Item 1 is tried;
the rest are still a plan. Current decode ceiling context: about 6088 MiB read per token,
weight-only ceiling about 36 tok/s at the isolated 228 GB/s MMVQ rate; MTP 2
already reaches about 40.9 tok/s in the server sweep, so ordinary-decode gains
and MTP-mode gains are tracked separately below.

## Status (2026-12-27)

- [x] 1. MMVQ `rows_per_block` sweep: MXFP4 = 2 accepted (TG 128: 32.53 / 30.15
      tok/s), Q8_0 = 2 rejected (neutral). See Results.
- [ ] 2. MTP draft-head pruning + re-sweep.
- [ ] 3. MXFP4 decode fused expert-pair at `n = 1` / chunk-major repack.
- [ ] 4. Depth/KV: flash attention + indexer at depth 30,000.
- [ ] 5. GDP recurrence 24-head decode specialization.
- [ ] 6. Lossy: re-quantize dense Q8_0 to Q4_K/Q5.

## Ranking (by bang for buck)

1. **MMVQ `rows_per_block` sweep (Q8_0 + MXFP4, `ncols_dst == 1`).** Effort:
   hours. Expected: 0-3%. The warp sweep varied only `calc_nwarps`; in
   `calc_rows_per_block`, RDNA3.5 falls through to `return 1` and has never been
   swept. ORIN returns `nwarps` rows for Q8_0 and similar types. With 1 warp,
   `rows_per_block = 2` doubles the rows each warp has in flight. Test Q8_0
   first, then MXFP4, with the exact-shape perf harness and a TG 128 A/B.
2. **MTP draft-head pruning + re-sweep with Q8_0=1.** Effort: medium.
   Expected: up to about 10-27% in MTP mode. MTP itself is tried (n_max 1/2/3;
   2 wins). Not tried: pruning the 3.5 GB Q8_0 draft's LM head to the most-used
   vocabulary blocks, then re-running the n_max sweep against the new build.
   The draft head dominates draft bytes, and pruning is the standard lever
   (about +27% on B70 in the inference-optimization lever notes).
3. **MXFP4 decode: fused expert-pair at `n = 1` / chunk-major repack.**
   Effort: high. Expected: 2-4%. Warp counts are rejected (2 and 4 warps both
   worse than 1). The fused expert-pair kernel requires `ne[2] >= 64`, so decode
   still uses generic MMVQ up + down. Gufo's chunk-major repack gave +5.9% at
   PP 2048; a decode version needs a repack layout plus a fallback for every
   MXFP4 reader.
4. **Depth/KV: flash attention + indexer at depth 30,000.** Effort:
   medium-high. Expected: up to about 2-3% at depth 30,000 only. TG falls
   29.83 -> 27.69 tok/s at depth 30,000, and the PP depth profile put flash
   attention + indexer at 28.8% of the graph. Nothing here pays at depth 0.
5. **GDP recurrence 24-head decode specialization.** Effort: high. Expected:
   under 1%. The GDN MMA selector rejects 24 heads, so decode uses the
   per-token fallback. Gufo's staged-LDS cut recurrence by 22%, but recurrence
   is only about 2% of the (host-inflated) decode profile.
6. **Lossy: re-quantize dense Q8_0 to Q4_K/Q5.** Effort: high. Expected:
   +10-20%, quality trade. Dense Q8_0 is about 5195 of the 6088 MiB read per
   token, so halving it lifts the weight-only ceiling from about 36 tok/s
   toward about 50. Not lossless; last resort.

## Ruled out, do not redo

- HIP graphs: graphs-off wall matched graphs-on (29.86 tok/s), so launch
  overhead is not a lever.
- MXFP4 warps 2 / 4: slower than 1 warp on both expert shapes.
- Q6_K tuning: this model has no Q6_K tensors (56 MXFP4, 394 Q8_0, 598 F32).
- GDP q-skip on TG: neutral (29.72 vs 29.81 tok/s in the screening pair).
- HC_POST 3-stream on decode: neutral in screening; final dispatch is
  prefill-only (>= 128 tokens). HC_PRE 3-stream likewise requires >= 128 tokens.
- Dense Q8_0 MMQ-threshold probe: reverted, about +0.8-1.3% within noise.

## Results

### 1. MMVQ `rows_per_block` sweep (tried 2026-12-27)

RDNA3.5 `ncols_dst == 1` only, on top of Q8_0 `nwarps = 1`. Controls are the
`rows_per_block = 1` values from the warp sweep.

**Q8_0, `n = 1` (us/run):** `rows_per_block = 2` wins on the small shapes
(9216 x 3072: 37.01 vs 37.61; 1536 x 3072: 8.52 vs 9.95; 4096 x 3072: 18.46
vs 19.05) and loses on the large ones (12288 x 3072: 163.02 vs 143.57;
3072 x 12288: 163.94 vs 152.52; output 262144 x 3072: 3802.99 vs 3724.75).
End-to-end TG 128: 32.10 / 29.41 vs 32.10 / 29.39 for rpb = 1, i.e. neutral.
**Rejected:** the gains and losses cancel; a shape-selective version would
need `m` threaded into `calc_rows_per_block` for an expected ~0.2% at most.

**MXFP4, 512 experts, 10 used, `n = 1` (us/run):**

| Shape | rpb 1 | rpb 2 | rpb 4 |
| ---: | ---: | ---: | ---: |
| expert up, 4096 x 768 | 39.01 | **32.32** | 30.70 |
| expert down, 768 x 4096 | **27.00** | 27.76 | 29.74 |

rpb = 2 wins the up shape by 17% and loses the down shape by 3%; rpb = 4
improves up further but worsens down, net pair 60.44 vs 60.08 us for rpb = 2.
**Accepted: MXFP4 `rows_per_block = 2`.** TG 128 (`-b 2048 -ub 512`, 7 reps):

| Depth | rpb 1 (Q8_0=1) | rpb 2, run 1 | rpb 2, run 2 |
| ---: | ---: | ---: | ---: |
| 0 | 32.10 | 32.44 | **32.53** |
| 30,000 | 29.39 | 30.16 | **30.15** |

Greedy `llama-server` check (six prompts, temperature 0, seed 42, 64 tokens):
rpb = 2 matched the rpb = 1 control on **6/6** prompts, token for token.
Change: `calc_rows_per_block`, `MMVQ_PARAMETERS_RDNA3_5`, `ncols_dst == 1`,
`GGML_TYPE_MXFP4` returns 2 instead of 1. Q8_0 stays at 1 row per block.
