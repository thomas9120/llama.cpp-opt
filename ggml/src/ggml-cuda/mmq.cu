#include "common-arch.cuh"
#include "common-context.cuh"
#include "mmq-config.cuh"
#include "mmq.cuh"
#include "quantize.cuh"
#include "mmid.cuh"

#include <climits>
#include <cstdint>

static void ggml_cuda_mul_mat_q_switch_type(ggml_backend_cuda_context & ctx, const mmq_args & args, cudaStream_t stream, const ggml_prec prec_src1) {
    switch (args.type_x) {
        case GGML_TYPE_Q1_0:
            mul_mat_q_case<GGML_TYPE_Q1_0, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_Q2_0:
            mul_mat_q_case<GGML_TYPE_Q2_0, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_Q4_0:
            mul_mat_q_case<GGML_TYPE_Q4_0, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_Q4_1:
            mul_mat_q_case<GGML_TYPE_Q4_1, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_Q5_0:
            mul_mat_q_case<GGML_TYPE_Q5_0, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_Q5_1:
            mul_mat_q_case<GGML_TYPE_Q5_1, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_Q8_0:
            mul_mat_q_case<GGML_TYPE_Q8_0, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_TQ1_0:
            mul_mat_q_case<GGML_TYPE_TQ1_0, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_TQ2_0:
            mul_mat_q_case<GGML_TYPE_TQ2_0, GGML_PREC_Q8>(ctx, args, stream);
            break;
// -----------------------------------------------------------------------
        case GGML_TYPE_Q2_K:
            mul_mat_q_case<GGML_TYPE_Q2_K, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_Q3_K:
            mul_mat_q_case<GGML_TYPE_Q3_K, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_Q4_K:
            mul_mat_q_case<GGML_TYPE_Q4_K, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_Q5_K:
            mul_mat_q_case<GGML_TYPE_Q5_K, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_Q6_K:
            mul_mat_q_case<GGML_TYPE_Q6_K, GGML_PREC_Q8>(ctx, args, stream);
            break;
// -----------------------------------------------------------------------
        case GGML_TYPE_IQ1_S:
            mul_mat_q_case<GGML_TYPE_IQ1_S, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_IQ2_XXS:
            mul_mat_q_case<GGML_TYPE_IQ2_XXS, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_IQ2_XS:
            mul_mat_q_case<GGML_TYPE_IQ2_XS, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_IQ2_S:
            mul_mat_q_case<GGML_TYPE_IQ2_S, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_IQ3_XXS:
            mul_mat_q_case<GGML_TYPE_IQ3_XXS, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_IQ3_S:
            mul_mat_q_case<GGML_TYPE_IQ3_S, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_IQ4_XS:
            mul_mat_q_case<GGML_TYPE_IQ4_XS, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_IQ4_NL:
            mul_mat_q_case<GGML_TYPE_IQ4_NL, GGML_PREC_Q8>(ctx, args, stream);
            break;
// -----------------------------------------------------------------------
        case GGML_TYPE_MXFP4:
            // src1 at Q4 uses the native FP4 instructions, which are Blackwell-only
            if (prec_src1 == GGML_PREC_Q4) {
                mul_mat_q_case<GGML_TYPE_MXFP4, GGML_PREC_Q4>(ctx, args, stream);
                break;
            }
            mul_mat_q_case<GGML_TYPE_MXFP4, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_NVFP4:
            if (prec_src1 == GGML_PREC_Q4) {
                mul_mat_q_case<GGML_TYPE_NVFP4, GGML_PREC_Q4>(ctx, args, stream);
                break;
            }
            mul_mat_q_case<GGML_TYPE_NVFP4, GGML_PREC_Q8>(ctx, args, stream);
            break;
        default:
            GGML_ABORT("fatal error");
    }
}

// overrides the src1 precision requested by the graph, "auto" keeps the requested one
static ggml_prec ggml_cuda_mmq_get_prec_env() {
    const char * env_c = getenv("GGML_CUDA_MMQ_PREC");
    if (env_c == nullptr) {
        return GGML_PREC_UNDEFINED;
    }
    std::string env_cpp = env_c;
    for (char & c : env_cpp) {
        c = std::tolower(c);
    }
    if (env_cpp == "q4") {
        return GGML_PREC_Q4;
    }
    if (env_cpp == "q8") {
        return GGML_PREC_Q8;
    }
    if (env_cpp != "auto") {
        GGML_LOG_WARN("%s: Unknown value for GGML_CUDA_MMQ_PREC: '%s'. Available: 'q4', 'q8', 'auto'.\n", __func__, env_cpp.c_str());
    }
    return GGML_PREC_UNDEFINED;
}

// GGML_CUDA_MMQ_PREC if set, else the src1 precision requested by the graph
static ggml_prec ggml_cuda_mmq_get_prec(const ggml_prec prec_requested) {
    static const ggml_prec prec_env = ggml_cuda_mmq_get_prec_env();
    return prec_env != GGML_PREC_UNDEFINED ? prec_env : prec_requested;
}

bool ggml_cuda_mmq_prec_src1_supported(const ggml_prec prec_requested) {
    const ggml_prec prec = ggml_cuda_mmq_get_prec(prec_requested);
    return prec == GGML_PREC_UNDEFINED || prec == GGML_PREC_Q8 || prec == GGML_PREC_Q4;
}

// src1 is quantized to Q8_1 unless the FP4 types can use 4-bit activations, in which case they
// default to the native W4A4 instructions on Blackwell.
ggml_prec ggml_cuda_mmq_get_prec_src1(const ggml_type type, const ggml_prec prec_requested, const int cc) {
    GGML_ASSERT(ggml_cuda_mmq_prec_src1_supported(prec_requested));
    const ggml_prec prec = ggml_cuda_mmq_get_prec(prec_requested);

    // Q4 only for the FP4 types on Blackwell
    const bool can_use_q4 = (type == GGML_TYPE_NVFP4 || type == GGML_TYPE_MXFP4) && blackwell_mma_available(cc);
    if (prec == GGML_PREC_Q8 || !can_use_q4) {
        return GGML_PREC_Q8;
    }
    return GGML_PREC_Q4;
}

// Tile width in ne11 (dense) / ne12 (MoE) direction with the fewest tiles that fits into shared memory, 0 if there is none.
static int ggml_cuda_mmq_get_J_best(
        const ggml_type type, const int64_t ncols, const bool fallback, const int cc, const size_t smpbo, const ggml_prec prec_src1,
        int * nthreads_best = nullptr) {
    int J_best        = 0;
    int ntiles_J_best = INT_MAX;

    for (int J = 8; J <= 128 && ntiles_J_best > 1; J += 8) {
        const ggml_cuda_mmq_config config = ggml_cuda_mmq_get_config(type, J, fallback, cc, prec_src1);
        if (config.type == GGML_TYPE_COUNT) {
            continue;
        }

        if (mmq_get_nbytes_shared(config, cc) > smpbo) {
            continue;
        }

        const int ntiles_x = (ncols + config.J - 1) / config.J;

        if (ntiles_x < ntiles_J_best) {
            J_best = J;
            if (nthreads_best) {
                *nthreads_best = config.nthreads;
            }
            ntiles_J_best = ntiles_x;
        }
    }
    return J_best;
}

struct mmq_routes {
    ggml_cuda_pool_alloc<int32_t> rows;
    ggml_cuda_pool_alloc<ggml_cuda_mm_id_tile_spec> tiles;
    int width = 0;
};

static __global__ void clear_skipped_routes(const int32_t * ids, int64_t stride, float * dst, int64_t nrows, int used) {
    const int64_t token = blockIdx.x;
    for (int slot = 0; slot < used; ++slot) {
        if (ids[token*stride + slot] >= 0) {
            continue;
        }
        float * row = dst + (token*used + slot)*nrows;
        for (int64_t i = threadIdx.x; i < nrows; i += blockDim.x) {
            row[i] = 0.0f;
        }
    }
}

#ifdef GGML_USE_HIP
// Each block runs one 64-column expert tile of the MXFP4 up projection and writes the capped squared ReLU directly as the down projection's Q8_1 input.
static __global__ void __launch_bounds__(256) mxfp4_up_pack_routes(
        const char * __restrict__ weights, const int * __restrict__ input,
        const ggml_cuda_mm_id_tile_spec * __restrict__ tile_spec, block_q8_1_mmq * __restrict__ packed,
        const int routes, const int nrows_x, const int stride_row_x, const int stride_channel_x, const int nblocks) {
#if defined(RDNA3_5) && defined(AMD_WMMA_AVAILABLE)
    const ggml_cuda_mm_id_tile_spec ts = tile_spec[blockIdx.y];
    const int col_low  = ts.col_low;
    const int live     = ts.col_high - col_low;
    if (live <= 0) {
        return;
    }

    const int it = blockIdx.x;
    constexpr int I = 128;
    const int offset_x = ts.expert * stride_channel_x + it * I * stride_row_x;
    const int offset_y = col_low * (sizeof(block_q8_1_mmq) / sizeof(int));
    const int tile_x_i_max = nrows_x - it * I - 1;

    extern __shared__ int scratch[];
    const int tid = threadIdx.y * 32 + threadIdx.x;
    if (tid < 64) {
        scratch[tid] = tid;
    }
    __syncthreads();
    float * values = (float *) (scratch + 64);

    mul_mat_q_process_tile<GGML_TYPE_MXFP4, 64, false, false, GGML_PREC_Q8, false, 64>(
        weights, nullptr, offset_x, input + offset_y, scratch, values, 0, nullptr,
        nullptr, GGML_GLU_OP_REGLU, 0.0f, nullptr, nullptr,
        stride_row_x, routes, I, tile_x_i_max, live, 0, nblocks, GGML_TYPE_F32, true, true);
    __syncthreads();

    // Same D4 scales and byte order as quantize_mmq_q8_1, one wave per row.
    const int lane = threadIdx.x;
    for (int j = threadIdx.y; j < live; j += 8) {
        const float4 v = ((const float4 *) values)[j*32 + lane];
        float amax = fmaxf(fmaxf(v.x, v.y), fmaxf(v.z, v.w));
#pragma unroll
        for (int mask = 4; mask; mask >>= 1) {
            amax = fmaxf(amax, ggml_cuda_shfl_xor(amax, mask, 32));
        }
        const float inv = amax == 0.0f ? 0.0f : 127.0f / amax;
        char4 q;
        q.x = roundf(v.x * inv);
        q.y = roundf(v.y * inv);
        q.z = roundf(v.z * inv);
        q.w = roundf(v.w * inv);
        block_q8_1_mmq & block = packed[it * routes + col_low + j];
        ((char4 *) block.qs)[lane] = q;
        if (lane % 8 == 0) {
            block.d4[lane / 8] = amax == 0.0f ? 0.0f : 1.0f / inv;
        }
    }
#else
    GGML_UNUSED_VARS(weights, input, tile_spec, packed, routes, nrows_x, stride_row_x, stride_channel_x, nblocks);
#if defined(__HIP_DEVICE_COMPILE__)
    NO_DEVICE_CODE;
#endif
#endif
}
#endif

static void ggml_cuda_mul_mat_q_impl(
        ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * dst,
        const ggml_cuda_mm_fusion_args_host * fusion, bool softcap_relu_sqr, mmq_routes & routes) {
    GGML_ASSERT(        src1->type == GGML_TYPE_F32 || src1->type == GGML_TYPE_BF16);
    GGML_ASSERT(        dst->type  == GGML_TYPE_F32 || dst->type  == GGML_TYPE_BF16);
    GGML_ASSERT(!ids || ids->type  == GGML_TYPE_I32); // Optional, used for batched GGML_MUL_MAT_ID.

    // Fused gate/up/GLU: src0 is the up weight, dst the GLU output.
    // Fused scale (no gate): dst is the MUL_MAT whose attached weight scale is applied.
    const ggml_tensor * gate = fusion ? fusion->gate : nullptr;
    ggml_cuda_mm_fusion_args_device fusion_device = {};
    if (fusion) {
        GGML_ASSERT(!fusion->x_bias && !fusion->gate_bias);
        // NVFP4 weight scales (only applied for NVFP4): one value per tensor, or one per expert with ids.
        for (const ggml_tensor * scale : { fusion->x_scale, fusion->gate_scale }) {
            GGML_ASSERT(!scale || (src0->type == GGML_TYPE_NVFP4 && scale->type == GGML_TYPE_F32 && ggml_is_contiguous(scale) &&
                ggml_nelements(scale) == (ids ? src0->ne[2] : 1)));
        }
        if (gate) {
            GGML_ASSERT(!fusion->x_scale == !fusion->gate_scale);
            GGML_ASSERT(gate->type == src0->type && ggml_are_same_shape(gate, src0) && ggml_are_same_stride(gate, src0));
            fusion_device.gate       = gate->data;
            fusion_device.gate_scale = fusion->gate_scale ? fusion->gate_scale->data : nullptr;
            fusion_device.glu_op     = fusion->glu_op;
            fusion_device.glu_limit  = fusion->glu_limit;
        } else {
            GGML_ASSERT(!fusion->gate_scale && fusion->x_scale);
        }
        fusion_device.x_scale = fusion->x_scale ? fusion->x_scale->data : nullptr;
    }

    GGML_TENSOR_BINARY_OP_LOCALS;

    cudaStream_t stream = ctx.stream();

    const int    id    = ggml_cuda_get_device();
    const int    cc    = ggml_cuda_info().devices[id].cc;
    const size_t smpbo = ggml_cuda_info().devices[id].smpbo;

    const size_t ts_src0 = ggml_type_size(src0->type);
    const size_t ts_src1 = ggml_type_size(src1->type);
    const size_t ts_dst  = ggml_type_size(dst->type);

    GGML_ASSERT(        nb00       == ts_src0);
    GGML_ASSERT(        nb10       == ts_src1);
    GGML_ASSERT(        nb0        == ts_dst);
    GGML_ASSERT(!ids || ids->nb[0] == ggml_type_size(ids->type));

    const char  * src0_d = (const char  *) src0->data;
    void        *  dst_d =                  dst->data;

    // If src0 (or the fused gate weight) is a temporary compute buffer, clear any potential padding.
    for (const ggml_tensor * t : { src0, gate }) {
        if (t && ggml_backend_buffer_get_usage(t->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE) {
            const size_t size_data  = ggml_nbytes(t);
            const size_t size_alloc = ggml_backend_buffer_get_alloc_size(t->buffer, t);
            if (size_alloc > size_data) {
                GGML_ASSERT(ggml_is_contiguously_allocated(t));
                GGML_ASSERT(!t->view_src);
                CUDA_CHECK(cudaMemsetAsync((char *) t->data + size_data, 0, size_alloc - size_data, stream));
            }
        }
    }

    const int64_t ne10_padded = GGML_PAD(ne10, MATRIX_ROW_PADDING);

    const int64_t s01 = src0->nb[1] / ts_src0;
    const int64_t s1  =  dst->nb[1] / ts_dst;
    const int64_t s02 = src0->nb[2] / ts_src0;
    const int64_t s2  =  dst->nb[2] / ts_dst;
    const int64_t s03 = src0->nb[3] / ts_src0;
    const int64_t s3  =  dst->nb[3] / ts_dst;

    const bool fallback = ggml_cuda_mmq_needs_fallback(ne01);

    // With fusion dst can be the GLU output, not a MUL_MAT; the src1 precision requested by the fused MUL_MATs is in the fusion args.
    const ggml_prec prec_src1 = ggml_cuda_mmq_get_prec_src1(src0->type, fusion ? fusion->prec_src1 : ggml_prec_get_src(dst, 1), cc);

    const bool use_native_fp4 = prec_src1 == GGML_PREC_Q4;
    const size_t y_block_size       = use_native_fp4 ? sizeof(block_fp4_mmq) : sizeof(block_q8_1_mmq);
    const size_t y_values_per_block = use_native_fp4 ? QK_FP4_MMQ            : QK8_1_MMQ;

    int J_best        = 0;
    int nthreads_best = 0;
    int nstages_best  = 0;
    {
        int64_t ncols_opt = ne11;
        if (ids) {
            const int64_t n_expert_used = ids->ne[0];
            ncols_opt = ne12;

            // Each expert only sees ne12*n_expert_used/ne02 tokens on average.
            ncols_opt = (ne12*n_expert_used + ne02 - 1) / ne02;
            if (cc == GGML_CUDA_CC_BLACKWELL && !fallback && ncols_opt <= 16 &&
                    (src0->type == GGML_TYPE_Q4_K || src0->type == GGML_TYPE_Q5_K)) {
                ncols_opt = ncols_opt <= 8 ? 16 : 32;
            }
        }

        // MoE: try a 2-stage config first, with tiles wider than the mean tokens per expert.
        auto get_config_pipe = [&](const int J) {
            const ggml_cuda_mmq_config config = ggml_cuda_mmq_get_config(src0->type, J, fallback, cc, prec_src1, 2);
            return config.type != GGML_TYPE_COUNT && (size_t) ggml_cuda_mmq_kq_pipe_nbytes_shared(config) <= smpbo;
        };
        if (ids && !fallback && ne13 == 1 && ncols_opt >= GGML_CUDA_MMQ_KQ_PIPE_J_MIN && ncols_opt <= 128 &&
                get_config_pipe(GGML_PAD(ncols_opt, 8))) {
            for (int J = GGML_PAD(std::min<int64_t>(128, std::max(ncols_opt + 16, 3*ncols_opt/2)), 8); J >= 8; J -= 8) {
                if (!get_config_pipe(J)) {
                    continue;
                }
                const ggml_cuda_mmq_config config = ggml_cuda_mmq_get_config(src0->type, J, fallback, cc, prec_src1, 2);
                if (ggml_cuda_mmq_moe_pipe_ok(config, fusion_device.gate != nullptr, src0->data, fusion_device.gate,
                        ne01, ne00, ne12*ids->ne[0], ne02, ggml_cuda_info().devices[id].nsm)) {
                    J_best        = J;
                    nthreads_best = config.nthreads;
                    nstages_best  = config.nstages;
                }
                break;
            }
        }
        if (nstages_best == 0) {
            J_best = ggml_cuda_mmq_get_J_best(src0->type, ncols_opt, fallback, cc, smpbo, prec_src1, &nthreads_best);
#ifdef GGML_USE_HIP
            if (ids && src0->type == GGML_TYPE_MXFP4 && !fallback && prec_src1 == GGML_PREC_Q8 && GGML_CUDA_CC_IS_RDNA3_5(cc) &&
                    ncols_opt >= 2 && ncols_opt <= 64) {
                // One 64-column tile per expert; the kernel narrows it to the live rows.
                const ggml_cuda_mmq_config config = ggml_cuda_mmq_get_config(src0->type, 64, fallback, cc, prec_src1);
                GGML_ASSERT(config.type != GGML_TYPE_COUNT && mmq_get_nbytes_shared(config, cc) <= smpbo);
                J_best = 64;
                nthreads_best = config.nthreads;
            }
#endif
        }
    }
    GGML_ASSERT(J_best > 0);

    // A tile of size J can read in at most J - 1 extra columns.
    // For simplicity, round up the padding of a full tile to a multiple of the number of bytes that nthreads can load in parallel.
    const size_t src1_load_chunk_size = nthreads_best * sizeof(int);
    const size_t src1_q8_1_padding = ((J_best * sizeof(block_q8_1_mmq) + src1_load_chunk_size - 1) / src1_load_chunk_size)
        * src1_load_chunk_size;

    if (!ids) {
        const int ntj = (ne1 + J_best - 1) / J_best;

        const size_t nbytes_src1_q8_1 = ne13*ne12 * ne11*ne10_padded * y_block_size/y_values_per_block + src1_q8_1_padding;
        ggml_cuda_pool_alloc<char> src1_q8_1(ctx.pool(), nbytes_src1_q8_1);
        ggml_cuda_pool_alloc<float> src1_scale(ctx.pool());
        if (src0->type == GGML_TYPE_NVFP4 && use_native_fp4) {
            src1_scale.alloc(ne13*ne12*ne11 + J_best-1); // Needs to be padded for unconditional memory access.
        }

        {
            const int64_t s11 = src1->nb[1] / ts_src1;
            const int64_t s12 = src1->nb[2] / ts_src1;
            const int64_t s13 = src1->nb[3] / ts_src1;
            if (use_native_fp4) {
                static constexpr size_t align_float8 = 32;
                const bool use_aligned_float8 = ggml_cuda_is_aligned(src1, align_float8);
                static_assert(sizeof(block_fp4_mmq) == 4 * sizeof(block_q8_1));
                quantize_mmq_fp4_cuda(src1->data, src1->type, nullptr, src1_q8_1.get(), src1_scale.ptr, src0->type, use_aligned_float8, ne10, s11, s12, s13, ne10_padded,
                                        ne11, ne12, ne13, stream);

            } else {
                quantize_mmq_q8_1_cuda(src1->data, src1->type, nullptr, src1_q8_1.get(), src0->type, ne10, s11, s12, s13, ne10_padded,
                                       ne11, ne12, ne13, stream);
            }
            CUDA_CHECK(cudaGetLastError());
        }

        // Stride depends on quantization format
        const int64_t s12 = use_native_fp4 ?
                                ne11 * ne10_padded * sizeof(block_fp4_mmq) / (QK_FP4_MMQ * sizeof(int)) :
                                ne11 * ne10_padded * sizeof(block_q8_1) / (QK8_1 * sizeof(int));
        const int64_t s13 = ne12*s12;

        const mmq_args args = {
            src0_d, src0->type, (const int *) src1_q8_1.ptr, nullptr, nullptr, dst_d, dst->type,
            src0->type == GGML_TYPE_NVFP4 && use_native_fp4 ? src1_scale.ptr : nullptr,
            ne00, ne01, ne1, s01, ne11, s1,
            ne02, ne12, s02, s12, s2,
            ne03, ne13, s03, s13, s3,
            ntj, J_best, fusion_device};
        ggml_cuda_mul_mat_q_switch_type(ctx, args, stream, prec_src1);
        return;
    }

    GGML_ASSERT(ne13 == 1);
    GGML_ASSERT(nb12 % nb11 == 0);
    GGML_ASSERT(nb2  % nb1  == 0);

    const int64_t n_expert_used = ids->ne[0];
    const int64_t ne_get_rows = ne12 * n_expert_used;
    GGML_ASSERT(ne1 == n_expert_used);

    const int ntj = ggml_cuda_mm_ids_n_tiles(ne02, ne_get_rows, J_best);
    const bool reuse = routes.width != 0;
    ggml_cuda_pool_alloc<int32_t> ids_src1;

    // gate/up activations are broadcast across experts (ne11 == 1): quantize each token once and
    // scatter to its slots. ids_src1 then holds the inverse map (token slot -> compact row).
    const bool dedup_bcast = ne11 == 1 && n_expert_used > 1;

    if (!reuse) {
        routes.width = J_best;
        routes.rows.alloc(ctx.pool(), ne_get_rows + J_best-1); // Padded for unconditional reads.
        routes.tiles.alloc(ctx.pool(), ntj);
        ids_src1.alloc(ctx.pool(), ne_get_rows);
        GGML_ASSERT(ids->nb[0] == ggml_element_size(ids));
        const int si1  = ids->nb[1] / ggml_element_size(ids);
        const int sis1 = nb12 / nb11;

        ggml_cuda_launch_mm_ids_helper((const int32_t *) ids->data, ids_src1.get(), routes.rows.get(), routes.tiles.get(),
            ne02, ne12, n_expert_used, ne11, J_best, si1, sis1, /*write_inverse =*/ dedup_bcast, dst_d, ne0, s1, s2, dst->type, stream);
        CUDA_CHECK(cudaGetLastError());
    } else {
        GGML_ASSERT(routes.width == J_best && !dedup_bcast && softcap_relu_sqr);
        // The first sort cleared skipped rows of the up projection only.
        clear_skipped_routes<<<ne12, 32, 0, stream>>>(
            (const int32_t *) ids->data, ids->nb[1]/sizeof(int32_t), (float *) dst_d, ne0, n_expert_used);
        CUDA_CHECK(cudaGetLastError());
    }

    const size_t nbytes_src1_q8_1 = ne12*n_expert_used*ne10_padded * y_block_size/y_values_per_block + src1_q8_1_padding;
    ggml_cuda_pool_alloc<char> src1_q8_1(ctx.pool(), nbytes_src1_q8_1);
    ggml_cuda_pool_alloc<float> src1_scale(ctx.pool());
    if (src0->type == GGML_TYPE_NVFP4 && use_native_fp4) {
        src1_scale.alloc(ne12*n_expert_used + J_best-1); // Needs to be padded for unconditional memory access.
    }

    const int64_t ne11_flat = ne12*n_expert_used;
    const int64_t ne12_flat = 1;
    const int64_t ne13_flat = 1;

    {
        const int64_t s11 = src1->nb[1] / ts_src1;
        const int64_t s12 = src1->nb[2] / ts_src1;
        const int64_t s13 = src1->nb[3] / ts_src1;

        if (use_native_fp4) {
            static constexpr size_t align_float8 = 32;
            const bool use_aligned_float8 = ggml_cuda_is_aligned(src1, align_float8);
            if (dedup_bcast) {
                quantize_scatter_mmq_fp4_cuda(src1->data, src1->type, ids_src1.get(), src1_q8_1.get(), src1_scale.ptr, src0->type, use_aligned_float8, ne10,
                                        /*stride_token=*/s12, ne10_padded, ne12, ne11_flat, n_expert_used, stream);
            } else {
                quantize_mmq_fp4_cuda(src1->data, src1->type, ids_src1.get(), src1_q8_1.get(), src1_scale.ptr, src0->type, use_aligned_float8, ne10, s11, s12, s13,
                                        ne10_padded, ne11_flat, ne12_flat, ne13_flat, stream);
            }
        } else if (dedup_bcast) {
            quantize_scatter_mmq_q8_1_cuda(src1->data, src1->type, ids_src1.get(), src1_q8_1.get(), src0->type, ne10,
                                    /*stride_token=*/s12, ne10_padded, ne12, ne11_flat, n_expert_used, stream);
        } else {
            // A contiguous up output uses the same slot numbers as the down input.
            quantize_mmq_q8_1_cuda(src1->data, src1->type, reuse ? routes.rows.get() : ids_src1.get(), src1_q8_1.get(), src0->type, ne10, s11, s12, s13,
                                   ne10_padded, ne11_flat, ne12_flat, ne13_flat, stream, softcap_relu_sqr);
        }
        CUDA_CHECK(cudaGetLastError());
    }

    static_assert(QK_FP4_MMQ == 8 * QK_MXFP4, "QK_FP4_MMQ needs to be 8 * QK_MXFP4");
    const int64_t s12 = use_native_fp4 ? ne11 * ne10_padded * sizeof(block_fp4_mmq) / (QK_FP4_MMQ * sizeof(int)) :
                                         ne11 * ne10_padded * sizeof(block_q8_1) / (QK8_1 * sizeof(int));
    const int64_t s13 = ne12*s12;

    // Note that ne02 is used instead of ne12 because the number of y channels determines the z dimension of the CUDA grid.
    const mmq_args args = {
        src0_d, src0->type, (const int *) src1_q8_1.get(), routes.rows.get(), routes.tiles.get(), dst_d, dst->type,
        src1_scale.ptr,
        ne00, ne01, ne_get_rows, s01, ne_get_rows, s1,
        ne02,    1, s02, s12, s2,
        ne03, ne13, s03, s13, s3,
        ntj, J_best, fusion_device, nstages_best};

    ggml_cuda_mul_mat_q_switch_type(ctx, args, stream, prec_src1);
}

void ggml_cuda_mul_mat_q(
        ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * dst,
        const ggml_cuda_mm_fusion_args_host * fusion, bool softcap_relu_sqr) {
    mmq_routes routes;
    ggml_cuda_mul_mat_q_impl(ctx, src0, src1, ids, dst, fusion, softcap_relu_sqr, routes);
}

#ifdef GGML_USE_HIP
static bool ggml_cuda_mxfp4_pair_pack_supported(
        const ggml_backend_cuda_context & ctx, const ggml_tensor * up, const ggml_tensor * down) {
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    if (!GGML_CUDA_CC_IS_RDNA3_5(cc)) {
        return false;
    }
    const ggml_tensor * w_up   = up->src[0];
    const ggml_tensor * x_up   = up->src[1];
    const ggml_tensor * ids    = up->src[2];
    const ggml_tensor * w_down = down->src[0];
    const ggml_tensor * x_down = down->src[1];
    if (!w_up || !x_up || !ids || !w_down || !x_down) {
        return false;
    }
    if (up->op != GGML_OP_MUL_MAT_ID || down->op != GGML_OP_MUL_MAT_ID) {
        return false;
    }
    if (w_up->type != GGML_TYPE_MXFP4 || w_down->type != GGML_TYPE_MXFP4 ||
            x_up->type != GGML_TYPE_F32 || x_down->type != GGML_TYPE_F32 ||
            up->type != GGML_TYPE_F32 || down->type != GGML_TYPE_F32) {
        return false;
    }
    if (ids->type != GGML_TYPE_I32 || down->src[2] != ids || ids->ne[2] != 1 || ids->ne[3] != 1 ||
            ids->nb[0] != ggml_element_size(ids)) {
        return false;
    }
    const int64_t n_used = ids->ne[0];
    const int64_t n_tokens = ids->ne[1];
    const int64_t n_experts = w_up->ne[2];
    if (n_used <= 1 || n_experts != w_down->ne[2] || w_up->ne[3] != 1 || w_down->ne[3] != 1) {
        return false;
    }
    if (x_up->ne[0] != w_up->ne[0] || x_up->ne[1] != 1 || x_up->ne[2] != n_tokens || x_up->ne[3] != 1) {
        return false;
    }
    if (x_down->ne[0] != w_down->ne[0] || x_down->ne[1] != n_used || x_down->ne[2] != n_tokens || x_down->ne[3] != 1) {
        return false;
    }
    if (w_down->ne[0] != w_up->ne[1]) {
        return false;
    }
    if (!ggml_is_contiguous(w_up) || !ggml_is_contiguous(w_down) || !ggml_is_contiguous(x_up) || !ggml_is_contiguous(down)) {
        return false;
    }
    if (ggml_cuda_mmq_needs_fallback(w_up->ne[1]) || ggml_cuda_mmq_needs_fallback(w_down->ne[1])) {
        return false;
    }
    const int64_t mean_rows = (n_tokens * n_used + n_experts - 1) / n_experts;
    if (mean_rows < 2 || mean_rows > 64) {
        return false;
    }
    const ggml_cuda_mmq_config config = ggml_cuda_mmq_get_config(GGML_TYPE_MXFP4, 64, false, cc, GGML_PREC_Q8);
    if (config.type == GGML_TYPE_COUNT || config.I != 128 || config.nthreads != 256) {
        return false;
    }
    if (mmq_get_nbytes_shared(config, cc) > ggml_cuda_info().devices[ctx.device].smpbo) {
        return false;
    }
    if (w_up->ne[0] % ggml_cuda_type_traits<GGML_TYPE_MXFP4>::qk != 0 ||
            w_down->ne[0] % ggml_cuda_type_traits<GGML_TYPE_MXFP4>::qk != 0) {
        return false;
    }
    return true;
}

static void ggml_cuda_mxfp4_pair_pack(ggml_backend_cuda_context & ctx, ggml_tensor * up, ggml_tensor * down) {
    cudaStream_t stream = ctx.stream();
    const int id = ggml_cuda_get_device();
    const int cc = ggml_cuda_info().devices[id].cc;

    const ggml_tensor * w_up   = up->src[0];
    const ggml_tensor * x_up   = up->src[1];
    const ggml_tensor * ids    = up->src[2];
    const ggml_tensor * w_down = down->src[0];
    const ggml_tensor * x_down = down->src[1];

    constexpr int J_best = 64;
    const int64_t n_used      = ids->ne[0];
    const int64_t n_tokens    = ids->ne[1];
    const int64_t n_experts   = w_up->ne[2];
    const int64_t ne_get_rows = n_tokens * n_used;
    const int ntj = (int) ggml_cuda_mm_ids_n_tiles(n_experts, ne_get_rows, J_best);

    const ggml_cuda_mmq_config config = ggml_cuda_mmq_get_config(GGML_TYPE_MXFP4, J_best, false, cc, GGML_PREC_Q8);
    const int nthreads     = config.nthreads;
    const int I            = config.I;
    const int nbytes_shared = (int) mmq_get_nbytes_shared(config, cc);
    const int nti_up       = (int) (w_up->ne[1] / I);

    const size_t src1_load_chunk_size = (size_t) nthreads * sizeof(int);
    const size_t src1_q8_1_padding =
        ((J_best * sizeof(block_q8_1_mmq) + src1_load_chunk_size - 1) / src1_load_chunk_size) * src1_load_chunk_size;

    const int64_t ne10_padded = GGML_PAD(w_up->ne[0], MATRIX_ROW_PADDING);
    const size_t nbytes_input = (size_t) ne_get_rows * (size_t) (ne10_padded / QK8_1_MMQ) * sizeof(block_q8_1_mmq) + src1_q8_1_padding;
    const size_t nbytes_hidden = (size_t) nti_up * (size_t) ne_get_rows * sizeof(block_q8_1_mmq) + src1_q8_1_padding;
    ggml_cuda_pool_alloc<char> input_q8_1(ctx.pool(), nbytes_input);
    ggml_cuda_pool_alloc<char> hidden(ctx.pool(), nbytes_hidden);
    ggml_cuda_pool_alloc<int32_t> ids_src1(ctx.pool(), ne_get_rows);

    mmq_routes routes;
    routes.width = J_best;
    routes.rows.alloc(ctx.pool(), ne_get_rows + J_best - 1);
    routes.tiles.alloc(ctx.pool(), ntj);

    const int si1 = (int) (ids->nb[1] / ggml_element_size(ids));
    const int64_t nb11 = (int64_t) x_up->nb[1];
    const int64_t nb12 = (int64_t) x_up->nb[2];
    GGML_ASSERT(nb12 % nb11 == 0);
    const int sis1 = (int) (nb12 / nb11);
    const size_t ts_down = ggml_type_size(down->type);
    const int64_t down_s1 = (int64_t) (down->nb[1] / ts_down);
    const int64_t down_s2 = (int64_t) (down->nb[2] / ts_down);

    ggml_cuda_launch_mm_ids_helper(
        (const int32_t *) ids->data, ids_src1.get(), routes.rows.get(), routes.tiles.get(),
        (int) n_experts, (int) n_tokens, (int) n_used, (int) x_up->ne[1], J_best, si1, sis1, /*write_inverse =*/ true,
        down->data, down->ne[0], down_s1, down_s2, down->type, stream);
    CUDA_CHECK(cudaGetLastError());

    const int64_t stride_token = (int64_t) (x_up->nb[2] / ggml_type_size(x_up->type));
    quantize_scatter_mmq_q8_1_cuda(x_up->data, x_up->type, ids_src1.get(), input_q8_1.get(), w_up->type,
        w_up->ne[0], stride_token, ne10_padded, n_tokens, ne_get_rows, (int) n_used, stream);
    CUDA_CHECK(cudaGetLastError());

    const size_t ts_up = ggml_type_size(w_up->type);
    const int stride_row_up     = (int) (w_up->nb[1] / ts_up);
    const int stride_channel_up = (int) (w_up->nb[2] / ts_up);
    const int nblocks_up        = (int) (w_up->ne[0] / ggml_cuda_type_traits<GGML_TYPE_MXFP4>::qk);
    const dim3 block_dims(32, nthreads / 32, 1);
    const dim3 grid_up(nti_up, ntj, 1);
    CUDA_SET_SHARED_MEMORY_LIMIT((mxfp4_up_pack_routes), nbytes_shared);
    mxfp4_up_pack_routes<<<grid_up, block_dims, nbytes_shared, stream>>>(
        (const char *) w_up->data, (const int *) input_q8_1.get(), routes.tiles.get(), (block_q8_1_mmq *) hidden.get(),
        (int) ne_get_rows, (int) w_up->ne[1], stride_row_up, stride_channel_up, nblocks_up);
    CUDA_CHECK(cudaGetLastError());

    const size_t ts_down_w = ggml_type_size(w_down->type);
    const int64_t d_ne00 = w_down->ne[0];
    const int64_t d_ne01 = w_down->ne[1];
    const int64_t d_ne02 = w_down->ne[2];
    const int64_t d_ne03 = w_down->ne[3];
    const int64_t d_s01  = (int64_t) (w_down->nb[1] / ts_down_w);
    const int64_t d_s02  = (int64_t) (w_down->nb[2] / ts_down_w);
    const int64_t d_s03  = (int64_t) (w_down->nb[3] / ts_down_w);
    const int64_t d_s1   = down_s1;
    const int64_t d_s2   = down_s2;
    const int64_t d_s3   = (int64_t) (down->nb[3] / ts_down);
    const int64_t ne10_down_padded = GGML_PAD(x_down->ne[0], MATRIX_ROW_PADDING);
    const int64_t d_s12 = x_down->ne[1] * ne10_down_padded * sizeof(block_q8_1) / (QK8_1 * sizeof(int));
    const int64_t d_s13 = x_down->ne[2] * d_s12;
    const ggml_cuda_mm_fusion_args_device fusion_device = {};
    const mmq_args args = {
        (const char *) w_down->data, w_down->type, (const int *) hidden.get(), routes.rows.get(), routes.tiles.get(),
        down->data, down->type, nullptr,
        d_ne00, d_ne01, ne_get_rows, d_s01, ne_get_rows, d_s1,
        d_ne02, 1, d_s02, d_s12, d_s2,
        d_ne03, x_down->ne[3], d_s03, d_s13, d_s3,
        ntj, J_best, fusion_device};

    ggml_cuda_mul_mat_q_switch_type(ctx, args, stream, GGML_PREC_Q8);
    CUDA_CHECK(cudaGetLastError());
}
#endif

void ggml_cuda_mxfp4_expert_pair(ggml_backend_cuda_context & ctx, ggml_tensor * up, ggml_tensor * down) {
#ifdef GGML_USE_HIP
    if (ggml_cuda_mxfp4_pair_pack_supported(ctx, up, down)) {
        ggml_cuda_mxfp4_pair_pack(ctx, up, down);
        return;
    }
#endif
    mmq_routes routes;
    ggml_cuda_mul_mat_q_impl(ctx, up->src[0], up->src[1], up->src[2], up, nullptr, false, routes);
    ggml_cuda_mul_mat_q_impl(ctx, down->src[0], up, down->src[2], down, nullptr, true, routes);
}

bool ggml_cuda_should_use_mmq(enum ggml_type type, int cc, int64_t ne11, int64_t n_experts) {
#ifdef GGML_CUDA_FORCE_CUBLAS
    return false;
#endif // GGML_CUDA_FORCE_CUBLAS

    bool mmq_supported;

    switch (type) {
        case GGML_TYPE_Q1_0:
        case GGML_TYPE_Q2_0:
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q8_0:
// -------------------------------------------------
        case GGML_TYPE_Q2_K:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
// -------------------------------------------------
        case GGML_TYPE_IQ1_S:
        case GGML_TYPE_IQ2_XXS:
        case GGML_TYPE_IQ2_XS:
        case GGML_TYPE_IQ2_S:
        case GGML_TYPE_IQ3_XXS:
        case GGML_TYPE_IQ3_S:
        case GGML_TYPE_IQ4_XS:
        case GGML_TYPE_IQ4_NL:
// -------------------------------------------------
        case GGML_TYPE_MXFP4:
        case GGML_TYPE_NVFP4:
            mmq_supported = true;
            break;
        case GGML_TYPE_TQ1_0:
        case GGML_TYPE_TQ2_0:
            // MMQ configs exist for NVIDIA only.
            mmq_supported = !GGML_CUDA_CC_IS_AMD(cc);
            break;
        default:
            mmq_supported = false;
            break;
    }

    if (!mmq_supported) {
        return false;
    }

    // MMQ tiles require at least 48 KiB per-block shared memory; fall back to BLAS otherwise.
    {
        const int    id    = ggml_cuda_get_device();
        const size_t smpbo = ggml_cuda_info().devices[id].smpbo;
        if (smpbo < 48 * 1024) {
            return false;
        }
    }

    // sm_80: MMQ saturates earlier than cuBLAS.
    if (cc == GGML_CUDA_CC_AMPERE && n_experts == 0) {
        switch (type) {
            case GGML_TYPE_IQ2_XS:
            case GGML_TYPE_IQ2_S:
            case GGML_TYPE_TQ1_0:
                return ne11 < 192;
            case GGML_TYPE_Q1_0:
                return ne11 < 512;
            case GGML_TYPE_Q2_0:
            case GGML_TYPE_Q4_0:
            case GGML_TYPE_Q4_1:
            case GGML_TYPE_Q5_0:
            case GGML_TYPE_Q5_1:
            case GGML_TYPE_Q3_K:
            case GGML_TYPE_Q4_K:
            case GGML_TYPE_IQ1_S:
            case GGML_TYPE_IQ4_XS:
            case GGML_TYPE_IQ4_NL:
            case GGML_TYPE_TQ2_0:
                return ne11 < 384;
            default:
                return ne11 < 256;
        }
    }

    if (turing_mma_available(cc)) {
        return true;
    }

    if (ggml_cuda_highest_compiled_arch(cc) < GGML_CUDA_CC_DP4A) {
        // for MoE, mmq is faster even without native dp4a
        // TODO: check if cards older than pascal might benefit from this as well
        return cc >= GGML_CUDA_CC_PASCAL && n_experts > 0;
    }

#ifdef GGML_CUDA_FORCE_MMQ
    return true;
#endif //GGML_CUDA_FORCE_MMQ

    if (GGML_CUDA_CC_IS_NVIDIA(cc)) {
        return !fp16_mma_hardware_available(cc) || ne11 < MMQ_DP4A_MAX_BATCH_SIZE || n_experts > 0;
    }

    if (amd_mfma_available(cc)) {
        // As of ROCM 7.0 rocblas/tensile performs very poorly on CDNA3 and hipblaslt (via ROCBLAS_USE_HIPBLASLT)
        // performs better but is currently suffering from a crash on this architecture.
        // TODO: Revisit when hipblaslt is fixed on CDNA3
        if (GGML_CUDA_CC_IS_CDNA3(cc)) {
            return true;
        }
        if (n_experts > 64 || ne11 <= 128) {
            return true;
        }
        if (type == GGML_TYPE_Q4_0 || type == GGML_TYPE_Q4_1 || type == GGML_TYPE_Q5_0 || type == GGML_TYPE_Q5_1) {
            return true;
        }
        if (ne11 <= 256 && (type == GGML_TYPE_Q2_K || type == GGML_TYPE_Q3_K || type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K || type == GGML_TYPE_IQ2_XS || type == GGML_TYPE_IQ2_S)) {
            return true;
        }
        return false;
    }

    if (amd_wmma_available(cc)) {
        if (GGML_CUDA_CC_IS_RDNA3(cc) || GGML_CUDA_CC_IS_RDNA4_M(cc)) {
            // High expert counts are almost always better on MMQ due to
            //     the synchronization overhead in the cuBLAS/hipBLAS path:
            // https://github.com/ggml-org/llama.cpp/pull/18202
            if (n_experts >= 64) {
                return true;
            }

            // For some quantization types MMQ can have lower peak TOPS than hipBLAS
            //     so it's only faster for sufficiently small batch sizes:
            switch (type) {
                case GGML_TYPE_Q6_K:
                    return ne11 <= (GGML_CUDA_CC_IS_RDNA3_0(cc) ? 128 : 256);
                case GGML_TYPE_Q8_0:
                    return !GGML_CUDA_CC_IS_RDNA3_5(cc) || ne11 <= 512;
                case GGML_TYPE_IQ2_XS:
                case GGML_TYPE_IQ2_S:
                    return GGML_CUDA_CC_IS_RDNA3_5(cc) || GGML_CUDA_CC_IS_RDNA4_M(cc) || ne11 <= 128;
                default:
                    return true;
            }
        }

        // For RDNA4 MMQ is consistently faster than dequantization + hipBLAS:
        // https://github.com/ggml-org/llama.cpp/pull/18537#issuecomment-3706422301
        return true;
    }

    // gfx900 (Vega 10), gfx909, and gfx90c lack native dp4a, losing to dequant + hipBLAS
    // for dense matrices; keep MMQ only for MoE, where the
    // hipBLAS path is much slower.
    if (cc == GGML_CUDA_CC_VEGA || GGML_CUDA_CC_IS_GCN_APU(cc)) {
        return n_experts > 0;
    }

    // MUSA: the MMQ kernels compute wrong values on PH1 (MTT S5000).
    if (cc == GGML_CUDA_CC_PH1) {
        return false;
    }

    return (!GGML_CUDA_CC_IS_CDNA(cc)) || ne11 < MMQ_DP4A_MAX_BATCH_SIZE;
}

bool ggml_cuda_mmq_fusion_is_efficient(
        const ggml_type type, const ggml_prec prec_requested, const int64_t nrows_x, const int64_t ncols, const int64_t nchannels, const int device) {
    const int    cc    = ggml_cuda_info().devices[device].cc;
    const int    nsm   = ggml_cuda_info().devices[device].nsm;
    const size_t smpbo = ggml_cuda_info().devices[device].smpbo;

    // Same tile width as ggml_cuda_mul_mat_q; the fused kernel has no fallback and writes I/2 output rows per tile.
    const bool      fallback  = false;
    const ggml_prec prec_src1 = ggml_cuda_mmq_get_prec_src1(type, prec_requested, cc);
    const int       J_best    = ggml_cuda_mmq_get_J_best(type, ncols, fallback, cc, smpbo, prec_src1);
    if (J_best == 0) {
        return false;
    }
    const int64_t nrows_tile = ggml_cuda_mmq_get_config(type, J_best, fallback, cc, prec_src1).I / 2;
    const int64_t ntiles     = (ncols + J_best - 1)/J_best * ((nrows_x + nrows_tile - 1)/nrows_tile) * nchannels;
    // Same condition as launch_mul_mat_q uses to run the stream-k kernel with one block per tile.
    const int64_t tiles_nwaves             = (ntiles + nsm - 1) / nsm;
    const int64_t tiles_efficiency_percent = 100 * ntiles / (nsm*tiles_nwaves);
    return tiles_efficiency_percent >= 90;
}
