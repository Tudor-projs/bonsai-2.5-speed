#include "common.cuh"
#include "convert.cuh"
#include "fwht.cuh"
#include "mmvdq.cuh"   // engine q8act: DQW_Q8_QA_BYTES

template <int N, typename T>
__launch_bounds__(4*ggml_cuda_get_physical_warp_size(), 1)
__global__ void fwht_cuda(const T * src, float * dst, const int64_t n_rows, const float scale) {
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();

    const int64_t r = (int64_t) blockIdx.x * blockDim.y + threadIdx.y;

    if (r >= n_rows) {
        return;
    }

    src += r * N;
    dst += r * N;

    static constexpr int el_w = N / warp_size;
    float     reg[el_w];
    const int lane = threadIdx.x;

    ggml_cuda_pdl_sync();
#pragma unroll
    for (int i = 0; i < el_w; ++i) {
        reg[i] = ggml_cuda_cast<float>(src[i * warp_size + lane]) * scale;
    }

#pragma unroll
    for (int h = 1; h < warp_size; h *= 2) {
#pragma unroll
        for (int j = 0; j < el_w; j++) {
            const float val  = reg[j];
            const float val2 = ggml_cuda_shfl_xor_f(val, h, warp_size);

            reg[j] = (lane & h) == 0 ? val + val2 : val2 - val;
        }
    }

#pragma unroll
    for (int h = warp_size; h < N; h *= 2) {
        const int step = h / warp_size;
#pragma unroll
        for (int j = 0; j < el_w; j += 2 * step) {
#pragma unroll
            for (int k = 0; k < step; k++) {
                const float x = reg[j + k];
                const float y = reg[j + k + step];

                reg[j + k]        = x + y;
                reg[j + k + step] = x - y;
            }
        }
    }

#pragma unroll
    for (int i = 0; i < el_w; ++i) {
        dst[i * warp_size + lane] = reg[i];
    }
}

// daily4b_bonsai (from llama.cpp b12483): wide FWHT blocks (1024-8192, e.g. Bonsai 2 prism.hadamard block 1024).
// One row per thread block; stages below the warp width shuffle, up to the block width use shared memory, the rest stay in registers.
#define GGML_CUDA_FWHT_BLOCK_NT 256
static __device__ __forceinline__ float d4b_gather_ld(const d4b_gather & g, const long long f) {   // engine cont_fold
    const long long i0 = f % g.ne0, f1 = f / g.ne0, i1 = f1 % g.ne1, f2 = f1 / g.ne1, i2 = f2 % g.ne2, i3 = f2 / g.ne2;
    return g.base[i0 + i1 * g.nb1 + i2 * g.nb2 + i3 * g.nb3];
}

template <int N, int NT, typename T, bool SG = false, bool GA = false>
__launch_bounds__(NT, 1)
__global__ void fwht_cuda_block(const T * src, float * dst, const int64_t n_rows, const float scale, const float * __restrict__ sg = nullptr, const int cps = 1,
                                const d4b_gather ga = {}) {
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int NE        = N / NT;
    static_assert(NE >= 1 && N % NT == 0 && NT % warp_size == 0, "bad FWHT block shape");

    __shared__ float s[N];

    const int64_t r = blockIdx.x;
    if (r >= n_rows) {
        return;
    }

    src += r * N;
    dst += r * N;

    const int tid  = threadIdx.x;
    const int lane = tid % warp_size;

    ggml_cuda_pdl_sync();

    float reg[NE];
    if constexpr (SG && GA) {   // engine cont_fold: the skipped CONT's value, then (x * s) * scale
        const float * sgr = sg + (int64_t) (r % cps) * N;
#pragma unroll
        for (int i = 0; i < NE; ++i) {
            reg[i] = (d4b_gather_ld(ga, (long long) r * N + i * NT + tid) * sgr[i * NT + tid]) * scale;
        }
    } else if constexpr (SG) {   // engine fwht_signs: (x * s) * scale, as the MUL node then this load
        const float * sgr = sg + (int64_t) (r % cps) * N;
#pragma unroll
        for (int i = 0; i < NE; ++i) {
            reg[i] = (ggml_cuda_cast<float>(src[i * NT + tid]) * sgr[i * NT + tid]) * scale;
        }
    } else {
#pragma unroll
    for (int i = 0; i < NE; ++i) {
        reg[i] = ggml_cuda_cast<float>(src[i * NT + tid]) * scale;
    }
    }

#pragma unroll
    for (int h = 1; h < warp_size; h *= 2) {
#pragma unroll
        for (int j = 0; j < NE; j++) {
            const float val  = reg[j];
            const float val2 = ggml_cuda_shfl_xor_f(val, h, warp_size);
            reg[j] = (lane & h) == 0 ? val + val2 : val2 - val;
        }
    }

#pragma unroll
    for (int h = warp_size; h < NT; h *= 2) {
#pragma unroll
        for (int j = 0; j < NE; j++) {
            s[j * NT + tid] = reg[j];
        }
        __syncthreads();
#pragma unroll
        for (int j = 0; j < NE; j++) {
            const float val  = reg[j];
            const float val2 = s[j * NT + (tid ^ h)];
            reg[j] = (tid & h) == 0 ? val + val2 : val2 - val;
        }
        __syncthreads();
    }

#pragma unroll
    for (int h = NT; h < N; h *= 2) {
        const int step = h / NT;
#pragma unroll
        for (int j = 0; j < NE; j += 2 * step) {
#pragma unroll
            for (int k = 0; k < step; k++) {
                const float x = reg[j + k];
                const float y = reg[j + k + step];
                reg[j + k]        = x + y;
                reg[j + k + step] = x - y;
            }
        }
    }

#pragma unroll
    for (int i = 0; i < NE; ++i) {
        dst[i * NT + tid] = reg[i];
    }
}

#if defined(GGML_USE_HIP)
// engine fwht_prep: fwht_cuda_block<1024, NT, float> (same stages, same sums) + the dq_wmma activation layout of its result
// (mmvdq.cu dqw_prep: yf[(sb*16 + s)*32 + lane] = 8 f16 of token lane % 16 at k = 256 sb + 128 (lane / 16) + 8 s + {0,2,1,3,4,6,5,7}[e],
// zeros for tokens >= n_tok). Blocks [0, R): the R = cpt * n_tok FWHT rows (row = token * cpt + chunk, cpt = K / 1024);
// blocks [R, R + (16 - n_tok) * cpt): the zero lanes of tokens n_tok..15.
static __device__ __forceinline__ int fwht_prep_idx(const int k, const int tok) {
    const int sb = k >> 8, w = k & 255, h = w >> 7, rr = w & 127, s = rr >> 3, j = rr & 7;
    const int e = j == 1 ? 2 : j == 2 ? 1 : j == 5 ? 6 : j == 6 ? 5 : j;
    return ((sb * 16 + s) * 32 + tok + 16 * h) * 8 + e;
}
// engine q8act: one wave per 64-block of a token's rotated values s[0 .. 64*nblk) (blocks b0 .. b0+nblk-1 of the row): d = absmax/127,
// q = rint(x * 127/absmax), sc[b*16 + tok] = {d, d*sum(q)}, q into the q8act layout (mmvdq.cuh) - the values dqw_q8_prep gives
static __device__ __forceinline__ void q8act_put(int8_t * __restrict__ qa, const int b, const int i, const int tok, const int q) {
    const int h = i >> 5, rr = i & 31, by = rr >> 2, ii = rr & 3;
    const int s = 2 * (by >> 2) + (ii >> 1), j = 4 * (ii & 1) + (by & 3);
    qa[(((int64_t) b * 4 + s) * 32 + tok + 16 * h) * 8 + j] = (int8_t) q;
}
static __device__ __forceinline__ void q8act_quant(const float * s, const int nblk, const int b0, const int tok, int8_t * __restrict__ qa, float2 * __restrict__ sc,
                                                   const int tid, const int nt) {
    const int wv = tid >> 5, lane = tid & 31;
    for (int bl = wv; bl < nblk; bl += nt >> 5) {
        const float v0 = s[bl * 64 + lane], v1 = s[bl * 64 + 32 + lane];
        float a = fmaxf(fabsf(v0), fabsf(v1));
        for (int o = 16; o > 0; o >>= 1) a = fmaxf(a, __shfl_xor(a, o, 32));
        const float d = a / 127.0f, inv = a > 0.0f ? 127.0f / a : 0.0f;
        const int q0 = (int) rintf(v0 * inv), q1 = (int) rintf(v1 * inv);
        int sq = q0 + q1;
        for (int o = 16; o > 0; o >>= 1) sq += __shfl_xor(sq, o, 32);
        const int b = b0 + bl;
        if (lane == 0) sc[(int64_t) b * 16 + tok] = make_float2(d, d * (float) sq);
        q8act_put(qa, b, lane, tok, q0);
        q8act_put(qa, b, 32 + lane, tok, q1);
    }
}

template <int NT, bool SG = false, bool GA = false>
__launch_bounds__(NT, 1)
__global__ void fwht_prep_1024(const float * src, float * dst, _Float16 * yf, const int R, const int cpt, const int n_tok, const float scale,
                               const float * __restrict__ sg = nullptr, const int cps = 1, const d4b_gather ga = {},
                               int8_t * __restrict__ qa = nullptr, float2 * __restrict__ qsc = nullptr) {
    constexpr int N         = 1024;
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int NE        = N / NT;
    static_assert(NE >= 1 && N % NT == 0 && NT % warp_size == 0, "bad FWHT block shape");

    __shared__ float s[N];

    const int r    = blockIdx.x;
    const int tid  = threadIdx.x;
    const int lane = tid % warp_size;

    ggml_cuda_pdl_sync();

    if (r >= R) {
        const int rz = r - R, tok = n_tok + rz / cpt, c = rz % cpt;
#pragma unroll
        for (int i = 0; i < NE; ++i) {
            yf[fwht_prep_idx(c * N + i * NT + tid, tok)] = (_Float16) 0.0f;
        }
        return;
    }

    src += (int64_t) r * N;
    dst += (int64_t) r * N;

    float reg[NE];
    if constexpr (SG && GA) {   // engine cont_fold
        const float * sgr = sg + (int64_t) (r % cps) * N;
#pragma unroll
        for (int i = 0; i < NE; ++i) {
            reg[i] = (d4b_gather_ld(ga, (long long) r * N + i * NT + tid) * sgr[i * NT + tid]) * scale;
        }
    } else if constexpr (SG) {   // engine fwht_signs: (x * s) * scale, as the MUL node then this load
        const float * sgr = sg + (int64_t) (r % cps) * N;
#pragma unroll
        for (int i = 0; i < NE; ++i) {
            reg[i] = (src[i * NT + tid] * sgr[i * NT + tid]) * scale;
        }
    } else {
#pragma unroll
    for (int i = 0; i < NE; ++i) {
        reg[i] = src[i * NT + tid] * scale;
    }
    }

#pragma unroll
    for (int h = 1; h < warp_size; h *= 2) {
#pragma unroll
        for (int j = 0; j < NE; j++) {
            const float val  = reg[j];
            const float val2 = ggml_cuda_shfl_xor_f(val, h, warp_size);
            reg[j] = (lane & h) == 0 ? val + val2 : val2 - val;
        }
    }

#pragma unroll
    for (int h = warp_size; h < NT; h *= 2) {
#pragma unroll
        for (int j = 0; j < NE; j++) {
            s[j * NT + tid] = reg[j];
        }
        __syncthreads();
#pragma unroll
        for (int j = 0; j < NE; j++) {
            const float val  = reg[j];
            const float val2 = s[j * NT + (tid ^ h)];
            reg[j] = (tid & h) == 0 ? val + val2 : val2 - val;
        }
        __syncthreads();
    }

#pragma unroll
    for (int h = NT; h < N; h *= 2) {
        const int step = h / NT;
#pragma unroll
        for (int j = 0; j < NE; j += 2 * step) {
#pragma unroll
            for (int k = 0; k < step; k++) {
                const float x = reg[j + k];
                const float y = reg[j + k + step];
                reg[j + k]        = x + y;
                reg[j + k + step] = x - y;
            }
        }
    }

    const int tok = r / cpt, c = r % cpt;
#pragma unroll
    for (int i = 0; i < NE; ++i) {
        dst[i * NT + tid] = reg[i];
        yf[fwht_prep_idx(c * N + i * NT + tid, tok)] = (_Float16) reg[i];
    }
    if (qa != nullptr) {   // engine q8act
#pragma unroll
        for (int i = 0; i < NE; ++i) { s[i * NT + tid] = reg[i]; }
        __syncthreads();
        q8act_quant(s, 16, 16 * c, tok, qa, qsc, tid, NT);
    }
}
#endif // defined(GGML_USE_HIP)

#if defined(GGML_USE_HIP)
// engine norm_fwht: rms_norm_f32<1024, true>'s computation line for line (same partial sums, same block_reduce, same products), then the
// sign multiply and fwht_prep_1024's butterflies (same pairs in the same order, lower + upper / lower - upper) for the CPT chunks of the row
template <int CPT>
__launch_bounds__(1024, 1)
__global__ void norm_fwht_prep(const float * x, const float * w, const float * sg, float * nw, float * f, _Float16 * yf,
                               const int ncols, const int n_tok, const float eps, const float scale, int8_t * __restrict__ qa, float2 * __restrict__ qsc) {
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    const int tok  = blockIdx.x;
    const int tid  = threadIdx.x;
    const int lane = tid % warp_size;
    if (tok >= n_tok) {   // the zero lanes of tokens n_tok..15 (as fwht_prep_1024's extra blocks)
#pragma unroll
        for (int c = 0; c < CPT; ++c) {
            yf[fwht_prep_idx(c * 1024 + tid, tok)] = (_Float16) 0.0f;
        }
        return;
    }
    x  += (int64_t) tok * ncols;
    nw += (int64_t) tok * ncols;
    f  += (int64_t) tok * ncols;
    __shared__ float s_sum[32];
    __shared__ float s[CPT * 1024];

    float tmp = 0.0f; // partial sum for thread in warp
    for (int col = tid; col < ncols; col += 1024) {
        const float xi = x[col];
        tmp += xi * xi;
    }
    tmp = block_reduce<block_reduce_method::SUM, 1024>(tmp, s_sum);
    const float mean  = tmp / ncols;
    const float scl   = rsqrtf(mean + eps);

    float v[CPT];
#pragma unroll
    for (int c = 0; c < CPT; ++c) {
        const int   col = c * 1024 + tid;
        const float d   = scl * x[col] * w[col];
        nw[col] = d;
        v[c] = (d * sg[col]) * scale;
    }
#pragma unroll
    for (int h = 1; h < warp_size; h *= 2) {
#pragma unroll
        for (int c = 0; c < CPT; ++c) {
            const float val  = v[c];
            const float val2 = ggml_cuda_shfl_xor_f(val, h, warp_size);
            v[c] = (lane & h) == 0 ? val + val2 : val2 - val;
        }
    }
#pragma unroll
    for (int h = warp_size; h < 1024; h *= 2) {
#pragma unroll
        for (int c = 0; c < CPT; ++c) {
            s[c * 1024 + tid] = v[c];
        }
        __syncthreads();
#pragma unroll
        for (int c = 0; c < CPT; ++c) {
            const float val  = v[c];
            const float val2 = s[c * 1024 + (tid ^ h)];
            v[c] = (tid & h) == 0 ? val + val2 : val2 - val;
        }
        __syncthreads();
    }
#pragma unroll
    for (int c = 0; c < CPT; ++c) {
        f[c * 1024 + tid] = v[c];
        yf[fwht_prep_idx(c * 1024 + tid, tok)] = (_Float16) v[c];
    }
    if (qa != nullptr) {   // engine q8act
#pragma unroll
        for (int c = 0; c < CPT; ++c) { s[c * 1024 + tid] = v[c]; }
        __syncthreads();
        q8act_quant(s, 16 * CPT, 0, tok, qa, qsc, tid, 1024);
    }
}
// engine norm_fwht v2: one 256-thread block per (token, 1024-chunk), as fwht_prep_1024. The row's sum of squares is rebuilt per block with
// rms_norm_f32<1024>'s exact tree: partial p (= thread p of the 1024) sums x[p], x[p + 1024], ... in order; this block's thread tid holds
// partials p = tid + 256 q (q = 0..3), i.e. lane tid % 32 of 1024-warp (tid / 32) + 8 q -> warp_reduce_sum per q = that warp's sum; the
// 32 warp sums then go through block_reduce's second warp_reduce_sum unchanged. Then the chunk's norm values, signs and fwht_prep_1024's stages.
template <int NT>
__launch_bounds__(NT, 1)
__global__ void norm_fwht_prep2(const float * x, const float * w, const float * sg, float * nw, float * f, _Float16 * yf,
                                const int ncols, const int cpt, const int R, const int n_tok, const float eps, const float scale,
                                int8_t * __restrict__ qa, float2 * __restrict__ qsc) {
    constexpr int N         = 1024;
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int NE        = N / NT;
    static_assert(NT == 256 && warp_size == 32, "norm_fwht_prep2: 256 threads, wave32");
    __shared__ float s[N];
    __shared__ float s_w[32];
    const int r    = blockIdx.x;
    const int tid  = threadIdx.x;
    const int lane = tid % warp_size;
    if (r >= R) {   // the zero lanes of tokens n_tok..15
        const int rz = r - R, tok = n_tok + rz / cpt, c = rz % cpt;
#pragma unroll
        for (int i = 0; i < NE; ++i) {
            yf[fwht_prep_idx(c * N + i * NT + tid, tok)] = (_Float16) 0.0f;
        }
        return;
    }
    const int tok = r / cpt, c = r % cpt;
    x  += (int64_t) tok * ncols;
    nw += (int64_t) tok * ncols;
    f  += (int64_t) r * N;
    float part[4];
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        float tmp = 0.0f; // partial sum for thread in warp
        for (int col = tid + 256 * q; col < ncols; col += 1024) {
            const float xi = x[col];
            tmp += xi * xi;
        }
        part[q] = warp_reduce_sum<warp_size>(tmp);
    }
    if (lane == 0) {
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            s_w[tid / warp_size + 8 * q] = part[q];
        }
    }
    __syncthreads();
    float tot = s_w[lane];   // block_reduce: lane < 1024 / 32 = all 32 lanes
    tot = warp_reduce_sum<warp_size>(tot);
    const float mean = tot / ncols;
    const float scl  = rsqrtf(mean + eps);

    float reg[NE];
#pragma unroll
    for (int i = 0; i < NE; ++i) {
        const int   col = c * N + i * NT + tid;
        const float d   = scl * x[col] * w[col];
        nw[col] = d;
        reg[i] = (d * sg[col]) * scale;
    }
#pragma unroll
    for (int h = 1; h < warp_size; h *= 2) {
#pragma unroll
        for (int j = 0; j < NE; j++) {
            const float val  = reg[j];
            const float val2 = ggml_cuda_shfl_xor_f(val, h, warp_size);
            reg[j] = (lane & h) == 0 ? val + val2 : val2 - val;
        }
    }
#pragma unroll
    for (int h = warp_size; h < NT; h *= 2) {
#pragma unroll
        for (int j = 0; j < NE; j++) {
            s[j * NT + tid] = reg[j];
        }
        __syncthreads();
#pragma unroll
        for (int j = 0; j < NE; j++) {
            const float val  = reg[j];
            const float val2 = s[j * NT + (tid ^ h)];
            reg[j] = (tid & h) == 0 ? val + val2 : val2 - val;
        }
        __syncthreads();
    }
#pragma unroll
    for (int h = NT; h < N; h *= 2) {
        const int step = h / NT;
#pragma unroll
        for (int j = 0; j < NE; j += 2 * step) {
#pragma unroll
            for (int k = 0; k < step; k++) {
                const float a = reg[j + k];
                const float b = reg[j + k + step];
                reg[j + k]        = a + b;
                reg[j + k + step] = a - b;
            }
        }
    }
#pragma unroll
    for (int i = 0; i < NE; ++i) {
        f[i * NT + tid] = reg[i];
        yf[fwht_prep_idx(c * N + i * NT + tid, tok)] = (_Float16) reg[i];
    }
    if (qa != nullptr) {   // engine q8act
#pragma unroll
        for (int i = 0; i < NE; ++i) { s[i * NT + tid] = reg[i]; }
        __syncthreads();
        q8act_quant(s, 16, 16 * c, tok, qa, qsc, tid, NT);
    }
}
#endif // defined(GGML_USE_HIP)

bool ggml_cuda_norm_fwht_prep(ggml_backend_cuda_context & ctx, const float * x, const float * w, const float * sg, float * nw, float * f, void * yf,
                              const int ncols, const int n_tok, const float eps, void * q8) {
    int8_t * qa = (int8_t *) q8; float2 * qsc = q8 ? (float2 *) ((char *) q8 + DQW_Q8_QA_BYTES) : nullptr;   // engine q8act
#if defined(GGML_USE_HIP)
    if (ncols != 5120 || n_tok < 1 || n_tok > 16 || yf == nullptr) {
        return false;
    }
    const float scale = 1 / sqrtf(1024);   // as ggml_cuda_fwht_prep
    static const bool v2 = !(getenv("DAILY4B_NORM_FWHT_V") && atoi(getenv("DAILY4B_NORM_FWHT_V")) == 1);   // engine norm_fwht: 2 = per chunk (default)
    if (v2) {
        const int cpt = ncols / 1024, R = cpt * n_tok;
        const ggml_cuda_kernel_launch_params lp = ggml_cuda_kernel_launch_params(dim3((unsigned) (R + (16 - n_tok) * cpt), 1, 1), dim3(256, 1, 1), 0, ctx.stream());
        ggml_cuda_kernel_launch(norm_fwht_prep2<256>, lp, x, w, sg, nw, f, (_Float16 *) yf, ncols, cpt, R, n_tok, eps, scale, qa, qsc);
        return true;
    }
    const ggml_cuda_kernel_launch_params lp = ggml_cuda_kernel_launch_params(dim3(16, 1, 1), dim3(1024, 1, 1), 0, ctx.stream());
    ggml_cuda_kernel_launch(norm_fwht_prep<5>, lp, x, w, sg, nw, f, (_Float16 *) yf, ncols, n_tok, eps, scale, qa, qsc);
    return true;
#else
    GGML_UNUSED_VARS(ctx, x, w, sg, nw, f, yf, ncols, n_tok, eps, q8);
    return false;
#endif
}

bool ggml_cuda_fwht_prep(ggml_backend_cuda_context & ctx, const ggml_tensor * src, ggml_tensor * dst, void * yf, const int K, const int n_tok,
                         const float * sx, const float * sg, const int sl, const d4b_gather * gx, void * q8) {
    int8_t * qa = (int8_t *) q8; float2 * qsc = q8 ? (float2 *) ((char *) q8 + DQW_Q8_QA_BYTES) : nullptr;   // engine q8act
#if defined(GGML_USE_HIP)
    if (src->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 || src->ne[0] != 1024 || !ggml_is_contiguous(src) || !ggml_is_contiguous(dst) ||
        !ggml_are_same_shape(src, dst) || K % 1024 != 0 || n_tok < 1 || n_tok > 16 || yf == nullptr) {
        return false;
    }
    const int     n   = 1024;
    const int     cpt = K / 1024;
    const int64_t R   = ggml_nrows(src);
    if (R != (int64_t) cpt * n_tok) {
        return false;
    }
    constexpr int nt = GGML_CUDA_FWHT_BLOCK_NT;
    const float scale = 1 / sqrtf(n);   // as ggml_cuda_op_fwht_impl
    const ggml_cuda_kernel_launch_params lp = ggml_cuda_kernel_launch_params(dim3((unsigned) (R + (int64_t) (16 - n_tok) * cpt), 1, 1), dim3(nt, 1, 1), 0, ctx.stream());
    if (sx != nullptr) {   // engine fwht_signs
        if (sg == nullptr || sl <= 0 || sl % n != 0 || ((int64_t) sl / n) <= 0) { return false; }
        if (gx != nullptr) {   // engine cont_fold
            ggml_cuda_kernel_launch(fwht_prep_1024<nt, true, true>, lp, sx, (float *) dst->data, (_Float16 *) yf, (int) R, cpt, n_tok, scale, sg, sl / n, *gx, qa, qsc);
            return true;
        }
        ggml_cuda_kernel_launch(fwht_prep_1024<nt, true>, lp, sx, (float *) dst->data, (_Float16 *) yf, (int) R, cpt, n_tok, scale, sg, sl / n, d4b_gather{}, qa, qsc);
        return true;
    }
    if (gx != nullptr) { return false; }
    ggml_cuda_kernel_launch(fwht_prep_1024<nt>, lp, (const float *) src->data, (float *) dst->data, (_Float16 *) yf, (int) R, cpt, n_tok, scale, (const float *) nullptr, 1, d4b_gather{}, qa, qsc);
    return true;
#else
    GGML_UNUSED_VARS(ctx, src, dst, yf, K, n_tok, sx, sg, sl, gx, q8);
    return false;
#endif
}

template <typename T>
static bool ggml_cuda_op_fwht_impl(ggml_backend_cuda_context & ctx, const ggml_tensor * src, ggml_tensor * dst) {
    const int     n    = src->ne[0];
    const int64_t rows = ggml_nrows(src);

    const T *     src_d = (const T *) src->data;
    float *       dst_d = (float *) dst->data;

    const int warp_size = ggml_cuda_info().devices[ggml_cuda_get_device()].warp_size;
    const int rows_per_block = 4;

    const int64_t num_blocks = (rows + rows_per_block - 1) / rows_per_block;

    cudaStream_t                         stream = ctx.stream();
    dim3                                 grid_dims(num_blocks, 1, 1);
    dim3                                 block_dims(warp_size, rows_per_block, 1);
    const ggml_cuda_kernel_launch_params launch_params =
        ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, stream);

    const float scale = 1 / sqrtf(n);

    switch (n) {
        case 64:
            ggml_cuda_kernel_launch(fwht_cuda<64, T>, launch_params, src_d, dst_d, rows, scale);
            return true;
        case 128:
            ggml_cuda_kernel_launch(fwht_cuda<128, T>, launch_params, src_d, dst_d, rows, scale);
            return true;
        case 256:
            ggml_cuda_kernel_launch(fwht_cuda<256, T>, launch_params, src_d, dst_d, rows, scale);
            return true;
        case 512:
            ggml_cuda_kernel_launch(fwht_cuda<512, T>, launch_params, src_d, dst_d, rows, scale);
            return true;
        default:
            break;
    }

    // wide blocks: one row per thread block
    {
        constexpr int nt = GGML_CUDA_FWHT_BLOCK_NT;
        dim3 grid_dims_w(rows, 1, 1);
        dim3 block_dims_w(nt, 1, 1);
        const ggml_cuda_kernel_launch_params launch_params_w = ggml_cuda_kernel_launch_params(grid_dims_w, block_dims_w, 0, stream);
        switch (n) {
            case 1024: ggml_cuda_kernel_launch(fwht_cuda_block<1024, nt, T>, launch_params_w, src_d, dst_d, rows, scale, (const float *) nullptr, 1, d4b_gather{}); return true;
            case 2048: ggml_cuda_kernel_launch(fwht_cuda_block<2048, nt, T>, launch_params_w, src_d, dst_d, rows, scale, (const float *) nullptr, 1, d4b_gather{}); return true;
            case 4096: ggml_cuda_kernel_launch(fwht_cuda_block<4096, nt, T>, launch_params_w, src_d, dst_d, rows, scale, (const float *) nullptr, 1, d4b_gather{}); return true;
            case 8192: ggml_cuda_kernel_launch(fwht_cuda_block<8192, nt, T>, launch_params_w, src_d, dst_d, rows, scale, (const float *) nullptr, 1, d4b_gather{}); return true;
            default:   return false;
        }
    }
}

bool ggml_cuda_op_mul_mat_use_fwht(const struct ggml_tensor * op) {
    const struct ggml_tensor * a = op->src[0];
    const struct ggml_tensor * b = op->src[1];

    return op->op == GGML_OP_MUL_MAT && ggml_get_op_params_i32(op, 1) == GGML_HINT_SRC0_IS_HADAMARD &&
           a->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 &&
           (b->type == GGML_TYPE_F32 || b->type == GGML_TYPE_F16) && ggml_is_contiguous(b) && ggml_is_contiguous(op) &&
           ggml_are_same_shape(b, op);
}

bool ggml_cuda_op_fwht(ggml_backend_cuda_context & ctx, const ggml_tensor * src, ggml_tensor * dst, const float * sx, const float * sg, const int sl,
                       const d4b_gather * gx) {
    GGML_ASSERT(ggml_are_same_shape(src, dst));
    if (!ggml_is_contiguous(src) || !ggml_is_contiguous(dst)) {
        return false;
    }
    if (dst->type != GGML_TYPE_F32) {
        return false;
    }
    if (sx != nullptr) {   // engine fwht_signs: 1024-wide F32 rows only
        if (src->type != GGML_TYPE_F32 || src->ne[0] != 1024 || sg == nullptr || sl <= 0 || sl % 1024 != 0) {
            return false;
        }
        constexpr int nt = GGML_CUDA_FWHT_BLOCK_NT;
        const int64_t rows = ggml_nrows(src);
        const ggml_cuda_kernel_launch_params lp = ggml_cuda_kernel_launch_params(dim3((unsigned) rows, 1, 1), dim3(nt, 1, 1), 0, ctx.stream());
        if (gx != nullptr) {   // engine cont_fold
            ggml_cuda_kernel_launch(fwht_cuda_block<1024, nt, float, true, true>, lp, sx, (float *) dst->data, rows, 1 / sqrtf(1024.0f), sg, sl / 1024, *gx);
            return true;
        }
        ggml_cuda_kernel_launch(fwht_cuda_block<1024, nt, float, true>, lp, sx, (float *) dst->data, rows, 1 / sqrtf(1024.0f), sg, sl / 1024, d4b_gather{});
        return true;
    }
    if (gx != nullptr) { return false; }

    switch (src->type) {
        case GGML_TYPE_F32:
            return ggml_cuda_op_fwht_impl<float>(ctx, src, dst);
        case GGML_TYPE_F16:
            return ggml_cuda_op_fwht_impl<half>(ctx, src, dst);
        default:
            return false;
    }
}
