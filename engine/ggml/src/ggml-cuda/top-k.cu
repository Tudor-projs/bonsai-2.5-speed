#include <thread>
#include <chrono>
#include <climits>
#include <cstdlib>
#include "argsort.cuh"
#include "top-k.cuh"

#ifdef GGML_CUDA_USE_CUB
#    include <cub/cub.cuh>
#    if (CCCL_MAJOR_VERSION >= 3 && CCCL_MINOR_VERSION >= 2)
#        define CUB_TOP_K_AVAILABLE
#        include <cuda/iterator>
using namespace cub;
#    endif  // CCCL_MAJOR_VERSION >= 3 && CCCL_MINOR_VERSION >= 2
#endif      // GGML_CUDA_USE_CUB

#ifdef CUB_TOP_K_AVAILABLE

static void top_k_cub(ggml_cuda_pool & pool,
                      const float *    src,
                      int *            dst,
                      const int        ncols,
                      const int        k,
                      cudaStream_t     stream) {
    auto requirements = cuda::execution::require(cuda::execution::determinism::not_guaranteed,
                                                 cuda::execution::output_ordering::unsorted);
    auto stream_env   = cuda::stream_ref{ stream };
    auto env          = cuda::std::execution::env{ stream_env, requirements };

    auto indexes_in = cuda::make_counting_iterator(0);

    size_t temp_storage_bytes = 0;
    CUDA_CHECK(DeviceTopK::MaxPairs(nullptr, temp_storage_bytes, src, cuda::discard_iterator(), indexes_in, dst, ncols, k,
                         env));

    ggml_cuda_pool_alloc<uint8_t> temp_storage_alloc(pool, temp_storage_bytes);
    void *                        d_temp_storage = temp_storage_alloc.get();

    CUDA_CHECK(DeviceTopK::MaxPairs(d_temp_storage, temp_storage_bytes, src, cuda::discard_iterator(), indexes_in, dst,
                         ncols, k, env));
}

#elif defined(GGML_CUDA_USE_CUB)  // CUB_TOP_K_AVAILABLE

static int next_power_of_2(int x) {
    int n = 1;
    while (n < x) {
        n *= 2;
    }
    return n;
}

#endif                            // CUB_TOP_K_AVAILABLE

#if !defined(GGML_CUDA_USE_CUB) && defined(GGML_USE_HIP)

static __device__ __forceinline__ uint32_t top_k_float_to_ordered(float value) {
    const uint32_t bits = __float_as_uint(value);
    const uint32_t mask = (uint32_t) (-(int32_t) (bits >> 31)) | 0x80000000U;
    return bits ^ mask;
}

struct top_k_radix_state {
    uint32_t prefix;
    uint32_t prefix_mask;
    int rank;
    int greater_count;
    int equal_count;
};

static __global__ void top_k_radix_init(top_k_radix_state * states, int nrows, int k) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < nrows) {
        states[row] = {0, 0, k, 0, 0};
    }
}

template<int BLOCK_SIZE, int RADIX_BITS>
static __global__ void top_k_radix_histogram(
        const float * __restrict__ src,
        const top_k_radix_state * __restrict__ states,
        int * __restrict__ block_histograms,
        int ncols,
        int blocks_per_row,
        int shift) {
    constexpr int NBINS = 1 << RADIX_BITS;

    const int row = blockIdx.x / blocks_per_row;
    const int row_block = blockIdx.x % blocks_per_row;
    const int tid = threadIdx.x;
    const float * row_src = src + (size_t) row * ncols;
    __shared__ int histogram[NBINS];

    histogram[tid] = 0;
    __syncthreads();

    const top_k_radix_state state = states[row];
    for (int col = row_block * BLOCK_SIZE + tid;
         col < ncols;
         col += blocks_per_row * BLOCK_SIZE) {
        const uint32_t key = top_k_float_to_ordered(row_src[col]);
        if ((key & state.prefix_mask) == state.prefix) {
            atomicAdd(&histogram[(key >> shift) & (NBINS - 1)], 1);
        }
    }
    __syncthreads();

    const size_t histogram_offset =
        ((size_t) row * blocks_per_row + row_block) * NBINS;
    block_histograms[histogram_offset + tid] = histogram[tid];
}

template<int BLOCK_SIZE, int RADIX_BITS>
static __global__ void top_k_radix_select(
        const int * __restrict__ block_histograms,
        top_k_radix_state * __restrict__ states,
        int blocks_per_row,
        int shift) {
    constexpr int NBINS = 1 << RADIX_BITS;

    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    __shared__ int histogram[NBINS];

    int count = 0;
    for (int row_block = 0; row_block < blocks_per_row; ++row_block) {
        const size_t offset = ((size_t) row * blocks_per_row + row_block) * NBINS;
        count += block_histograms[offset + tid];
    }
    histogram[tid] = count;
    __syncthreads();

    if (tid == 0) {
        top_k_radix_state state = states[row];
        int bin = NBINS - 1;
        while (bin > 0 && histogram[bin] < state.rank) {
            state.rank -= histogram[bin--];
        }
        state.prefix |= (uint32_t) bin << shift;
        state.prefix_mask |= (uint32_t) (NBINS - 1) << shift;
        states[row] = state;
    }
}

static __global__ void top_k_radix_reset_counters(top_k_radix_state * states, int nrows) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < nrows) {
        states[row].greater_count = 0;
        states[row].equal_count = 0;
    }
}

template<int BLOCK_SIZE>
static __global__ void top_k_radix_gather(
        const float * __restrict__ src,
        int * __restrict__ dst,
        top_k_radix_state * __restrict__ states,
        int ncols,
        int k,
        int blocks_per_row) {
    const int row = blockIdx.x / blocks_per_row;
    const int row_block = blockIdx.x % blocks_per_row;
    const int tid = threadIdx.x;
    const float * row_src = src + (size_t) row * ncols;
    int * row_dst = dst + (size_t) row * k;
    top_k_radix_state * state = &states[row];

    for (int col = row_block * BLOCK_SIZE + tid;
         col < ncols;
         col += blocks_per_row * BLOCK_SIZE) {
        const uint32_t key = top_k_float_to_ordered(row_src[col]);
        if (key > state->prefix) {
            const int pos = atomicAdd(&state->greater_count, 1);
            row_dst[pos] = col;
        } else if (key == state->prefix) {
            const int pos = atomicAdd(&state->equal_count, 1);
            if (pos < state->rank) {
                row_dst[k - state->rank + pos] = col;
            }
        }
    }
}

static void top_k_radix_cuda(
        ggml_cuda_pool & pool,
        const float * src, int * dst, int ncols, int nrows, int k, cudaStream_t stream) {
    constexpr int BLOCK_SIZE = 256;
    constexpr int RADIX_BITS = 8;
    constexpr int NBINS = 1 << RADIX_BITS;
    const int blocks_per_row = std::min((ncols + 1023) / 1024, 64);

    ggml_cuda_pool_alloc<top_k_radix_state> states_alloc(pool, nrows);
    ggml_cuda_pool_alloc<int> histograms_alloc(pool, (size_t) nrows * blocks_per_row * NBINS);
    top_k_radix_state * states = states_alloc.get();
    int * histograms = histograms_alloc.get();

    top_k_radix_init<<<(nrows + BLOCK_SIZE - 1) / BLOCK_SIZE, BLOCK_SIZE, 0, stream>>>(states, nrows, k);

    const dim3 row_grid(blocks_per_row * nrows);
    for (int shift = 32 - RADIX_BITS; shift >= 0; shift -= RADIX_BITS) {
        top_k_radix_histogram<BLOCK_SIZE, RADIX_BITS>
            <<<row_grid, BLOCK_SIZE, 0, stream>>>(
                src, states, histograms, ncols, blocks_per_row, shift);
        top_k_radix_select<BLOCK_SIZE, RADIX_BITS>
            <<<nrows, BLOCK_SIZE, 0, stream>>>(histograms, states, blocks_per_row, shift);
    }

    top_k_radix_reset_counters
        <<<(nrows + BLOCK_SIZE - 1) / BLOCK_SIZE, BLOCK_SIZE, 0, stream>>>(states, nrows);
    top_k_radix_gather<BLOCK_SIZE>
        <<<row_grid, BLOCK_SIZE, 0, stream>>>(
            src, dst, states, ncols, k, blocks_per_row);
}

// daily4b (2026-10-13): two-kernel top-k for small k (<= 16) over long rows (the DFlash helper's top-10 over 248K words, 16 rows
// a check; the radix select above is 11 kernels each). Each thread keeps its best K_MAX (value desc, index asc) of a strided
// slice; then k rounds of a block-wide max pop the winners: the exact top-k, sorted descending, ties to the lower index.
// DAILY4B_TOPK_SMALL=0 turns it off.
static bool top_k_small_on() {
    static const bool on = [] { const char * v = getenv("DAILY4B_TOPK_SMALL"); return !(v && atoi(v) == 0); }();
    return on;
}

static __device__ __forceinline__ bool top_k_small_better(const float a, const int ia, const float b, const int ib) {
    return a > b || (a == b && ia < ib);
}

// One stage: block (row, seg) takes candidates j in [seg*seg_len, min(n, (seg+1)*seg_len)) of its row (value vals[row*n + j],
// id ids[row*n + j] or j) and writes its top-k, sorted, to out_v/out_i[(row*nseg + seg)*k + r] (out_v null: only ids).
// Stage 1: 32 segments per row; stage 2: one block merges the 32*k candidates of a row.
template <int K_MAX, int BLOCK>
static __global__ void __launch_bounds__(BLOCK) top_k_small(const float * __restrict__ vals, const int * __restrict__ ids,
        const int n, const int nseg, const int seg_len, float * __restrict__ out_v, int * __restrict__ out_i, const int k) {
    constexpr int NW = BLOCK / WARP_SIZE;
    const int row = blockIdx.x / nseg, seg = blockIdx.x % nseg, tid = threadIdx.x, warp = tid / WARP_SIZE, lane = tid % WARP_SIZE;
    const float * x  = vals + (size_t) row * n;
    const int   * xi = ids ? ids + (size_t) row * n : nullptr;
    const int beg = seg * seg_len, end = min(n, beg + seg_len);

    float v[K_MAX];
    int   id[K_MAX];
#pragma unroll
    for (int i = 0; i < K_MAX; ++i) { v[i] = -INFINITY; id[i] = INT_MAX; }

    auto push = [&](float cv, int ci) {
        if (top_k_small_better(cv, ci, v[K_MAX - 1], id[K_MAX - 1])) {
#pragma unroll
            for (int i = 0; i < K_MAX; ++i) {
                if (top_k_small_better(cv, ci, v[i], id[i])) {
                    const float tv = v[i]; const int ti = id[i];
                    v[i] = cv; id[i] = ci; cv = tv; ci = ti;
                }
            }
        }
    };
    // positions: 16 values per thread per step (4 x float4 loads in flight), then the scalar tail
    int done = beg;
    if (!xi && (uintptr_t) (x + beg) % 16 == 0) {
        const int n4 = (end - beg) / 4;
        const float4 * x4 = (const float4 *) (x + beg);
        for (int b = tid; b < n4; b += 4 * BLOCK) {
            float4 q[4];
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                const int j = b + u * BLOCK;
                q[u] = j < n4 ? x4[j] : make_float4(-INFINITY, -INFINITY, -INFINITY, -INFINITY);
            }
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                const int j = b + u * BLOCK, c = beg + 4 * j;
                if (j < n4) { push(q[u].x, c); push(q[u].y, c + 1); push(q[u].z, c + 2); push(q[u].w, c + 3); }
            }
        }
        done = beg + 4 * n4;
    }
    for (int j = done + tid; j < end; j += BLOCK) {
        push(x[j], xi ? xi[j] : j);
    }

    __shared__ float s_v[NW];
    __shared__ int   s_i[NW];
    __shared__ int   s_t[NW];
    __shared__ int   win_t;
    const size_t out0 = ((size_t) row * nseg + seg) * k;
    for (int r = 0; r < k; ++r) {
        float bv = v[0]; int bi = id[0]; int bt = tid;
#pragma unroll
        for (int off = WARP_SIZE / 2; off > 0; off >>= 1) {
            const float ov = __shfl_xor(bv, off, WARP_SIZE); const int oi = __shfl_xor(bi, off, WARP_SIZE); const int ot = __shfl_xor(bt, off, WARP_SIZE);
            if (top_k_small_better(ov, oi, bv, bi)) { bv = ov; bi = oi; bt = ot; }
        }
        if (lane == 0) { s_v[warp] = bv; s_i[warp] = bi; s_t[warp] = bt; }
        __syncthreads();
        if (warp == 0) {
            bv = lane < NW ? s_v[lane] : -INFINITY; bi = lane < NW ? s_i[lane] : INT_MAX; bt = lane < NW ? s_t[lane] : -1;
#pragma unroll
            for (int off = WARP_SIZE / 2; off > 0; off >>= 1) {
                const float ov = __shfl_xor(bv, off, WARP_SIZE); const int oi = __shfl_xor(bi, off, WARP_SIZE); const int ot = __shfl_xor(bt, off, WARP_SIZE);
                if (top_k_small_better(ov, oi, bv, bi)) { bv = ov; bi = oi; bt = ot; }
            }
            if (lane == 0) {
                if (out_v) out_v[out0 + r] = bv;
                out_i[out0 + r] = bi;
                win_t = bt;
            }
        }
        __syncthreads();
        if (tid == win_t) {
#pragma unroll
            for (int i = 0; i < K_MAX - 1; ++i) { v[i] = v[i + 1]; id[i] = id[i + 1]; }
            v[K_MAX - 1] = -INFINITY; id[K_MAX - 1] = INT_MAX;
        }
        __syncthreads();
    }
}

// daily4b topk_fast (DAILY4B_TOPK_THRESH=1): top-k by a threshold from the warp maxima (see patch_topk_thresh.py)
static bool top_k_thresh_on() {
    static const bool on = [] { const char * v = getenv("DAILY4B_TOPK_THRESH"); return v && atoi(v) == 1; }();
    return on;
}
#define TKT_CAP 2048
static __device__ __forceinline__ uint64_t tkt_key(const float v, const int id) {   // larger = better: value desc, then id asc
    const uint32_t b = __float_as_uint(v);
    const uint32_t o = b ^ ((uint32_t) (-(int32_t) (b >> 31)) | 0x80000000U);
    return ((uint64_t) o << 32) | (uint32_t) (~(uint32_t) id);
}
static __device__ __forceinline__ uint64_t tkt_shfl_max(uint64_t m) {
#pragma unroll
    for (int off = WARP_SIZE / 2; off > 0; off >>= 1) {
        const uint32_t lo = __shfl_xor((uint32_t) m, off, WARP_SIZE), hi = __shfl_xor((uint32_t) (m >> 32), off, WARP_SIZE);
        const uint64_t o = ((uint64_t) hi << 32) | lo;
        m = o > m ? o : m;
    }
    return m;
}
template <int E>   // the warp's k best of its lanes' E keys each (0 = none): lane r < k gets the r-th best
static __device__ __forceinline__ uint64_t tkt_warp_topk(uint64_t (&key)[E], const int k) {
    const int lane = threadIdx.x % WARP_SIZE;
    uint64_t lm = 0; int le = 0;
#pragma unroll
    for (int e = 0; e < E; ++e) { if (key[e] > lm) { lm = key[e]; le = e; } }
    uint64_t mine = 0;
    for (int r = 0; r < k; ++r) {
        const uint64_t m = tkt_shfl_max(lm);
        if (lane == r) { mine = m; }
        if (m != 0 && lm == m) {   // (keys are unique: one lane)
#pragma unroll
            for (int e = 0; e < E; ++e) { if (e == le) { key[e] = 0; } }
            lm = 0; le = 0;
#pragma unroll
            for (int e = 0; e < E; ++e) { if (key[e] > lm) { lm = key[e]; le = e; } }
        }
    }
    return mine;
}
template <int BLOCK, int E>   // the block's k best -> out[0 .. k-1] sorted (written by warp 0)
static __device__ __forceinline__ void tkt_block_topk(uint64_t (&key)[E], const int k, uint64_t * out) {
    constexpr int NW = BLOCK / WARP_SIZE;
    __shared__ uint64_t s_k[NW * WARP_SIZE];
    const int tid = threadIdx.x, warp = tid / WARP_SIZE, lane = tid % WARP_SIZE;
    const uint64_t w = tkt_warp_topk<E>(key, k);
    s_k[warp * WARP_SIZE + lane] = w;
    __syncthreads();
    if (warp == 0) {
        uint64_t k2[NW];
#pragma unroll
        for (int q = 0; q < NW; ++q) { k2[q] = s_k[q * WARP_SIZE + lane]; }
        const uint64_t b = tkt_warp_topk<NW>(k2, k);
        if (lane < k) { out[lane] = b; }
    }
    __syncthreads();
}
template <int BLOCK, int E>
static __global__ void __launch_bounds__(BLOCK) tkt_wmax(const float * __restrict__ x, const int n, const int nseg, const int seg_len, uint64_t * __restrict__ wmax) {
    const int row = blockIdx.x / nseg, seg = blockIdx.x % nseg, tid = threadIdx.x, warp = tid / WARP_SIZE, lane = tid % WARP_SIZE;
    const float * xr = x + (size_t) row * n;
    const int beg = seg * seg_len, end = min(n, beg + seg_len), len = max(0, end - beg);
    uint64_t m = 0;
#pragma unroll
    for (int e = 0; e < E; ++e) { const int j = e * BLOCK + tid; if (j < len) { const uint64_t kk = tkt_key(xr[beg + j], beg + j); m = kk > m ? kk : m; } }
    m = tkt_shfl_max(m);
    if (lane == 0) { wmax[((size_t) row * nseg + seg) * (BLOCK / WARP_SIZE) + warp] = m; }
}
// daily4b topk_v2: DAILY4B_TOPK_V (see topk_v2\patch_topk_v2.py)
static int d4b_topk_v() {
    static const int v = [] { const char * e = getenv("DAILY4B_TOPK_V"); return e ? atoi(e) : 0; }();
    return v;
}
// tkt_wmax with float4 loads: thread tid reads elements e*4*BLOCK + 4*tid + c (e, c < 4) of its segment, so warp w's group is the 4 runs
// e*4*BLOCK + 128*w .. + 127. Needs seg_len % 4 == 0, n % 4 == 0 and a 16-byte aligned x.
template <int BLOCK>
static __global__ void __launch_bounds__(BLOCK) tkt_wmax4(const float * __restrict__ x, const int n, const int nseg, const int seg_len, uint64_t * __restrict__ wmax) {
    const int row = blockIdx.x / nseg, seg = blockIdx.x % nseg, tid = threadIdx.x, warp = tid / WARP_SIZE, lane = tid % WARP_SIZE;
    const float * xr = x + (size_t) row * n;
    const int beg = seg * seg_len, end = min(n, beg + seg_len), len = max(0, end - beg);
    float4 q[4];
#pragma unroll
    for (int e = 0; e < 4; ++e) { const int j = e * 4 * BLOCK + 4 * tid; q[e] = j + 3 < len ? *(const float4 *) (xr + beg + j) : make_float4(0.f, 0.f, 0.f, 0.f); }
    uint64_t m = 0;
#pragma unroll
    for (int e = 0; e < 4; ++e) {
        const int j = e * 4 * BLOCK + 4 * tid, c0 = beg + j;
        if (j + 3 < len) {
            uint64_t kk = tkt_key(q[e].x, c0);     m = kk > m ? kk : m;
            kk = tkt_key(q[e].y, c0 + 1);          m = kk > m ? kk : m;
            kk = tkt_key(q[e].z, c0 + 2);          m = kk > m ? kk : m;
            kk = tkt_key(q[e].w, c0 + 3);          m = kk > m ? kk : m;
        } else {
            for (int c = 0; c < 4; ++c) { if (j + c < len) { const uint64_t kk = tkt_key(xr[c0 + c], c0 + c); m = kk > m ? kk : m; } }
        }
    }
    m = tkt_shfl_max(m);
    if (lane == 0) { wmax[((size_t) row * nseg + seg) * (BLOCK / WARP_SIZE) + warp] = m; }
}
template <int BLOCK, int E>
static __global__ void __launch_bounds__(BLOCK) tkt_thresh(const uint64_t * __restrict__ wmax, const int m, const int k, uint64_t * __restrict__ th, int * __restrict__ cnt) {
    const int row = blockIdx.x, tid = threadIdx.x;
    uint64_t key[E];
#pragma unroll
    for (int e = 0; e < E; ++e) { const int j = e * BLOCK + tid; key[e] = j < m ? wmax[(size_t) row * m + j] : 0; }
    __shared__ uint64_t best[WARP_SIZE];
    tkt_block_topk<BLOCK, E>(key, k, best);
    if (tid == 0) { th[row] = best[k - 1]; cnt[row] = 0; }
}
template <int BLOCK, int E>
static __global__ void __launch_bounds__(BLOCK) tkt_collect(const float * __restrict__ x, const int n, const int nseg, const int seg_len,
                                                           const uint64_t * __restrict__ th, int * __restrict__ cnt, uint64_t * __restrict__ list) {
    const int row = blockIdx.x / nseg, seg = blockIdx.x % nseg, tid = threadIdx.x;
    const float * xr = x + (size_t) row * n;
    const int beg = seg * seg_len, end = min(n, beg + seg_len), len = max(0, end - beg);
    const uint64_t t = th[row];
#pragma unroll
    for (int e = 0; e < E; ++e) {
        const int j = e * BLOCK + tid;
        if (j < len) {
            const uint64_t kk = tkt_key(xr[beg + j], beg + j);
            if (kk >= t) { const int p = atomicAdd(&cnt[row], 1); if (p < TKT_CAP) { list[(size_t) row * TKT_CAP + p] = kk; } }
        }
    }
}
template <int BLOCK, int E>
static __global__ void __launch_bounds__(BLOCK) tkt_final(const float * __restrict__ x, const int n, const uint64_t * __restrict__ list,
                                                         const int * __restrict__ cnt, const int k, int * __restrict__ dst) {
    const int row = blockIdx.x, tid = threadIdx.x;
    __shared__ uint64_t best[WARP_SIZE];
    const int c = cnt[row];
    if (c <= TKT_CAP) {
        uint64_t key[E];
#pragma unroll
        for (int e = 0; e < E; ++e) { const int j = e * BLOCK + tid; key[e] = j < c ? list[(size_t) row * TKT_CAP + j] : 0; }
        tkt_block_topk<BLOCK, E>(key, k, best);
    } else {   // the list overflowed: the whole row, tile by tile, keeping the k best so far (exact, slow)
        if (tid < WARP_SIZE) { best[tid] = 0; }
        __syncthreads();
        const float * xr = x + (size_t) row * n;
        for (int base = 0; base < n; base += BLOCK * E) {
            uint64_t key[E + 1];
#pragma unroll
            for (int e = 0; e < E; ++e) { const int j = base + e * BLOCK + tid; key[e] = j < n ? tkt_key(xr[j], j) : 0; }
            key[E] = tid < k ? best[tid] : 0;
            __syncthreads();
            tkt_block_topk<BLOCK, E + 1>(key, k, best);
        }
    }
    if (tid < k) { dst[(size_t) row * k + tid] = best[tid] ? (int) ~(uint32_t) (best[tid] & 0xffffffffu) : 0; }
}
// ---- daily4b topk_fuse (DAILY4B_TOPK_FUSE=1; 2 = check against the 4-launch path): threshold + collect + final in one launch per row ----
static int top_k_fuse_mode() {
    static const int v = [] { const char * e = getenv("DAILY4B_TOPK_FUSE"); return e ? atoi(e) : 0; }();
    return v;
}
template <int BLOCK, int EW>   // EW * BLOCK >= the row's warp maxima (nseg * NW)
static __global__ void __launch_bounds__(BLOCK) tkf_rest(const float * __restrict__ x, const int n, const int nseg, const int seg_len,
                                                        const uint64_t * __restrict__ wmax, const int k, int * __restrict__ dst) {
    constexpr int NW = BLOCK / WARP_SIZE, E1 = 16, CAPE = TKT_CAP / BLOCK;
    const int row = blockIdx.x, tid = threadIdx.x, warp = tid / WARP_SIZE, lane = tid % WARP_SIZE, m = nseg * NW;
    __shared__ uint64_t s_best[WARP_SIZE];
    __shared__ uint64_t s_list[TKT_CAP];
    __shared__ int s_w[BLOCK * EW];
    __shared__ int s_nw, s_cnt;
    const uint64_t * wr = wmax + (size_t) row * m;
    {   // the threshold: the k-th best warp maximum (tkt_thresh)
        uint64_t key[EW];
#pragma unroll
        for (int e = 0; e < EW; ++e) { const int j = e * BLOCK + tid; key[e] = j < m ? wr[j] : 0; }
        tkt_block_topk<BLOCK, EW>(key, k, s_best);
    }
    const uint64_t t = s_best[k - 1];
    if (tid == 0) { s_nw = 0; s_cnt = 0; }
    __syncthreads();
    for (int j = tid; j < m; j += BLOCK) {   // the warps whose maximum reaches it
        if (wr[j] >= t) { const int q = atomicAdd(&s_nw, 1); s_w[q] = j; }
    }
    __syncthreads();
    const float * xr = x + (size_t) row * n;
    const int nw = s_nw;
    for (int q = warp; q < nw; q += NW) {   // their keys >= threshold (tkt_collect, one warp of tkt_wmax's layout at a time)
        const int wi = s_w[q], seg = wi / NW, w = wi % NW;
        const int beg = seg * seg_len, len = max(0, min(n, beg + seg_len) - beg);
#pragma unroll
        for (int e = 0; e < E1; ++e) {
            const int j = e * BLOCK + w * WARP_SIZE + lane;
            if (j < len) {
                const uint64_t kk = tkt_key(xr[beg + j], beg + j);
                if (kk >= t) { const int c = atomicAdd(&s_cnt, 1); if (c < TKT_CAP) { s_list[c] = kk; } }
            }
        }
    }
    __syncthreads();
    const int c = s_cnt;
    if (c <= TKT_CAP) {   // the k best (tkt_final)
        uint64_t key[CAPE];
#pragma unroll
        for (int e = 0; e < CAPE; ++e) { const int j = e * BLOCK + tid; key[e] = j < c ? s_list[j] : 0; }
        tkt_block_topk<BLOCK, CAPE>(key, k, s_best);
    } else {   // more than TKT_CAP keys qualify: the whole row, tile by tile (tkt_final's fallback)
        if (tid < WARP_SIZE) { s_best[tid] = 0; }
        __syncthreads();
        for (int base = 0; base < n; base += BLOCK * CAPE) {
            uint64_t key[CAPE + 1];
#pragma unroll
            for (int e = 0; e < CAPE; ++e) { const int j = base + e * BLOCK + tid; key[e] = j < n ? tkt_key(xr[j], j) : 0; }
            key[CAPE] = tid < k ? s_best[tid] : 0;
            __syncthreads();
            tkt_block_topk<BLOCK, CAPE + 1>(key, k, s_best);
        }
    }
    if (tid < k) { dst[(size_t) row * k + tid] = s_best[tid] ? (int) ~(uint32_t) (s_best[tid] & 0xffffffffu) : 0; }
}
static __global__ void tkf_cmp(const int * a, const int * b, const int n, const int k, unsigned int * nbad) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        if (a[i] != b[i]) {
            const unsigned int q = atomicAdd(nbad, 1u);
            if (q < 8) { printf("topk_fuse MISMATCH row %d rank %d: fused %d, 4-launch %d\n", i / k, i % k, a[i], b[i]); }
        }
    }
}
static void top_k_thresh_cuda(ggml_cuda_pool & pool, const float * src, int * dst, const int ncols, const int nrows, const int k, cudaStream_t stream) {
    if (top_k_fuse_mode() == 1 || top_k_fuse_mode() == 2) {   // daily4b topk_fuse
        constexpr int BLOCK = 256, E1 = 16, NW = BLOCK / WARP_SIZE;
        const int nseg = (ncols + BLOCK * E1 - 1) / (BLOCK * E1);   // <= 256 (ncols <= 1M)
        const int seg_len = (ncols + nseg - 1) / nseg;
        static bool said = false;
        if (!said) { said = true; GGML_LOG_WARN("daily4b topk_fuse: on (mode %d), first call %d x %d, k %d\n", top_k_fuse_mode(), nrows, ncols, k); }
        ggml_cuda_pool_alloc<uint64_t> wmax(pool, (size_t) nrows * nseg * NW);
        tkt_wmax<BLOCK, E1><<<nrows * nseg, BLOCK, 0, stream>>>(src, ncols, nseg, seg_len, wmax.get());
        if (top_k_fuse_mode() == 1) {
            tkf_rest<BLOCK, (256 * NW) / BLOCK><<<nrows, BLOCK, 0, stream>>>(src, ncols, nseg, seg_len, wmax.get(), k, dst);
            return;
        }
        static unsigned int * nbad = nullptr;
        if (nbad == nullptr) { CUDA_CHECK(cudaMalloc((void **) &nbad, sizeof(unsigned int))); CUDA_CHECK(cudaMemset(nbad, 0, sizeof(unsigned int))); }
        ggml_cuda_pool_alloc<int> fused(pool, (size_t) nrows * k);
        tkf_rest<BLOCK, (256 * NW) / BLOCK><<<nrows, BLOCK, 0, stream>>>(src, ncols, nseg, seg_len, wmax.get(), k, fused.get());
        ggml_cuda_pool_alloc<uint64_t> th(pool, (size_t) nrows);
        ggml_cuda_pool_alloc<int>      cnt(pool, (size_t) nrows);
        ggml_cuda_pool_alloc<uint64_t> list(pool, (size_t) nrows * TKT_CAP);
        tkt_thresh<BLOCK, (256 * NW) / BLOCK><<<nrows, BLOCK, 0, stream>>>(wmax.get(), nseg * NW, k, th.get(), cnt.get());
        tkt_collect<BLOCK, E1><<<nrows * nseg, BLOCK, 0, stream>>>(src, ncols, nseg, seg_len, th.get(), cnt.get(), list.get());
        tkt_final<BLOCK, TKT_CAP / BLOCK><<<nrows, BLOCK, 0, stream>>>(src, ncols, list.get(), cnt.get(), k, dst);
        tkf_cmp<<<1, 256, 0, stream>>>(fused.get(), dst, nrows * k, k, nbad);
        return;
    }
    constexpr int BLOCK = 256, E1 = 16, NW = BLOCK / WARP_SIZE;
    const int nseg = (ncols + BLOCK * E1 - 1) / (BLOCK * E1);   // <= 256 (ncols <= 1M)
    const int seg_len = (ncols + nseg - 1) / nseg;
    ggml_cuda_pool_alloc<uint64_t> wmax(pool, (size_t) nrows * nseg * NW);
    ggml_cuda_pool_alloc<uint64_t> th(pool, (size_t) nrows);
    ggml_cuda_pool_alloc<int>      cnt(pool, (size_t) nrows);
    ggml_cuda_pool_alloc<uint64_t> list(pool, (size_t) nrows * TKT_CAP);
    tkt_wmax<BLOCK, E1><<<nrows * nseg, BLOCK, 0, stream>>>(src, ncols, nseg, seg_len, wmax.get());
    tkt_thresh<BLOCK, (256 * NW) / BLOCK><<<nrows, BLOCK, 0, stream>>>(wmax.get(), nseg * NW, k, th.get(), cnt.get());
    tkt_collect<BLOCK, E1><<<nrows * nseg, BLOCK, 0, stream>>>(src, ncols, nseg, seg_len, th.get(), cnt.get(), list.get());
    tkt_final<BLOCK, TKT_CAP / BLOCK><<<nrows, BLOCK, 0, stream>>>(src, ncols, list.get(), cnt.get(), k, dst);
}

// ---- daily4b topk17 (DAILY4B_TOPK_SORT=1; 2 = compare): tkf_rest's two k-step tournaments -> bitonic sorts in shared memory ----
static int top_k_sort_mode() {
    static const int v = [] { const char * e = getenv("DAILY4B_TOPK_SORT"); return e ? atoi(e) : 0; }();
    return v;
}
template <int BLOCK>   // s[0 .. N) sorted descending (N a power of 2), all threads of the block
static __device__ __forceinline__ void tks_bitonic_desc(uint64_t * s, const int N) {
    for (int size = 2; size <= N; size <<= 1) {
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            for (int i = threadIdx.x; i < N / 2; i += BLOCK) {
                const int lo = 2 * i - (i & (stride - 1)), hi = lo + stride;
                const bool desc = (lo & size) == 0;
                const uint64_t a = s[lo], b = s[hi];
                if ((a < b) == desc) { s[lo] = b; s[hi] = a; }
            }
            __syncthreads();
        }
    }
}
// daily4b topk_v5: tks_bitonic_desc for N == 2*BLOCK (2 keys per thread: elements 2*tid, 2*tid + 1), the same compare-exchanges:
// pair (lo, lo ^ stride), descending when (lo & size) == 0 -> the lower index keeps the larger key, else the smaller
static __device__ __forceinline__ uint64_t tks_shfl_xor64(const uint64_t v, const int m) {
    const uint32_t lo = __shfl_xor((uint32_t) v, m, WARP_SIZE), hi = __shfl_xor((uint32_t) (v >> 32), m, WARP_SIZE);
    return ((uint64_t) hi << 32) | lo;
}
template <int BLOCK>
static __device__ __forceinline__ void tks_bitonic_desc2(uint64_t * s, const int N) {   // N == 2 * BLOCK; s filled, block barrier passed
    const int tid = threadIdx.x;
    uint64_t r0 = s[2 * tid], r1 = s[2 * tid + 1];
    for (int size = 2; size <= N; size <<= 1) {
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            if (stride == 1) {   // inside the thread: elements 2*tid (lower) and 2*tid + 1
                const bool d = ((2 * tid) & size) == 0;
                const uint64_t a = r0, b = r1;
                r0 = d ? (a > b ? a : b) : (a < b ? a : b);
                r1 = d ? (a < b ? a : b) : (a > b ? a : b);
            } else if (stride < 2 * WARP_SIZE) {   // inside the warp: the partner element sits in thread tid ^ (stride / 2)
                const uint64_t o0 = tks_shfl_xor64(r0, stride >> 1), o1 = tks_shfl_xor64(r1, stride >> 1);
                const int i0 = 2 * tid, i1 = 2 * tid + 1;
                const int l0 = i0 < (i0 ^ stride) ? i0 : (i0 ^ stride), l1 = i1 < (i1 ^ stride) ? i1 : (i1 ^ stride);
                const bool k0 = (i0 == l0) == ((l0 & size) == 0), k1 = (i1 == l1) == ((l1 & size) == 0);   // keep the larger?
                r0 = k0 ? (r0 > o0 ? r0 : o0) : (r0 < o0 ? r0 : o0);
                r1 = k1 ? (r1 > o1 ? r1 : o1) : (r1 < o1 ? r1 : o1);
            } else {   // across warps: through shared memory
                s[2 * tid] = r0; s[2 * tid + 1] = r1;
                __syncthreads();
                const int i0 = 2 * tid, i1 = 2 * tid + 1;
                const uint64_t o0 = s[i0 ^ stride], o1 = s[i1 ^ stride];
                const int l0 = i0 < (i0 ^ stride) ? i0 : (i0 ^ stride), l1 = i1 < (i1 ^ stride) ? i1 : (i1 ^ stride);
                const bool k0 = (i0 == l0) == ((l0 & size) == 0), k1 = (i1 == l1) == ((l1 & size) == 0);
                r0 = k0 ? (r0 > o0 ? r0 : o0) : (r0 < o0 ? r0 : o0);
                r1 = k1 ? (r1 > o1 ? r1 : o1) : (r1 < o1 ? r1 : o1);
                __syncthreads();
            }
        }
    }
    s[2 * tid] = r0; s[2 * tid + 1] = r1;
    __syncthreads();
}
template <int BLOCK, bool V4 = false>   // daily4b topk_v2: V4 = groups of tkt_wmax4
static __global__ void __launch_bounds__(BLOCK) tkf_sort(const float * __restrict__ x, const int n, const int nseg, const int seg_len,
                                                        const uint64_t * __restrict__ wmax, const int k, int * __restrict__ dst, const int stop = 0, const int rank4 = 0) {
    constexpr int NW = BLOCK / WARP_SIZE, E1 = 16, BK = 128, TILE = TKT_CAP - BK;
    const int row = blockIdx.x, tid = threadIdx.x, warp = tid / WARP_SIZE, lane = tid % WARP_SIZE, m = nseg * NW;
    __shared__ uint64_t s_list[TKT_CAP];
    __shared__ int s_w[TKT_CAP];
    __shared__ int s_nw, s_cnt;
    __shared__ uint64_t s_t;
    const uint64_t * wr = wmax + (size_t) row * m;
    int M = 1;
    while (M < m) { M <<= 1; }
    if (rank4 & 1) {   // daily4b topk_v4: the k-th best group maximum by ranking (keys unique; 0 = an empty group)
        for (int j = tid; j < m; j += BLOCK) { s_list[j] = wr[j]; }
        if (tid == 0) { s_t = 0; s_nw = 0; s_cnt = 0; }
        __syncthreads();
        for (int j = tid; j < m; j += BLOCK) {
            const uint64_t key = s_list[j];
            int above = 0;
            for (int q = 0; q < m; ++q) { above += s_list[q] > key ? 1 : 0; }
            if (key != 0 && above == k - 1) { s_t = key; }
        }
        __syncthreads();
    } else {
    for (int j = tid; j < M; j += BLOCK) { s_list[j] = j < m ? wr[j] : 0; }
    __syncthreads();
    if ((rank4 & 4) && M == 2 * BLOCK) { tks_bitonic_desc2<BLOCK>(s_list, M); }   // daily4b topk_v5
    else { tks_bitonic_desc<BLOCK>(s_list, M); }   // the threshold: the k-th best warp maximum
    if (tid == 0) { s_t = s_list[k - 1]; s_nw = 0; s_cnt = 0; }
    __syncthreads();
    }
    const uint64_t t = s_t;
    if (stop == 1) { if (tid == 0) { dst[(size_t) row * k] = (int) t; } return; }   // daily4b topk_v3: timing only
    for (int j = tid; j < m; j += BLOCK) {   // the warps whose maximum reaches it
        if (wr[j] >= t) { const int q = atomicAdd(&s_nw, 1); s_w[q] = j; }
    }
    __syncthreads();
    const float * xr = x + (size_t) row * n;
    const int nw = s_nw;
    if constexpr (V4) { if (rank4 & 2) {   // daily4b topk_v4: two groups per warp per round, all 8 float4 loads issued first
        for (int q = warp; q < nw; q += 2 * NW) {
            float4 qa[2][4];
            int c0s[2], lens[2], ws[2];
#pragma unroll
            for (int u = 0; u < 2; ++u) {
                const int qq = q + u * NW;
                ws[u] = -1; lens[u] = 0; c0s[u] = 0;
                if (qq < nw) {
                    const int wi = s_w[qq], seg = wi / NW;
                    ws[u] = wi % NW; c0s[u] = seg * seg_len; lens[u] = max(0, min(n, c0s[u] + seg_len) - c0s[u]);
                }
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const int j = e * 4 * BLOCK + ws[u] * 4 * WARP_SIZE + 4 * lane;
                    qa[u][e] = ws[u] >= 0 && j + 3 < lens[u] ? *(const float4 *) (xr + c0s[u] + j) : make_float4(0.f, 0.f, 0.f, 0.f);
                }
            }
#pragma unroll
            for (int u = 0; u < 2; ++u) {
                if (ws[u] < 0) { continue; }
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const int j = e * 4 * BLOCK + ws[u] * 4 * WARP_SIZE + 4 * lane, c0 = c0s[u] + j;
#pragma unroll
                    for (int cc = 0; cc < 4; ++cc) {
                        if (j + cc < lens[u]) {
                            const float v = j + 3 < lens[u] ? (cc == 0 ? qa[u][e].x : cc == 1 ? qa[u][e].y : cc == 2 ? qa[u][e].z : qa[u][e].w) : xr[c0 + cc];
                            const uint64_t kk = tkt_key(v, c0 + cc);
                            if (kk >= t) { const int c = atomicAdd(&s_cnt, 1); if (c < TKT_CAP) { s_list[c] = kk; } }
                        }
                    }
                }
            }
        }
    } }
    for (int q = warp; q < ((V4 && (rank4 & 2)) ? 0 : nw); q += NW) {   // their keys >= threshold (as tkf_rest)
        const int wi = s_w[q], seg = wi / NW, w = wi % NW;
        const int beg = seg * seg_len, len = max(0, min(n, beg + seg_len) - beg);
        if constexpr (V4) {   // daily4b topk_v2: warp w's 4 runs of 128 (tkt_wmax4's layout), lane: 4 neighbours per run
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int j = e * 4 * BLOCK + w * 4 * WARP_SIZE + 4 * lane, c0 = beg + j;
                float4 q = make_float4(0.f, 0.f, 0.f, 0.f);
                if (j + 3 < len) { q = *(const float4 *) (xr + c0); }
#pragma unroll
                for (int cc = 0; cc < 4; ++cc) {
                    if (j + cc < len) {
                        const float v = j + 3 < len ? (cc == 0 ? q.x : cc == 1 ? q.y : cc == 2 ? q.z : q.w) : xr[c0 + cc];
                        const uint64_t kk = tkt_key(v, c0 + cc);
                        if (kk >= t) { const int c = atomicAdd(&s_cnt, 1); if (c < TKT_CAP) { s_list[c] = kk; } }
                    }
                }
            }
        } else {
#pragma unroll
        for (int e = 0; e < E1; ++e) {
            const int j = e * BLOCK + w * WARP_SIZE + lane;
            if (j < len) {
                const uint64_t kk = tkt_key(xr[beg + j], beg + j);
                if (kk >= t) { const int c = atomicAdd(&s_cnt, 1); if (c < TKT_CAP) { s_list[c] = kk; } }
            }
        }
        }
    }
    __syncthreads();
    const int c = s_cnt;
    if (stop == 2) { if (tid == 0) { dst[(size_t) row * k] = c; } return; }   // daily4b topk_v3: timing only
    if (c <= TKT_CAP) {
        int N = 1;
        while (N < c) { N <<= 1; }
        for (int j = c + tid; j < N; j += BLOCK) { s_list[j] = 0; }
        __syncthreads();
        tks_bitonic_desc<BLOCK>(s_list, N);
    } else {   // more than TKT_CAP keys reach the threshold (e.g. a constant row): one pass over the row keeping only keys above the k-th
               // best so far (none of the others can be in the top k) in s_list[BK ..); sorted together with the best BK when it fills (exact)
        constexpr int CH = 4 * BLOCK;
        for (int j = tid; j < BK; j += BLOCK) { s_list[j] = 0; }
        if (tid == 0) { s_t = 0; s_cnt = 0; }
        __syncthreads();
        for (int base = 0; base < n; base += CH) {
            const uint64_t cut = s_t;
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int col = base + e * BLOCK + tid;
                if (col < n) {
                    const uint64_t kk = tkt_key(xr[col], col);
                    if (kk > cut) { const int q = atomicAdd(&s_cnt, 1); s_list[BK + q] = kk; }
                }
            }
            __syncthreads();
            const int pend = s_cnt;
            if (pend > TILE - CH || base + CH >= n) {
                for (int j = BK + pend + tid; j < TKT_CAP; j += BLOCK) { s_list[j] = 0; }
                __syncthreads();
                tks_bitonic_desc<BLOCK>(s_list, TKT_CAP);
                if (tid == 0) { s_t = s_list[k - 1]; s_cnt = 0; }
            }
            __syncthreads();
        }
    }
    for (int j = tid; j < k; j += BLOCK) { dst[(size_t) row * k + j] = s_list[j] ? (int) ~(uint32_t) (s_list[j] & 0xffffffffu) : 0; }
}
static __global__ void tks_cmp(const float * __restrict__ x, const int n, const int * __restrict__ a, const int * __restrict__ ref, const int k,
                               const int exact_order, unsigned long long * cnt) {   // one block per row: cnt[0] ids compared, [1] differ, [2] ties
    const int row = blockIdx.x;
    const int * ar = a + (size_t) row * k, * rr = ref + (size_t) row * k;
    for (int i = threadIdx.x; i < k; i += blockDim.x) {
        bool bad;
        if (exact_order) {
            bad = ar[i] != rr[i];
        } else {
            bool found = false;
            for (int j = 0; j < k; ++j) { found |= rr[j] == ar[i]; }
            bad = !found;
        }
        if (bad) {
            // a tie at the boundary (radix keeps any of the equal values): the same value as the k-th of the new list
            const bool tie = !exact_order && x[(size_t) row * n + ar[i]] == x[(size_t) row * n + ar[k - 1]];
            atomicAdd(cnt + (tie ? 2 : 1), 1ull);
        }
        atomicAdd(cnt + 0, 1ull);
    }
}
static void top_k_sort_cuda(ggml_cuda_pool & pool, const float * src, int * dst, const int ncols, const int nrows, const int k, cudaStream_t stream) {
    constexpr int BLOCK = 256, E1 = 16, NW = BLOCK / WARP_SIZE;
    const int nseg = (ncols + BLOCK * E1 - 1) / (BLOCK * E1);
    const int d4b_v = d4b_topk_v();   // daily4b topk_v2
    const bool v4 = (d4b_v >= 2 && d4b_v <= 5) && ncols % 4 == 0 && ((uintptr_t) src) % 16 == 0;
    const int rank4 = !v4 ? 0 : d4b_v == 4 ? 3 : d4b_v == 5 ? 6 : 0;   // daily4b topk_v4 / v5: 1 rank threshold, 2 two-group gather, 4 warp bitonic
    static const int d4b_stop = [] { const char * e = getenv("DAILY4B_TOPK_STOP"); return e ? atoi(e) : 0; }();   // daily4b topk_v3
    const int seg_len = v4 ? ((((ncols + nseg - 1) / nseg) + 3) & ~3) : (ncols + nseg - 1) / nseg;
    GGML_ASSERT(nseg * NW <= TKT_CAP && k <= nseg * NW && k <= 128 && seg_len <= BLOCK * E1);
    static bool said = false;
    if (!said) { said = true; GGML_LOG_WARN("daily4b topk17: sort top-k on (mode %d), first call %d x %d, k %d\n", top_k_sort_mode(), nrows, ncols, k); }
    ggml_cuda_pool_alloc<uint64_t> wmax(pool, (size_t) nrows * nseg * NW);
    if (v4) { tkt_wmax4<BLOCK><<<nrows * nseg, BLOCK, 0, stream>>>(src, ncols, nseg, seg_len, wmax.get()); }
    else    { tkt_wmax<BLOCK, E1><<<nrows * nseg, BLOCK, 0, stream>>>(src, ncols, nseg, seg_len, wmax.get()); }
    if (d4b_v == 1 || d4b_v == 3) { return; }   // daily4b topk_v2 / v3: timing only
    if (v4) { tkf_sort<BLOCK, true><<<nrows, BLOCK, 0, stream>>>(src, ncols, nseg, seg_len, wmax.get(), k, dst, d4b_stop, rank4); }
    else    { tkf_sort<BLOCK><<<nrows, BLOCK, 0, stream>>>(src, ncols, nseg, seg_len, wmax.get(), k, dst, d4b_stop); }
    if (top_k_sort_mode() != 2) {
        return;
    }
    static unsigned long long * cnt = nullptr;
    if (cnt == nullptr) {
        CUDA_CHECK(hipHostMalloc((void **) &cnt, 3 * sizeof(unsigned long long), hipHostMallocCoherent));
        for (int i = 0; i < 3; ++i) { ((volatile unsigned long long *) cnt)[i] = 0; }
        std::thread([] { for (int s2 = 0; ; ++s2) { std::this_thread::sleep_for(std::chrono::seconds(2));
            GGML_LOG_WARN("daily4b topk17 check: %d s, %llu ids compared, %llu differ, %llu ties at the k-th value\n", 2 * (s2 + 1),
                          ((volatile unsigned long long *) cnt)[0], ((volatile unsigned long long *) cnt)[1], ((volatile unsigned long long *) cnt)[2]); } }).detach();
    }
    ggml_cuda_pool_alloc<int> ref(pool, (size_t) nrows * k);
    if (k <= 32) {
        top_k_thresh_cuda(pool, src, ref.get(), ncols, nrows, k, stream);
    } else {
        top_k_radix_cuda(pool, src, ref.get(), ncols, nrows, k, stream);
    }
    tks_cmp<<<nrows, 64, 0, stream>>>(src, ncols, dst, ref.get(), k, k <= 32 ? 1 : 0, cnt);
}

// ---- daily4b helper_fast topk_mapped (DAILY4B_TOPK_MAPPED): see ggml-cuda.cu d4b_topk_mapped_node ----
// tmp[row][r] = the r-th best column of src_m's row (threshold top-k); dst = map[tmp] unless the row's picks are not all above -inf:
// then the whole full row, as tkt_final's overflow branch (exact).
template <int BLOCK, int E>
static __global__ void __launch_bounds__(BLOCK) tkm_map(const float * __restrict__ src_m, const int m, const int64_t * __restrict__ map,
                                                       const float * __restrict__ full, const int n, const int k, const int * __restrict__ tmp,
                                                       int * __restrict__ dst) {
    const int row = blockIdx.x, tid = threadIdx.x;
    __shared__ int bad;
    __shared__ uint64_t best[WARP_SIZE];
    if (tid == 0) { bad = 0; }
    __syncthreads();
    if (tid < k) {
        const float v = full[(size_t) row * n + map[tmp[(size_t) row * k + tid]]];   // (v5: the full row - the 64K rows' memory may be the TOP_K output)
        if (!(v > -INFINITY)) { atomicExch(&bad, 1); }
    }
    __syncthreads();
    if (!bad) {
        if (tid < k) { dst[(size_t) row * k + tid] = (int) map[tmp[(size_t) row * k + tid]]; }
        return;
    }
    if (tid < WARP_SIZE) { best[tid] = 0; }
    __syncthreads();
    const float * xr = full + (size_t) row * n;
    for (int base = 0; base < n; base += BLOCK * E) {
        uint64_t key[E + 1];
#pragma unroll
        for (int e = 0; e < E; ++e) { const int j = base + e * BLOCK + tid; key[e] = j < n ? tkt_key(xr[j], j) : 0; }
        key[E] = tid < k ? best[tid] : 0;
        __syncthreads();
        tkt_block_topk<BLOCK, E + 1>(key, k, best);
    }
    if (tid < k) { dst[(size_t) row * k + tid] = best[tid] ? (int) ~(uint32_t) (best[tid] & 0xffffffffu) : 0; }
}
bool ggml_cuda_top_k_mapped(ggml_backend_cuda_context & ctx, const float * src_m, const int m, const int64_t * map, const float * full,
                            const int n, const int nrows, const int k, int * dst) {
    if (!top_k_thresh_on() || m <= 1024 || m > (1 << 20) || n <= 1024 || n > (1 << 20) || k < 1 || k > 32) return false;
    ggml_cuda_pool_alloc<int> tmp(ctx.pool(), (size_t) nrows * k);
    top_k_thresh_cuda(ctx.pool(), src_m, tmp.get(), m, nrows, k, ctx.stream());
    tkm_map<256, TKT_CAP / 256><<<nrows, 256, 0, ctx.stream()>>>(src_m, m, map, full, n, k, tmp.get(), dst);
    return true;
}
#else
bool ggml_cuda_top_k_mapped(ggml_backend_cuda_context &, const float *, const int, const int64_t *, const float *, const int, const int, const int, int *) {
    return false;
}
#endif // !defined(GGML_CUDA_USE_CUB) && defined(GGML_USE_HIP)

void ggml_cuda_op_top_k(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0   = dst->src[0];
    const float *       src0_d = (const float *) src0->data;
    int *               dst_d  = (int *) dst->data;
    cudaStream_t        stream = ctx.stream();

    // are these asserts truly necessary?
    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_I32);
    GGML_ASSERT(ggml_is_contiguous(src0));

    const int64_t    ncols = src0->ne[0];
    const int64_t    nrows = ggml_nrows(src0);
    const int64_t    k     = dst->ne[0];
    ggml_cuda_pool & pool  = ctx.pool();
#ifdef CUB_TOP_K_AVAILABLE
    // TODO: Switch to `DeviceSegmentedTopK` for multi-row TopK once implemented
    // https://github.com/NVIDIA/cccl/issues/6391
    // TODO: investigate if there exists a point where parallelized argsort is faster than sequential top-k
    for (int i = 0; i < nrows; i++) {
        top_k_cub(pool, src0_d + i * ncols, dst_d + i * k, ncols, k, stream);
    }
#elif defined(GGML_CUDA_USE_CUB)  // CUB_TOP_K_AVAILABLE
    // Fall back to argsort + copy
    const int    ncols_pad      = next_power_of_2(ncols);
    const size_t shared_mem     = ncols_pad * sizeof(int);
    const size_t max_shared_mem = ggml_cuda_info().devices[ggml_cuda_get_device()].smpb;
    const bool   use_bitonic    = shared_mem <= max_shared_mem && ncols <= 1024;
    const int    chunk_nrows    = argsort_f32_i32_cuda_cub_chunk_nrows(src0->nb[1], nrows);

    ggml_cuda_pool_alloc<int> temp_dst_alloc(pool, ncols * chunk_nrows);
    int *                     tmp_dst = temp_dst_alloc.get();

    for (int64_t i = 0; i < nrows; i += chunk_nrows) {
        int iter_nrows = std::min((int64_t) chunk_nrows, nrows - i);

        if (use_bitonic) {
            argsort_f32_i32_cuda_bitonic(src0_d, tmp_dst, ncols, iter_nrows, GGML_SORT_ORDER_DESC, stream);
        } else {
            argsort_f32_i32_cuda_cub(pool, src0_d, tmp_dst, ncols, iter_nrows, GGML_SORT_ORDER_DESC, stream);
        }
        CUDA_CHECK(cudaMemcpy2DAsync(dst_d, k * sizeof(int), tmp_dst, ncols * sizeof(int), k * sizeof(int), iter_nrows,
                                     cudaMemcpyDeviceToDevice, stream));

        src0_d += ncols * iter_nrows;
        dst_d  += k     * iter_nrows;
    }
#else                             // GGML_CUDA_USE_CUB
#if defined(GGML_USE_HIP)
    if (top_k_sort_mode() >= 1 && ncols > 1024 && ncols <= (1 << 20) && k >= 1 && k <= 128 && top_k_thresh_on()) {   // daily4b topk17
        top_k_sort_cuda(pool, src0_d, dst_d, (int) ncols, (int) nrows, (int) k, stream);
    } else if (ncols > 1024 && ncols <= (1 << 20) && k >= 1 && k <= 32 && top_k_thresh_on()) {   // daily4b topk_fast
        top_k_thresh_cuda(pool, src0_d, dst_d, (int) ncols, (int) nrows, (int) k, stream);
    } else if (ncols > 1024 && k <= 16 && top_k_small_on()) {   // daily4b: two kernels instead of 11
        const int nseg = 32;
        const int seg_len = (((ncols + nseg - 1) / nseg) + 3) & ~3;
        ggml_cuda_pool_alloc<float> cand_v(pool, (size_t) nrows * nseg * k);
        ggml_cuda_pool_alloc<int>   cand_i(pool, (size_t) nrows * nseg * k);
        top_k_small<16, 256><<<nrows * nseg, 256, 0, stream>>>(src0_d, nullptr, ncols, nseg, seg_len, cand_v.get(), cand_i.get(), k);
        top_k_small<16, 512><<<nrows, 512, 0, stream>>>(cand_v.get(), cand_i.get(), nseg * k, 1, nseg * k, nullptr, dst_d, k);
    } else if (ncols > 1024) {
        top_k_radix_cuda(pool, src0_d, dst_d, ncols, nrows, k, stream);
    } else {
#endif // defined(GGML_USE_HIP)
        ggml_cuda_pool_alloc<int> temp_dst_alloc(pool, ncols * nrows);
        int *                     tmp_dst = temp_dst_alloc.get();
        argsort_f32_i32_cuda_bitonic(src0_d, tmp_dst, ncols, nrows, GGML_SORT_ORDER_DESC, stream);
        CUDA_CHECK(cudaMemcpy2DAsync(dst_d, k * sizeof(int), tmp_dst, ncols * sizeof(int), k * sizeof(int), nrows,
                                     cudaMemcpyDeviceToDevice, stream));
#if defined(GGML_USE_HIP)
    }
#endif // defined(GGML_USE_HIP)
#endif
}

#if defined(GGML_USE_HIP)   // engine: the selectors below use the HIP-only top-k kernels above
// codex_r4 guess_tail, isolated V2 compact selector

template <int BLOCK, bool V4 = false>   // daily4b topk_v2: V4 = groups of tkt_wmax4
static __global__ void __launch_bounds__(BLOCK) ca_gt_sort(const float * __restrict__ x, const int n, const int nseg, const int seg_len,
                                                        const uint64_t * __restrict__ wmax, const int k, int * __restrict__ dst, const int stop, const int rank4, const int64_t * d2t, const int * inverse, const int full_n, uint32_t * out_values) {
    constexpr int NW = BLOCK / WARP_SIZE, E1 = 16, BK = 128, TILE = TKT_CAP - BK;
    const int row = blockIdx.x, tid = threadIdx.x, warp = tid / WARP_SIZE, lane = tid % WARP_SIZE, m = nseg * NW;
    __shared__ uint64_t s_list[TKT_CAP];
    __shared__ int s_w[TKT_CAP];
    __shared__ int s_nw, s_cnt;
    __shared__ uint64_t s_t;
    const uint64_t * wr = wmax + (size_t) row * m;
    int M = 1;
    while (M < m) { M <<= 1; }
    if (rank4 & 1) {   // daily4b topk_v4: the k-th best group maximum by ranking (keys unique; 0 = an empty group)
        for (int j = tid; j < m; j += BLOCK) { s_list[j] = wr[j]; }
        if (tid == 0) { s_t = 0; s_nw = 0; s_cnt = 0; }
        __syncthreads();
        for (int j = tid; j < m; j += BLOCK) {
            const uint64_t key = s_list[j];
            int above = 0;
            for (int q = 0; q < m; ++q) { above += s_list[q] > key ? 1 : 0; }
            if (key != 0 && above == k - 1) { s_t = key; }
        }
        __syncthreads();
    } else {
    for (int j = tid; j < M; j += BLOCK) { s_list[j] = j < m ? wr[j] : 0; }
    __syncthreads();
    if ((rank4 & 4) && M == 2 * BLOCK) { tks_bitonic_desc2<BLOCK>(s_list, M); }   // daily4b topk_v5
    else { tks_bitonic_desc<BLOCK>(s_list, M); }   // the threshold: the k-th best warp maximum
    if (tid == 0) { s_t = s_list[k - 1]; s_nw = 0; s_cnt = 0; }
    __syncthreads();
    }
    const uint64_t t = s_t;
    if (stop == 1) { if (tid == 0) { dst[(size_t) row * k] = (int) t; } return; }   // daily4b topk_v3: timing only
    for (int j = tid; j < m; j += BLOCK) {   // the warps whose maximum reaches it
        if (wr[j] >= t) { const int q = atomicAdd(&s_nw, 1); s_w[q] = j; }
    }
    __syncthreads();
    const float * xr = x + (size_t) row * n;
    const int nw = s_nw;
    if constexpr (V4) { if (rank4 & 2) {   // daily4b topk_v4: two groups per warp per round, all 8 float4 loads issued first
        for (int q = warp; q < nw; q += 2 * NW) {
            float4 qa[2][4];
            int c0s[2], lens[2], ws[2];
#pragma unroll
            for (int u = 0; u < 2; ++u) {
                const int qq = q + u * NW;
                ws[u] = -1; lens[u] = 0; c0s[u] = 0;
                if (qq < nw) {
                    const int wi = s_w[qq], seg = wi / NW;
                    ws[u] = wi % NW; c0s[u] = seg * seg_len; lens[u] = max(0, min(n, c0s[u] + seg_len) - c0s[u]);
                }
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const int j = e * 4 * BLOCK + ws[u] * 4 * WARP_SIZE + 4 * lane;
                    qa[u][e] = ws[u] >= 0 && j + 3 < lens[u] ? *(const float4 *) (xr + c0s[u] + j) : make_float4(0.f, 0.f, 0.f, 0.f);
                }
            }
#pragma unroll
            for (int u = 0; u < 2; ++u) {
                if (ws[u] < 0) { continue; }
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const int j = e * 4 * BLOCK + ws[u] * 4 * WARP_SIZE + 4 * lane, c0 = c0s[u] + j;
#pragma unroll
                    for (int cc = 0; cc < 4; ++cc) {
                        if (j + cc < lens[u]) {
                            const float v = j + 3 < lens[u] ? (cc == 0 ? qa[u][e].x : cc == 1 ? qa[u][e].y : cc == 2 ? qa[u][e].z : qa[u][e].w) : xr[c0 + cc];
                            const uint64_t kk = tkt_key(v, c0 + cc);
                            if (kk >= t) { const int c = atomicAdd(&s_cnt, 1); if (c < TKT_CAP) { s_list[c] = kk; } }
                        }
                    }
                }
            }
        }
    } }
    for (int q = warp; q < ((V4 && (rank4 & 2)) ? 0 : nw); q += NW) {   // their keys >= threshold (as tkf_rest)
        const int wi = s_w[q], seg = wi / NW, w = wi % NW;
        const int beg = seg * seg_len, len = max(0, min(n, beg + seg_len) - beg);
        if constexpr (V4) {   // daily4b topk_v2: warp w's 4 runs of 128 (tkt_wmax4's layout), lane: 4 neighbours per run
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int j = e * 4 * BLOCK + w * 4 * WARP_SIZE + 4 * lane, c0 = beg + j;
                float4 q = make_float4(0.f, 0.f, 0.f, 0.f);
                if (j + 3 < len) { q = *(const float4 *) (xr + c0); }
#pragma unroll
                for (int cc = 0; cc < 4; ++cc) {
                    if (j + cc < len) {
                        const float v = j + 3 < len ? (cc == 0 ? q.x : cc == 1 ? q.y : cc == 2 ? q.z : q.w) : xr[c0 + cc];
                        const uint64_t kk = tkt_key(v, c0 + cc);
                        if (kk >= t) { const int c = atomicAdd(&s_cnt, 1); if (c < TKT_CAP) { s_list[c] = kk; } }
                    }
                }
            }
        } else {
#pragma unroll
        for (int e = 0; e < E1; ++e) {
            const int j = e * BLOCK + w * WARP_SIZE + lane;
            if (j < len) {
                const uint64_t kk = tkt_key(xr[beg + j], beg + j);
                if (kk >= t) { const int c = atomicAdd(&s_cnt, 1); if (c < TKT_CAP) { s_list[c] = kk; } }
            }
        }
        }
    }
    __syncthreads();
    const int c = s_cnt;
    if (stop == 2) { if (tid == 0) { dst[(size_t) row * k] = c; } return; }   // daily4b topk_v3: timing only
    if (c <= TKT_CAP) {
        int N = 1;
        while (N < c) { N <<= 1; }
        for (int j = c + tid; j < N; j += BLOCK) { s_list[j] = 0; }
        __syncthreads();
        tks_bitonic_desc<BLOCK>(s_list, N);
    } else {   // more than TKT_CAP keys reach the threshold (e.g. a constant row): one pass over the row keeping only keys above the k-th
               // best so far (none of the others can be in the top k) in s_list[BK ..); sorted together with the best BK when it fills (exact)
        constexpr int CH = 4 * BLOCK;
        for (int j = tid; j < BK; j += BLOCK) { s_list[j] = 0; }
        if (tid == 0) { s_t = 0; s_cnt = 0; }
        __syncthreads();
        for (int base = 0; base < n; base += CH) {
            const uint64_t cut = s_t;
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int col = base + e * BLOCK + tid;
                if (col < n) {
                    const uint64_t kk = tkt_key(xr[col], col);
                    if (kk > cut) { const int q = atomicAdd(&s_cnt, 1); s_list[BK + q] = kk; }
                }
            }
            __syncthreads();
            const int pend = s_cnt;
            if (pend > TILE - CH || base + CH >= n) {
                for (int j = BK + pend + tid; j < TKT_CAP; j += BLOCK) { s_list[j] = 0; }
                __syncthreads();
                tks_bitonic_desc<BLOCK>(s_list, TKT_CAP);
                if (tid == 0) { s_t = s_list[k - 1]; s_cnt = 0; }
            }
            __syncthreads();
        }
    }
    // Below this boundary omitted -inf entries can win. Use the ORIGINAL full-ID
    // total-order keys, including signed zeros/NaN payload ordering, on that row.
    const bool full_scan = s_list[k-1] <= tkt_key(-INFINITY, 0);
    if (full_scan) {
        constexpr int CH = 4 * BLOCK;
        for (int j = tid; j < BK; j += BLOCK) s_list[j] = 0;
        if (tid == 0) { s_t = 0; s_cnt = 0; }
        __syncthreads();
        for (int base = 0; base < full_n; base += CH) {
            const uint64_t cut = s_t;
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int col = base + e*BLOCK + tid;
                if (col < full_n) {
                    const int ix = inverse[col];
                    const uint32_t bits = ix >= 0 ? ((const uint32_t *)xr)[ix] : 0xff800000u;
                    const uint64_t kk = tkt_key(__uint_as_float(bits), col);
                    if (kk > cut) { const int q = atomicAdd(&s_cnt,1); s_list[BK+q] = kk; }
                }
            }
            __syncthreads();
            const int pend = s_cnt;
            if (pend > TILE-CH || base+CH >= full_n) {
                for (int j = BK+pend+tid; j < TKT_CAP; j += BLOCK) s_list[j] = 0;
                __syncthreads();
                tks_bitonic_desc<BLOCK>(s_list,TKT_CAP);
                if (tid == 0) { s_t = s_list[k-1]; s_cnt = 0; }
            }
            __syncthreads();
        }
    }
    for (int j = tid; j < k; j += BLOCK) {
        const int selected = (int)~(uint32_t)s_list[j];
        const int target = full_scan ? selected : (int)d2t[selected];
        const int compact = full_scan ? inverse[target] : selected;
        dst[(size_t)row*k+j] = target;
        out_values[(size_t)row*k+j] = compact >= 0 ? ((const uint32_t *)xr)[compact] : 0xff800000u;
    }
}

// Narrow caller guarantees compact/full contiguous float32, validated increasing d2t.

void ca_guess_full_cuda(ggml_backend_cuda_context & ctx, const float * compact,
                       const int64_t * d2t, const int32_t * inverse,
                       int32_t * ids, float * values, int full_n, int n, int rows, int k) {
    constexpr int BLOCK=256, NW=BLOCK/WARP_SIZE;
    const int nseg=(n+4095)/4096, seg_len=4096;
    GGML_ASSERT(n==65536 && full_n==248320 && rows>=1 && rows<=16 && k<=128);
    // The llama-side contract pins the compact tensor through the whole graph.
    // Thus no saved-row copy and no expanded-logit write is required.
    ggml_cuda_pool_alloc<uint64_t> maxima(ctx.pool(),(size_t)rows*nseg*NW);
    tkt_wmax4<BLOCK><<<rows*nseg,BLOCK,0,ctx.stream()>>>(compact,n,nseg,seg_len,maxima.get());
    ca_gt_sort<BLOCK,true><<<rows,BLOCK,0,ctx.stream()>>>(compact,n,nseg,seg_len,maxima.get(),k,ids,0,0,d2t,inverse,full_n,(uint32_t *)values);
    CUDA_CHECK(cudaGetLastError());
}

// ---- daily4b lmhead_max (DAILY4B_LMHEAD_MAX=1): the sorted top-k from the matmul's per-16-column key maxima ----
template <int BLOCK>
static __global__ void __launch_bounds__(BLOCK) tkg_sort(const float * __restrict__ x, const int n, const uint64_t * __restrict__ gmax,
                                                        const int nblk, const int k, int * __restrict__ dst) {
    constexpr int NW = BLOCK / WARP_SIZE, BK = 128, TILE = TKT_CAP - BK;
    const int row = blockIdx.x, tid = threadIdx.x, warp = tid / WARP_SIZE, lane = tid % WARP_SIZE;
    const int ng = (nblk + 31) / 32;   // groups of 32 matmul blocks = 512 consecutive columns
    __shared__ uint64_t s_list[TKT_CAP];
    __shared__ uint64_t s_g[2 * BLOCK];
    __shared__ int s_w[2 * BLOCK];
    __shared__ int s_nw, s_cnt;
    __shared__ uint64_t s_t;
    const uint64_t * gr = gmax + (size_t) row * nblk;
    for (int j = tid; j < 2 * BLOCK; j += BLOCK) {
        uint64_t m = 0;
        if (j < ng) {
            const int b0 = j * 32, b1 = min(nblk, b0 + 32);
#pragma unroll 8
            for (int b = b0; b < b1; ++b) { const uint64_t v = gr[b]; m = v > m ? v : m; }
        }
        s_g[j] = m; s_list[j] = m;
    }
    if (tid == 0) { s_nw = 0; s_cnt = 0; }
    __syncthreads();
    tks_bitonic_desc2<BLOCK>(s_list, 2 * BLOCK);   // the k-th best group maximum
    if (tid == 0) { s_t = s_list[k - 1]; }
    __syncthreads();
    const uint64_t t = s_t;
    for (int j = tid; j < ng; j += BLOCK) {   // the groups whose maximum reaches it
        if (s_g[j] >= t) { const int q = atomicAdd(&s_nw, 1); s_w[q] = j; }
    }
    __syncthreads();
    const float * xr = x + (size_t) row * n;
    const int nw = s_nw;
    for (int q = warp; q < nw; q += 2 * NW) {   // two groups per warp, all 8 float4 loads first; lane: columns e*128 + 4*lane .. + 3
        float4 qa[2][4];
        int base[2];
#pragma unroll
        for (int u = 0; u < 2; ++u) {
            base[u] = q + u * NW < nw ? s_w[q + u * NW] * 512 : -1;
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int j = base[u] + e * 128 + 4 * lane;
                qa[u][e] = base[u] >= 0 && j + 3 < n ? *(const float4 *) (xr + j) : make_float4(0.f, 0.f, 0.f, 0.f);
            }
        }
#pragma unroll
        for (int u = 0; u < 2; ++u) {
            if (base[u] < 0) { continue; }
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int j = base[u] + e * 128 + 4 * lane;
#pragma unroll
                for (int cc = 0; cc < 4; ++cc) {
                    if (j + cc < n) {
                        const float v = j + 3 < n ? (cc == 0 ? qa[u][e].x : cc == 1 ? qa[u][e].y : cc == 2 ? qa[u][e].z : qa[u][e].w) : xr[j + cc];
                        const uint64_t kk = tkt_key(v, j + cc);
                        if (kk >= t) { const int c = atomicAdd(&s_cnt, 1); if (c < TKT_CAP) { s_list[c] = kk; } }
                    }
                }
            }
        }
    }
    __syncthreads();
    const int c = s_cnt;
    if (c <= TKT_CAP) {
        int N = 1;
        while (N < c) { N <<= 1; }
        for (int j = c + tid; j < N; j += BLOCK) { s_list[j] = 0; }
        __syncthreads();
        tks_bitonic_desc<BLOCK>(s_list, N);
    } else {   // more than TKT_CAP keys reach the threshold: tkf_sort's pass over the whole row (exact)
        constexpr int CH = 4 * BLOCK;
        for (int j = tid; j < BK; j += BLOCK) { s_list[j] = 0; }
        if (tid == 0) { s_t = 0; s_cnt = 0; }
        __syncthreads();
        for (int base = 0; base < n; base += CH) {
            const uint64_t cut = s_t;
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int col = base + e * BLOCK + tid;
                if (col < n) {
                    const uint64_t kk = tkt_key(xr[col], col);
                    if (kk > cut) { const int q = atomicAdd(&s_cnt, 1); s_list[BK + q] = kk; }
                }
            }
            __syncthreads();
            const int pend = s_cnt;
            if (pend > TILE - CH || base + CH >= n) {
                for (int j = BK + pend + tid; j < TKT_CAP; j += BLOCK) { s_list[j] = 0; }
                __syncthreads();
                tks_bitonic_desc<BLOCK>(s_list, TKT_CAP);
                if (tid == 0) { s_t = s_list[k - 1]; s_cnt = 0; }
            }
            __syncthreads();
        }
    }
    for (int j = tid; j < k; j += BLOCK) { dst[(size_t) row * k + j] = s_list[j] ? (int) ~(uint32_t) (s_list[j] & 0xffffffffu) : 0; }
}
// false: not this path (the caller runs the normal TOP_K); only where the normal TOP_K would take the sorted path (exact order)
bool ggml_cuda_top_k_from_gmax(ggml_backend_cuda_context & ctx, const float * src, const uint64_t * gmax, const int nblk, const int ncols,
                               const int nrows, const int k, int * dst) {
    constexpr int BLOCK = 256;
    const int ng = (nblk + 31) / 32;
    if (!(top_k_sort_mode() >= 1 && top_k_thresh_on() && ncols > 1024 && ncols <= (1 << 20))) { return false; }
    if (ng > 2 * BLOCK || k < 1 || k > 128 || k > ng || ncols % 4 != 0 || ((uintptr_t) src) % 16 != 0 || (int64_t) nblk * 16 < ncols) { return false; }
    tkg_sort<BLOCK><<<nrows, BLOCK, 0, ctx.stream()>>>(src, ncols, gmax, nblk, k, dst);
    CUDA_CHECK(cudaGetLastError());
    return true;
}
#else   // engine: CUDA builds - stubs (only the daily4b DFlash-helper paths on RDNA4 call these)
void ca_guess_full_cuda(ggml_backend_cuda_context &, const float *, const int64_t *, const int32_t *, int32_t *, float *, int, int, int, int) {
    GGML_ABORT("ca_guess_full_cuda: HIP only");
}
bool ggml_cuda_top_k_from_gmax(ggml_backend_cuda_context &, const float *, const uint64_t *, const int, const int, const int, const int, int *) {
    return false;
}
#endif // defined(GGML_USE_HIP)
