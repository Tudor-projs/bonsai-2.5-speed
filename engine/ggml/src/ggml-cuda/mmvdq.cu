#include "mmvdq.cuh"
#include "unary.cuh"

#include <cstdlib>

// -1 = unset (use arch default), 0 = force off, 1 = force on.
static int dq_env_override(const char * name) {
    const char * v = getenv(name);
    if (!v) return -1;
    return (v[0] == '0' && v[1] == '\0') ? 0 : 1;
}

bool ggml_cuda_dq_mmv_enabled(bool arch_default) {
    static const int ov = dq_env_override("GGML_CUDA_DQ_MMV");
    return ov < 0 ? arch_default : (bool) ov;
}

bool ggml_cuda_dq_q6k_enabled(bool arch_default) {
    static const int ov = dq_env_override("GGML_CUDA_DQ_Q6K");
    return ov < 0 ? arch_default : (bool) ov;
}

// Rows-per-block tuning knob. Only 1/2/4/8 are instantiated; anything else
// warns once and falls back to 1. Cached so we don't re-read the env per matvec.
static int dq_num_rows_init() {
    const char * v = getenv("GGML_CUDA_DQ_ROWS");
    if (!v) return 1;
    const int r = atoi(v);
    if (r == 1 || r == 2 || r == 4 || r == 8) return r;
    GGML_LOG_WARN("%s: unsupported GGML_CUDA_DQ_ROWS=%s (expected 1/2/4/8), using 1\n", __func__, v);
    return 1;
}

static int dq_num_rows() {
    static const int rows = dq_num_rows_init();
    return rows;
}

// Q4_K scale/min extraction, identical to get_scale_min_k4 in convert.cu.
static __device__ __forceinline__ void dq_get_scale_min_k4(int j, const uint8_t * q, uint8_t & d, uint8_t & m) {
    if (j < 4) {
        d = q[j] & 63; m = q[j + 4] & 63;
    } else {
        d = (q[j+4] & 0xF) | ((q[j-4] >> 6) << 4);
        m = (q[j+4] >>  4) | ((q[j-0] >> 6) << 4);
    }
}

// Per-super-block dot for one Q4_K block against pre-loaded (float4) activation.
// Shared by the plain and gate+up-fused kernels so the dequant math lives once.
static __device__ __forceinline__ float dq_dot_q4_K(
        const block_q4_K * b, int q_offset, int v_im,
        const float4 & by10, const float4 & by132, const float4 & by20, const float4 & by232,
        float sum10, float sum32, float sum20, float sum42) {
    const float dall = __low2float(b->dm);
    const float dmin = __high2float(b->dm);

    uint8_t dx, mx, dy, my, dz, mz, dw, mw;
    dq_get_scale_min_k4(2*v_im + 0, b->scales, dx, mx);
    dq_get_scale_min_k4(2*v_im + 1, b->scales, dy, my);
    dq_get_scale_min_k4(2*v_im + 4, b->scales, dz, mz);
    dq_get_scale_min_k4(2*v_im + 5, b->scales, dw, mw);

    const uint32_t * qs32 = (const uint32_t *) b->qs;
    const uint32_t qs0  = qs32[q_offset/4     ];
    const uint32_t qs64 = qs32[q_offset/4 + 16];

    const float sx =
        by10.x * (float) ((qs0 >>  0) & 0xF) + by10.y * (float) ((qs0 >>  8) & 0xF) +
        by10.z * (float) ((qs0 >> 16) & 0xF) + by10.w * (float) ((qs0 >> 24) & 0xF);
    const float sy =
        by132.x * (float) ((qs0 >>  4) & 0xF) + by132.y * (float) ((qs0 >> 12) & 0xF) +
        by132.z * (float) ((qs0 >> 20) & 0xF) + by132.w * (float) ((qs0 >> 28) & 0xF);
    const float sz =
        by20.x * (float) ((qs64 >>  0) & 0xF) + by20.y * (float) ((qs64 >>  8) & 0xF) +
        by20.z * (float) ((qs64 >> 16) & 0xF) + by20.w * (float) ((qs64 >> 24) & 0xF);
    const float sw =
        by232.x * (float) ((qs64 >>  4) & 0xF) + by232.y * (float) ((qs64 >> 12) & 0xF) +
        by232.z * (float) ((qs64 >> 20) & 0xF) + by232.w * (float) ((qs64 >> 28) & 0xF);

    const float smin = sum10*mx + sum32*my + sum20*mz + sum42*mw;
    return dall * (sx*dx + sy*dy + sz*dz + sw*dw) - dmin*smin;
}

// Per-super-block dot for one Q5_K block against pre-loaded (float2) activation.
// Scale unpacking (s04l/s04h/s8) and the qh bit-plane merges mirror the canonical
// vec_dot_q5_K_q8_1 in vecdotq.cuh — keep in sync if that changes.
static __device__ __forceinline__ float dq_dot_q5_K(
        const block_q5_K * b, int q_offset, int l0, int v_im,
        const float2 & by10, const float2 & by116, const float2 & by132, const float2 & by148,
        const float2 & by20, const float2 & by216, const float2 & by232, const float2 & by248,
        float smin_x, float smin_y, float smin_z, float smin_w) {
    const float dall = __low2float(b->dm);
    const float dmin = __high2float(b->dm);

    const uint16_t * sc16 = (const uint16_t *) b->scales;
    const uint32_t scale0 = sc16[v_im    ];
    const uint32_t scale4 = sc16[v_im + 2];
    const uint32_t scale8 = sc16[v_im + 4];
    const uint32_t s04l = (scale4 << 16) | scale0;
    const uint32_t s04h = (s04l & 0xC0C0C0C0u) >> 2;
    const uint32_t s04m = s04l & 0x3F3F3F3Fu;
    const uint32_t s8   = (((scale8 << 12) | scale8) & 0x0F0F0F0Fu) | s04h;

    const float sc0 = (float) ((s04m >>  0) & 0xFF);
    const float sc1 = (float) ((s04m >>  8) & 0xFF);
    const float sc2 = (float) ((s04m >> 16) & 0xFF);
    const float sc3 = (float) ((s04m >> 24) & 0xFF);
    const float sc4 = (float) ((s8   >>  0) & 0xFF);
    const float sc5 = (float) ((s8   >>  8) & 0xFF);
    const float sc6 = (float) ((s8   >> 16) & 0xFF);
    const float sc7 = (float) ((s8   >> 24) & 0xFF);

    const uint16_t * qs16 = (const uint16_t *) b->qs;
    const uint32_t qs0  = (uint32_t) qs16[q_offset/2     ] | ((uint32_t) qs16[q_offset/2 +  8] << 16);
    const uint32_t qs64 = (uint32_t) qs16[q_offset/2 + 32] | ((uint32_t) qs16[q_offset/2 + 40] << 16);

    uint32_t qs0_lo  = qs0  & 0x0F0F0F0Fu;
    uint32_t qs0_hi  = (qs0  >> 4) & 0x0F0F0F0Fu;
    uint32_t qs64_lo = qs64 & 0x0F0F0F0Fu;
    uint32_t qs64_hi = (qs64 >> 4) & 0x0F0F0F0Fu;

    const uint16_t * qh16 = (const uint16_t *) b->qh;
    const uint32_t qh = (uint32_t) qh16[l0/2] | ((uint32_t) qh16[l0/2 + 8] << 16);

    qs0_lo  += ((qh >> (2*v_im)) & 0x01010101u) << 4;
    qs0_hi  += ((qh >> (2*v_im)) & 0x02020202u) << 3;
    qs64_lo += ((qh >> (2*v_im)) & 0x10101010u);
    qs64_hi += ((qh >> (2*v_im)) & 0x20202020u) >> 1;

    const float sx =
        by10.x  * (float) ((qs0_lo  >>  0) & 0xFF) + by10.y  * (float) ((qs0_lo  >>  8) & 0xFF) +
        by116.x * (float) ((qs0_lo  >> 16) & 0xFF) + by116.y * (float) ((qs0_lo  >> 24) & 0xFF);
    const float sy =
        by132.x * (float) ((qs0_hi  >>  0) & 0xFF) + by132.y * (float) ((qs0_hi  >>  8) & 0xFF) +
        by148.x * (float) ((qs0_hi  >> 16) & 0xFF) + by148.y * (float) ((qs0_hi  >> 24) & 0xFF);
    const float sz =
        by20.x  * (float) ((qs64_lo >>  0) & 0xFF) + by20.y  * (float) ((qs64_lo >>  8) & 0xFF) +
        by216.x * (float) ((qs64_lo >> 16) & 0xFF) + by216.y * (float) ((qs64_lo >> 24) & 0xFF);
    const float sw =
        by232.x * (float) ((qs64_hi >>  0) & 0xFF) + by232.y * (float) ((qs64_hi >>  8) & 0xFF) +
        by248.x * (float) ((qs64_hi >> 16) & 0xFF) + by248.y * (float) ((qs64_hi >> 24) & 0xFF);

    const float smin = smin_x*sc2 + smin_y*sc3 + smin_z*sc6 + smin_w*sc7;
    return dall * (sx*sc0 + sy*sc1 + sz*sc4 + sw*sc5) - dmin*smin;
}

// Per-super-block dot for one Q6_K block against pre-loaded (float4) activation.
// The ql/qh bit-plane merges (q0u..q3u) and the -32 bias mirror the canonical
// vec_dot_q6_K_q8_1 in vecdotq.cuh — keep in sync if that changes.
static __device__ __forceinline__ float dq_dot_q6_K(
        const block_q6_K * b, int ql_offset, int qh_offset, int s_offset,
        const float4 & by0, const float4 & by32, const float4 & by64, const float4 & by96) {
    const float d = __half2float(b->d);

    const uint16_t * ql16 = (const uint16_t *) b->ql;
    const uint32_t ql0  = (uint32_t) ql16[ql_offset/2     ] | ((uint32_t) ql16[ql_offset/2 +  1] << 16);
    const uint32_t ql32 = (uint32_t) ql16[ql_offset/2 + 16] | ((uint32_t) ql16[ql_offset/2 + 17] << 16);

    const uint32_t ql0_lo  = ql0  & 0x0F0F0F0Fu;
    const uint32_t ql0_hi  = (ql0  >> 4) & 0x0F0F0F0Fu;
    const uint32_t ql32_lo = ql32 & 0x0F0F0F0Fu;
    const uint32_t ql32_hi = (ql32 >> 4) & 0x0F0F0F0Fu;

    const uint16_t * qh16 = (const uint16_t *) b->qh;
    const uint32_t qh = (uint32_t) qh16[qh_offset/2] | ((uint32_t) qh16[qh_offset/2 + 1] << 16);

    const uint32_t q0u = ql0_lo  | ((qh & 0x03030303u) << 4);
    const uint32_t q1u = ql32_lo | ((qh & 0x0C0C0C0Cu) << 2);
    const uint32_t q2u = ql0_hi  |  (qh & 0x30303030u);
    const uint32_t q3u = ql32_hi | ((qh & 0xC0C0C0C0u) >> 2);

    const int8_t * sc = b->scales + s_offset;
    const float sc0 = (float) sc[0];
    const float sc2 = (float) sc[2];
    const float sc4 = (float) sc[4];
    const float sc6 = (float) sc[6];

    const float sum0 =
        by0.x * (float) ((int) ((q0u >>  0) & 0xFF) - 32) + by0.y * (float) ((int) ((q0u >>  8) & 0xFF) - 32) +
        by0.z * (float) ((int) ((q0u >> 16) & 0xFF) - 32) + by0.w * (float) ((int) ((q0u >> 24) & 0xFF) - 32);
    const float sum1 =
        by32.x * (float) ((int) ((q1u >>  0) & 0xFF) - 32) + by32.y * (float) ((int) ((q1u >>  8) & 0xFF) - 32) +
        by32.z * (float) ((int) ((q1u >> 16) & 0xFF) - 32) + by32.w * (float) ((int) ((q1u >> 24) & 0xFF) - 32);
    const float sum2 =
        by64.x * (float) ((int) ((q2u >>  0) & 0xFF) - 32) + by64.y * (float) ((int) ((q2u >>  8) & 0xFF) - 32) +
        by64.z * (float) ((int) ((q2u >> 16) & 0xFF) - 32) + by64.w * (float) ((int) ((q2u >> 24) & 0xFF) - 32);
    const float sum3 =
        by96.x * (float) ((int) ((q3u >>  0) & 0xFF) - 32) + by96.y * (float) ((int) ((q3u >>  8) & 0xFF) - 32) +
        by96.z * (float) ((int) ((q3u >> 16) & 0xFF) - 32) + by96.w * (float) ((int) ((q3u >> 24) & 0xFF) - 32);

    return d * (sum0*sc0 + sum1*sc2 + sum2*sc4 + sum3*sc6);
}

// ---- Q4_K geometry ----
struct dq_geom_q4_K {
    int itid, ix, v_im, q_offset, y_offset;
};
static __device__ __forceinline__ dq_geom_q4_K dq_setup_q4_K(int tid) {
    const int itid = tid % 16;
    const int ix   = tid / 16;
    const int il   = itid / 4;
    const int ir   = itid % 4;
    const int v_im = il / 2;
    const int v_in = il % 2;
    const int l0   = 4 * (2 * ir + v_in);
    return { itid, ix, v_im, 32 * v_im + l0, 64 * v_im + l0 };
}

// mul_mat_vec_q4_k shader: 16 threads process one super-block, each block
// computes NUM_ROWS output rows, activations are loaded once as float4 and
// reused across rows. No q8_1 activation pass (unlike mul_mat_vec_q).
template <int warp_size, int num_rows>
static __global__ void mul_mat_vec_dq_q4_K(
        const void * __restrict__ vx, const float * __restrict__ y, float * __restrict__ dst,
        const int ncols_x, const int nrows_x) {
    const int first_row = num_rows * blockIdx.x;
    const int nblocks   = ncols_x / QK_K;
    const int it_size   = warp_size / 16;

    const dq_geom_q4_K g = dq_setup_q4_K(threadIdx.x);
    const block_q4_K * x = (const block_q4_K *) vx;

    float sumf[num_rows];
#pragma unroll
    for (int n = 0; n < num_rows; ++n) sumf[n] = 0.0f;

    for (int i = g.ix; i < nblocks; i += it_size) {
        const float * yb = y + (int64_t) i * QK_K;
        const float4 by10  = *(const float4 *) (yb + g.y_offset      );
        const float4 by132 = *(const float4 *) (yb + g.y_offset +  32);
        const float4 by20  = *(const float4 *) (yb + g.y_offset + 128);
        const float4 by232 = *(const float4 *) (yb + g.y_offset + 160);

        const float sum10 = by10.x  + by10.y  + by10.z  + by10.w;
        const float sum32 = by132.x + by132.y + by132.z + by132.w;
        const float sum20 = by20.x  + by20.y  + by20.z  + by20.w;
        const float sum42 = by232.x + by232.y + by232.z + by232.w;

#pragma unroll
        for (int n = 0; n < num_rows; ++n) {
            const int row = min(first_row + n, nrows_x - 1);
            const block_q4_K * b = &x[(int64_t) row * nblocks + i];
            sumf[n] += dq_dot_q4_K(b, g.q_offset, g.v_im, by10, by132, by20, by232, sum10, sum32, sum20, sum42);
        }
    }

#pragma unroll
    for (int n = 0; n < num_rows; ++n) {
        const float total = warp_reduce_sum<warp_size>(sumf[n]);
        if (threadIdx.x == 0 && first_row + n < nrows_x) dst[first_row + n] = total;
    }
}

// Fused gate+up SwiGLU dequant matvec for Q4_K: computes up and gate matvecs
// from the shared activation in one pass, writes silu(gate)*up.
template <int warp_size, int num_rows>
static __global__ void mul_mat_vec_dq_glu_q4_K(
        const void * __restrict__ vx_up, const void * __restrict__ vx_gate,
        const float * __restrict__ y, float * __restrict__ dst,
        const int ncols_x, const int nrows_x) {
    const int first_row = num_rows * blockIdx.x;
    const int nblocks   = ncols_x / QK_K;
    const int it_size   = warp_size / 16;

    const dq_geom_q4_K g = dq_setup_q4_K(threadIdx.x);
    const block_q4_K * xu = (const block_q4_K *) vx_up;
    const block_q4_K * xg = (const block_q4_K *) vx_gate;

    if (num_rows >= 8) {
        // Two-pass: one accumulator array at a time keeps register pressure at
        // plain-kernel levels. up is reduced and stashed in dst, then pass 2
        // computes gate and combines. Weights are still read once each; only the
        // small activation vector y is re-read. Avoids the single-pass VGPR spill.
        for (int pass = 0; pass < 2; ++pass) {
            const block_q4_K * xw = pass == 0 ? xu : xg;
            float acc[num_rows];
#pragma unroll
            for (int n = 0; n < num_rows; ++n) acc[n] = 0.0f;

            for (int i = g.ix; i < nblocks; i += it_size) {
                const float * yb = y + (int64_t) i * QK_K;
                const float4 by10  = *(const float4 *) (yb + g.y_offset      );
                const float4 by132 = *(const float4 *) (yb + g.y_offset +  32);
                const float4 by20  = *(const float4 *) (yb + g.y_offset + 128);
                const float4 by232 = *(const float4 *) (yb + g.y_offset + 160);

                const float sum10 = by10.x  + by10.y  + by10.z  + by10.w;
                const float sum32 = by132.x + by132.y + by132.z + by132.w;
                const float sum20 = by20.x  + by20.y  + by20.z  + by20.w;
                const float sum42 = by232.x + by232.y + by232.z + by232.w;

#pragma unroll
                for (int n = 0; n < num_rows; ++n) {
                    const int row = min(first_row + n, nrows_x - 1);
                    acc[n] += dq_dot_q4_K(&xw[(int64_t) row * nblocks + i], g.q_offset, g.v_im, by10, by132, by20, by232, sum10, sum32, sum20, sum42);
                }
            }

#pragma unroll
            for (int n = 0; n < num_rows; ++n) {
                const float r = warp_reduce_sum<warp_size>(acc[n]);
                if (threadIdx.x == 0 && first_row + n < nrows_x) {
                    if (pass == 0) dst[first_row + n] = r;
                    else           dst[first_row + n] = ggml_cuda_op_silu_single(r) * dst[first_row + n];
                }
            }
        }
        return;
    }

    float up[num_rows], gate[num_rows];
#pragma unroll
    for (int n = 0; n < num_rows; ++n) { up[n] = 0.0f; gate[n] = 0.0f; }

    for (int i = g.ix; i < nblocks; i += it_size) {
        const float * yb = y + (int64_t) i * QK_K;
        const float4 by10  = *(const float4 *) (yb + g.y_offset      );
        const float4 by132 = *(const float4 *) (yb + g.y_offset +  32);
        const float4 by20  = *(const float4 *) (yb + g.y_offset + 128);
        const float4 by232 = *(const float4 *) (yb + g.y_offset + 160);

        const float sum10 = by10.x  + by10.y  + by10.z  + by10.w;
        const float sum32 = by132.x + by132.y + by132.z + by132.w;
        const float sum20 = by20.x  + by20.y  + by20.z  + by20.w;
        const float sum42 = by232.x + by232.y + by232.z + by232.w;

#pragma unroll
        for (int n = 0; n < num_rows; ++n) {
            const int row = min(first_row + n, nrows_x - 1);
            const int64_t off = (int64_t) row * nblocks + i;
            up[n]   += dq_dot_q4_K(&xu[off], g.q_offset, g.v_im, by10, by132, by20, by232, sum10, sum32, sum20, sum42);
            gate[n] += dq_dot_q4_K(&xg[off], g.q_offset, g.v_im, by10, by132, by20, by232, sum10, sum32, sum20, sum42);
        }
    }

#pragma unroll
    for (int n = 0; n < num_rows; ++n) {
        const float u = warp_reduce_sum<warp_size>(up[n]);
        const float gt = warp_reduce_sum<warp_size>(gate[n]);
        if (threadIdx.x == 0 && first_row + n < nrows_x) dst[first_row + n] = ggml_cuda_op_silu_single(gt) * u;
    }
}

// ---- Q5_K geometry ----
struct dq_geom_q5_K {
    int ix, l0, v_im, q_offset, y_offset;
};
static __device__ __forceinline__ dq_geom_q5_K dq_setup_q5_K(int tid) {
    const int itid = tid % 16;
    const int ix   = tid / 16;
    const int il   = itid / 4;
    const int ir   = itid % 4;
    const int v_im = il / 2;
    const int v_in = il % 2;
    const int l0   = 4 * ir + 2 * v_in;
    return { ix, l0, v_im, 32 * v_im + l0, 64 * v_im + l0 };
}

#define DQ_Q5_K_LOAD_ACT()                                                          \
    const float2 by10  = *(const float2 *) (yb + g.y_offset      );                 \
    const float2 by116 = *(const float2 *) (yb + g.y_offset +  16);                 \
    const float2 by132 = *(const float2 *) (yb + g.y_offset +  32);                 \
    const float2 by148 = *(const float2 *) (yb + g.y_offset +  48);                 \
    const float2 by20  = *(const float2 *) (yb + g.y_offset + 128);                 \
    const float2 by216 = *(const float2 *) (yb + g.y_offset + 144);                 \
    const float2 by232 = *(const float2 *) (yb + g.y_offset + 160);                 \
    const float2 by248 = *(const float2 *) (yb + g.y_offset + 176);                 \
    const float smin_x = by10.x  + by10.y  + by116.x + by116.y;                     \
    const float smin_y = by132.x + by132.y + by148.x + by148.y;                     \
    const float smin_z = by20.x  + by20.y  + by216.x + by216.y;                     \
    const float smin_w = by232.x + by232.y + by248.x + by248.y

#define DQ_Q5_K_ARGS by10, by116, by132, by148, by20, by216, by232, by248, smin_x, smin_y, smin_z, smin_w

template <int warp_size, int num_rows>
static __global__ void mul_mat_vec_dq_q5_K(
        const void * __restrict__ vx, const float * __restrict__ y, float * __restrict__ dst,
        const int ncols_x, const int nrows_x) {
    const int first_row = num_rows * blockIdx.x;
    const int nblocks   = ncols_x / QK_K;
    const int it_size   = warp_size / 16;

    const dq_geom_q5_K g = dq_setup_q5_K(threadIdx.x);
    const block_q5_K * x = (const block_q5_K *) vx;

    float sumf[num_rows];
#pragma unroll
    for (int n = 0; n < num_rows; ++n) sumf[n] = 0.0f;

    for (int i = g.ix; i < nblocks; i += it_size) {
        const float * yb = y + (int64_t) i * QK_K;
        DQ_Q5_K_LOAD_ACT();

#pragma unroll
        for (int n = 0; n < num_rows; ++n) {
            const int row = min(first_row + n, nrows_x - 1);
            const block_q5_K * b = &x[(int64_t) row * nblocks + i];
            sumf[n] += dq_dot_q5_K(b, g.q_offset, g.l0, g.v_im, DQ_Q5_K_ARGS);
        }
    }

#pragma unroll
    for (int n = 0; n < num_rows; ++n) {
        const float total = warp_reduce_sum<warp_size>(sumf[n]);
        if (threadIdx.x == 0 && first_row + n < nrows_x) dst[first_row + n] = total;
    }
}

template <int warp_size, int num_rows>
static __global__ void mul_mat_vec_dq_glu_q5_K(
        const void * __restrict__ vx_up, const void * __restrict__ vx_gate,
        const float * __restrict__ y, float * __restrict__ dst,
        const int ncols_x, const int nrows_x) {
    const int first_row = num_rows * blockIdx.x;
    const int nblocks   = ncols_x / QK_K;
    const int it_size   = warp_size / 16;

    const dq_geom_q5_K g = dq_setup_q5_K(threadIdx.x);
    const block_q5_K * xu = (const block_q5_K *) vx_up;
    const block_q5_K * xg = (const block_q5_K *) vx_gate;

    if (num_rows >= 8) {
        // Two-pass: one accumulator array at a time keeps register pressure at
        // plain-kernel levels. up is reduced and stashed in dst, then pass 2
        // computes gate and combines. Weights are still read once each; only the
        // small activation vector y is re-read. Avoids the single-pass VGPR spill.
        for (int pass = 0; pass < 2; ++pass) {
            const block_q5_K * xw = pass == 0 ? xu : xg;
            float acc[num_rows];
#pragma unroll
            for (int n = 0; n < num_rows; ++n) acc[n] = 0.0f;

            for (int i = g.ix; i < nblocks; i += it_size) {
                const float * yb = y + (int64_t) i * QK_K;
                DQ_Q5_K_LOAD_ACT();

#pragma unroll
                for (int n = 0; n < num_rows; ++n) {
                    const int row = min(first_row + n, nrows_x - 1);
                    acc[n] += dq_dot_q5_K(&xw[(int64_t) row * nblocks + i], g.q_offset, g.l0, g.v_im, DQ_Q5_K_ARGS);
                }
            }

#pragma unroll
            for (int n = 0; n < num_rows; ++n) {
                const float r = warp_reduce_sum<warp_size>(acc[n]);
                if (threadIdx.x == 0 && first_row + n < nrows_x) {
                    if (pass == 0) dst[first_row + n] = r;
                    else           dst[first_row + n] = ggml_cuda_op_silu_single(r) * dst[first_row + n];
                }
            }
        }
        return;
    }

    float up[num_rows], gate[num_rows];
#pragma unroll
    for (int n = 0; n < num_rows; ++n) { up[n] = 0.0f; gate[n] = 0.0f; }

    for (int i = g.ix; i < nblocks; i += it_size) {
        const float * yb = y + (int64_t) i * QK_K;
        DQ_Q5_K_LOAD_ACT();

#pragma unroll
        for (int n = 0; n < num_rows; ++n) {
            const int row = min(first_row + n, nrows_x - 1);
            const int64_t off = (int64_t) row * nblocks + i;
            up[n]   += dq_dot_q5_K(&xu[off], g.q_offset, g.l0, g.v_im, DQ_Q5_K_ARGS);
            gate[n] += dq_dot_q5_K(&xg[off], g.q_offset, g.l0, g.v_im, DQ_Q5_K_ARGS);
        }
    }

#pragma unroll
    for (int n = 0; n < num_rows; ++n) {
        const float u = warp_reduce_sum<warp_size>(up[n]);
        const float gt = warp_reduce_sum<warp_size>(gate[n]);
        if (threadIdx.x == 0 && first_row + n < nrows_x) dst[first_row + n] = ggml_cuda_op_silu_single(gt) * u;
    }
}

// ---- Q6_K geometry ----
struct dq_geom_q6_K {
    int ix, ql_offset, qh_offset, s_offset, y_offset;
};
static __device__ __forceinline__ dq_geom_q6_K dq_setup_q6_K(int tid) {
    const int itid = tid % 16;
    const int ix   = tid / 16;
    const int v_im = itid / 8;
    const int v_in = itid % 8;
    const int l0   = 4 * v_in;
    const int is   = v_in / 4;
    return { ix, 64 * v_im + l0, 32 * v_im + l0, 8 * v_im + is, 128 * v_im + l0 };
}

template <int warp_size, int num_rows>
static __global__ void mul_mat_vec_dq_q6_K(
        const void * __restrict__ vx, const float * __restrict__ y, float * __restrict__ dst,
        const int ncols_x, const int nrows_x) {
    const int first_row = num_rows * blockIdx.x;
    const int nblocks   = ncols_x / QK_K;
    const int it_size   = warp_size / 16;

    const dq_geom_q6_K g = dq_setup_q6_K(threadIdx.x);
    const block_q6_K * x = (const block_q6_K *) vx;

    float sumf[num_rows];
#pragma unroll
    for (int n = 0; n < num_rows; ++n) sumf[n] = 0.0f;

    for (int i = g.ix; i < nblocks; i += it_size) {
        const float * yb = y + (int64_t) i * QK_K;
        const float4 by0  = *(const float4 *) (yb + g.y_offset      );
        const float4 by32 = *(const float4 *) (yb + g.y_offset +  32);
        const float4 by64 = *(const float4 *) (yb + g.y_offset +  64);
        const float4 by96 = *(const float4 *) (yb + g.y_offset +  96);

#pragma unroll
        for (int n = 0; n < num_rows; ++n) {
            const int row = min(first_row + n, nrows_x - 1);
            const block_q6_K * b = &x[(int64_t) row * nblocks + i];
            sumf[n] += dq_dot_q6_K(b, g.ql_offset, g.qh_offset, g.s_offset, by0, by32, by64, by96);
        }
    }

#pragma unroll
    for (int n = 0; n < num_rows; ++n) {
        const float total = warp_reduce_sum<warp_size>(sumf[n]);
        if (threadIdx.x == 0 && first_row + n < nrows_x) dst[first_row + n] = total;
    }
}

template <int warp_size, int num_rows>
static __global__ void mul_mat_vec_dq_glu_q6_K(
        const void * __restrict__ vx_up, const void * __restrict__ vx_gate,
        const float * __restrict__ y, float * __restrict__ dst,
        const int ncols_x, const int nrows_x) {
    const int first_row = num_rows * blockIdx.x;
    const int nblocks   = ncols_x / QK_K;
    const int it_size   = warp_size / 16;

    const dq_geom_q6_K g = dq_setup_q6_K(threadIdx.x);
    const block_q6_K * xu = (const block_q6_K *) vx_up;
    const block_q6_K * xg = (const block_q6_K *) vx_gate;

    if (num_rows >= 8) {
        // Two-pass: one accumulator array at a time keeps register pressure at
        // plain-kernel levels. up is reduced and stashed in dst, then pass 2
        // computes gate and combines. Weights are still read once each; only the
        // small activation vector y is re-read. Avoids the single-pass VGPR spill.
        for (int pass = 0; pass < 2; ++pass) {
            const block_q6_K * xw = pass == 0 ? xu : xg;
            float acc[num_rows];
#pragma unroll
            for (int n = 0; n < num_rows; ++n) acc[n] = 0.0f;

            for (int i = g.ix; i < nblocks; i += it_size) {
                const float * yb = y + (int64_t) i * QK_K;
                const float4 by0  = *(const float4 *) (yb + g.y_offset      );
                const float4 by32 = *(const float4 *) (yb + g.y_offset +  32);
                const float4 by64 = *(const float4 *) (yb + g.y_offset +  64);
                const float4 by96 = *(const float4 *) (yb + g.y_offset +  96);

#pragma unroll
                for (int n = 0; n < num_rows; ++n) {
                    const int row = min(first_row + n, nrows_x - 1);
                    acc[n] += dq_dot_q6_K(&xw[(int64_t) row * nblocks + i], g.ql_offset, g.qh_offset, g.s_offset, by0, by32, by64, by96);
                }
            }

#pragma unroll
            for (int n = 0; n < num_rows; ++n) {
                const float r = warp_reduce_sum<warp_size>(acc[n]);
                if (threadIdx.x == 0 && first_row + n < nrows_x) {
                    if (pass == 0) dst[first_row + n] = r;
                    else           dst[first_row + n] = ggml_cuda_op_silu_single(r) * dst[first_row + n];
                }
            }
        }
        return;
    }

    float up[num_rows], gate[num_rows];
#pragma unroll
    for (int n = 0; n < num_rows; ++n) { up[n] = 0.0f; gate[n] = 0.0f; }

    for (int i = g.ix; i < nblocks; i += it_size) {
        const float * yb = y + (int64_t) i * QK_K;
        const float4 by0  = *(const float4 *) (yb + g.y_offset      );
        const float4 by32 = *(const float4 *) (yb + g.y_offset +  32);
        const float4 by64 = *(const float4 *) (yb + g.y_offset +  64);
        const float4 by96 = *(const float4 *) (yb + g.y_offset +  96);

#pragma unroll
        for (int n = 0; n < num_rows; ++n) {
            const int row = min(first_row + n, nrows_x - 1);
            const int64_t off = (int64_t) row * nblocks + i;
            up[n]   += dq_dot_q6_K(&xu[off], g.ql_offset, g.qh_offset, g.s_offset, by0, by32, by64, by96);
            gate[n] += dq_dot_q6_K(&xg[off], g.ql_offset, g.qh_offset, g.s_offset, by0, by32, by64, by96);
        }
    }

#pragma unroll
    for (int n = 0; n < num_rows; ++n) {
        const float u = warp_reduce_sum<warp_size>(up[n]);
        const float gt = warp_reduce_sum<warp_size>(gate[n]);
        if (threadIdx.x == 0 && first_row + n < nrows_x) dst[first_row + n] = ggml_cuda_op_silu_single(gt) * u;
    }
}

// ---- launchers ----
#define DQ_LAUNCH_PLAIN(KERN, NR)                                                                 \
    do {                                                                                          \
        const dim3 bn((nrows_x + (NR) - 1) / (NR), 1, 1);                                         \
        const dim3 bd(warp_size, 1, 1);                                                           \
        if (warp_size == 64) KERN<64, NR><<<bn, bd, 0, stream>>>(vx, y, d, ncols_x, nrows_x);     \
        else                 KERN<32, NR><<<bn, bd, 0, stream>>>(vx, y, d, ncols_x, nrows_x);     \
    } while (0)

#define DQ_LAUNCH_GLU(KERN, NR)                                                                         \
    do {                                                                                                \
        const dim3 bn((nrows_x + (NR) - 1) / (NR), 1, 1);                                               \
        const dim3 bd(warp_size, 1, 1);                                                                 \
        if (warp_size == 64) KERN<64, NR><<<bn, bd, 0, stream>>>(vx_up, vx_gate, y, d, ncols_x, nrows_x); \
        else                 KERN<32, NR><<<bn, bd, 0, stream>>>(vx_up, vx_gate, y, d, ncols_x, nrows_x); \
    } while (0)

template <int num_rows>
static void launch_dq_q4_K(const void * vx, const float * y, float * d, int ncols_x, int nrows_x, int warp_size, cudaStream_t stream) {
    DQ_LAUNCH_PLAIN(mul_mat_vec_dq_q4_K, num_rows);
}
template <int num_rows>
static void launch_dq_q5_K(const void * vx, const float * y, float * d, int ncols_x, int nrows_x, int warp_size, cudaStream_t stream) {
    DQ_LAUNCH_PLAIN(mul_mat_vec_dq_q5_K, num_rows);
}
template <int num_rows>
static void launch_dq_q6_K(const void * vx, const float * y, float * d, int ncols_x, int nrows_x, int warp_size, cudaStream_t stream) {
    DQ_LAUNCH_PLAIN(mul_mat_vec_dq_q6_K, num_rows);
}
template <int num_rows>
static void launch_dq_glu_q4_K(const void * vx_up, const void * vx_gate, const float * y, float * d, int ncols_x, int nrows_x, int warp_size, cudaStream_t stream) {
    DQ_LAUNCH_GLU(mul_mat_vec_dq_glu_q4_K, num_rows);
}
template <int num_rows>
static void launch_dq_glu_q5_K(const void * vx_up, const void * vx_gate, const float * y, float * d, int ncols_x, int nrows_x, int warp_size, cudaStream_t stream) {
    DQ_LAUNCH_GLU(mul_mat_vec_dq_glu_q5_K, num_rows);
}
template <int num_rows>
static void launch_dq_glu_q6_K(const void * vx_up, const void * vx_gate, const float * y, float * d, int ncols_x, int nrows_x, int warp_size, cudaStream_t stream) {
    DQ_LAUNCH_GLU(mul_mat_vec_dq_glu_q6_K, num_rows);
}

#define DQ_DISPATCH_ROWS(LAUNCH, ...)                          \
    switch (dq_num_rows()) {                                   \
        case 2:  LAUNCH<2>(__VA_ARGS__); break;               \
        case 4:  LAUNCH<4>(__VA_ARGS__); break;               \
        case 8:  LAUNCH<8>(__VA_ARGS__); break;               \
        default: LAUNCH<1>(__VA_ARGS__); break;               \
    }

void ggml_cuda_mul_mat_vec_dq_q4_K(
        ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    const int ncols_x = src0->ne[0];
    const int nrows   = src0->ne[1];
    cudaStream_t stream = ctx.stream();
    const int warp_size = ggml_cuda_info().devices[ctx.device].warp_size;
    const void  * vx = src0->data;
    const float * y  = (const float *) src1->data;
    float       * d  = (float *) dst->data;
    DQ_DISPATCH_ROWS(launch_dq_q4_K, vx, y, d, ncols_x, nrows, warp_size, stream);
}

void ggml_cuda_mul_mat_vec_dq_q5_K(
        ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    const int ncols_x = src0->ne[0];
    const int nrows   = src0->ne[1];
    cudaStream_t stream = ctx.stream();
    const int warp_size = ggml_cuda_info().devices[ctx.device].warp_size;
    const void  * vx = src0->data;
    const float * y  = (const float *) src1->data;
    float       * d  = (float *) dst->data;
    DQ_DISPATCH_ROWS(launch_dq_q5_K, vx, y, d, ncols_x, nrows, warp_size, stream);
}

void ggml_cuda_mul_mat_vec_dq_q6_K(
        ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    const int ncols_x = src0->ne[0];
    const int nrows   = src0->ne[1];
    cudaStream_t stream = ctx.stream();
    const int warp_size = ggml_cuda_info().devices[ctx.device].warp_size;
    const void  * vx = src0->data;
    const float * y  = (const float *) src1->data;
    float       * d  = (float *) dst->data;
    DQ_DISPATCH_ROWS(launch_dq_q6_K, vx, y, d, ncols_x, nrows, warp_size, stream);
}

void ggml_cuda_mul_mat_vec_dq_glu(
        ggml_backend_cuda_context & ctx, const ggml_tensor * up, const ggml_tensor * gate,
        const ggml_tensor * src1, ggml_tensor * dst) {
    const int ncols_x = up->ne[0];
    const int nrows   = up->ne[1];
    cudaStream_t stream = ctx.stream();
    const int warp_size = ggml_cuda_info().devices[ctx.device].warp_size;
    const void  * vx_up   = up->data;
    const void  * vx_gate = gate->data;
    const float * y = (const float *) src1->data;
    float       * d = (float *) dst->data;
    switch (up->type) {
        case GGML_TYPE_Q4_K: DQ_DISPATCH_ROWS(launch_dq_glu_q4_K, vx_up, vx_gate, y, d, ncols_x, nrows, warp_size, stream); break;
        case GGML_TYPE_Q5_K: DQ_DISPATCH_ROWS(launch_dq_glu_q5_K, vx_up, vx_gate, y, d, ncols_x, nrows, warp_size, stream); break;
        default:             DQ_DISPATCH_ROWS(launch_dq_glu_q6_K, vx_up, vx_gate, y, d, ncols_x, nrows, warp_size, stream); break;
    }
}

// ---- daily4b dq_mc: the same dequant matvec for 2..16 tokens at once (17a checking DFlash guesses) ----
// GGML_CUDA_DQ_MC = max tokens (0/unset = off), GGML_CUDA_DQ_MC_ROWS = rows per warp (1/2/4, default 2).
int ggml_cuda_dq_mc_max() {
    static const int v = [] { const char * e = getenv("GGML_CUDA_DQ_MC"); const int n = e ? atoi(e) : 0; return n < 0 ? 0 : (n > 16 ? 16 : n); }();
    return v;
}
int ggml_cuda_dq_mc_maxrows() {
    static const int v = [] { const char * e = getenv("GGML_CUDA_DQ_MC_MAXROWS"); return e ? atoi(e) : (1 << 30); }();
    return v;
}
static int dq_mc_rows() {
    static const int v = [] { const char * e = getenv("GGML_CUDA_DQ_MC_ROWS"); const int n = e ? atoi(e) : 2; return (n == 1 || n == 4) ? n : 2; }();
    return v;
}

// One thread's 16 weights of a super-block, as floats, in the order of its 4 activation float4 loads (offsets 0, o1, o2, o3).
struct dq_mc_q4_K {
    typedef block_q4_K block_t;
    static constexpr int o1 = 32, o2 = 128, o3 = 160;
    int ix, v_im, q_offset, y_offset;
    __device__ __forceinline__ dq_mc_q4_K(int tid) {
        const dq_geom_q4_K g = dq_setup_q4_K(tid);
        ix = g.ix; v_im = g.v_im; q_offset = g.q_offset; y_offset = g.y_offset;
    }
    __device__ __forceinline__ void deq(const block_t * b, float * w) const {
        const float dall = __low2float(b->dm);
        const float dmin = __high2float(b->dm);
        uint8_t dx, mx, dy, my, dz, mz, dw, mw;
        dq_get_scale_min_k4(2*v_im + 0, b->scales, dx, mx);
        dq_get_scale_min_k4(2*v_im + 1, b->scales, dy, my);
        dq_get_scale_min_k4(2*v_im + 4, b->scales, dz, mz);
        dq_get_scale_min_k4(2*v_im + 5, b->scales, dw, mw);
        const uint32_t * qs32 = (const uint32_t *) b->qs;
        const uint32_t qs0  = qs32[q_offset/4     ];
        const uint32_t qs64 = qs32[q_offset/4 + 16];
        const float ax = dall*dx, bx = dmin*mx, ay = dall*dy, by = dmin*my;
        const float az = dall*dz, bz = dmin*mz, aw = dall*dw, bw = dmin*mw;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            w[k     ] = ax * (float) ((qs0  >> (8*k    )) & 0xF) - bx;
            w[k +  4] = ay * (float) ((qs0  >> (8*k + 4)) & 0xF) - by;
            w[k +  8] = az * (float) ((qs64 >> (8*k    )) & 0xF) - bz;
            w[k + 12] = aw * (float) ((qs64 >> (8*k + 4)) & 0xF) - bw;
        }
    }
};

struct dq_mc_q6_K {
    typedef block_q6_K block_t;
    static constexpr int o1 = 32, o2 = 64, o3 = 96;
    int ix, ql_offset, qh_offset, s_offset, y_offset;
    __device__ __forceinline__ dq_mc_q6_K(int tid) {
        const dq_geom_q6_K g = dq_setup_q6_K(tid);
        ix = g.ix; ql_offset = g.ql_offset; qh_offset = g.qh_offset; s_offset = g.s_offset; y_offset = g.y_offset;
    }
    __device__ __forceinline__ void deq(const block_t * b, float * w) const {
        const float d = __half2float(b->d);
        const uint16_t * ql16 = (const uint16_t *) b->ql;
        const uint32_t ql0  = (uint32_t) ql16[ql_offset/2     ] | ((uint32_t) ql16[ql_offset/2 +  1] << 16);
        const uint32_t ql32 = (uint32_t) ql16[ql_offset/2 + 16] | ((uint32_t) ql16[ql_offset/2 + 17] << 16);
        const uint16_t * qh16 = (const uint16_t *) b->qh;
        const uint32_t qh = (uint32_t) qh16[qh_offset/2] | ((uint32_t) qh16[qh_offset/2 + 1] << 16);
        const uint32_t q0u = (ql0  & 0x0F0F0F0Fu)        | ((qh & 0x03030303u) << 4);
        const uint32_t q1u = (ql32 & 0x0F0F0F0Fu)        | ((qh & 0x0C0C0C0Cu) << 2);
        const uint32_t q2u = ((ql0  >> 4) & 0x0F0F0F0Fu) |  (qh & 0x30303030u);
        const uint32_t q3u = ((ql32 >> 4) & 0x0F0F0F0Fu) | ((qh & 0xC0C0C0C0u) >> 2);
        const int8_t * sc = b->scales + s_offset;
        const float a0 = d * (float) sc[0], a1 = d * (float) sc[2], a2 = d * (float) sc[4], a3 = d * (float) sc[6];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            w[k     ] = a0 * (float) ((int) ((q0u >> (8*k)) & 0xFF) - 32);
            w[k +  4] = a1 * (float) ((int) ((q1u >> (8*k)) & 0xFF) - 32);
            w[k +  8] = a2 * (float) ((int) ((q2u >> (8*k)) & 0xFF) - 32);
            w[k + 12] = a3 * (float) ((int) ((q3u >> (8*k)) & 0xFF) - 32);
        }
    }
};

// daily4b_bonsai: Q2_0 (64-weight blocks, one f16 scale, 2-bit codes c -> (c - 1) * d; weight j = byte j/4, bits 2*(j%4)) read as a
// 256-weight super-block of 4 consecutive blocks. Thread t (of 16 per super-block) takes weights 4t..4t+3 of each block = one code byte per block.
struct block_q2_0x4 { block_q2_0 b[4]; };
static_assert(sizeof(block_q2_0x4) == 4 * sizeof(block_q2_0), "block_q2_0x4 padding");
struct dq_mc_q2_0 {
    typedef block_q2_0x4 block_t;
    static constexpr int o1 = 64, o2 = 128, o3 = 192;
    int ix, t, y_offset;
    __device__ __forceinline__ dq_mc_q2_0(int tid) { ix = tid / 16; t = tid % 16; y_offset = 4 * t; }
    __device__ __forceinline__ void deq(const block_t * b, float * w) const {
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            const float d    = __half2float(b->b[g].d);
            const int   byte = b->b[g].qs[t];
#pragma unroll
            for (int k = 0; k < 4; ++k) w[4*g + k] = d * (float) (((byte >> (2*k)) & 3) - 1);
        }
    }
};

// dst[c][row] = sum_k x[row][k] * y[c][k] for c < ncols_y (<= ncols_max); one warp per num_rows rows.
template <typename T, int warp_size, int ncols_max, int num_rows>
static __global__ void mul_mat_vec_dq_mc(
        const void * __restrict__ vx, const float * __restrict__ y, float * __restrict__ dst,
        const int ncols_x, const int nrows_x, const int ncols_y, const int64_t stride_y, const int64_t stride_d) {
    const int first_row = num_rows * blockIdx.x;
    const int nblocks   = ncols_x / QK_K;
    const int it_size   = warp_size / 16;
    const T t(threadIdx.x);
    const typename T::block_t * x = (const typename T::block_t *) vx;

    float acc[num_rows][ncols_max];
#pragma unroll
    for (int r = 0; r < num_rows; ++r) {
#pragma unroll
        for (int c = 0; c < ncols_max; ++c) acc[r][c] = 0.0f;
    }

    for (int i = t.ix; i < nblocks; i += it_size) {
        float w[num_rows][16];
#pragma unroll
        for (int r = 0; r < num_rows; ++r) {
            const int row = min(first_row + r, nrows_x - 1);
            t.deq(&x[(int64_t) row * nblocks + i], w[r]);
        }
#pragma unroll
        for (int c = 0; c < ncols_max; ++c) {
            if (c < ncols_y) {
                const float * yb = y + c * stride_y + (int64_t) i * QK_K + t.y_offset;
                const float4 a0 = *(const float4 *) (yb       );
                const float4 a1 = *(const float4 *) (yb + T::o1);
                const float4 a2 = *(const float4 *) (yb + T::o2);
                const float4 a3 = *(const float4 *) (yb + T::o3);
#pragma unroll
                for (int r = 0; r < num_rows; ++r) {
                    const float * wr = w[r];
                    acc[r][c] += wr[ 0]*a0.x + wr[ 1]*a0.y + wr[ 2]*a0.z + wr[ 3]*a0.w
                               + wr[ 4]*a1.x + wr[ 5]*a1.y + wr[ 6]*a1.z + wr[ 7]*a1.w
                               + wr[ 8]*a2.x + wr[ 9]*a2.y + wr[10]*a2.z + wr[11]*a2.w
                               + wr[12]*a3.x + wr[13]*a3.y + wr[14]*a3.z + wr[15]*a3.w;
                }
            }
        }
    }

#pragma unroll
    for (int r = 0; r < num_rows; ++r) {
#pragma unroll
        for (int c = 0; c < ncols_max; ++c) {
            if (c < ncols_y) {
                const float total = warp_reduce_sum<warp_size>(acc[r][c]);
                if (threadIdx.x == 0 && first_row + r < nrows_x) dst[c * stride_d + first_row + r] = total;
            }
        }
    }
}

template <typename T, int ncols_max, int num_rows>
static void launch_dq_mc(const void * vx, const float * y, float * d, int ncols_x, int nrows_x, int ncols_y,
                         int64_t stride_y, int64_t stride_d, int warp_size, cudaStream_t stream) {
    const dim3 bn((nrows_x + num_rows - 1) / num_rows, 1, 1);
    const dim3 bd(warp_size, 1, 1);
    if (warp_size == 64) mul_mat_vec_dq_mc<T, 64, ncols_max, num_rows><<<bn, bd, 0, stream>>>(vx, y, d, ncols_x, nrows_x, ncols_y, stride_y, stride_d);
    else                 mul_mat_vec_dq_mc<T, 32, ncols_max, num_rows><<<bn, bd, 0, stream>>>(vx, y, d, ncols_x, nrows_x, ncols_y, stride_y, stride_d);
}

template <typename T, int num_rows>
static void launch_dq_mc_cols(const void * vx, const float * y, float * d, int ncols_x, int nrows_x, int ncols_y,
                              int64_t stride_y, int64_t stride_d, int warp_size, cudaStream_t stream) {
    if      (ncols_y <= 2) launch_dq_mc<T,  2, num_rows>(vx, y, d, ncols_x, nrows_x, ncols_y, stride_y, stride_d, warp_size, stream);
    else if (ncols_y <= 4) launch_dq_mc<T,  4, num_rows>(vx, y, d, ncols_x, nrows_x, ncols_y, stride_y, stride_d, warp_size, stream);
    else if (ncols_y <= 8) launch_dq_mc<T,  8, num_rows>(vx, y, d, ncols_x, nrows_x, ncols_y, stride_y, stride_d, warp_size, stream);
    else                   launch_dq_mc<T, 16, num_rows>(vx, y, d, ncols_x, nrows_x, ncols_y, stride_y, stride_d, warp_size, stream);
}

template <typename T>
static void launch_dq_mc_rows(const void * vx, const float * y, float * d, int ncols_x, int nrows_x, int ncols_y,
                              int64_t stride_y, int64_t stride_d, int warp_size, cudaStream_t stream) {
    switch (dq_mc_rows()) {
        case 1:  launch_dq_mc_cols<T, 1>(vx, y, d, ncols_x, nrows_x, ncols_y, stride_y, stride_d, warp_size, stream); break;
        case 4:  launch_dq_mc_cols<T, 4>(vx, y, d, ncols_x, nrows_x, ncols_y, stride_y, stride_d, warp_size, stream); break;
        default: launch_dq_mc_cols<T, 2>(vx, y, d, ncols_x, nrows_x, ncols_y, stride_y, stride_d, warp_size, stream); break;
    }
}

void ggml_cuda_mul_mat_vec_dq_mc(
        ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    const int ncols_x = src0->ne[0];
    const int nrows   = src0->ne[1];
    const int ncols_y = src1->ne[1];
    const int64_t stride_y = src1->nb[1] / sizeof(float);
    const int64_t stride_d = dst->nb[1]  / sizeof(float);
    cudaStream_t stream = ctx.stream();
    const int warp_size = ggml_cuda_info().devices[ctx.device].warp_size;
    const float * y = (const float *) src1->data;
    float       * d = (float *) dst->data;
    if (src0->type == GGML_TYPE_Q4_K) launch_dq_mc_rows<dq_mc_q4_K>(src0->data, y, d, ncols_x, nrows, ncols_y, stride_y, stride_d, warp_size, stream);
    else if (src0->type == GGML_TYPE_Q2_0) launch_dq_mc_rows<dq_mc_q2_0>(src0->data, y, d, ncols_x, nrows, ncols_y, stride_y, stride_d, warp_size, stream);
    else                              launch_dq_mc_rows<dq_mc_q6_K>(src0->data, y, d, ncols_x, nrows, ncols_y, stride_y, stride_d, warp_size, stream);
}

// ---- daily4b dq_wmma: 3..16 tokens on the RDNA4 matrix units (17a checking DFlash guesses at once) ----
// Weights are decoded once to f16 with their scales applied; the tokens' activations are converted to f16 once per matrix by a
// small pre-pass, already in the matrix units' lane order; 16x16x16 f16 matrix ops with f32 sums. One wave per 16 rows; W waves
// split the K range and are summed in LDS in a fixed order (deterministic); each wave loads the next super-block's weights while
// multiplying the current one. Layouts verified on the card (dflash\kernel\wmma_layout.hip): A row = lane%16, k = 8*(lane/16)+e;
// B col = lane%16, same k; D row = 8*(lane/16)+e, col = lane%16. Logical k for step s, lane half h, element e:
// weight 128h + 8s + [0,2,1,3,4,6,5,7][e] of the super-block (same order for weights and activations).
// W: rows of 10 or 16 super-blocks (K = 2560 / 4096) get one super-block per wave (W = 10 / 16), others W = 8 (longer rows: W = 4
// was 9% faster alone but not measurable in a DFlash check and changes rounding, so GGML_CUDA_DQ_WMMA_WL=4 only on request)
// (dflash\kernel\wmma_bench3.hip). G (v7): gate + up + SwiGLU fused - both matrices in the same wave share the activations and
// the result silu(gate) * up is written directly (one kernel instead of two matrix kernels, two pre-passes and the GLU op).
// GGML_CUDA_DQ_WMMA = smallest token count (0/unset = off); GGML_CUDA_DQ_WMMA_GLU=0 turns the fusion off;
// GGML_CUDA_DQ_WMMA_WK=0 always uses W = 8; GGML_CUDA_DQ_WMMA_WL = W for long rows (default 8).
int ggml_cuda_dq_wmma_min() {
    static const int v = [] { const char * e = getenv("GGML_CUDA_DQ_WMMA"); const int n = e ? atoi(e) : 0; return n < 0 ? 0 : n; }();
    return v;
}
static bool dq_wmma_flag(const char * name) {
    const char * e = getenv(name);
    return !(e && atoi(e) == 0);
}
static int dq_wmma_pick_w(const int nb) {
    static const bool wk = dq_wmma_flag("GGML_CUDA_DQ_WMMA_WK");
    static const int  wl = [] { const char * e = getenv("GGML_CUDA_DQ_WMMA_WL"); return (e && atoi(e) == 4) ? 4 : 8; }();
    if (!wk) return 8;
    if (nb == 10 || nb == 16) return nb;
    return nb > 16 ? wl : 8;
}

#if defined(GGML_USE_HIP)   // engine: the RDNA4 matrix-unit code (f16 vectors, amdgcn builtins); CUDA builds get stubs
typedef _Float16 dqw_h2 __attribute__((ext_vector_type(2)));
typedef _Float16 dqw_h8 __attribute__((ext_vector_type(8)));
typedef float    dqw_f8 __attribute__((ext_vector_type(8)));

static __device__ __forceinline__ dqw_h2 dqw_u2h(uint32_t u) { return __builtin_bit_cast(dqw_h2, u); }

// bytes e=0..7 of (lo, hi), each value < 1024 -> f16 (v - off) * a - b, in element order [0,2,1,3,4,6,5,7]
static __device__ __forceinline__ dqw_h8 dqw_deq8(uint32_t lo, uint32_t hi, _Float16 off, dqw_h2 a, dqw_h2 b) {
    const uint32_t M = 0x64006400u;
    const dqw_h2 o = {off, off};
    const dqw_h2 p0 = (dqw_u2h(( lo       & 0x00FF00FFu) | M) - o) * a - b;
    const dqw_h2 p1 = (dqw_u2h(((lo >> 8) & 0x00FF00FFu) | M) - o) * a - b;
    const dqw_h2 p2 = (dqw_u2h(( hi       & 0x00FF00FFu) | M) - o) * a - b;
    const dqw_h2 p3 = (dqw_u2h(((hi >> 8) & 0x00FF00FFu) | M) - o) * a - b;
    return (dqw_h8) {p0.x, p0.y, p1.x, p1.y, p2.x, p2.y, p3.x, p3.y};
}

// activations [ncols][K] f32 -> yf[(sb*16 + s)*32 + lane] = 8 f16 of token lane%16 (zeros past ncols)
static __global__ void dqw_prep(const float * __restrict__ y, dqw_h8 * __restrict__ yf, const int K, const int ncols, const int64_t sy) {
    const int t = blockIdx.x * blockDim.x + threadIdx.x, lane = t & 31, s = (t >> 5) & 15, sb = t >> 9;
    if (sb >= K / QK_K) return;
    const int n = lane & 15, h = lane >> 4;
    dqw_h8 v = {0, 0, 0, 0, 0, 0, 0, 0};
    if (n < ncols) {
        const float * p = y + (int64_t) n * sy + QK_K * sb + 128 * h + 8 * s;
        const float4 u = *(const float4 *) p, w = *(const float4 *) (p + 4);
        v = (dqw_h8) {(_Float16) u.x, (_Float16) u.z, (_Float16) u.y, (_Float16) u.w, (_Float16) w.x, (_Float16) w.z, (_Float16) w.y, (_Float16) w.w};
    }
    yf[t] = v;
}

// v9 (2026-10-14): matrices that read the same activations one after another (17a: q / k / v; qkv / gates / z) share one
// conversion. A fixed per-stream buffer (never freed or moved: captured graphs point at it) remembers which tensor it holds;
// every graph evaluation starts empty (ggml_cuda_dqw_new_graph from graph_compute). Same values as converting again.
// GGML_CUDA_DQ_WMMA_SHARE=0 = one conversion per matrix into the pool (v8 behaviour).
#include <unordered_map>
#define DQW_SHARE_BYTES ((size_t) 32768 * 32)   // engine: 27B ffn_down inputs (17408) too
static uint64_t dqw_epoch = 1;
void ggml_cuda_dqw_new_graph() {
    dqw_epoch++;
}
struct dqw_share_t {
    void * buf = nullptr; uint64_t epoch = 0; const ggml_tensor * t = nullptr; const void * data = nullptr; int K = 0, ncols = 0; int64_t sy = 0;
};
static dqw_share_t & dqw_share_state(cudaStream_t st) {   // daily4b norm_prep
    static std::unordered_map<cudaStream_t, dqw_share_t> m;
    return m[st];
}
// the converted activations of src1 (converting them only if the buffer holds something else); nullptr = sharing off / too big
static const dqw_h8 * dqw_prep_shared(ggml_backend_cuda_context & ctx, const ggml_tensor * src1, const int K, const int ncols, const int64_t sy) {
    static const bool on = dq_wmma_flag("GGML_CUDA_DQ_WMMA_SHARE");
    if (!on || (size_t) K * 32 > DQW_SHARE_BYTES) return nullptr;
    dqw_share_t & s = dqw_share_state(ctx.stream());   // daily4b norm_prep: shared with ggml_cuda_dqw_share_claim
    if (s.buf == nullptr) {
        CUDA_CHECK(cudaMalloc(&s.buf, DQW_SHARE_BYTES));   // graphs are captured in relaxed mode: allowed
    }
    if (!(s.epoch == dqw_epoch && s.t == src1 && s.data == src1->data && s.K == K && s.ncols == ncols && s.sy == sy)) {
        dqw_prep<<<K / QK_K * 2, 256, 0, ctx.stream()>>>((const float *) src1->data, (dqw_h8 *) s.buf, K, ncols, sy);
        s.epoch = dqw_epoch; s.t = src1; s.data = src1->data; s.K = K; s.ncols = ncols; s.sy = sy;
    }
    return (const dqw_h8 *) s.buf;
}

// sum the W waves' tiles in LDS (fixed order); G: write silu(gate) * up; bias (v8): write sum + bias[n][row] (the residual add of
// the next ADD node, same single f32 add -> bit-identical to the separate op)
static __device__ __forceinline__ uint64_t d4b_lm_key(const float v, const int id) {   // = top-k.cu tkt_key: larger = better, value desc then id asc
    const uint32_t b = __float_as_uint(v);
    const uint32_t o = b ^ ((uint32_t) (-(int32_t) (b >> 31)) | 0x80000000U);
    return ((uint64_t) o << 32) | (uint32_t) (~(uint32_t) id);
}
template <int W, bool G, bool MX = false>   // daily4b lmhead_max: MX = + gmax
static __device__ __forceinline__ void dqw_finish(dqw_f8 acc, dqw_f8 accg, float * __restrict__ dst, const int row0, const int nrows, const int ncols, const int64_t sd,
                                                  const float * __restrict__ bias, const int64_t sb, uint64_t * __restrict__ gmax = nullptr) {
    const int lane = threadIdx.x, w = threadIdx.y, h = lane >> 4, n = lane & 15;
    if constexpr (W > 1) {
        __shared__ float red[W - 1][G ? 16 : 8][32];
        if (w > 0) {
#pragma unroll
            for (int e = 0; e < 8; ++e) { red[w - 1][e][lane] = acc[e]; if constexpr (G) red[w - 1][8 + e][lane] = accg[e]; }
        }
        __syncthreads();
        if (w > 0) return;
#pragma unroll
        for (int ww = 0; ww < W - 1; ++ww)
#pragma unroll
            for (int e = 0; e < 8; ++e) { acc[e] += red[ww][e][lane]; if constexpr (G) accg[e] += red[ww][8 + e][lane]; }
    }
    if constexpr (MX) {   // daily4b lmhead_max (no gate, no bias): the same writes; lanes n and n + 16 hold 8 rows each of tree row n
        uint64_t m = 0;
        if (n < ncols) {
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int row = row0 + 8 * h + e;
                if (row < nrows) {
                    dst[n * sd + row] = acc[e];
                    const uint64_t kk = d4b_lm_key(acc[e], row);
                    m = kk > m ? kk : m;
                }
            }
        }
        const uint32_t olo = __shfl_xor((uint32_t) m, 16, 32), ohi = __shfl_xor((uint32_t) (m >> 32), 16, 32);
        const uint64_t o = ((uint64_t) ohi << 32) | olo;
        m = o > m ? o : m;
        if (h == 0 && n < ncols) { gmax[(size_t) n * gridDim.x + blockIdx.x] = m; }
        return;
    }
    if (n >= ncols) return;
#pragma unroll
    for (int e = 0; e < 8; ++e) {
        const int row = row0 + 8 * h + e;
        if (row < nrows) dst[n * sd + row] = G ? ggml_cuda_op_silu_single(accg[e]) * acc[e] : (bias ? acc[e] + bias[n * sb + row] : acc[e]);
    }
}

// ---- per-type weight loading and decoding: load(regs, block row, super-block, lane half); frag(regs, scales, step) -> 8 f16 ----
struct dqw_q4_K_t {
    typedef block_q4_K block_t;
    struct regs { uint4 q[4]; uint32_t s[4]; };    // this lane's 64 bytes of qs; d|dmin word + 3 scale words
    struct scl  { dqw_h2 a[4], b[4]; };
    static __device__ __forceinline__ void load(regs & g, const block_t * row, const int sb, const int h) {
        const block_t * bk = row + sb;
        const uint4 * qp = (const uint4 *) (bk->qs + 64 * h);
#pragma unroll
        for (int i = 0; i < 4; ++i) g.q[i] = qp[i];
        const uint32_t * w32 = (const uint32_t *) bk;
#pragma unroll
        for (int i = 0; i < 4; ++i) g.s[i] = w32[i];
    }
    template <int K> static __device__ __forceinline__ uint32_t sbyte(const regs & g) {   // daily4b dqw_lean: byte K of the 12 scale bytes
        return (g.s[1 + K / 4] >> (8 * (K % 4))) & 0xFFu;
    }
    template <int JJ> static __device__ __forceinline__ void scale1(const regs & g, _Float16 & av, _Float16 & bv) {   // = dq_get_scale_min_k4(JJ, ...)
        const dqw_h2 dm = dqw_u2h(g.s[0]);
        const float d = (float) dm.x, dmin = (float) dm.y;
        uint8_t sc, mn;
        if constexpr (JJ < 4) { sc = (uint8_t) (sbyte<JJ>(g) & 63); mn = (uint8_t) (sbyte<JJ + 4>(g) & 63); }
        else { sc = (uint8_t) ((sbyte<JJ + 4>(g) & 0xF) | ((sbyte<JJ - 4>(g) >> 6) << 4)); mn = (uint8_t) ((sbyte<JJ + 4>(g) >> 4) | ((sbyte<JJ>(g) >> 6) << 4)); }
        av = (_Float16) (d * sc); bv = (_Float16) (dmin * mn);
    }
    template <int J> static __device__ __forceinline__ void scale_h(const regs & g, const int h, scl & c) {   // both lane halves, then pick (no runtime byte index)
        _Float16 a0, b0, a1, b1;
        scale1<J>(g, a0, b0); scale1<J + 4>(g, a1, b1);
        const _Float16 av = h ? a1 : a0, bv = h ? b1 : b0;
        c.a[J] = (dqw_h2) {av, av}; c.b[J] = (dqw_h2) {bv, bv};
    }
    static __device__ __forceinline__ void scales(const regs & g, scl & c, const int h) {   // daily4b dqw_lean: no byte array (was in scratch)
        scale_h<0>(g, h, c); scale_h<1>(g, h, c); scale_h<2>(g, h, c); scale_h<3>(g, h, c);
    }
    static __device__ __forceinline__ dqw_h8 frag(const regs & g, const scl & c, const int s, const int = 0) {
        const int qi = 2 * (s / 8) + (s % 4) / 2, hf = (s % 4) % 2, sh = 4 * ((s / 4) % 2), j = s / 4;
        const uint32_t lo = hf ? g.q[qi].z : g.q[qi].x, hi = hf ? g.q[qi].w : g.q[qi].y;
        return dqw_deq8((lo >> sh) & 0x0F0F0F0Fu, (hi >> sh) & 0x0F0F0F0Fu, (_Float16) 1024, c.a[j], c.b[j]);
    }
    static __device__ __forceinline__ dqw_h8 frag_sc(const regs & g, const int h, const int s) {   // daily4b dqw_lean: this step's scale here
        scl c;
        switch (s / 4) { case 0: scale_h<0>(g, h, c); break; case 1: scale_h<1>(g, h, c); break; case 2: scale_h<2>(g, h, c); break; default: scale_h<3>(g, h, c); break; }
        return frag(g, c, s);
    }
    static __device__ __forceinline__ const block_t * row(const block_t * x, const int r, const int K) { return x + (int64_t) r * (K / QK_K); }
};

struct dqw_q6_K_t {
    typedef block_q6_K block_t;
    struct regs { uint32_t ql[16], qh[8], sc[2]; uint16_t d; };
    struct scl  { dqw_h2 a[8]; };
    static __device__ __forceinline__ void load(regs & g, const block_t * row, const int sb, const int h) {
        const block_t * bk = row + sb;
        const uint16_t * l16 = (const uint16_t *) (bk->ql + 64 * h);   // q6_K blocks are 210 bytes: only 2-byte aligned
        const uint16_t * q16 = (const uint16_t *) (bk->qh + 32 * h);
        const uint16_t * s16 = (const uint16_t *) (bk->scales + 8 * h);
#pragma unroll
        for (int i = 0; i < 16; ++i) g.ql[i] = (uint32_t) l16[2 * i] | ((uint32_t) l16[2 * i + 1] << 16);
#pragma unroll
        for (int i = 0; i < 8; ++i) g.qh[i] = (uint32_t) q16[2 * i] | ((uint32_t) q16[2 * i + 1] << 16);
#pragma unroll
        for (int i = 0; i < 2; ++i) g.sc[i] = (uint32_t) s16[2 * i] | ((uint32_t) s16[2 * i + 1] << 16);
        g.d = *(const uint16_t *) &bk->d;
    }
    static __device__ __forceinline__ void scales(const regs & g, scl & c, const int) {
        const float d = (float) __builtin_bit_cast(_Float16, g.d);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int8_t sc = (int8_t) (g.sc[i / 4] >> (8 * (i % 4)));
            const _Float16 av = (_Float16) (d * sc); c.a[i] = (dqw_h2) {av, av};
        }
    }
    static __device__ __forceinline__ dqw_h8 frag(const regs & g, const scl & c, const int s, const int = 0) {
        const int j = s / 4, cc = s % 4, li = 8 * (j & 1) + 2 * cc, hi = 2 * cc, shl = 4 * (j >> 1), shh = 2 * j, sci = cc / 2 + 2 * j;
        const uint32_t v0 = ((g.ql[li    ] >> shl) & 0x0F0F0F0Fu) | (((g.qh[hi    ] >> shh) & 0x03030303u) << 4);
        const uint32_t v1 = ((g.ql[li + 1] >> shl) & 0x0F0F0F0Fu) | (((g.qh[hi + 1] >> shh) & 0x03030303u) << 4);
        const dqw_h2 zero = {0, 0};
        return dqw_deq8(v0, v1, (_Float16) 1056, c.a[sci], zero);
    }
    static __device__ __forceinline__ dqw_h8 frag_sc(const regs & g, const int, const int s) {   // daily4b dqw_lean: this step's scale here
        const int sci = (s % 4) / 2 + 2 * (s / 4);
        const float d = (float) __builtin_bit_cast(_Float16, g.d);
        const int8_t scv = (int8_t) (g.sc[sci / 4] >> (8 * (sci % 4)));
        const _Float16 av = (_Float16) (d * scv);
        scl c; c.a[sci] = (dqw_h2) {av, av};
        return frag(g, c, s);
    }
    static __device__ __forceinline__ const block_t * row(const block_t * x, const int r, const int K) { return x + (int64_t) r * (K / QK_K); }
};

// base-27B Q5_K: the Q4_K layout plus 32 bytes qh (bit 2g / 2g+1 of byte l = 5th bit of weight l of the 64-weight group g's
// low / high nibble). Lane half h: qs bytes 64h..64h+63 (as Q4_K), all 32 qh bytes; step s takes qh bytes 8(s%4).. at bit 4h + s/4.
struct dqw_q5_K_t {
    typedef block_q5_K block_t;
    struct regs { uint4 q[4]; uint4 qh[2]; uint32_t s[4]; int hb4; };   // hb4 = 4 * lane half (set by load: every variant passes h there)
    struct scl  { dqw_h2 a[4], b[4]; };
    static __device__ __forceinline__ void load(regs & g, const block_t * row, const int sb, const int h) {
        const block_t * bk = row + sb;
        const uint4 * qp = (const uint4 *) (bk->qs + 64 * h);
#pragma unroll
        for (int i = 0; i < 4; ++i) g.q[i] = qp[i];
        const uint4 * hp = (const uint4 *) bk->qh;
        g.qh[0] = hp[0]; g.qh[1] = hp[1];
        g.hb4 = 4 * h;
        const uint32_t * w32 = (const uint32_t *) bk;
#pragma unroll
        for (int i = 0; i < 4; ++i) g.s[i] = w32[i];
    }
    static __device__ __forceinline__ void scales(const regs & g, scl & c, const int h) {
        const dqw_h2 dm = dqw_u2h(g.s[0]);
        const float d = (float) dm.x, dmin = (float) dm.y;
        uint8_t sc8[12];
        __builtin_memcpy(sc8, &g.s[1], 12);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            uint8_t sc, mn;
            dq_get_scale_min_k4(4 * h + j, sc8, sc, mn);
            const _Float16 av = (_Float16) (d * sc), bv = (_Float16) (dmin * mn);
            c.a[j] = (dqw_h2) {av, av}; c.b[j] = (dqw_h2) {bv, bv};
        }
    }
    static __device__ __forceinline__ dqw_h8 frag(const regs & g, const scl & c, const int s, const int = 0) {
        const int qi = 2 * (s / 8) + (s % 4) / 2, hf = (s % 4) % 2, sh = 4 * ((s / 4) % 2), j = s / 4, hb = g.hb4 + j;
        const uint32_t lo = hf ? g.q[qi].z : g.q[qi].x, hi = hf ? g.q[qi].w : g.q[qi].y;
        const uint4 & qh = g.qh[(s % 4) / 2];
        const uint32_t hl = hf ? qh.z : qh.x, hh = hf ? qh.w : qh.y;
        const uint32_t v0 = ((lo >> sh) & 0x0F0F0F0Fu) | (((hl >> hb) & 0x01010101u) << 4);
        const uint32_t v1 = ((hi >> sh) & 0x0F0F0F0Fu) | (((hh >> hb) & 0x01010101u) << 4);
        return dqw_deq8(v0, v1, (_Float16) 1024, c.a[j], c.b[j]);
    }
    static __device__ __forceinline__ dqw_h8 frag_sc(const regs & g, const int h, const int s) { scl c; scales(g, c, h); return frag(g, c, s); }   // engine: dqw_lean SC variant
    static __device__ __forceinline__ const block_t * row(const block_t * x, const int r, const int K) { return x + (int64_t) r * (K / QK_K); }
};

// base-27B IQ4_XS: 136-byte super-block = f16 d, 16-bit scales_h, 4 bytes scales_l, 128 bytes qs (8 sub-blocks of 32: weight j of
// sub-block ib = nibble (j < 16 ? low : high) of qs[16 ib + j % 16], value kvalues_iq4nl[q] * d * (ls - 32)). Lane half h = sub-blocks
// 4h..4h+3 = qs bytes 64h..64h+63 (8-byte aligned: blocks are 136 bytes). Step s: sub-block 4h + s/4, bytes 16(s/4) + 8((s%4)&1)..+7,
// nibble (s%4)>>1. Table lookup = vecdotq's HIP get_int_from_table_16 with the 16 values as constants; int8 -> f16 as Q8_0 below.
struct dqw_iq4_xs_t {
    typedef block_iq4_xs block_t;
    struct regs { uint2 hdr; uint2 q[8]; };
    struct scl  { dqw_h2 a[4]; };
    static __device__ __forceinline__ void load(regs & g, const block_t * row, const int sb, const int h) {
        const uint2 * p = (const uint2 *) ((const uint8_t *) row + 136 * sb);
        g.hdr = p[0];
#pragma unroll
        for (int i = 0; i < 8; ++i) g.q[i] = p[1 + 8 * h + i];
    }
    static __device__ __forceinline__ void scales(const regs & g, scl & c, const int h) {
        const float d = (float) __builtin_bit_cast(_Float16, (uint16_t) (g.hdr.x & 0xFFFFu));
        const uint32_t sh = g.hdr.x >> 16, sl = g.hdr.y;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int ib = 4 * h + j;
            const int ls = (int) (((sl >> (8 * (ib / 2) + 4 * (ib % 2))) & 0xFu) | (((sh >> (2 * ib)) & 3u) << 4));
            const _Float16 av = (_Float16) (d * (float) (ls - 32)); c.a[j] = (dqw_h2) {av, av};
        }
    }
    static __device__ __forceinline__ uint32_t tbl(const uint32_t q, const bool odd) {   // kvalues_iq4nl of the 4 even (low) or odd (high) nibbles
        const uint32_t t0 = 0xBFAD9881u, t1 = 0xF6EADDCFu, t2 = 0x26190D01u, t3 = 0x71594535u;   // -127 -104 -83 -65 | -49 -35 -22 -10 | 1 13 25 38 | 53 69 89 113
        const uint32_t qq = odd ? (q >> 4) : q;
        const uint32_t lo = __builtin_amdgcn_perm(t1, t0, qq & 0x07070707u);
        const uint32_t hi = __builtin_amdgcn_perm(t3, t2, qq & 0x07070707u);
        return __builtin_amdgcn_perm(hi, lo, 0x03020100u | ((qq & 0x08080808u) >> 1));
    }
    static __device__ __forceinline__ dqw_h8 frag(const regs & g, const scl & c, const int s, const int = 0) {
        const int j = s / 4; const uint2 w = g.q[2 * j + ((s % 4) & 1)]; const bool odd = (s % 4) >> 1;
        const dqw_h2 zero = {0, 0};
        return dqw_deq8(tbl(w.x, odd) ^ 0x80808080u, tbl(w.y, odd) ^ 0x80808080u, (_Float16) 1152, c.a[j], zero);
    }
    static __device__ __forceinline__ dqw_h8 frag_sc(const regs & g, const int h, const int s) { scl c; scales(g, c, h); return frag(g, c, s); }   // engine: dqw_lean SC variant
    static __device__ __forceinline__ const block_t * row(const block_t * x, const int r, const int K) { return x + (int64_t) r * (K / QK_K); }
};

// daily4b_bonsai Q2_0 (ternary Bonsai): one 256-weight super-block = 4 blocks of 18 bytes (f16 d + 16 code bytes; weight j of a
// block = bits 2*(j%4) of code byte j/4, value (code - 1) * d, exact in f16). Lane half h takes blocks 2h, 2h+1 = 36 contiguous
// bytes, 4-byte aligned (rows are 72-byte multiples) -> 9 word loads per super-block. Step s: block j = s/8, code bytes 2*(s%8)
// and 2*(s%8)+1 = weights 8*(s%8)..+7 of that block; each byte's 4 codes are spread to 4 bytes for dqw_deq8 (offset 1024 + 1).
struct dqw_q2_0_t {
    typedef block_q2_0 block_t;
    struct regs { uint32_t w[9]; };
    struct scl  { dqw_h2 a[2]; };
    static __device__ __forceinline__ void load(regs & g, const block_t * row, const int sb, const int h) {
        const uint32_t * p = (const uint32_t *) ((const uint8_t *) row + 72 * sb + 36 * h);
#pragma unroll
        for (int i = 0; i < 9; ++i) g.w[i] = p[i];
    }
    static __device__ __forceinline__ void scales(const regs & g, scl & c, const int) {
        const _Float16 d0 = __builtin_bit_cast(_Float16, (uint16_t) (g.w[0] & 0xFFFFu));
        const _Float16 d1 = __builtin_bit_cast(_Float16, (uint16_t) (g.w[4] >> 16));
        c.a[0] = (dqw_h2) {d0, d0}; c.a[1] = (dqw_h2) {d1, d1};
    }
    // v2: replicate one code byte to all 4 bytes (perm), mask a different 2-bit field into each f16 half and pick the f16 exponent
    // so the field reads as (base + code): bits 0-1 | 0x6400 = 1024 + c, bits 2-3 | 0x5C00 = 256 + c, bits 4-5 | 0x5400 = 64 + c,
    // bits 6-7 | 0x4C00 = 16 + c. (x - (base + 1)) * d is exact -> the same values as the v1 decode.
    static __device__ __forceinline__ dqw_h8 frag(const regs & g, const scl & c, const int s, const int = 0) {
        const int j = s / 8, b = 2 + 18 * j + 2 * (s % 8);   // first of this step's 2 code bytes within the lane's 36 bytes
        const uint32_t w = g.w[b / 4];
        const uint32_t r0 = __builtin_amdgcn_perm(w, w, 0x01010101u * (uint32_t) (b % 4));
        const uint32_t r1 = __builtin_amdgcn_perm(w, w, 0x01010101u * (uint32_t) (b % 4 + 1));
        const dqw_h2 o02 = {(_Float16) 1025, (_Float16) 65}, o13 = {(_Float16) 257, (_Float16) 17};
        const dqw_h2 p0 = (dqw_u2h((r0 & 0x00300003u) | 0x54006400u) - o02) * c.a[j];   // weights 0, 2
        const dqw_h2 p1 = (dqw_u2h((r0 & 0x00C0000Cu) | 0x4C005C00u) - o13) * c.a[j];   // weights 1, 3
        const dqw_h2 p2 = (dqw_u2h((r1 & 0x00300003u) | 0x54006400u) - o02) * c.a[j];   // weights 4, 6
        const dqw_h2 p3 = (dqw_u2h((r1 & 0x00C0000Cu) | 0x4C005C00u) - o13) * c.a[j];   // weights 5, 7
        return (dqw_h8) {p0.x, p0.y, p1.x, p1.y, p2.x, p2.y, p3.x, p3.y};
    }
    static __device__ __forceinline__ dqw_h8 frag_sc(const regs & g, const int h, const int s) { scl c; scales(g, c, h); return frag(g, c, s); }   // engine: dqw_lean SC variant
    static __device__ __forceinline__ const block_t * row(const block_t * x, const int r, const int K) { return x + (int64_t) r * (K / QK2_0); }
};

// Q8_0 (the DFlash helper's weights): one 256-weight super-block = 8 blocks of 34 bytes; lane half h takes blocks 4h..4h+3,
// which are 136 contiguous bytes starting 8-byte aligned (rows are 16-byte multiples) -> 17 8-byte loads per super-block.
struct dqw_q8_0_t {
    typedef block_q8_0 block_t;
    struct regs { uint2 w[17]; };
    struct scl  { dqw_h2 a[4]; };
    static __device__ __forceinline__ uint32_t word(const regs & g, const int i) { return (i & 1) ? g.w[i >> 1].y : g.w[i >> 1].x; }
    static __device__ __forceinline__ void load(regs & g, const block_t * row, const int sb, const int h) {
        const uint2 * p = (const uint2 *) ((const uint8_t *) row + 272 * sb + 136 * h);
#pragma unroll
        for (int i = 0; i < 17; ++i) g.w[i] = p[i];
    }
    static __device__ __forceinline__ void scales(const regs & g, scl & c, const int) {
        // block jj starts at byte 34*jj: d at words 0 (low), 8 (high), 17 (low), 25 (high)
        const uint32_t dbits[4] = {word(g, 0) & 0xFFFFu, word(g, 8) >> 16, word(g, 17) & 0xFFFFu, word(g, 25) >> 16};
#pragma unroll
        for (int jj = 0; jj < 4; ++jj) { const _Float16 av = __builtin_bit_cast(_Float16, (uint16_t) dbits[jj]); c.a[jj] = (dqw_h2) {av, av}; }
    }
    static __device__ __forceinline__ dqw_h8 frag(const regs & g, const scl & c, const int s, const int = 0) {
        const int jj = s / 4, cc = s % 4;
        const int w0 = (jj == 0 ? 0 : jj == 1 ? 9 : jj == 2 ? 17 : 26) + 2 * cc;   // qs words from 0 (+2 bytes), 9, 17 (+2), 26
        uint32_t q0, q1;
        if (jj % 2 == 0) {
            q0 = __builtin_amdgcn_alignbyte(word(g, w0 + 1), word(g, w0    ), 2);
            q1 = __builtin_amdgcn_alignbyte(word(g, w0 + 2), word(g, w0 + 1), 2);
        } else {
            q0 = word(g, w0); q1 = word(g, w0 + 1);
        }
        const dqw_h2 zero = {0, 0};
        return dqw_deq8(q0 ^ 0x80808080u, q1 ^ 0x80808080u, (_Float16) 1152, c.a[jj], zero);
    }
    static __device__ __forceinline__ dqw_h8 frag_sc(const regs & g, const int, const int s) { scl c; scales(g, c, 0); return frag(g, c, s); }   // daily4b dqw_lean
    static __device__ __forceinline__ const block_t * row(const block_t * x, const int r, const int K) { return x + (int64_t) r * (K / QK8_0); }
};

// dst[n][row] = sum_k x[row][k] y[n][k] for n < ncols; G: dst = silu(sum xg y) * (sum x y)  (x = up, xg = gate)
template <typename T, int W, bool G, bool ONE = false, int PF = 1, int SC = 0>   // daily4b dqw_fast: ONE = one super-block per wave; dqw_lean: PF / SC
static __global__ void __launch_bounds__(32 * W) dqw_mm(const typename T::block_t * __restrict__ x, const typename T::block_t * __restrict__ xg,
                                                       const dqw_h8 * __restrict__ yf, float * __restrict__ dst,
                                                       const int K, const int nrows, const int ncols, const int64_t sd,
                                                       const float * __restrict__ bias, const int64_t sb) {
#if defined(RDNA4)
    const int lane = threadIdx.x, w = threadIdx.y, m = lane & 15, h = lane >> 4;
    const int nb = K / QK_K, row0 = blockIdx.x * 16;
    dqw_f8 acc = {0, 0, 0, 0, 0, 0, 0, 0}, accg = {0, 0, 0, 0, 0, 0, 0, 0};
    const int r = min(row0 + m, nrows - 1);
    const typename T::block_t * xr  = T::row(x, r, K);
    const typename T::block_t * xgr = G ? T::row(xg, r, K) : nullptr;
    typename T::regs cur, curg;
    if constexpr (ONE) {   // daily4b dqw_fast: this wave's one super-block (nb == W): the loop's first and only pass, without nxt
        if (w < nb) {
            T::load(cur, xr, w, h); if constexpr (G) T::load(curg, xgr, w, h);
            typename T::scl c, cg;
            T::scales(cur, c, h);
            if constexpr (G) T::scales(curg, cg, h);
            const dqw_h8 * yb = yf + (int64_t) w * 512 + lane;
#pragma unroll
            for (int s = 0; s < 16; ++s) {
                const dqw_h8 bf = yb[32 * s];
                acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(T::frag(cur, c, s), bf, acc);
                if constexpr (G) accg = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(T::frag(curg, cg, s), bf, accg);
            }
        }
        dqw_finish<W, G>(acc, accg, dst, row0, nrows, ncols, sd, bias, sb);
        return;
    }
    if constexpr (!G && (PF != 1 || SC != 0)) {   // daily4b dqw_lean: PF 0 = no next-block prefetch, SC 1 = each step's scale at the step
        if (w < nb) { T::load(cur, xr, w, h); }
        for (int sb = w; sb < nb; sb += W) {
            typename T::regs nxt;
            const bool more = sb + W < nb;
            if constexpr (PF == 1) { if (more) { T::load(nxt, xr, sb + W, h); } }
            typename T::scl c;
            if constexpr (SC == 0) { T::scales(cur, c, h); }
            const dqw_h8 * yb = yf + (int64_t) sb * 512 + lane;
#pragma unroll
            for (int s = 0; s < 16; ++s) {
                const dqw_h8 bf = yb[32 * s];
                if constexpr (SC == 0) { acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(T::frag(cur, c, s), bf, acc); }
                else                   { acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(T::frag_sc(cur, h, s), bf, acc); }
            }
            if constexpr (PF == 1) { if (more) { cur = nxt; } }
            else                   { if (more) { T::load(cur, xr, sb + W, h); } }
        }
        dqw_finish<W, G>(acc, accg, dst, row0, nrows, ncols, sd, bias, sb);
        return;
    }
    if (w < nb) { T::load(cur, xr, w, h); if constexpr (G) T::load(curg, xgr, w, h); }
    for (int sb = w; sb < nb; sb += W) {
        typename T::regs nxt, nxtg;
        const bool more = sb + W < nb;
        if (more) { T::load(nxt, xr, sb + W, h); if constexpr (G) T::load(nxtg, xgr, sb + W, h); }
        typename T::scl c, cg;
        T::scales(cur, c, h);
        if constexpr (G) T::scales(curg, cg, h);
        const dqw_h8 * yb = yf + (int64_t) sb * 512 + lane;
#pragma unroll
        for (int s = 0; s < 16; ++s) {
            const dqw_h8 bf = yb[32 * s];
            acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(T::frag(cur, c, s, h), bf, acc);
            if constexpr (G) accg = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(T::frag(curg, cg, s, h), bf, accg);
        }
        if (more) { cur = nxt; if constexpr (G) curg = nxtg; }
    }
    dqw_finish<W, G>(acc, accg, dst, row0, nrows, ncols, sd, bias, sb);
#else
    GGML_UNUSED_VARS(x, xg, yf, dst, K, nrows, ncols, sd, bias, sb);
    NO_DEVICE_CODE;
#endif // defined(RDNA4)
}

// daily4b lmhead_max: dqw_mm + the per-block top-k key maxima (dqw_finish<W, G, true>)
template <typename T, int W, bool G, bool ONE = false, int PF = 1, int SC = 0>   // daily4b dqw_fast: ONE = one super-block per wave; dqw_lean: PF / SC
static __global__ void __launch_bounds__(32 * W) dqw_mm_mx(const typename T::block_t * __restrict__ x, const typename T::block_t * __restrict__ xg,
                                                       const dqw_h8 * __restrict__ yf, float * __restrict__ dst,
                                                       const int K, const int nrows, const int ncols, const int64_t sd,
                                                       const float * __restrict__ bias, const int64_t sb, uint64_t * __restrict__ gmax) {
#if defined(RDNA4)
    const int lane = threadIdx.x, w = threadIdx.y, m = lane & 15, h = lane >> 4;
    const int nb = K / QK_K, row0 = blockIdx.x * 16;
    dqw_f8 acc = {0, 0, 0, 0, 0, 0, 0, 0}, accg = {0, 0, 0, 0, 0, 0, 0, 0};
    const int r = min(row0 + m, nrows - 1);
    const typename T::block_t * xr  = T::row(x, r, K);
    const typename T::block_t * xgr = G ? T::row(xg, r, K) : nullptr;
    typename T::regs cur, curg;
    if constexpr (ONE) {   // daily4b dqw_fast: this wave's one super-block (nb == W): the loop's first and only pass, without nxt
        if (w < nb) {
            T::load(cur, xr, w, h); if constexpr (G) T::load(curg, xgr, w, h);
            typename T::scl c, cg;
            T::scales(cur, c, h);
            if constexpr (G) T::scales(curg, cg, h);
            const dqw_h8 * yb = yf + (int64_t) w * 512 + lane;
#pragma unroll
            for (int s = 0; s < 16; ++s) {
                const dqw_h8 bf = yb[32 * s];
                acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(T::frag(cur, c, s), bf, acc);
                if constexpr (G) accg = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(T::frag(curg, cg, s), bf, accg);
            }
        }
        dqw_finish<W, G, true>(acc, accg, dst, row0, nrows, ncols, sd, bias, sb, gmax);
        return;
    }
    if constexpr (!G && (PF != 1 || SC != 0)) {   // daily4b dqw_lean: PF 0 = no next-block prefetch, SC 1 = each step's scale at the step
        if (w < nb) { T::load(cur, xr, w, h); }
        for (int sb = w; sb < nb; sb += W) {
            typename T::regs nxt;
            const bool more = sb + W < nb;
            if constexpr (PF == 1) { if (more) { T::load(nxt, xr, sb + W, h); } }
            typename T::scl c;
            if constexpr (SC == 0) { T::scales(cur, c, h); }
            const dqw_h8 * yb = yf + (int64_t) sb * 512 + lane;
#pragma unroll
            for (int s = 0; s < 16; ++s) {
                const dqw_h8 bf = yb[32 * s];
                if constexpr (SC == 0) { acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(T::frag(cur, c, s), bf, acc); }
                else                   { acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(T::frag_sc(cur, h, s), bf, acc); }
            }
            if constexpr (PF == 1) { if (more) { cur = nxt; } }
            else                   { if (more) { T::load(cur, xr, sb + W, h); } }
        }
        dqw_finish<W, G, true>(acc, accg, dst, row0, nrows, ncols, sd, bias, sb, gmax);
        return;
    }
    if (w < nb) { T::load(cur, xr, w, h); if constexpr (G) T::load(curg, xgr, w, h); }
    for (int sb = w; sb < nb; sb += W) {
        typename T::regs nxt, nxtg;
        const bool more = sb + W < nb;
        if (more) { T::load(nxt, xr, sb + W, h); if constexpr (G) T::load(nxtg, xgr, sb + W, h); }
        typename T::scl c, cg;
        T::scales(cur, c, h);
        if constexpr (G) T::scales(curg, cg, h);
        const dqw_h8 * yb = yf + (int64_t) sb * 512 + lane;
#pragma unroll
        for (int s = 0; s < 16; ++s) {
            const dqw_h8 bf = yb[32 * s];
            acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(T::frag(cur, c, s), bf, acc);
            if constexpr (G) accg = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(T::frag(curg, cg, s), bf, accg);
        }
        if (more) { cur = nxt; if constexpr (G) curg = nxtg; }
    }
    dqw_finish<W, G, true>(acc, accg, dst, row0, nrows, ncols, sd, bias, sb, gmax);
#else
    GGML_UNUSED_VARS(x, xg, yf, dst, K, nrows, ncols, sd, bias, sb, gmax);
    NO_DEVICE_CODE;
#endif // defined(RDNA4)
}


// engine dqw_cs (2026-11-26, Bonsai; GGML_CUDA_DQ_CS=1, Q2_0 only): dqw_mm's split (8 waves, wave w = super-blocks w, w + 8, ... in order) and
// dqw_finish's order, each super-block's weights loaded at the top of its own pass (no copy-forward). Same sums, same writes (bench kbench\q2bench:
// bit-identical, 3-14% faster on Bonsai's shapes).
template <typename T, bool G>
static __device__ __forceinline__ void dqw_cs_body(const typename T::block_t * __restrict__ x, const typename T::block_t * __restrict__ xg,
                                                   const dqw_h8 * __restrict__ yf, float * __restrict__ dst, const int K, const int nrows, const int ncols,
                                                   const int64_t sd, const float * __restrict__ bias, const int64_t sbias, const int blk) {
#if defined(RDNA4)
    const int lane = threadIdx.x, w = threadIdx.y, m = lane & 15, h = lane >> 4;
    const int nb = K / QK_K, row0 = blk * 16;
    dqw_f8 acc = {0, 0, 0, 0, 0, 0, 0, 0}, accg = {0, 0, 0, 0, 0, 0, 0, 0};
    const int r = min(row0 + m, nrows - 1);
    const typename T::block_t * xr  = T::row(x, r, K);
    const typename T::block_t * xgr = G ? T::row(xg, r, K) : nullptr;
    for (int sb = w; sb < nb; sb += 8) {
        typename T::regs cur, curg;
        T::load(cur, xr, sb, h);
        if constexpr (G) T::load(curg, xgr, sb, h);
        typename T::scl c, cg;
        T::scales(cur, c, h);
        if constexpr (G) T::scales(curg, cg, h);
        const dqw_h8 * yb = yf + (int64_t) sb * 512 + lane;
#pragma unroll
        for (int s = 0; s < 16; ++s) {
            const dqw_h8 bf = yb[32 * s];
            acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(T::frag(cur, c, s), bf, acc);
            if constexpr (G) accg = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(T::frag(curg, cg, s), bf, accg);
        }
    }
    dqw_finish<8, G>(acc, accg, dst, row0, nrows, ncols, sd, bias, sbias);
#else
    GGML_UNUSED_VARS(x, xg, yf, dst, K, nrows, ncols, sd, bias, sbias, blk);
#endif // defined(RDNA4)
}
template <typename T, bool G>
static __global__ void __launch_bounds__(256) dqw_mm_cs(const typename T::block_t * __restrict__ x, const typename T::block_t * __restrict__ xg,
                                                        const dqw_h8 * __restrict__ yf, float * __restrict__ dst, const int K, const int nrows, const int ncols,
                                                        const int64_t sd, const float * __restrict__ bias, const int64_t sbias) {
#if defined(RDNA4)
    dqw_cs_body<T, G>(x, xg, yf, dst, K, nrows, ncols, sd, bias, sbias, blockIdx.x);
#else
    GGML_UNUSED_VARS(x, xg, yf, dst, K, nrows, ncols, sd, bias, sbias);
    NO_DEVICE_CODE;
#endif // defined(RDNA4)
}
static bool dqw_cs_on() {   // engine dqw_cs
    static const bool on = [] { const char * e = getenv("GGML_CUDA_DQ_CS"); return e && atoi(e) == 1; }();
    return on;
}
static int dqw_lean_mode() {   // daily4b dqw_lean
    static const int v = [] { const char * e = getenv("GGML_CUDA_DQ_LEAN"); const int n = e ? atoi(e) : 0; return (n >= 0 && n <= 3) ? n : 0; }();
    return v;
}
static bool dqw_one_on() {   // daily4b dqw_fast
    static const bool on = [] { const char * e = getenv("GGML_CUDA_DQ_WMMA_ONE"); return e && atoi(e) == 1; }();
    return on;
}
template <typename T, bool G>
static void dqw_launch(const void * x, const void * xg, const dqw_h8 * yf, float * d, const int K, const int nrows, const int ncols,
                       const int64_t sd, const float * bias, const int64_t sb, cudaStream_t stream) {
    typedef typename T::block_t BT;
    const dim3 grid((nrows + 15) / 16);
    switch (dq_wmma_pick_w(K / QK_K)) {
        case 4:  dqw_mm<T, 4,  G><<<grid, dim3(32, 4),  0, stream>>>((const BT *) x, (const BT *) xg, yf, d, K, nrows, ncols, sd, bias, sb); break;
        case 10:
            if (G && dqw_one_on() && K / QK_K == 10) { dqw_mm<T, 10, G, true><<<grid, dim3(32, 10), 0, stream>>>((const BT *) x, (const BT *) xg, yf, d, K, nrows, ncols, sd, bias, sb); break; }
            dqw_mm<T, 10, G><<<grid, dim3(32, 10), 0, stream>>>((const BT *) x, (const BT *) xg, yf, d, K, nrows, ncols, sd, bias, sb); break;
        case 16:
            if (G && dqw_one_on() && K / QK_K == 16) { dqw_mm<T, 16, G, true><<<grid, dim3(32, 16), 0, stream>>>((const BT *) x, (const BT *) xg, yf, d, K, nrows, ncols, sd, bias, sb); break; }
            dqw_mm<T, 16, G><<<grid, dim3(32, 16), 0, stream>>>((const BT *) x, (const BT *) xg, yf, d, K, nrows, ncols, sd, bias, sb); break;
        default:
            if constexpr (std::is_same_v<T, dqw_q2_0_t>) {   // engine dqw_cs (Bonsai's Q2_0)
                if (dqw_cs_on()) { dqw_mm_cs<T, G><<<grid, dim3(32, 8), 0, stream>>>((const BT *) x, (const BT *) xg, yf, d, K, nrows, ncols, sd, bias, sb); break; }
            }
            if constexpr (!G) {   // daily4b dqw_lean: GGML_CUDA_DQ_LEAN 1 = no prefetch, 2 = scales at the step, 3 = both (0 = as before)
                const int v = dqw_lean_mode();
                if (v == 1) { dqw_mm<T, 8, false, false, 0, 0><<<grid, dim3(32, 8), 0, stream>>>((const BT *) x, (const BT *) xg, yf, d, K, nrows, ncols, sd, bias, sb); break; }
                if (v == 2) { dqw_mm<T, 8, false, false, 1, 1><<<grid, dim3(32, 8), 0, stream>>>((const BT *) x, (const BT *) xg, yf, d, K, nrows, ncols, sd, bias, sb); break; }
                if (v == 3) { dqw_mm<T, 8, false, false, 0, 1><<<grid, dim3(32, 8), 0, stream>>>((const BT *) x, (const BT *) xg, yf, d, K, nrows, ncols, sd, bias, sb); break; }
            }
            dqw_mm<T, 8,  G><<<grid, dim3(32, 8),  0, stream>>>((const BT *) x, (const BT *) xg, yf, d, K, nrows, ncols, sd, bias, sb); break;
    }
}

// daily4b lmhead_max
template <typename T, bool G>
static void dqw_launch_mx(uint64_t * gmax, const void * x, const void * xg, const dqw_h8 * yf, float * d, const int K, const int nrows, const int ncols,
                       const int64_t sd, const float * bias, const int64_t sb, cudaStream_t stream) {
    typedef typename T::block_t BT;
    const dim3 grid((nrows + 15) / 16);
    switch (dq_wmma_pick_w(K / QK_K)) {
        case 4:  dqw_mm_mx<T, 4,  G><<<grid, dim3(32, 4),  0, stream>>>((const BT *) x, (const BT *) xg, yf, d, K, nrows, ncols, sd, bias, sb, gmax); break;
        case 10:
            if (G && dqw_one_on() && K / QK_K == 10) { dqw_mm_mx<T, 10, G, true><<<grid, dim3(32, 10), 0, stream>>>((const BT *) x, (const BT *) xg, yf, d, K, nrows, ncols, sd, bias, sb, gmax); break; }
            dqw_mm_mx<T, 10, G><<<grid, dim3(32, 10), 0, stream>>>((const BT *) x, (const BT *) xg, yf, d, K, nrows, ncols, sd, bias, sb, gmax); break;
        case 16:
            if (G && dqw_one_on() && K / QK_K == 16) { dqw_mm_mx<T, 16, G, true><<<grid, dim3(32, 16), 0, stream>>>((const BT *) x, (const BT *) xg, yf, d, K, nrows, ncols, sd, bias, sb, gmax); break; }
            dqw_mm_mx<T, 16, G><<<grid, dim3(32, 16), 0, stream>>>((const BT *) x, (const BT *) xg, yf, d, K, nrows, ncols, sd, bias, sb, gmax); break;
        default:
            if constexpr (!G) {   // daily4b dqw_lean: GGML_CUDA_DQ_LEAN 1 = no prefetch, 2 = scales at the step, 3 = both (0 = as before)
                const int v = dqw_lean_mode();
                if (v == 1) { dqw_mm_mx<T, 8, false, false, 0, 0><<<grid, dim3(32, 8), 0, stream>>>((const BT *) x, (const BT *) xg, yf, d, K, nrows, ncols, sd, bias, sb, gmax); break; }
                if (v == 2) { dqw_mm_mx<T, 8, false, false, 1, 1><<<grid, dim3(32, 8), 0, stream>>>((const BT *) x, (const BT *) xg, yf, d, K, nrows, ncols, sd, bias, sb, gmax); break; }
                if (v == 3) { dqw_mm_mx<T, 8, false, false, 0, 1><<<grid, dim3(32, 8), 0, stream>>>((const BT *) x, (const BT *) xg, yf, d, K, nrows, ncols, sd, bias, sb, gmax); break; }
            }
            dqw_mm_mx<T, 8,  G><<<grid, dim3(32, 8),  0, stream>>>((const BT *) x, (const BT *) xg, yf, d, K, nrows, ncols, sd, bias, sb, gmax); break;
    }
}

// ---- engine q8act (2026-11-27, Bonsai Q2_0, DAILY4B_Q8ACT=1; kbench\i8bench.hip "P64r1"): Q2_0 x 1..16 tokens on the int8 matrix units.
// Activations int8 with one scale per 64 values per token (d = absmax/127, q = rint(x/d)); weight 2-bit codes fed UNSIGNED (value = code - 1):
// a 64-block's sum = d_w * d * (sum(code*q) - sum(q)), one int32 sum + one float conversion per 64-block. Weights as the matrix op's B
// (lane n = weight row, lane half h = codes 32h..32h+31 of each block); the lane loads 5 dwords of its row's 36-byte block pair (2h + 0,1,2,5,6).
// NOT bit-identical to the f16 path (8-bit instead of f16 activation rounding): i8bench rel. RMS error 0.9% vs exact (f16 path 0.02%).
// Same values whichever kernel fills the buffer (fwht_prep / norm_fwht or dqw_q8_prep below). Generic Q2_0 (no shared-scale precondition).
int ggml_cuda_q8act_mode() {
    static const int v = [] { const char * e = getenv("DAILY4B_Q8ACT"); return (e && atoi(e) == 1) ? 1 : 0; }();
    return v;
}
#define DQW_Q8_BYTES (DQW_Q8_QA_BYTES + (size_t) 32768 / 64 * 16 * 8)
static __global__ void dqw_q8_prep(const float * __restrict__ y, int8_t * __restrict__ qa, float2 * __restrict__ sc, const int K, const int ncols, const int64_t sy) {
    const int b = blockIdx.x, t = blockIdx.y, i = threadIdx.x;   // 64 threads = one 64-block of one token (t < ncols)
    __shared__ float red[2]; __shared__ int redi[2];
    const float v = y[(int64_t) t * sy + 64 * b + i];
    float a = fabsf(v);
    for (int o = 16; o > 0; o >>= 1) a = fmaxf(a, __shfl_xor(a, o, 32));
    if ((i & 31) == 0) red[i >> 5] = a;
    __syncthreads();
    const float amax = fmaxf(red[0], red[1]);
    const float d = amax / 127.0f, inv = amax > 0.0f ? 127.0f / amax : 0.0f;
    const int q = (int) rintf(v * inv);
    int sq = q;
    for (int o = 16; o > 0; o >>= 1) sq += __shfl_xor(sq, o, 32);
    if ((i & 31) == 0) redi[i >> 5] = sq;
    __syncthreads();
    if (i == 0) sc[(int64_t) b * 16 + t] = make_float2(d, d * (float) (redi[0] + redi[1]));
    const int h = i >> 5, rr = i & 31, by = rr >> 2, ii = rr & 3;
    const int s = 2 * (by >> 2) + (ii >> 1), j = 4 * (ii & 1) + (by & 3);
    qa[(((int64_t) b * 4 + s) * 32 + t + 16 * h) * 8 + j] = (int8_t) q;
}
struct dqw_q8_share_t {
    void * buf = nullptr; uint64_t epoch = 0; const ggml_tensor * t = nullptr; const void * data = nullptr; int K = 0, ncols = 0; int64_t sy = 0;
};
static dqw_q8_share_t & dqw_q8_state(cudaStream_t st) {
    static std::unordered_map<cudaStream_t, dqw_q8_share_t> m;
    return m[st];
}
static bool dqw_q8_ok(const int K, const int ncols) { return ggml_cuda_q8act_mode() == 1 && K % 128 == 0 && (size_t) K * 16 <= DQW_Q8_QA_BYTES && ncols >= 1 && ncols <= 16; }
// the int8 activations of src1 (quantized here unless a producer already filled the buffer for this src1 in this graph evaluation)
static const void * dqw_q8_get(ggml_backend_cuda_context & ctx, const ggml_tensor * src1, const int K, const int ncols, const int64_t sy) {
    dqw_q8_share_t & s = dqw_q8_state(ctx.stream());
    if (s.buf == nullptr) {
        CUDA_CHECK(cudaMalloc(&s.buf, DQW_Q8_BYTES));
    }
    if (!(s.epoch == dqw_epoch && s.t == src1 && s.data == src1->data && s.K == K && s.ncols == ncols && s.sy == sy)) {
        dqw_q8_prep<<<dim3(K / 64, ncols), 64, 0, ctx.stream()>>>((const float *) src1->data, (int8_t *) s.buf, (float2 *) ((char *) s.buf + DQW_Q8_QA_BYTES), K, ncols, sy);
        s.epoch = dqw_epoch; s.t = src1; s.data = src1->data; s.K = K; s.ncols = ncols; s.sy = sy;
    }
    return s.buf;
}
typedef int dqw_v2i __attribute__((ext_vector_type(2)));
typedef int dqw_v8i __attribute__((ext_vector_type(8)));
template <bool G, bool MX>
static __device__ __forceinline__ void dqw_q8_body(const uint8_t * __restrict__ x, const uint8_t * __restrict__ xg, const uint2 * __restrict__ qa,
        const float4 * __restrict__ sc4, float * __restrict__ dst, const int K, const int nrows, const int ncols, const int64_t sd,
        const float * __restrict__ bias, const int64_t sbias, uint64_t * __restrict__ gmax, const int blk) {
#if defined(RDNA4)
    constexpr int W = 8;
    const int lane = threadIdx.x, w = threadIdx.y, n = lane & 15, h = lane >> 4;
    const int ng = K / 128, row0 = blk * 16;
    const int r = min(row0 + n, nrows - 1);
    const uint32_t * xr  = (const uint32_t *) (x + (int64_t) r * ng * 36) + 2 * h;
    const uint32_t * xgr = G ? (const uint32_t *) (xg + (int64_t) r * ng * 36) + 2 * h : nullptr;
    dqw_f8 acc = {0, 0, 0, 0, 0, 0, 0, 0}, accg = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int g = w; g < ng; g += W) {
        uint32_t c[4], cg[4]; float dw[2], dwg[2];
        {
            const uint32_t * p = xr + 9 * g;
            const uint32_t L0 = p[0], L1 = p[1], L2 = p[2], L3 = p[5], L4 = p[6];
            c[0] = __builtin_amdgcn_alignbit(L1, L0, 16); c[1] = __builtin_amdgcn_alignbit(L2, L1, 16); c[2] = L3; c[3] = L4;
            const uint32_t mine = h ? (L2 >> 16) : (L0 & 0xFFFFu), oth = __shfl_xor(mine, 16, 32);
            dw[0] = (float) __builtin_bit_cast(_Float16, (uint16_t) (h ? oth : mine)); dw[1] = (float) __builtin_bit_cast(_Float16, (uint16_t) (h ? mine : oth));
        }
        if constexpr (G) {
            const uint32_t * p = xgr + 9 * g;
            const uint32_t E0 = p[0], E1 = p[1], E2 = p[2], E3 = p[5], E4 = p[6];
            cg[0] = __builtin_amdgcn_alignbit(E1, E0, 16); cg[1] = __builtin_amdgcn_alignbit(E2, E1, 16); cg[2] = E3; cg[3] = E4;
            const uint32_t mg = h ? (E2 >> 16) : (E0 & 0xFFFFu), og = __shfl_xor(mg, 16, 32);
            dwg[0] = (float) __builtin_bit_cast(_Float16, (uint16_t) (h ? og : mg)); dwg[1] = (float) __builtin_bit_cast(_Float16, (uint16_t) (h ? mg : og));
        }
#pragma unroll
        for (int hb = 0; hb < 2; ++hb) {
            const int b = 2 * g + hb;
            const uint2 * qb = qa + (int64_t) b * 128 + lane;
            dqw_v8i a1 = {0, 0, 0, 0, 0, 0, 0, 0}, g1 = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
            for (int st = 0; st < 4; ++st) {
                const uint2 q = qb[32 * st];
                const dqw_v2i A = {(int) q.x, (int) q.y};
                const int sh = 4 * (st & 1), ci = 2 * hb + (st >> 1);
                const dqw_v2i B = {(int) ((c[ci] >> sh) & 0x03030303u), (int) ((c[ci] >> (sh + 2)) & 0x03030303u)};
                a1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, A, false, B, a1, false);
                if constexpr (G) {
                    const dqw_v2i Bg = {(int) ((cg[ci] >> sh) & 0x03030303u), (int) ((cg[ci] >> (sh + 2)) & 0x03030303u)};
                    g1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, A, false, Bg, g1, false);
                }
            }
            const float4 * sp = sc4 + (int64_t) b * 8 + 4 * h;
            const float4 s0 = sp[0], s1 = sp[1], s2 = sp[2], s3 = sp[3];
            const float da[8] = {s0.x, s0.z, s1.x, s1.z, s2.x, s2.z, s3.x, s3.z}, dq[8] = {s0.y, s0.w, s1.y, s1.w, s2.y, s2.w, s3.y, s3.w};
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                acc[k] = fmaf(dw[hb], fmaf(da[k], (float) a1[k], -dq[k]), acc[k]);
                if constexpr (G) accg[k] = fmaf(dwg[hb], fmaf(da[k], (float) g1[k], -dq[k]), accg[k]);
            }
        }
    }
    __shared__ float red[W - 1][G ? 16 : 8][32];
    if (w > 0) {
#pragma unroll
        for (int k = 0; k < 8; ++k) { red[w - 1][k][lane] = acc[k]; if constexpr (G) red[w - 1][8 + k][lane] = accg[k]; }
    }
    __syncthreads();
    if (w > 0) return;
#pragma unroll
    for (int ww = 0; ww < W - 1; ++ww)
#pragma unroll
        for (int k = 0; k < 8; ++k) { acc[k] += red[ww][k][lane]; if constexpr (G) accg[k] += red[ww][8 + k][lane]; }
    const int row = row0 + n;
    if constexpr (MX) {   // daily4b lmhead_max: the same writes + per tree row (token) the best key of this block's 16 rows
        uint64_t key[8];
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int t = 8 * h + k;
            const bool ok = row < nrows && t < ncols;
            if (ok) dst[t * sd + row] = acc[k];
            key[k] = ok ? d4b_lm_key(acc[k], row) : 0;
        }
#pragma unroll
        for (int o = 8; o > 0; o >>= 1) {
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                const uint32_t lo = __shfl_xor((uint32_t) key[k], o, 32), hi = __shfl_xor((uint32_t) (key[k] >> 32), o, 32);
                const uint64_t ov = ((uint64_t) hi << 32) | lo;
                key[k] = ov > key[k] ? ov : key[k];
            }
        }
        if (n == 0) {
#pragma unroll
            for (int k = 0; k < 8; ++k) { const int t = 8 * h + k; if (t < ncols) gmax[(size_t) t * gridDim.x + blockIdx.x] = key[k]; }
        }
        return;
    }
    if (row >= nrows) return;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const int t = 8 * h + k;
        if (t < ncols) dst[t * sd + row] = G ? ggml_cuda_op_silu_single(accg[k]) * acc[k] : (bias ? acc[k] + bias[t * sbias + row] : acc[k]);
    }
#else
    GGML_UNUSED_VARS(x, xg, qa, sc4, dst, K, nrows, ncols, sd, bias, sbias, gmax, blk);
#endif // defined(RDNA4)
}
template <bool G, bool MX>
static __global__ void __launch_bounds__(256) dqw_q8_mm(const uint8_t * __restrict__ x, const uint8_t * __restrict__ xg, const uint2 * __restrict__ qa,
        const float4 * __restrict__ sc4, float * __restrict__ dst, const int K, const int nrows, const int ncols, const int64_t sd,
        const float * __restrict__ bias, const int64_t sbias, uint64_t * __restrict__ gmax) {
#if defined(RDNA4)
    dqw_q8_body<G, MX>(x, xg, qa, sc4, dst, K, nrows, ncols, sd, bias, sbias, gmax, blockIdx.x);
#else
    GGML_UNUSED_VARS(x, xg, qa, sc4, dst, K, nrows, ncols, sd, bias, sbias, gmax);
    NO_DEVICE_CODE;
#endif // defined(RDNA4)
}
static void dqw_q8_launch(const void * x, const void * xg, const void * q8, float * d, const int K, const int nrows, const int ncols, const int64_t sd,
                          const float * bias, const int64_t sb, uint64_t * gmax, cudaStream_t stream) {
    const uint2 * qa = (const uint2 *) q8;
    const float4 * sc = (const float4 *) ((const char *) q8 + DQW_Q8_QA_BYTES);
    const dim3 grid((nrows + 15) / 16), block(32, 8);
    if (gmax != nullptr) { dqw_q8_mm<false, true><<<grid, block, 0, stream>>>((const uint8_t *) x, nullptr, qa, sc, d, K, nrows, ncols, sd, nullptr, 0, gmax); return; }
    if (xg != nullptr)   { dqw_q8_mm<true, false><<<grid, block, 0, stream>>>((const uint8_t *) x, (const uint8_t *) xg, qa, sc, d, K, nrows, ncols, sd, nullptr, 0, nullptr); return; }
    dqw_q8_mm<false, false><<<grid, block, 0, stream>>>((const uint8_t *) x, nullptr, qa, sc, d, K, nrows, ncols, sd, bias, sb, nullptr);
}
// daily4b lmhead_max: ggml-cuda.cu arms one matmul (its dst) before computing it; dqw_run then runs dqw_mm_mx into gmax
static thread_local uint64_t * d4b_lm_gmax = nullptr;
static thread_local const ggml_tensor * d4b_lm_dst = nullptr;
static thread_local bool d4b_lm_done = false;
void ggml_cuda_dqw_lm_max_arm(uint64_t * gmax, const ggml_tensor * dst) { d4b_lm_gmax = gmax; d4b_lm_dst = dst; d4b_lm_done = false; }
bool ggml_cuda_dqw_lm_max_take() { const bool d = d4b_lm_done; d4b_lm_gmax = nullptr; d4b_lm_dst = nullptr; d4b_lm_done = false; return d; }
// x = src0 weights (up when fusing), xg = gate weights or nullptr, activations src1, result dst (+ bias: [ncols][nrows] f32, v8)
static void dqw_run(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * gate0, const ggml_tensor * src1, ggml_tensor * dst,
                    const ggml_tensor * bias = nullptr) {
    const int K     = src0->ne[0];
    const int nrows = src0->ne[1];
    const int ncols = src1->ne[1];
    const int64_t sy = src1->nb[1] / sizeof(float);
    const int64_t sd = bias ? nrows : dst->nb[1] / sizeof(float);   // with a bias: dst and bias are contiguous [ncols][nrows] (any view shape)
    cudaStream_t stream = ctx.stream();
    if (src0->type == GGML_TYPE_Q2_0 && (gate0 == nullptr || gate0->type == GGML_TYPE_Q2_0) && dqw_q8_ok(K, ncols)) {   // engine q8act
        const void * q8 = dqw_q8_get(ctx, src1, K, ncols, sy);
        float * d8 = (float *) dst->data;
        const void * xg8 = gate0 ? gate0->data : nullptr;
        if (d4b_lm_gmax != nullptr && dst == d4b_lm_dst && xg8 == nullptr && bias == nullptr) {   // daily4b lmhead_max
            uint64_t * gm = d4b_lm_gmax; d4b_lm_gmax = nullptr; d4b_lm_dst = nullptr; d4b_lm_done = true;
            dqw_q8_launch(src0->data, nullptr, q8, d8, K, nrows, ncols, sd, nullptr, 0, gm, stream);
            return;
        }
        dqw_q8_launch(src0->data, xg8, q8, d8, K, nrows, ncols, sd, (xg8 == nullptr && bias) ? (const float *) bias->data : nullptr,
                      (xg8 == nullptr && bias) ? nrows : 0, nullptr, stream);
        return;
    }
    const dqw_h8 * yfp = dqw_prep_shared(ctx, src1, K, ncols, sy);
    ggml_cuda_pool_alloc<char> yf(ctx.pool());
    if (yfp == nullptr) {
        yf.alloc((size_t) K * 32);
        dqw_prep<<<K / QK_K * 2, 256, 0, stream>>>((const float *) src1->data, (dqw_h8 *) yf.get(), K, ncols, sy);
        yfp = (const dqw_h8 *) yf.get();
    }
    float * d = (float *) dst->data;
    const void * xg = gate0 ? gate0->data : nullptr;
    const float * bp = bias ? (const float *) bias->data : nullptr;
    const int64_t sb = bias ? nrows : 0;
    if (d4b_lm_gmax != nullptr && dst == d4b_lm_dst && xg == nullptr && bias == nullptr && ncols <= 16) {   // daily4b lmhead_max
        uint64_t * gm = d4b_lm_gmax; d4b_lm_gmax = nullptr; d4b_lm_dst = nullptr; d4b_lm_done = true;
        switch (src0->type) {
            case GGML_TYPE_Q4_K: dqw_launch_mx<dqw_q4_K_t, false>(gm, src0->data, nullptr, yfp, d, K, nrows, ncols, sd, nullptr, 0, stream); break;
            case GGML_TYPE_Q8_0: dqw_launch_mx<dqw_q8_0_t, false>(gm, src0->data, nullptr, yfp, d, K, nrows, ncols, sd, nullptr, 0, stream); break;
        case GGML_TYPE_Q5_K: dqw_launch_mx<dqw_q5_K_t, false>(gm, src0->data, nullptr, yfp, d, K, nrows, ncols, sd, nullptr, 0, stream); break;   // engine: 27B heads
        case GGML_TYPE_IQ4_XS: dqw_launch_mx<dqw_iq4_xs_t, false>(gm, src0->data, nullptr, yfp, d, K, nrows, ncols, sd, nullptr, 0, stream); break;
        case GGML_TYPE_Q2_0: dqw_launch_mx<dqw_q2_0_t, false>(gm, src0->data, nullptr, yfp, d, K, nrows, ncols, sd, nullptr, 0, stream); break;
            default:             dqw_launch_mx<dqw_q6_K_t, false>(gm, src0->data, nullptr, yfp, d, K, nrows, ncols, sd, nullptr, 0, stream); break;
        }
        return;
    }
    switch (src0->type) {
        case GGML_TYPE_Q4_K: if (xg) dqw_launch<dqw_q4_K_t, true>(src0->data, xg, yfp, d, K, nrows, ncols, sd, nullptr, 0, stream); else dqw_launch<dqw_q4_K_t, false>(src0->data, nullptr, yfp, d, K, nrows, ncols, sd, bp, sb, stream); break;
        case GGML_TYPE_Q5_K:   if (xg) dqw_launch<dqw_q5_K_t, true>(src0->data, xg, yfp, d, K, nrows, ncols, sd, nullptr, 0, stream); else dqw_launch<dqw_q5_K_t, false>(src0->data, nullptr, yfp, d, K, nrows, ncols, sd, bp, sb, stream); break;
        case GGML_TYPE_IQ4_XS: if (xg) dqw_launch<dqw_iq4_xs_t, true>(src0->data, xg, yfp, d, K, nrows, ncols, sd, nullptr, 0, stream); else dqw_launch<dqw_iq4_xs_t, false>(src0->data, nullptr, yfp, d, K, nrows, ncols, sd, bp, sb, stream); break;
        case GGML_TYPE_Q2_0: if (xg) dqw_launch<dqw_q2_0_t, true>(src0->data, xg, yfp, d, K, nrows, ncols, sd, nullptr, 0, stream); else dqw_launch<dqw_q2_0_t, false>(src0->data, nullptr, yfp, d, K, nrows, ncols, sd, bp, sb, stream); break;
        case GGML_TYPE_Q8_0: if (xg) dqw_launch<dqw_q8_0_t, true>(src0->data, xg, yfp, d, K, nrows, ncols, sd, nullptr, 0, stream); else dqw_launch<dqw_q8_0_t, false>(src0->data, nullptr, yfp, d, K, nrows, ncols, sd, bp, sb, stream); break;
        default:             if (xg) dqw_launch<dqw_q6_K_t, true>(src0->data, xg, yfp, d, K, nrows, ncols, sd, nullptr, 0, stream); else dqw_launch<dqw_q6_K_t, false>(src0->data, nullptr, yfp, d, K, nrows, ncols, sd, bp, sb, stream); break;
    }
}

void ggml_cuda_mul_mat_dq_wmma(
        ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    dqw_run(ctx, src0, nullptr, src1, dst);
}

// ---- daily4b qkv_merge (2026-10-19): dqw_mm's body (no gate, no bias) for block blk of one matrix ----
template <typename T, int W>
static __device__ __forceinline__ void dqw_mm_body(const typename T::block_t * __restrict__ x, const dqw_h8 * __restrict__ yf, float * __restrict__ dst,
                                                   const int K, const int nrows, const int ncols, const int64_t sd, const int blk) {
#if defined(RDNA4)
    const int lane = threadIdx.x, w = threadIdx.y, m = lane & 15, h = lane >> 4;
    const int nb = K / QK_K, row0 = blk * 16;
    dqw_f8 acc = {0, 0, 0, 0, 0, 0, 0, 0}, accg = {0, 0, 0, 0, 0, 0, 0, 0};
    const int r = min(row0 + m, nrows - 1);
    const typename T::block_t * xr = T::row(x, r, K);
    typename T::regs cur;
    if (w < nb) { T::load(cur, xr, w, h); }
    for (int sb = w; sb < nb; sb += W) {
        typename T::regs nxt;
        const bool more = sb + W < nb;
        if (more) { T::load(nxt, xr, sb + W, h); }
        typename T::scl c;
        T::scales(cur, c, h);
        const dqw_h8 * yb = yf + (int64_t) sb * 512 + lane;
#pragma unroll
        for (int s = 0; s < 16; ++s) {
            const dqw_h8 bf = yb[32 * s];
            acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(T::frag(cur, c, s), bf, acc);
        }
        if (more) { cur = nxt; }
    }
    dqw_finish<W, false>(acc, accg, dst, row0, nrows, ncols, sd, nullptr, 0);
#else
    GGML_UNUSED_VARS(x, yf, dst, K, nrows, ncols, sd, blk);
#endif // defined(RDNA4)
}

#define DQW_MAXN 16
struct dqwN_args { const void * x[DQW_MAXN]; float * d[DQW_MAXN]; int n[DQW_MAXN]; int64_t sd[DQW_MAXN]; int start[DQW_MAXN + 1]; int q6[DQW_MAXN]; int cnt; };

// blocks [start[p], start[p + 1]) do matrix p; one weight type T for all
template <typename T, int W>
static __global__ void __launch_bounds__(32 * W) dqw_mmN_t(const dqwN_args a, const dqw_h8 * __restrict__ yf, const int K, const int ncols) {
#if defined(RDNA4)
    const int b = blockIdx.x;
    int p = 0;
    while (p + 1 < a.cnt && b >= a.start[p + 1]) { ++p; }
    if constexpr (std::is_same_v<T, dqw_q2_0_t> && W == 8) {   // engine dqw_cs: the same per-row sums (see dqw_cs_body)
        if (a.q6[0] == 2) {   // marked by the host when GGML_CUDA_DQ_CS=1
            dqw_cs_body<T, false>((const typename T::block_t *) a.x[p], nullptr, yf, a.d[p], K, a.n[p], ncols, a.sd[p], nullptr, 0, b - a.start[p]);
            return;
        }
    }
    dqw_mm_body<T, W>((const typename T::block_t *) a.x[p], yf, a.d[p], K, a.n[p], ncols, a.sd[p], b - a.start[p]);
#else
    GGML_UNUSED_VARS(a, yf, K, ncols);
    NO_DEVICE_CODE;
#endif // defined(RDNA4)
}
// mixed Q4_K / Q6_K: the body for matrix p's type
template <int W>
static __global__ void __launch_bounds__(32 * W) dqw_mmN_mix(const dqwN_args a, const dqw_h8 * __restrict__ yf, const int K, const int ncols) {
#if defined(RDNA4)
    const int b = blockIdx.x;
    int p = 0;
    while (p + 1 < a.cnt && b >= a.start[p + 1]) { ++p; }
    if (a.q6[p]) {
        dqw_mm_body<dqw_q6_K_t, W>((const dqw_q6_K_t::block_t *) a.x[p], yf, a.d[p], K, a.n[p], ncols, a.sd[p], b - a.start[p]);
    } else {
        dqw_mm_body<dqw_q4_K_t, W>((const dqw_q4_K_t::block_t *) a.x[p], yf, a.d[p], K, a.n[p], ncols, a.sd[p], b - a.start[p]);
    }
#else
    GGML_UNUSED_VARS(a, yf, K, ncols);
    NO_DEVICE_CODE;
#endif // defined(RDNA4)
}

// mm[0..n-1] (2 <= n <= 16): MUL_MAT nodes with the same src1 that ggml_cuda_mul_mat would each send to dqw_run without gate / bias
// (the caller checks that); weights Q4_K / Q6_K, K with 10 waves (17a / the helper: 2560). false = not handled, nothing launched.
// engine q8act: the all-Q2_0 group (qkv_q2) on the int8 kernel; blocks [start[p], start[p + 1]) do matrix p
static __global__ void __launch_bounds__(256) dqw_q8_mmN(const dqwN_args a, const uint2 * __restrict__ qa, const float4 * __restrict__ sc4, const int K, const int ncols) {
#if defined(RDNA4)
    const int b = blockIdx.x;
    int p = 0;
    while (p + 1 < a.cnt && b >= a.start[p + 1]) { ++p; }
    dqw_q8_body<false, false>((const uint8_t *) a.x[p], nullptr, qa, sc4, a.d[p], K, a.n[p], ncols, a.sd[p], nullptr, 0, nullptr, b - a.start[p]);
#else
    GGML_UNUSED_VARS(a, qa, sc4, K, ncols);
    NO_DEVICE_CODE;
#endif // defined(RDNA4)
}
bool ggml_cuda_dq_wmma_multi(ggml_backend_cuda_context & ctx, ggml_tensor * const * mm, const int n) {
    if (n < 2 || n > DQW_MAXN) return false;
    const ggml_tensor * src1 = mm[0]->src[1];
    const int K = mm[0]->src[0]->ne[0];
    // engine qkv_q2 (2026-11-26, Bonsai): all-Q2_0 groups with the single-matrix kernel's own wave count (8): dqw_mm_body = dqw_mm's loop
    bool all_q2 = true;
    for (int i = 0; i < n; ++i) { all_q2 = all_q2 && mm[i]->src[0]->type == GGML_TYPE_Q2_0; }
    if (all_q2) {
        if (dq_wmma_pick_w(K / QK_K) != 8) return false;
        for (int i = 0; i < n; ++i) { if (mm[i]->src[1] != src1 || mm[i]->src[0]->ne[0] != K) return false; }
    } else {
    if (dq_wmma_pick_w(K / QK_K) != 10) return false;
    for (int i = 0; i < n; ++i) {
        const ggml_tensor * w = mm[i]->src[0];
        if (mm[i]->src[1] != src1 || w->ne[0] != K || (w->type != GGML_TYPE_Q4_K && w->type != GGML_TYPE_Q6_K)) return false;
    }
    }
    const int ncols = src1->ne[1];
    const int64_t sy = src1->nb[1] / sizeof(float);
    cudaStream_t stream = ctx.stream();
    if (all_q2 && dqw_q8_ok(K, ncols)) {   // engine q8act
        const void * q8 = dqw_q8_get(ctx, src1, K, ncols, sy);
        dqwN_args a8 = {};
        a8.cnt = n;
        for (int i = 0; i < n; ++i) {
            const ggml_tensor * t = mm[i];
            a8.x[i] = t->src[0]->data; a8.d[i] = (float *) t->data; a8.n[i] = (int) t->src[0]->ne[1]; a8.sd[i] = t->nb[1] / sizeof(float);
            a8.start[i + 1] = a8.start[i] + (a8.n[i] + 15) / 16;
        }
        dqw_q8_mmN<<<dim3(a8.start[n]), dim3(32, 8), 0, stream>>>(a8, (const uint2 *) q8, (const float4 *) ((const char *) q8 + DQW_Q8_QA_BYTES), K, ncols);
        return true;
    }
    const dqw_h8 * yfp = dqw_prep_shared(ctx, src1, K, ncols, sy);
    ggml_cuda_pool_alloc<char> yf(ctx.pool());
    if (yfp == nullptr) {
        yf.alloc((size_t) K * 32);
        dqw_prep<<<K / QK_K * 2, 256, 0, stream>>>((const float *) src1->data, (dqw_h8 *) yf.get(), K, ncols, sy);
        yfp = (const dqw_h8 *) yf.get();
    }
    dqwN_args a = {};
    a.cnt = n;
    int n6 = 0;
    for (int i = 0; i < n; ++i) {
        const ggml_tensor * t = mm[i];
        a.x[i] = t->src[0]->data; a.d[i] = (float *) t->data; a.n[i] = (int) t->src[0]->ne[1]; a.sd[i] = t->nb[1] / sizeof(float);
        a.q6[i] = t->src[0]->type == GGML_TYPE_Q6_K ? 1 : 0; n6 += a.q6[i];
        a.start[i + 1] = a.start[i] + (a.n[i] + 15) / 16;
    }
    if (all_q2) {   // engine qkv_q2
        if (dqw_cs_on()) { a.q6[0] = 2; }   // engine dqw_cs (q6 is unused for an all-Q2_0 group)
        dqw_mmN_t<dqw_q2_0_t, 8><<<dim3(a.start[n]), dim3(32, 8), 0, stream>>>(a, yfp, K, ncols);
        return true;
    }
    const dim3 grid(a.start[n]), block(32, 10);
    if (n6 == 0) {
        dqw_mmN_t<dqw_q4_K_t, 10><<<grid, block, 0, stream>>>(a, yfp, K, ncols);
    } else if (n6 == n) {
        dqw_mmN_t<dqw_q6_K_t, 10><<<grid, block, 0, stream>>>(a, yfp, K, ncols);
    } else {
        dqw_mmN_mix<10><<<grid, block, 0, stream>>>(a, yfp, K, ncols);
    }
    return true;
}

// v8: dst = src0 x src1 + bias in one kernel (bias f32, same shape as dst, rows contiguous): the residual add after a matrix
void ggml_cuda_mul_mat_dq_wmma_bias(
        ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * bias, ggml_tensor * dst) {
    dqw_run(ctx, src0, nullptr, src1, dst, bias);
}

static bool dqw_weights_ok(const ggml_tensor * w) {
    return (w->type == GGML_TYPE_Q4_K || w->type == GGML_TYPE_Q6_K || w->type == GGML_TYPE_Q8_0 || w->type == GGML_TYPE_Q2_0 || w->type == GGML_TYPE_Q5_K || w->type == GGML_TYPE_IQ4_XS) && ggml_is_contiguous(w)
        && w->ne[2] == 1 && w->ne[3] == 1 && w->ne[0] % QK_K == 0 && (uintptr_t) w->data % 16 == 0;
}

// gate + up + SwiGLU (silu(gate) * up, not swapped) on the same activations, both 3..16 tokens
bool ggml_cuda_dq_wmma_glu_ok(const ggml_tensor * up, const ggml_tensor * gate, const ggml_tensor * glu) {
    static const bool on = dq_wmma_flag("GGML_CUDA_DQ_WMMA_GLU");
    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    if (!on || !GGML_CUDA_CC_IS_RDNA4(cc) || ggml_cuda_dq_wmma_min() <= 0) return false;
    if (up->op != GGML_OP_MUL_MAT || gate->op != GGML_OP_MUL_MAT || glu->op != GGML_OP_GLU) return false;
    if (ggml_get_glu_op(glu) != GGML_GLU_OP_SWIGLU || ggml_get_op_params_i32(glu, 1) != 0) return false;
    if (glu->src[0] != gate || glu->src[1] != up) return false;
    const ggml_tensor * wu = up->src[0], * wg = gate->src[0], * y = up->src[1];
    if (gate->src[1] != y || wu->type != wg->type || !ggml_are_same_shape(wu, wg) || !dqw_weights_ok(wu) || !dqw_weights_ok(wg)) return false;
    if (y->type != GGML_TYPE_F32 || glu->type != GGML_TYPE_F32 || !ggml_is_contiguous(y) || !ggml_is_contiguous(glu)) return false;
    if (y->ne[2] != 1 || y->ne[3] != 1 || (uintptr_t) y->data % 16 != 0) return false;
    return y->ne[1] >= ggml_cuda_dq_wmma_min() && y->ne[1] <= 16;
}

void ggml_cuda_mul_mat_dq_wmma_glu(
        ggml_backend_cuda_context & ctx, const ggml_tensor * up, const ggml_tensor * gate, ggml_tensor * glu) {
    dqw_run(ctx, up->src[0], gate->src[0], up->src[1], glu);
}

#else   // engine: CUDA stubs (every caller checks GGML_CUDA_CC_IS_RDNA4 first)
void ggml_cuda_dqw_new_graph() {}
void ggml_cuda_dqw_lm_max_arm(uint64_t *, const ggml_tensor *) {}
bool ggml_cuda_dqw_lm_max_take() { return false; }
void ggml_cuda_mul_mat_dq_wmma(ggml_backend_cuda_context &, const ggml_tensor *, const ggml_tensor *, ggml_tensor *) { GGML_ABORT("dq_wmma: RDNA4 only"); }
bool ggml_cuda_dq_wmma_multi(ggml_backend_cuda_context &, ggml_tensor * const *, const int) { return false; }
void ggml_cuda_mul_mat_dq_wmma_bias(ggml_backend_cuda_context &, const ggml_tensor *, const ggml_tensor *, const ggml_tensor *, ggml_tensor *) { GGML_ABORT("dq_wmma: RDNA4 only"); }
bool ggml_cuda_dq_wmma_glu_ok(const ggml_tensor *, const ggml_tensor *, const ggml_tensor *) { return false; }
void ggml_cuda_mul_mat_dq_wmma_glu(ggml_backend_cuda_context &, const ggml_tensor *, const ggml_tensor *, ggml_tensor *) { GGML_ABORT("dq_wmma: RDNA4 only"); }
#endif // defined(GGML_USE_HIP)

// ---- daily4b gdn_fuse (2026-10-13): recurrent-layer gates of one token in one launch, bit-identical to the separate ops ----
// blocks 0..nrows-1: gate[r] = softplus(W_a[r] . y + dt[r]) * A[r]; blocks nrows..2*nrows-1: beta[r] = sigmoid(W_b[r] . y).
// The dot product is the body of mul_mat_vec_dq_q4_K<warp_size, 1> (same thread layout and order of sums).
template <int warp_size>
static __global__ void dq_gdn_gates_q4_K(const void * __restrict__ va, const void * __restrict__ vb, const float * __restrict__ y,
        const float * __restrict__ dt, const float * __restrict__ A, float * __restrict__ gate, float * __restrict__ beta,
        const int ncols_x, const int nrows_x) {
    const bool is_beta   = (int) blockIdx.x >= nrows_x;
    const int  first_row = is_beta ? blockIdx.x - nrows_x : blockIdx.x;
    const int  nblocks   = ncols_x / QK_K;
    const int  it_size   = warp_size / 16;

    const dq_geom_q4_K g = dq_setup_q4_K(threadIdx.x);
    const block_q4_K * x = (const block_q4_K *) (is_beta ? vb : va);

    float sumf = 0.0f;
    for (int i = g.ix; i < nblocks; i += it_size) {
        const float * yb = y + (int64_t) i * QK_K;
        const float4 by10  = *(const float4 *) (yb + g.y_offset      );
        const float4 by132 = *(const float4 *) (yb + g.y_offset +  32);
        const float4 by20  = *(const float4 *) (yb + g.y_offset + 128);
        const float4 by232 = *(const float4 *) (yb + g.y_offset + 160);

        const float sum10 = by10.x  + by10.y  + by10.z  + by10.w;
        const float sum32 = by132.x + by132.y + by132.z + by132.w;
        const float sum20 = by20.x  + by20.y  + by20.z  + by20.w;
        const float sum42 = by232.x + by232.y + by232.z + by232.w;

        const int row = min(first_row, nrows_x - 1);
        const block_q4_K * b = &x[(int64_t) row * nblocks + i];
        sumf += dq_dot_q4_K(b, g.q_offset, g.v_im, by10, by132, by20, by232, sum10, sum32, sum20, sum42);
    }

    const float total = warp_reduce_sum<warp_size>(sumf);
    if (threadIdx.x == 0 && first_row < nrows_x) {
        if (is_beta) {
            beta[first_row] = 1.0f / (1.0f + expf(-total));
        } else {
            const float v  = total + dt[first_row];
            const float sp = (v > 20.0f) ? v : logf(1.0f + expf(v));
            gate[first_row] = sp * A[first_row];
        }
    }
}

void ggml_cuda_dq_gdn_gates(ggml_backend_cuda_context & ctx, const ggml_tensor * wa, const ggml_tensor * wb, const ggml_tensor * y,
                            const ggml_tensor * dt, const ggml_tensor * A, ggml_tensor * gate, ggml_tensor * beta) {
    const int ncols_x = wa->ne[0];
    const int nrows   = wa->ne[1];
    const int warp_size = ggml_cuda_info().devices[ctx.device].warp_size;
    const dim3 bn(2 * nrows), bd(warp_size);
    if (warp_size == 64) dq_gdn_gates_q4_K<64><<<bn, bd, 0, ctx.stream()>>>(wa->data, wb->data, (const float *) y->data, (const float *) dt->data,
                                                                         (const float *) A->data, (float *) gate->data, (float *) beta->data, ncols_x, nrows);
    else                 dq_gdn_gates_q4_K<32><<<bn, bd, 0, ctx.stream()>>>(wa->data, wb->data, (const float *) y->data, (const float *) dt->data,
                                                                         (const float *) A->data, (float *) gate->data, (float *) beta->data, ncols_x, nrows);
}

// ---- conv step of one token in one launch (B): replaces CONCAT(state, x) -> CPY(new state) -> SSM_CONV -> SILU ----
// per channel c: x = [s0, s1, s2, x_new]; out[c] = silu(sum_j x[j] * w[c][j]) (same order and formulas as ssm_conv_f32 with
// n_t = 1 and no bias); new state = [s1, s2, x_new] (what the CPY of the concat's last 3 columns writes)
static __global__ void gdn_conv_step(const float * __restrict__ st, const float * __restrict__ xn, const int64_t xn_stride,
        const float * __restrict__ w, float * __restrict__ out, float * __restrict__ st_new, const int nch) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= nch) return;
    float x[4];
    x[0] = st[3 * c + 0]; x[1] = st[3 * c + 1]; x[2] = st[3 * c + 2]; x[3] = xn[c * xn_stride];
    float wv[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) wv[j] = w[4 * c + j];
    float sumf = 0.0f;
#pragma unroll
    for (int j = 0; j < 4; ++j) sumf += x[j] * wv[j];
    sumf += 0.0f;
    out[c] = ggml_cuda_op_silu_single(sumf);
    st_new[3 * c + 0] = x[1]; st_new[3 * c + 1] = x[2]; st_new[3 * c + 2] = x[3];
}

void ggml_cuda_gdn_conv_step(ggml_backend_cuda_context & ctx, const ggml_tensor * st, const ggml_tensor * xn, const ggml_tensor * w,
                             ggml_tensor * out, ggml_tensor * st_new) {
    const int nch = w->ne[1];
    gdn_conv_step<<<(nch + 127) / 128, 128, 0, ctx.stream()>>>((const float *) st->data, (const float *) xn->data, xn->nb[1] / sizeof(float),
                                                              (const float *) w->data, (float *) out->data, (float *) st_new->data, nch);
}

#if defined(GGML_USE_HIP)   // engine: matrix-unit gates (RDNA4)
// ---- gates for 3..16 tokens (A2, 2026-10-14): the matrix-unit kernel of the separate path (dqw_mm<T, W, false>, same W and order of
// sums) for both 32-row matrices in one launch (tiles 0..ta-1 alpha, ta.. beta), the gate formulas applied at the write ----
template <typename T, int W>
static __global__ void __launch_bounds__(32 * W) dqw_gates(const typename T::block_t * __restrict__ xa, const typename T::block_t * __restrict__ xb,
        const dqw_h8 * __restrict__ yf, const float * __restrict__ dt, const float * __restrict__ A, float * __restrict__ gate, float * __restrict__ beta,
        const int K, const int nrows, const int ncols, const int64_t sdg, const int64_t sdb) {
#if defined(RDNA4)
    const int ta = (nrows + 15) / 16;
    const bool is_b = (int) blockIdx.x >= ta;
    const int lane = threadIdx.x, w = threadIdx.y, m = lane & 15, h = lane >> 4;
    const int nb = K / QK_K, row0 = (is_b ? blockIdx.x - ta : blockIdx.x) * 16;
    dqw_f8 acc = {0, 0, 0, 0, 0, 0, 0, 0};
    const int r = min(row0 + m, nrows - 1);
    const typename T::block_t * xr = T::row(is_b ? xb : xa, r, K);
    typename T::regs cur;
    if (w < nb) T::load(cur, xr, w, h);
    for (int sb = w; sb < nb; sb += W) {
        typename T::regs nxt;
        const bool more = sb + W < nb;
        if (more) T::load(nxt, xr, sb + W, h);
        typename T::scl c;
        T::scales(cur, c, h);
        const dqw_h8 * yb = yf + (int64_t) sb * 512 + lane;
#pragma unroll
        for (int s = 0; s < 16; ++s) {
            const dqw_h8 bf = yb[32 * s];
            acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(T::frag(cur, c, s, h), bf, acc);
        }
        if (more) cur = nxt;
    }
    // the LDS sum of dqw_finish<W, false>, then: beta = sigmoid(v); gate = softplus(v + dt) * A (unary.cu formulas)
    const int n = lane & 15;
    if constexpr (W > 1) {
        __shared__ float red[W - 1][8][32];
        if (w > 0) {
#pragma unroll
            for (int e = 0; e < 8; ++e) red[w - 1][e][lane] = acc[e];
        }
        __syncthreads();
        if (w > 0) return;
#pragma unroll
        for (int ww = 0; ww < W - 1; ++ww)
#pragma unroll
            for (int e = 0; e < 8; ++e) acc[e] += red[ww][e][lane];
    }
    if (n >= ncols) return;
#pragma unroll
    for (int e = 0; e < 8; ++e) {
        const int row = row0 + 8 * h + e;
        if (row >= nrows) continue;
        if (is_b) {
            beta[n * sdb + row] = 1.0f / (1.0f + expf(-acc[e]));
        } else {
            const float v  = acc[e] + dt[row];
            const float sp = (v > 20.0f) ? v : logf(1.0f + expf(v));
            gate[n * sdg + row] = sp * A[row];
        }
    }
#else
    GGML_UNUSED_VARS(xa, xb, yf, dt, A, gate, beta, K, nrows, ncols, sdg, sdb);
    NO_DEVICE_CODE;
#endif // defined(RDNA4)
}

void ggml_cuda_dq_gdn_gates_wmma(ggml_backend_cuda_context & ctx, const ggml_tensor * wa, const ggml_tensor * wb, const ggml_tensor * y,
                                 const ggml_tensor * dt, const ggml_tensor * A, ggml_tensor * gate, ggml_tensor * beta) {
    const int K = wa->ne[0], nrows = wa->ne[1], ncols = y->ne[1];
    const int64_t sy = y->nb[1] / sizeof(float);
    cudaStream_t stream = ctx.stream();
    // 2026-10-14: the shared conversion of patch_dq_mc.py v9 (qkv's matrix converted the same input just before)
    const dqw_h8 * yfs = dqw_prep_shared(ctx, y, K, ncols, sy);
    ggml_cuda_pool_alloc<char> yf(ctx.pool());
    if (yfs == nullptr) {
        yf.alloc((size_t) K * 32);
        dqw_prep<<<K / QK_K * 2, 256, 0, stream>>>((const float *) y->data, (dqw_h8 *) yf.get(), K, ncols, sy);
        yfs = (const dqw_h8 *) yf.get();
    }
    const dim3 grid(2 * ((nrows + 15) / 16));
    const int64_t sdg = nrows, sdb = nrows;
    const block_q4_K * xa = (const block_q4_K *) wa->data, * xb = (const block_q4_K *) wb->data;
#define DQG_ONE(WW) dqw_gates<dqw_q4_K_t, WW><<<grid, dim3(32, WW), 0, stream>>>(xa, xb, yfs, (const float *) dt->data, \
        (const float *) A->data, (float *) gate->data, (float *) beta->data, K, nrows, ncols, sdg, sdb)
    switch (dq_wmma_pick_w(K / QK_K)) {
        case 4:  DQG_ONE(4);  break;
        case 10: DQG_ONE(10); break;
        case 16: DQG_ONE(16); break;
        default: DQG_ONE(8);  break;
    }
#undef DQG_ONE
}

#else   // engine: CUDA stub
void ggml_cuda_dq_gdn_gates_wmma(ggml_backend_cuda_context &, const ggml_tensor *, const ggml_tensor *, const ggml_tensor *, const ggml_tensor *,
                                 const ggml_tensor *, ggml_tensor *, ggml_tensor *) { GGML_ABORT("dq_gdn_gates_wmma: RDNA4 only"); }
#endif // defined(GGML_USE_HIP)

bool ggml_cuda_dq_gdn_rows_ok() {
    return dq_num_rows() == 1;   // the separate path uses mul_mat_vec_dq_q4_K<.., 1> only with the default rows-per-block
}

// ---- daily4b small_fuse (2026-10-14) ----
// M1 (one token): matrix x token + the residual add after it. The body of mul_mat_vec_dq_q4_K / _q6_K<warp_size, 1> (same thread
// layout and order of sums), then dst = total + residual (the same single f32 add as the ADD node).
template <int warp_size>
static __global__ void sf_mmv_bias_q4_K(const void * __restrict__ vx, const float * __restrict__ y, const float * res,
        float * dst, const int ncols_x, const int nrows_x) {
    const int first_row = blockIdx.x;
    const int nblocks   = ncols_x / QK_K;
    const int it_size   = warp_size / 16;

    const dq_geom_q4_K g = dq_setup_q4_K(threadIdx.x);
    const block_q4_K * x = (const block_q4_K *) vx;

    float sumf = 0.0f;
    for (int i = g.ix; i < nblocks; i += it_size) {
        const float * yb = y + (int64_t) i * QK_K;
        const float4 by10  = *(const float4 *) (yb + g.y_offset      );
        const float4 by132 = *(const float4 *) (yb + g.y_offset +  32);
        const float4 by20  = *(const float4 *) (yb + g.y_offset + 128);
        const float4 by232 = *(const float4 *) (yb + g.y_offset + 160);

        const float sum10 = by10.x  + by10.y  + by10.z  + by10.w;
        const float sum32 = by132.x + by132.y + by132.z + by132.w;
        const float sum20 = by20.x  + by20.y  + by20.z  + by20.w;
        const float sum42 = by232.x + by232.y + by232.z + by232.w;

        const int row = min(first_row, nrows_x - 1);
        const block_q4_K * b = &x[(int64_t) row * nblocks + i];
        sumf += dq_dot_q4_K(b, g.q_offset, g.v_im, by10, by132, by20, by232, sum10, sum32, sum20, sum42);
    }

    const float total = warp_reduce_sum<warp_size>(sumf);
    if (threadIdx.x == 0 && first_row < nrows_x) dst[first_row] = total + res[first_row];
}

template <int warp_size>
static __global__ void sf_mmv_bias_q6_K(const void * __restrict__ vx, const float * __restrict__ y, const float * res,
        float * dst, const int ncols_x, const int nrows_x) {
    const int first_row = blockIdx.x;
    const int nblocks   = ncols_x / QK_K;
    const int it_size   = warp_size / 16;

    const dq_geom_q6_K g = dq_setup_q6_K(threadIdx.x);
    const block_q6_K * x = (const block_q6_K *) vx;

    float sumf = 0.0f;
    for (int i = g.ix; i < nblocks; i += it_size) {
        const float * yb = y + (int64_t) i * QK_K;
        const float4 by0  = *(const float4 *) (yb + g.y_offset      );
        const float4 by32 = *(const float4 *) (yb + g.y_offset +  32);
        const float4 by64 = *(const float4 *) (yb + g.y_offset +  64);
        const float4 by96 = *(const float4 *) (yb + g.y_offset +  96);

        const int row = min(first_row, nrows_x - 1);
        const block_q6_K * b = &x[(int64_t) row * nblocks + i];
        sumf += dq_dot_q6_K(b, g.ql_offset, g.qh_offset, g.s_offset, by0, by32, by64, by96);
    }

    const float total = warp_reduce_sum<warp_size>(sumf);
    if (threadIdx.x == 0 && first_row < nrows_x) dst[first_row] = total + res[first_row];
}

void ggml_cuda_sf_mmv_bias(ggml_backend_cuda_context & ctx, const ggml_tensor * w, const ggml_tensor * y, const ggml_tensor * res, ggml_tensor * dst) {
    const int ncols_x = w->ne[0], nrows = w->ne[1];
    const int warp_size = ggml_cuda_info().devices[ctx.device].warp_size;
    cudaStream_t stream = ctx.stream();
    const dim3 bn(nrows), bd(warp_size);
    const float * yd = (const float *) y->data, * rd = (const float *) res->data;
    float * dd = (float *) dst->data;
    if (w->type == GGML_TYPE_Q4_K) {
        if (warp_size == 64) sf_mmv_bias_q4_K<64><<<bn, bd, 0, stream>>>(w->data, yd, rd, dd, ncols_x, nrows);
        else                 sf_mmv_bias_q4_K<32><<<bn, bd, 0, stream>>>(w->data, yd, rd, dd, ncols_x, nrows);
    } else {
        if (warp_size == 64) sf_mmv_bias_q6_K<64><<<bn, bd, 0, stream>>>(w->data, yd, rd, dd, ncols_x, nrows);
        else                 sf_mmv_bias_q6_K<32><<<bn, bd, 0, stream>>>(w->data, yd, rd, dd, ncols_x, nrows);
    }
}

// M3 (one token): gdn_fuse B's conv step (same formulas as ssm_conv_f32 with n_t = 1: x . w from 0, + 0, silu) plus the l2 norm of
// the q/k heads after it (RMS_NORM + SCALE fused as rms_norm_f32<256, false, false, true>: 256 threads per 128-channel head,
// thread t holds channel t, threads 128..255 add 0, same block_reduce; then scale_out * (scale * x)). Block b = channels
// 128b..128b+127; blocks b < nh also write head b of the normed q/k.
static __global__ void __launch_bounds__(256) sf_conv_step_l2(const float * st, const float * xn, const int64_t xn_stride,
        const float * __restrict__ w, float * out, float * st_new, const int nch,
        float * __restrict__ qk, const int nh, const int hd, const float eps, const float scale_out) {
    const int t = threadIdx.x;
    const int c = blockIdx.x * 128 + t;
    float v = 0.0f;
    if (t < 128 && c < nch) {
        float x[4];
        x[0] = st[3 * c + 0]; x[1] = st[3 * c + 1]; x[2] = st[3 * c + 2]; x[3] = xn[c * xn_stride];
        float wv[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) wv[j] = w[4 * c + j];
        float sumf = 0.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) sumf += x[j] * wv[j];
        sumf += 0.0f;
        v = ggml_cuda_op_silu_single(sumf);
        out[c] = v;
        st_new[3 * c + 0] = x[1]; st_new[3 * c + 1] = x[2]; st_new[3 * c + 2] = x[3];
    }
    if ((int) blockIdx.x >= nh) {
        return;
    }
    float tmp = 0.0f;
    if (t < hd) {
        tmp += v * v;
    }
    __shared__ float s_sum[32];
    tmp = block_reduce<block_reduce_method::SUM, 256>(tmp, s_sum);
    const float mean  = tmp / hd;
    const float scale = rsqrtf(mean + eps);
    if (t < hd) {
        qk[blockIdx.x * hd + t] = scale_out * (scale * v);
    }
}

void ggml_cuda_sf_conv_step_l2(ggml_backend_cuda_context & ctx, const ggml_tensor * st, const ggml_tensor * xn, const ggml_tensor * w,
                               ggml_tensor * out, ggml_tensor * st_new, ggml_tensor * qk, const int nh, const float eps, const float scale_out) {
    const int nch = w->ne[1];
    sf_conv_step_l2<<<nch / 128, 256, 0, ctx.stream()>>>((const float *) st->data, (const float *) xn->data, xn->nb[1] / sizeof(float),
        (const float *) w->data, (float *) out->data, (float *) st_new->data, nch, (float *) qk->data, nh, 128, eps, scale_out);
}

// M3 (2..16 tokens): SSM_CONV + SILU (ssm_conv_f32<true, 128, 4>: per channel a ring of 4 inputs, x . w from 0, + 0, silu) and
// the q/k heads' l2 norm (as above, one block reduction per token, alternating LDS slots) in one launch.
static __global__ void __launch_bounds__(256) sf_conv_l2(const float * __restrict__ cx, const int sx, const float * __restrict__ w, const int sw,
        float * __restrict__ out, const int so, const int n_t, float * __restrict__ qk, const int nh, const int hd, const float eps, const float scale_out) {
    const int t = threadIdx.x;
    const int c = blockIdx.x * 128 + t;
    float y[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) y[i] = 0.0f;
    if (t < 128) {
        const float * xb = cx + (int64_t) c * sx;
        float wv[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) wv[j] = w[c * sw + j];
        float x[4];
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            if (i < n_t) {
                if (i == 0) {
#pragma unroll
                    for (int j = 0; j < 4; ++j) x[j] = xb[j];
                } else {
                    x[(i - 1) % 4] = xb[i + 3];
                }
                float sumf = 0.0f;
#pragma unroll
                for (int j = 0; j < 4; ++j) sumf += x[(i + j) % 4] * wv[j];
                sumf += 0.0f;
                y[i] = ggml_cuda_op_silu_single(sumf);
                out[(int64_t) i * so + c] = y[i];
            }
        }
    }
    if ((int) blockIdx.x >= nh) {
        return;
    }
    __shared__ float s_sum[2][32];
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        if (i < n_t) {
            float tmp = 0.0f;
            if (t < hd) {
                tmp += y[i] * y[i];
            }
            tmp = block_reduce<block_reduce_method::SUM, 256>(tmp, s_sum[i & 1]);
            const float mean  = tmp / hd;
            const float scale = rsqrtf(mean + eps);
            if (t < hd) {
                qk[((int64_t) i * nh + blockIdx.x) * hd + t] = scale_out * (scale * y[i]);
            }
        }
    }
}

void ggml_cuda_sf_conv_l2(ggml_backend_cuda_context & ctx, const ggml_tensor * conv, ggml_tensor * out, ggml_tensor * qk, const int nh,
                          const float eps, const float scale_out) {
    const ggml_tensor * cx = conv->src[0], * w = conv->src[1];
    const int nch = cx->ne[1], n_t = out->ne[1];
    sf_conv_l2<<<nch / 128, 256, 0, ctx.stream()>>>((const float *) cx->data, cx->nb[1] / sizeof(float), (const float *) w->data,
        w->nb[1] / sizeof(float), (float *) out->data, out->nb[1] / sizeof(float), n_t, (float *) qk->data, nh, 128, eps, scale_out);
}

// ---- daily4b norm_prep (2026-10-14): a norm kernel fills the shared conversion itself (patch_norm_prep.py). Returns the
// buffer, now marked as holding src1's conversion (the caller fills it right away on the same queue); nullptr = sharing off.
#if defined(GGML_USE_HIP)
void * ggml_cuda_dqw_share_claim(ggml_backend_cuda_context & ctx, const ggml_tensor * src1, const int K, const int ncols, const int64_t sy) {
    static const bool on = dq_wmma_flag("GGML_CUDA_DQ_WMMA_SHARE");
    if (!on || (size_t) K * 32 > DQW_SHARE_BYTES) return nullptr;
    dqw_share_t & s = dqw_share_state(ctx.stream());
    if (s.buf == nullptr) {
        CUDA_CHECK(cudaMalloc(&s.buf, DQW_SHARE_BYTES));
    }
    s.epoch = dqw_epoch; s.t = src1; s.data = src1->data; s.K = K; s.ncols = ncols; s.sy = sy;
    return s.buf;
}
void * ggml_cuda_dqw_q8_claim(ggml_backend_cuda_context & ctx, const ggml_tensor * src1, const int K, const int ncols, const int64_t sy) {   // engine q8act
    if (!dqw_q8_ok(K, ncols)) return nullptr;
    dqw_q8_share_t & s = dqw_q8_state(ctx.stream());
    if (s.buf == nullptr) {
        CUDA_CHECK(cudaMalloc(&s.buf, DQW_Q8_BYTES));
    }
    s.epoch = dqw_epoch; s.t = src1; s.data = src1->data; s.K = K; s.ncols = ncols; s.sy = sy;
    return s.buf;
}
#else   // engine: CUDA - no shared conversion
void * ggml_cuda_dqw_share_claim(ggml_backend_cuda_context &, const ggml_tensor *, const int, const int, const int64_t) { return nullptr; }
int ggml_cuda_q8act_mode() { return 0; }
void * ggml_cuda_dqw_q8_claim(ggml_backend_cuda_context &, const ggml_tensor *, const int, const int, const int64_t) { return nullptr; }
#endif
