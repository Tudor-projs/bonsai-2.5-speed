#include <thread>
#include <chrono>
#include "gated_delta_net.cuh"
#include "ggml-cuda/common.cuh"

// daily4b rs_direct (ggml-cuda.cu): the copy of the state input was not launched - read row ids[seq] of the cache instead.
// (s_ids is read before ggml_cuda_pdl_sync(): fine on HIP, where that sync is empty and launches are serial.)
bool ggml_cuda_rs_direct_take(const ggml_tensor * g, const float ** src, const int32_t ** ids, int64_t * row);

// checkspeed (2026-10-11): GGML_GDN_WARPS = warps (columns) per block, default 4 = original. Only the launch layout
// changes - every thread runs the identical code on the identical data, so the results are the same bit for bit;
// bigger blocks mean far fewer of them (49k tiny blocks per layer at 48 answers). An earlier variant that put several
// columns into one warp was faster but rounded differently (greedy answers split) and was dropped.
template <int S_v, bool KDA, bool keep_rs_t, int NW = 4>
__global__ void __launch_bounds__((ggml_cuda_get_physical_warp_size() < S_v ? ggml_cuda_get_physical_warp_size() : S_v) * NW, 2)
gated_delta_net_cuda(const float * q,
                                     const float * k,
                                     const float * v,
                                     const float * g,
                                     const float * beta,
                                     const float * curr_state, const int32_t * s_ids, const int64_t s_row,
                                     float *       dst,
                                     float *       state,
                                     int64_t       H,
                                     int64_t       n_tokens,
                                     int64_t       n_seqs,
                                     int64_t       sq1,
                                     int64_t       sq2,
                                     int64_t       sq3,
                                     int64_t       sv1,
                                     int64_t       sv2,
                                     int64_t       sv3,
                                     int64_t       sb1,
                                     int64_t       sb2,
                                     int64_t       sb3,
                                     const uint3   neqk1_magic,
                                     const uint3   rq3_magic,
                                     float         scale,
                                     int64_t       state_slot_stride,
                                     int           K) {
    const uint32_t h_idx    = blockIdx.x;
    const uint32_t sequence = blockIdx.y;
    // each warp owns one column, using warp-level primitives to reduce across rows
    const int      lane     = threadIdx.x;
    const int      col      = blockIdx.z * blockDim.y + threadIdx.y;

    const uint32_t iq1 = fastmodulo(h_idx, neqk1_magic);
    const uint32_t iq3 = fastdiv(sequence, rq3_magic);

    float *       attn_data        = dst;

    // input state holds s0 only: [S_v, S_v, H, n_seqs] — seq stride is D = H * S_v * S_v.
    // output state layout (per-slot D * n_seqs) — same per-(seq,head) offset as before.
    const int64_t state_in_offset      = (s_ids != nullptr ? (int64_t) s_ids[sequence] * s_row : sequence * H * S_v * S_v) + h_idx * S_v * S_v;
    const int64_t state_out_offset     = (sequence * H + h_idx) * S_v * S_v;
    state += state_out_offset;
    curr_state += state_in_offset + col * S_v;
    attn_data += (sequence * n_tokens * H + h_idx) * S_v;

    constexpr int warp_size = ggml_cuda_get_physical_warp_size() < S_v ? ggml_cuda_get_physical_warp_size() : S_v;
    static_assert(S_v % warp_size == 0, "S_v must be a multiple of warp_size");
    constexpr int rows_per_lane = (S_v + warp_size - 1) / warp_size;
    float         s_shard[rows_per_lane];
    // state is stored transposed: M[col][i] = S[i][col], row col is contiguous

    ggml_cuda_pdl_sync();
#pragma unroll
    for (int r = 0; r < rows_per_lane; r++) {
        const int i = r * warp_size + lane;
        s_shard[r]  = curr_state[i];
    }

    for (int t = 0; t < n_tokens; t++) {
        const float * q_t = q + iq3 * sq3 + t * sq2 + iq1 * sq1;
        const float * k_t = k + iq3 * sq3 + t * sq2 + iq1 * sq1;
        const float * v_t = v + sequence * sv3 + t * sv2 + h_idx * sv1;

        const int64_t gb_offset = sequence * sb3 + t * sb2 + h_idx * sb1;
        const float * beta_t = beta + gb_offset;
        const float * g_t    = g    + gb_offset * (KDA ? S_v : 1);

        const float beta_val = *beta_t;

        // Cache k and q in registers
        float k_reg[rows_per_lane];
        float q_reg[rows_per_lane];
#pragma unroll
        for (int r = 0; r < rows_per_lane; r++) {
            const int i = r * warp_size + lane;
            k_reg[r] = k_t[i];
            q_reg[r] = q_t[i];
        }

        if constexpr (!KDA) {
            const float g_val = expf(*g_t);

            // kv[col] = (S^T @ k)[col] = sum_i S[i][col] * k[i]
            float kv_shard = 0.0f;
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                kv_shard += s_shard[r] * k_reg[r];
            }
            float kv_col = warp_reduce_sum<warp_size>(kv_shard);

            // delta[col] = (v[col] - g * kv[col]) * beta
            float delta_col = (v_t[col] - g_val * kv_col) * beta_val;

            // fused: S[i][col] = g * S[i][col] + k[i] * delta[col]
            // attn[col] = (S^T @ q)[col] = sum_i S[i][col] * q[i]
            float attn_partial = 0.0f;
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                s_shard[r]  = g_val * s_shard[r] + k_reg[r] * delta_col;
                attn_partial += s_shard[r] * q_reg[r];
            }

            float attn_col = warp_reduce_sum<warp_size>(attn_partial);

            if (lane == 0) {
                attn_data[col] = attn_col * scale;
            }
        } else {
            // kv[col] = sum_i g[i] * S[i][col] * k[i]
            float kv_shard = 0.0f;
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                const int i = r * warp_size + lane;
                kv_shard += expf(g_t[i]) * s_shard[r] * k_reg[r];
            }

            float kv_col = warp_reduce_sum<warp_size>(kv_shard);

            // delta[col] = (v[col] - kv[col]) * beta
            float delta_col = (v_t[col] - kv_col) * beta_val;

            // fused: S[i][col] = g[i] * S[i][col] + k[i] * delta[col]
            // attn[col] = (S^T @ q)[col] = sum_i S[i][col] * q[i]
            float attn_partial = 0.0f;
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                const int i = r * warp_size + lane;
                s_shard[r]  = expf(g_t[i]) * s_shard[r] + k_reg[r] * delta_col;
                attn_partial += s_shard[r] * q_reg[r];
            }

            float attn_col = warp_reduce_sum<warp_size>(attn_partial);

            if (lane == 0) {
                attn_data[col] = attn_col * scale;
            }
        }

        attn_data += S_v * H;

        if constexpr (keep_rs_t) {
            // snapshot slot mapping: slot 0 = most recent state, slot s = s tokens back.
            // When n_tokens < K only slots 0..n_tokens-1 are written; older slots are caller-owned.
            const int target_slot = (int) n_tokens - 1 - t;
            if (target_slot >= 0 && target_slot < K) {
                float * curr_state = state + target_slot * state_slot_stride;
#pragma unroll
                for (int r = 0; r < rows_per_lane; r++) {
                    const int i = r * warp_size + lane;
                    curr_state[col * S_v + i] = s_shard[r];
                }
            }
        }
    }

    if constexpr (!keep_rs_t) if (K >= 0) {   // daily4b tree: K < 0 = no state out
#pragma unroll
        for (int r = 0; r < rows_per_lane; r++) {
            const int i          = r * warp_size + lane;
            state[col * S_v + i] = s_shard[r];
        }
    }
}

// checkspeed SECOND CONTROL: v4.1 kernel, per-lane sums in reverse order (same precision, different rounding)
template <int S_v, bool KDA, bool keep_rs_t, int NW = 4>
__global__ void __launch_bounds__((ggml_cuda_get_physical_warp_size() < S_v ? ggml_cuda_get_physical_warp_size() : S_v) * NW, 2)
gated_delta_net_v41r_cuda(const float * q,
                                     const float * k,
                                     const float * v,
                                     const float * g,
                                     const float * beta,
                                     const float * curr_state, const int32_t * s_ids, const int64_t s_row,
                                     float *       dst,
                                     float *       state,
                                     int64_t       H,
                                     int64_t       n_tokens,
                                     int64_t       n_seqs,
                                     int64_t       sq1,
                                     int64_t       sq2,
                                     int64_t       sq3,
                                     int64_t       sv1,
                                     int64_t       sv2,
                                     int64_t       sv3,
                                     int64_t       sb1,
                                     int64_t       sb2,
                                     int64_t       sb3,
                                     const uint3   neqk1_magic,
                                     const uint3   rq3_magic,
                                     float         scale,
                                     int64_t       state_slot_stride,
                                     int           K) {
    const uint32_t h_idx    = blockIdx.x;
    const uint32_t sequence = blockIdx.y;
    // each warp owns one column, using warp-level primitives to reduce across rows
    const int      lane     = threadIdx.x;
    const int      col      = blockIdx.z * blockDim.y + threadIdx.y;

    const uint32_t iq1 = fastmodulo(h_idx, neqk1_magic);
    const uint32_t iq3 = fastdiv(sequence, rq3_magic);

    float *       attn_data        = dst;

    // input state holds s0 only: [S_v, S_v, H, n_seqs] — seq stride is D = H * S_v * S_v.
    // output state layout (per-slot D * n_seqs) — same per-(seq,head) offset as before.
    const int64_t state_in_offset      = (s_ids != nullptr ? (int64_t) s_ids[sequence] * s_row : sequence * H * S_v * S_v) + h_idx * S_v * S_v;
    const int64_t state_out_offset     = (sequence * H + h_idx) * S_v * S_v;
    state += state_out_offset;
    curr_state += state_in_offset + col * S_v;
    attn_data += (sequence * n_tokens * H + h_idx) * S_v;

    constexpr int warp_size = ggml_cuda_get_physical_warp_size() < S_v ? ggml_cuda_get_physical_warp_size() : S_v;
    static_assert(S_v % warp_size == 0, "S_v must be a multiple of warp_size");
    constexpr int rows_per_lane = (S_v + warp_size - 1) / warp_size;
    float         s_shard[rows_per_lane];
    // state is stored transposed: M[col][i] = S[i][col], row col is contiguous

    ggml_cuda_pdl_sync();
#pragma unroll
    for (int r = 0; r < rows_per_lane; r++) {
        const int i = r * warp_size + lane;
        s_shard[r]  = curr_state[i];
    }

    for (int t = 0; t < n_tokens; t++) {
        const float * q_t = q + iq3 * sq3 + t * sq2 + iq1 * sq1;
        const float * k_t = k + iq3 * sq3 + t * sq2 + iq1 * sq1;
        const float * v_t = v + sequence * sv3 + t * sv2 + h_idx * sv1;

        const int64_t gb_offset = sequence * sb3 + t * sb2 + h_idx * sb1;
        const float * beta_t = beta + gb_offset;
        const float * g_t    = g    + gb_offset * (KDA ? S_v : 1);

        const float beta_val = *beta_t;

        // Cache k and q in registers
        float k_reg[rows_per_lane];
        float q_reg[rows_per_lane];
#pragma unroll
        for (int r = 0; r < rows_per_lane; r++) {
            const int i = r * warp_size + lane;
            k_reg[r] = k_t[i];
            q_reg[r] = q_t[i];
        }

        if constexpr (!KDA) {
            const float g_val = expf(*g_t);

            // kv[col] = (S^T @ k)[col] = sum_i S[i][col] * k[i]
            float kv_shard = 0.0f;
#pragma unroll
            for (int r = rows_per_lane - 1; r >= 0; r--) {
                kv_shard += s_shard[r] * k_reg[r];
            }
            float kv_col = warp_reduce_sum<warp_size>(kv_shard);

            // delta[col] = (v[col] - g * kv[col]) * beta
            float delta_col = (v_t[col] - g_val * kv_col) * beta_val;

            // fused: S[i][col] = g * S[i][col] + k[i] * delta[col]
            // attn[col] = (S^T @ q)[col] = sum_i S[i][col] * q[i]
            float attn_partial = 0.0f;
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                s_shard[r]  = g_val * s_shard[r] + k_reg[r] * delta_col;
            }
#pragma unroll
            for (int r = rows_per_lane - 1; r >= 0; r--) {
                attn_partial += s_shard[r] * q_reg[r];
            }

            float attn_col = warp_reduce_sum<warp_size>(attn_partial);

            if (lane == 0) {
                attn_data[col] = attn_col * scale;
            }
        } else {
            // kv[col] = sum_i g[i] * S[i][col] * k[i]
            float kv_shard = 0.0f;
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                const int i = r * warp_size + lane;
                kv_shard += expf(g_t[i]) * s_shard[r] * k_reg[r];
            }

            float kv_col = warp_reduce_sum<warp_size>(kv_shard);

            // delta[col] = (v[col] - kv[col]) * beta
            float delta_col = (v_t[col] - kv_col) * beta_val;

            // fused: S[i][col] = g[i] * S[i][col] + k[i] * delta[col]
            // attn[col] = (S^T @ q)[col] = sum_i S[i][col] * q[i]
            float attn_partial = 0.0f;
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                const int i = r * warp_size + lane;
                s_shard[r]  = expf(g_t[i]) * s_shard[r] + k_reg[r] * delta_col;
                attn_partial += s_shard[r] * q_reg[r];
            }

            float attn_col = warp_reduce_sum<warp_size>(attn_partial);

            if (lane == 0) {
                attn_data[col] = attn_col * scale;
            }
        }

        attn_data += S_v * H;

        if constexpr (keep_rs_t) {
            // snapshot slot mapping: slot 0 = most recent state, slot s = s tokens back.
            // When n_tokens < K only slots 0..n_tokens-1 are written; older slots are caller-owned.
            const int target_slot = (int) n_tokens - 1 - t;
            if (target_slot >= 0 && target_slot < K) {
                float * curr_state = state + target_slot * state_slot_stride;
#pragma unroll
                for (int r = 0; r < rows_per_lane; r++) {
                    const int i = r * warp_size + lane;
                    curr_state[col * S_v + i] = s_shard[r];
                }
            }
        }
    }

    if constexpr (!keep_rs_t) if (K >= 0) {   // daily4b tree: K < 0 = no state out
#pragma unroll
        for (int r = 0; r < rows_per_lane; r++) {
            const int i          = r * warp_size + lane;
            state[col * S_v + i] = s_shard[r];
        }
    }
}

// checkspeed CONTROL: v4.1 kernel, rows lane*4..lane*4+3 per lane (same precision, different rounding)
template <int S_v, bool KDA, bool keep_rs_t, int NW = 4>
__global__ void __launch_bounds__((ggml_cuda_get_physical_warp_size() < S_v ? ggml_cuda_get_physical_warp_size() : S_v) * NW, 2)
gated_delta_net_v41p_cuda(const float * q,
                                     const float * k,
                                     const float * v,
                                     const float * g,
                                     const float * beta,
                                     const float * curr_state, const int32_t * s_ids, const int64_t s_row,
                                     float *       dst,
                                     float *       state,
                                     int64_t       H,
                                     int64_t       n_tokens,
                                     int64_t       n_seqs,
                                     int64_t       sq1,
                                     int64_t       sq2,
                                     int64_t       sq3,
                                     int64_t       sv1,
                                     int64_t       sv2,
                                     int64_t       sv3,
                                     int64_t       sb1,
                                     int64_t       sb2,
                                     int64_t       sb3,
                                     const uint3   neqk1_magic,
                                     const uint3   rq3_magic,
                                     float         scale,
                                     int64_t       state_slot_stride,
                                     int           K) {
    const uint32_t h_idx    = blockIdx.x;
    const uint32_t sequence = blockIdx.y;
    // each warp owns one column, using warp-level primitives to reduce across rows
    const int      lane     = threadIdx.x;
    const int      col      = blockIdx.z * blockDim.y + threadIdx.y;

    const uint32_t iq1 = fastmodulo(h_idx, neqk1_magic);
    const uint32_t iq3 = fastdiv(sequence, rq3_magic);

    float *       attn_data        = dst;

    // input state holds s0 only: [S_v, S_v, H, n_seqs] — seq stride is D = H * S_v * S_v.
    // output state layout (per-slot D * n_seqs) — same per-(seq,head) offset as before.
    const int64_t state_in_offset      = (s_ids != nullptr ? (int64_t) s_ids[sequence] * s_row : sequence * H * S_v * S_v) + h_idx * S_v * S_v;
    const int64_t state_out_offset     = (sequence * H + h_idx) * S_v * S_v;
    state += state_out_offset;
    curr_state += state_in_offset + col * S_v;
    attn_data += (sequence * n_tokens * H + h_idx) * S_v;

    constexpr int warp_size = ggml_cuda_get_physical_warp_size() < S_v ? ggml_cuda_get_physical_warp_size() : S_v;
    static_assert(S_v % warp_size == 0, "S_v must be a multiple of warp_size");
    constexpr int rows_per_lane = (S_v + warp_size - 1) / warp_size;
    float         s_shard[rows_per_lane];
    // state is stored transposed: M[col][i] = S[i][col], row col is contiguous

    ggml_cuda_pdl_sync();
#pragma unroll
    for (int r = 0; r < rows_per_lane; r++) {
        const int i = lane * rows_per_lane + r;
        s_shard[r]  = curr_state[i];
    }

    for (int t = 0; t < n_tokens; t++) {
        const float * q_t = q + iq3 * sq3 + t * sq2 + iq1 * sq1;
        const float * k_t = k + iq3 * sq3 + t * sq2 + iq1 * sq1;
        const float * v_t = v + sequence * sv3 + t * sv2 + h_idx * sv1;

        const int64_t gb_offset = sequence * sb3 + t * sb2 + h_idx * sb1;
        const float * beta_t = beta + gb_offset;
        const float * g_t    = g    + gb_offset * (KDA ? S_v : 1);

        const float beta_val = *beta_t;

        // Cache k and q in registers
        float k_reg[rows_per_lane];
        float q_reg[rows_per_lane];
#pragma unroll
        for (int r = 0; r < rows_per_lane; r++) {
            const int i = lane * rows_per_lane + r;
            k_reg[r] = k_t[i];
            q_reg[r] = q_t[i];
        }

        if constexpr (!KDA) {
            const float g_val = expf(*g_t);

            // kv[col] = (S^T @ k)[col] = sum_i S[i][col] * k[i]
            float kv_shard = 0.0f;
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                kv_shard += s_shard[r] * k_reg[r];
            }
            float kv_col = warp_reduce_sum<warp_size>(kv_shard);

            // delta[col] = (v[col] - g * kv[col]) * beta
            float delta_col = (v_t[col] - g_val * kv_col) * beta_val;

            // fused: S[i][col] = g * S[i][col] + k[i] * delta[col]
            // attn[col] = (S^T @ q)[col] = sum_i S[i][col] * q[i]
            float attn_partial = 0.0f;
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                s_shard[r]  = g_val * s_shard[r] + k_reg[r] * delta_col;
                attn_partial += s_shard[r] * q_reg[r];
            }

            float attn_col = warp_reduce_sum<warp_size>(attn_partial);

            if (lane == 0) {
                attn_data[col] = attn_col * scale;
            }
        } else {
            // kv[col] = sum_i g[i] * S[i][col] * k[i]
            float kv_shard = 0.0f;
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                const int i = lane * rows_per_lane + r;
                kv_shard += expf(g_t[i]) * s_shard[r] * k_reg[r];
            }

            float kv_col = warp_reduce_sum<warp_size>(kv_shard);

            // delta[col] = (v[col] - kv[col]) * beta
            float delta_col = (v_t[col] - kv_col) * beta_val;

            // fused: S[i][col] = g[i] * S[i][col] + k[i] * delta[col]
            // attn[col] = (S^T @ q)[col] = sum_i S[i][col] * q[i]
            float attn_partial = 0.0f;
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                const int i = lane * rows_per_lane + r;
                s_shard[r]  = expf(g_t[i]) * s_shard[r] + k_reg[r] * delta_col;
                attn_partial += s_shard[r] * q_reg[r];
            }

            float attn_col = warp_reduce_sum<warp_size>(attn_partial);

            if (lane == 0) {
                attn_data[col] = attn_col * scale;
            }
        }

        attn_data += S_v * H;

        if constexpr (keep_rs_t) {
            // snapshot slot mapping: slot 0 = most recent state, slot s = s tokens back.
            // When n_tokens < K only slots 0..n_tokens-1 are written; older slots are caller-owned.
            const int target_slot = (int) n_tokens - 1 - t;
            if (target_slot >= 0 && target_slot < K) {
                float * curr_state = state + target_slot * state_slot_stride;
#pragma unroll
                for (int r = 0; r < rows_per_lane; r++) {
                    const int i = lane * rows_per_lane + r;
                    curr_state[col * S_v + i] = s_shard[r];
                }
            }
        }
    }

    if constexpr (!keep_rs_t) if (K >= 0) {   // daily4b tree: K < 0 = no state out
#pragma unroll
        for (int r = 0; r < rows_per_lane; r++) {
            const int i          = lane * rows_per_lane + r;
            state[col * S_v + i] = s_shard[r];
        }
    }
}

// lpc lanes own each state column (lpc_req == 0: the whole warp), each lane holds S_v/lpc rows.
// A warp handles warp_size/lpc columns. Fewer lanes per column means shorter reductions.
template <int S_v, int lpc_req, bool KDA, bool keep_rs_t>
__global__ void __launch_bounds__((ggml_cuda_get_physical_warp_size() < S_v ? ggml_cuda_get_physical_warp_size() : S_v) * 4, 2)
gated_delta_net_lpc_cuda(const float * q,
                                     const float * k,
                                     const float * v,
                                     const float * g,
                                     const float * beta,
                                     const float * curr_state, const int32_t * s_ids, const int64_t s_row,
                                     float *       dst,
                                     float *       state,
                                     int64_t       H,
                                     int64_t       n_tokens,
                                     int64_t       n_seqs,
                                     int64_t       sq1,
                                     int64_t       sq2,
                                     int64_t       sq3,
                                     int64_t       sv1,
                                     int64_t       sv2,
                                     int64_t       sv3,
                                     int64_t       sb1,
                                     int64_t       sb2,
                                     int64_t       sb3,
                                     const uint3   neqk1_magic,
                                     const uint3   rq3_magic,
                                     float         scale,
                                     int64_t       state_slot_stride,
                                     int           K) {
    const uint32_t h_idx    = blockIdx.x;
    const uint32_t sequence = blockIdx.y;
    constexpr int warp_size     = ggml_cuda_get_physical_warp_size() < S_v ? ggml_cuda_get_physical_warp_size() : S_v;
    constexpr int lpc           = lpc_req == 0 ? warp_size : lpc_req; // 0: whole warp per column
    constexpr int cols_per_warp = warp_size / lpc;
    static_assert(warp_size % lpc == 0 && S_v % lpc == 0, "bad lanes per column");
    // groups of lpc lanes own one column, using warp-level primitives to reduce across rows
    const int      lane     = threadIdx.x % lpc;
    const int      col      = (blockIdx.z * blockDim.y + threadIdx.y) * cols_per_warp + threadIdx.x / lpc;

    const uint32_t iq1 = fastmodulo(h_idx, neqk1_magic);
    const uint32_t iq3 = fastdiv(sequence, rq3_magic);

    float *       attn_data        = dst;

    // input state holds s0 only: [S_v, S_v, H, n_seqs] — seq stride is D = H * S_v * S_v.
    // output state layout (per-slot D * n_seqs) — same per-(seq,head) offset as before.
    const int64_t state_in_offset      = (s_ids != nullptr ? (int64_t) s_ids[sequence] * s_row : sequence * H * S_v * S_v) + h_idx * S_v * S_v;
    const int64_t state_out_offset     = (sequence * H + h_idx) * S_v * S_v;
    state += state_out_offset;
    curr_state += state_in_offset + col * S_v;
    attn_data += (sequence * n_tokens * H + h_idx) * S_v;

    constexpr int rows_per_lane = S_v / lpc;
    float         s_shard[rows_per_lane];
    // state is stored transposed: M[col][i] = S[i][col], row col is contiguous

    ggml_cuda_pdl_sync();
#pragma unroll
    for (int r = 0; r < rows_per_lane; r++) {
        const int i = r * lpc + lane;
        s_shard[r]  = curr_state[i];
    }

    for (int t = 0; t < n_tokens; t++) {
        const float * q_t = q + iq3 * sq3 + t * sq2 + iq1 * sq1;
        const float * k_t = k + iq3 * sq3 + t * sq2 + iq1 * sq1;
        const float * v_t = v + sequence * sv3 + t * sv2 + h_idx * sv1;

        const int64_t gb_offset = sequence * sb3 + t * sb2 + h_idx * sb1;
        const float * beta_t = beta + gb_offset;
        const float * g_t    = g    + gb_offset * (KDA ? S_v : 1);

        const float beta_val = *beta_t;

        // Cache k and q in registers
        float k_reg[rows_per_lane];
        float q_reg[rows_per_lane];
#pragma unroll
        for (int r = 0; r < rows_per_lane; r++) {
            const int i = r * lpc + lane;
            k_reg[r] = k_t[i];
            q_reg[r] = q_t[i];
        }

        if constexpr (!KDA) {
            const float g_val = expf(*g_t);

            // kv[col] = (S^T @ k)[col] = sum_i S[i][col] * k[i]
            float kv_shard = 0.0f;
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                kv_shard += s_shard[r] * k_reg[r];
            }
            float kv_col = warp_reduce_sum<lpc>(kv_shard);

            // delta[col] = (v[col] - g * kv[col]) * beta
            float delta_col = (v_t[col] - g_val * kv_col) * beta_val;

            // fused: S[i][col] = g * S[i][col] + k[i] * delta[col]
            // attn[col] = (S^T @ q)[col] = sum_i S[i][col] * q[i]
            float attn_partial = 0.0f;
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                s_shard[r]  = g_val * s_shard[r] + k_reg[r] * delta_col;
                attn_partial += s_shard[r] * q_reg[r];
            }

            float attn_col = warp_reduce_sum<lpc>(attn_partial);

            if (lane == 0) {
                attn_data[col] = attn_col * scale;
            }
        } else {
            // kv[col] = sum_i g[i] * S[i][col] * k[i]
            float kv_shard = 0.0f;
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                const int i = r * lpc + lane;
                kv_shard += expf(g_t[i]) * s_shard[r] * k_reg[r];
            }

            float kv_col = warp_reduce_sum<lpc>(kv_shard);

            // delta[col] = (v[col] - kv[col]) * beta
            float delta_col = (v_t[col] - kv_col) * beta_val;

            // fused: S[i][col] = g[i] * S[i][col] + k[i] * delta[col]
            // attn[col] = (S^T @ q)[col] = sum_i S[i][col] * q[i]
            float attn_partial = 0.0f;
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                const int i = r * lpc + lane;
                s_shard[r]  = expf(g_t[i]) * s_shard[r] + k_reg[r] * delta_col;
                attn_partial += s_shard[r] * q_reg[r];
            }

            float attn_col = warp_reduce_sum<lpc>(attn_partial);

            if (lane == 0) {
                attn_data[col] = attn_col * scale;
            }
        }

        attn_data += S_v * H;

        if constexpr (keep_rs_t) {
            // snapshot slot mapping: slot 0 = most recent state, slot s = s tokens back.
            // When n_tokens < K only slots 0..n_tokens-1 are written; older slots are caller-owned.
            const int target_slot = (int) n_tokens - 1 - t;
            if (target_slot >= 0 && target_slot < K) {
                float * curr_state = state + target_slot * state_slot_stride;
#pragma unroll
                for (int r = 0; r < rows_per_lane; r++) {
                    const int i = r * lpc + lane;
                    curr_state[col * S_v + i] = s_shard[r];
                }
            }
        }
    }

    if constexpr (!keep_rs_t) if (K >= 0) {   // daily4b tree: K < 0 = no state out
#pragma unroll
        for (int r = 0; r < rows_per_lane; r++) {
            const int i          = r * lpc + lane;
            state[col * S_v + i] = s_shard[r];
        }
    }
}



// checkspeed: pairwise sum of n values held by one lane: (x0+x8)+(x4+x12)... - log2(n) roundings deep instead of n-1
template <int n>
static __device__ __forceinline__ float gdn_tree_sum(float * x) {
#pragma unroll
    for (int w = n / 2; w > 0; w >>= 1) {
#pragma unroll
        for (int i = 0; i < w; i++) {
            x[i] = x[i] + x[i + w];
        }
    }
    return x[0];
}

// lpc lanes own each state column (lpc_req == 0: the whole warp), each lane holds S_v/lpc rows.
// A warp handles warp_size/lpc columns. Fewer lanes per column means shorter reductions.
template <int S_v, int lpc_req, bool KDA, bool keep_rs_t>
__global__ void __launch_bounds__((ggml_cuda_get_physical_warp_size() < S_v ? ggml_cuda_get_physical_warp_size() : S_v) * 4, 2)
gated_delta_net_lpct_cuda(const float * q,
                                     const float * k,
                                     const float * v,
                                     const float * g,
                                     const float * beta,
                                     const float * curr_state, const int32_t * s_ids, const int64_t s_row,
                                     float *       dst,
                                     float *       state,
                                     int64_t       H,
                                     int64_t       n_tokens,
                                     int64_t       n_seqs,
                                     int64_t       sq1,
                                     int64_t       sq2,
                                     int64_t       sq3,
                                     int64_t       sv1,
                                     int64_t       sv2,
                                     int64_t       sv3,
                                     int64_t       sb1,
                                     int64_t       sb2,
                                     int64_t       sb3,
                                     const uint3   neqk1_magic,
                                     const uint3   rq3_magic,
                                     float         scale,
                                     int64_t       state_slot_stride,
                                     int           K) {
    const uint32_t h_idx    = blockIdx.x;
    const uint32_t sequence = blockIdx.y;
    constexpr int warp_size     = ggml_cuda_get_physical_warp_size() < S_v ? ggml_cuda_get_physical_warp_size() : S_v;
    constexpr int lpc           = lpc_req == 0 ? warp_size : lpc_req; // 0: whole warp per column
    constexpr int cols_per_warp = warp_size / lpc;
    static_assert(warp_size % lpc == 0 && S_v % lpc == 0, "bad lanes per column");
    // groups of lpc lanes own one column, using warp-level primitives to reduce across rows
    const int      lane     = threadIdx.x % lpc;
    const int      col      = (blockIdx.z * blockDim.y + threadIdx.y) * cols_per_warp + threadIdx.x / lpc;

    const uint32_t iq1 = fastmodulo(h_idx, neqk1_magic);
    const uint32_t iq3 = fastdiv(sequence, rq3_magic);

    float *       attn_data        = dst;

    // input state holds s0 only: [S_v, S_v, H, n_seqs] — seq stride is D = H * S_v * S_v.
    // output state layout (per-slot D * n_seqs) — same per-(seq,head) offset as before.
    const int64_t state_in_offset      = (s_ids != nullptr ? (int64_t) s_ids[sequence] * s_row : sequence * H * S_v * S_v) + h_idx * S_v * S_v;
    const int64_t state_out_offset     = (sequence * H + h_idx) * S_v * S_v;
    state += state_out_offset;
    curr_state += state_in_offset + col * S_v;
    attn_data += (sequence * n_tokens * H + h_idx) * S_v;

    constexpr int rows_per_lane = S_v / lpc;
    float         s_shard[rows_per_lane];
    // state is stored transposed: M[col][i] = S[i][col], row col is contiguous

    ggml_cuda_pdl_sync();
#pragma unroll
    for (int r = 0; r < rows_per_lane; r++) {
        const int i = r * lpc + lane;
        s_shard[r]  = curr_state[i];
    }

    for (int t = 0; t < n_tokens; t++) {
        const float * q_t = q + iq3 * sq3 + t * sq2 + iq1 * sq1;
        const float * k_t = k + iq3 * sq3 + t * sq2 + iq1 * sq1;
        const float * v_t = v + sequence * sv3 + t * sv2 + h_idx * sv1;

        const int64_t gb_offset = sequence * sb3 + t * sb2 + h_idx * sb1;
        const float * beta_t = beta + gb_offset;
        const float * g_t    = g    + gb_offset * (KDA ? S_v : 1);

        const float beta_val = *beta_t;

        // Cache k and q in registers
        float k_reg[rows_per_lane];
        float q_reg[rows_per_lane];
#pragma unroll
        for (int r = 0; r < rows_per_lane; r++) {
            const int i = r * lpc + lane;
            k_reg[r] = k_t[i];
            q_reg[r] = q_t[i];
        }

        if constexpr (!KDA) {
            const float g_val = expf(*g_t);

            // kv[col] = (S^T @ k)[col] = sum_i S[i][col] * k[i]
            float prod[rows_per_lane];
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                prod[r] = s_shard[r] * k_reg[r];
            }
            float kv_col = warp_reduce_sum<lpc>(gdn_tree_sum<rows_per_lane>(prod));

            // delta[col] = (v[col] - g * kv[col]) * beta
            float delta_col = (v_t[col] - g_val * kv_col) * beta_val;

            // fused: S[i][col] = g * S[i][col] + k[i] * delta[col]
            // attn[col] = (S^T @ q)[col] = sum_i S[i][col] * q[i]
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                s_shard[r] = g_val * s_shard[r] + k_reg[r] * delta_col;
                prod[r]    = s_shard[r] * q_reg[r];
            }

            float attn_col = warp_reduce_sum<lpc>(gdn_tree_sum<rows_per_lane>(prod));

            if (lane == 0) {
                attn_data[col] = attn_col * scale;
            }
        } else {
            // kv[col] = sum_i g[i] * S[i][col] * k[i]
            float kv_shard = 0.0f;
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                const int i = r * lpc + lane;
                kv_shard += expf(g_t[i]) * s_shard[r] * k_reg[r];
            }

            float kv_col = warp_reduce_sum<lpc>(kv_shard);

            // delta[col] = (v[col] - kv[col]) * beta
            float delta_col = (v_t[col] - kv_col) * beta_val;

            // fused: S[i][col] = g[i] * S[i][col] + k[i] * delta[col]
            // attn[col] = (S^T @ q)[col] = sum_i S[i][col] * q[i]
            float attn_partial = 0.0f;
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                const int i = r * lpc + lane;
                s_shard[r]  = expf(g_t[i]) * s_shard[r] + k_reg[r] * delta_col;
                attn_partial += s_shard[r] * q_reg[r];
            }

            float attn_col = warp_reduce_sum<lpc>(attn_partial);

            if (lane == 0) {
                attn_data[col] = attn_col * scale;
            }
        }

        attn_data += S_v * H;

        if constexpr (keep_rs_t) {
            // snapshot slot mapping: slot 0 = most recent state, slot s = s tokens back.
            // When n_tokens < K only slots 0..n_tokens-1 are written; older slots are caller-owned.
            const int target_slot = (int) n_tokens - 1 - t;
            if (target_slot >= 0 && target_slot < K) {
                float * curr_state = state + target_slot * state_slot_stride;
#pragma unroll
                for (int r = 0; r < rows_per_lane; r++) {
                    const int i = r * lpc + lane;
                    curr_state[col * S_v + i] = s_shard[r];
                }
            }
        }
    }

    if constexpr (!keep_rs_t) if (K >= 0) {   // daily4b tree: K < 0 = no state out
#pragma unroll
        for (int r = 0; r < rows_per_lane; r++) {
            const int i          = r * lpc + lane;
            state[col * S_v + i] = s_shard[r];
        }
    }
}


// checkspeed reference: the v4.1 kernel in 64-bit (state, products, sums, gate). Not for use - only to measure which
// 32-bit kernel is closer to the true result. Inputs and the stored state stay 32-bit, as in every real run.
template <int width>
static __device__ __forceinline__ double gdn_reduce_f64(double x) {
#pragma unroll
    for (int offset = width/2; offset > 0; offset >>= 1) {
        x += __shfl_xor_sync(0xffffffff, x, offset, width);
    }
    return x;
}

template <int S_v, bool keep_rs_t>
__global__ void __launch_bounds__((ggml_cuda_get_physical_warp_size() < S_v ? ggml_cuda_get_physical_warp_size() : S_v) * 4, 2)
gated_delta_net_f64_cuda(const float * q, const float * k, const float * v, const float * g, const float * beta,
                         const float * curr_state, const int32_t * s_ids, const int64_t s_row, float * dst, float * state, int64_t H, int64_t n_tokens, int64_t n_seqs,
                         int64_t sq1, int64_t sq2, int64_t sq3, int64_t sv1, int64_t sv2, int64_t sv3,
                         int64_t sb1, int64_t sb2, int64_t sb3, const uint3 neqk1_magic, const uint3 rq3_magic,
                         float scale_f, int64_t state_slot_stride, int K) {
    GGML_UNUSED(scale_f);
    const uint32_t h_idx    = blockIdx.x;
    const uint32_t sequence = blockIdx.y;
    const int      lane     = threadIdx.x;
    const int      col      = blockIdx.z * blockDim.y + threadIdx.y;
    const uint32_t iq1 = fastmodulo(h_idx, neqk1_magic);
    const uint32_t iq3 = fastdiv(sequence, rq3_magic);
    float * attn_data = dst;
    const int64_t state_in_offset  = (s_ids != nullptr ? (int64_t) s_ids[sequence] * s_row : sequence * H * S_v * S_v) + h_idx * S_v * S_v;
    const int64_t state_out_offset = (sequence * H + h_idx) * S_v * S_v;
    state += state_out_offset;
    curr_state += state_in_offset + col * S_v;
    attn_data += (sequence * n_tokens * H + h_idx) * S_v;
    constexpr int warp_size = ggml_cuda_get_physical_warp_size() < S_v ? ggml_cuda_get_physical_warp_size() : S_v;
    constexpr int rows_per_lane = (S_v + warp_size - 1) / warp_size;
    const double scale = 1.0 / sqrt((double) S_v);
    double s_shard[rows_per_lane];
    ggml_cuda_pdl_sync();
#pragma unroll
    for (int r = 0; r < rows_per_lane; r++) {
        s_shard[r] = curr_state[r * warp_size + lane];
    }
    for (int t = 0; t < n_tokens; t++) {
        const float * q_t = q + iq3 * sq3 + t * sq2 + iq1 * sq1;
        const float * k_t = k + iq3 * sq3 + t * sq2 + iq1 * sq1;
        const float * v_t = v + sequence * sv3 + t * sv2 + h_idx * sv1;
        const int64_t gb_offset = sequence * sb3 + t * sb2 + h_idx * sb1;
        const double beta_val = beta[gb_offset];
        const double g_val    = exp((double) g[gb_offset]);
        double k_reg[rows_per_lane];
        double q_reg[rows_per_lane];
#pragma unroll
        for (int r = 0; r < rows_per_lane; r++) {
            k_reg[r] = k_t[r * warp_size + lane];
            q_reg[r] = q_t[r * warp_size + lane];
        }
        double kv = 0.0;
#pragma unroll
        for (int r = 0; r < rows_per_lane; r++) {
            kv += s_shard[r] * k_reg[r];
        }
        kv = gdn_reduce_f64<warp_size>(kv);
        const double delta = ((double) v_t[col] - g_val * kv) * beta_val;
        double attn = 0.0;
#pragma unroll
        for (int r = 0; r < rows_per_lane; r++) {
            s_shard[r] = g_val * s_shard[r] + k_reg[r] * delta;
            attn += s_shard[r] * q_reg[r];
        }
        attn = gdn_reduce_f64<warp_size>(attn);
        if (lane == 0) {
            attn_data[col] = (float) (attn * scale);
        }
        attn_data += S_v * H;
        if constexpr (keep_rs_t) {
            const int target_slot = (int) n_tokens - 1 - t;
            if (target_slot >= 0 && target_slot < K) {
                float * cs = state + target_slot * state_slot_stride;
#pragma unroll
                for (int r = 0; r < rows_per_lane; r++) {
                    cs[col * S_v + r * warp_size + lane] = (float) s_shard[r];
                }
            }
        }
    }
    if constexpr (!keep_rs_t) if (K >= 0) {   // daily4b tree: K < 0 = no state out
#pragma unroll
        for (int r = 0; r < rows_per_lane; r++) {
            state[col * S_v + r * warp_size + lane] = (float) s_shard[r];
        }
    }
}

// checkspeed: GGML_GDN_MODE = (unset) lpct when reading a prompt, v4.1 kernel for one-token steps |
//             v41 = v4.1 kernel everywhere | lpc = v5's kernel | lpct = pairwise kernel | f64 = 64-bit reference
// lpct: v5's layout (+10% prompt reading) with pairwise sums; measured vs 64-bit on real data it is as precise
// as v4.1 (relative error within 1%), v5's sequential sums slightly less so.
static int gdn_mode() {
    static const int m = [] {
        const char * e = getenv("GGML_GDN_MODE");
        if (e == nullptr) { return 0; }
        if (strcmp(e, "lpc") == 0) { return 1; }
        if (strcmp(e, "f64") == 0) { return 2; }
        if (strcmp(e, "lpct") == 0) { return 3; }
        if (strcmp(e, "v41") == 0) { return 4; }
        if (strcmp(e, "v41p") == 0) { return 5; }
        if (strcmp(e, "v41r") == 0) { return 6; }
        return 0;
    }();
    return m;
}

// daily4b tree (2026-10-15): the gated delta net over a tree of tokens in one pass (llama-tree.h). trav = [ord | rst | sav], n_trav
// entries each: visit token ord[j] (< 0: stop), first restoring the state saved at level rst[j] (>= 0), after it saving the state at
// level sav[j] (>= 0). The same lanes per column and the same sums as gated_delta_net_lpct_cuda<S_v, 8> (the kernel of every
// multi-token decode), so a chain-shaped tree gives its exact bits. One warp per block; the saved states sit in shared memory
// ([level][row][thread]). K >= 0: the state after the last token visited is written (the commit).
template <int S_v, int lpc>
__global__ void __launch_bounds__(ggml_cuda_get_physical_warp_size() < S_v ? ggml_cuda_get_physical_warp_size() : S_v, 4)
gated_delta_net_tree_cuda(const float * q, const float * k, const float * v, const float * g, const float * beta,
                          const float * curr_state, const int32_t * s_ids, const int64_t s_row, float * dst, float * state,
                          const int32_t * trav, int n_trav, int64_t H, int64_t sq1, int64_t sq2, int64_t sv1, int64_t sv2,
                          int64_t sb1, int64_t sb2, const uint3 neqk1_magic, float scale, int K) {
    extern __shared__ float gdn_tree_stk[];
    constexpr int warp_size     = ggml_cuda_get_physical_warp_size() < S_v ? ggml_cuda_get_physical_warp_size() : S_v;
    constexpr int cols_per_warp = warp_size / lpc;
    constexpr int rows_per_lane = S_v / lpc;
    static_assert(warp_size % lpc == 0 && S_v % lpc == 0, "bad lanes per column");
    const uint32_t h_idx = blockIdx.x;
    const int      lane  = threadIdx.x % lpc;
    const int      col   = blockIdx.z * cols_per_warp + threadIdx.x / lpc;
    const uint32_t iq1   = fastmodulo(h_idx, neqk1_magic);

    curr_state += (s_ids != nullptr ? (int64_t) s_ids[0] * s_row : 0) + h_idx * S_v * S_v + col * S_v;
    state      += h_idx * S_v * S_v;
    float * attn_base = dst + h_idx * S_v;

    float s_shard[rows_per_lane];
    ggml_cuda_pdl_sync();
#pragma unroll
    for (int r = 0; r < rows_per_lane; r++) {
        s_shard[r] = curr_state[r * lpc + lane];
    }
    // daily4b_bonsai gdn_tree_pf: the next visited token's walk entry and q/k/v/g/beta are loaded while this token is computed
    // (the loop was two dependent global loads per token); the arithmetic and its order are unchanged
    int t = n_trav > 0 ? trav[0] : -1;
    float k_nx[rows_per_lane], q_nx[rows_per_lane], v_nx = 0.0f, b_nx = 0.0f, g_nx = 0.0f;
    if (t >= 0) {
        const float * q_t = q + t * sq2 + iq1 * sq1;
        const float * k_t = k + t * sq2 + iq1 * sq1;
#pragma unroll
        for (int r = 0; r < rows_per_lane; r++) {
            k_nx[r] = k_t[r * lpc + lane];
            q_nx[r] = q_t[r * lpc + lane];
        }
        const int64_t gbo = t * sb2 + h_idx * sb1;
        v_nx = v[t * sv2 + h_idx * sv1 + col]; b_nx = beta[gbo]; g_nx = g[gbo];
    }
    for (int j = 0; j < n_trav; j++) {
        if (t < 0) {
            break;
        }
        const int rl = trav[n_trav + j];
        const int sl = trav[2 * n_trav + j];
        const int tn = j + 1 < n_trav ? trav[j + 1] : -1;
        float k_reg[rows_per_lane];
        float q_reg[rows_per_lane];
#pragma unroll
        for (int r = 0; r < rows_per_lane; r++) {
            k_reg[r] = k_nx[r];
            q_reg[r] = q_nx[r];
        }
        const float v_col = v_nx, beta_val = b_nx, g_raw = g_nx;
        if (tn >= 0) {
            const float * q_n = q + tn * sq2 + iq1 * sq1;
            const float * k_n = k + tn * sq2 + iq1 * sq1;
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                k_nx[r] = k_n[r * lpc + lane];
                q_nx[r] = q_n[r * lpc + lane];
            }
            const int64_t gbo = tn * sb2 + h_idx * sb1;
            v_nx = v[tn * sv2 + h_idx * sv1 + col]; b_nx = beta[gbo]; g_nx = g[gbo];
        }
        if (rl >= 0) {
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                s_shard[r] = gdn_tree_stk[((size_t) rl * rows_per_lane + r) * warp_size + threadIdx.x];
            }
        }
        const float g_val = expf(g_raw);
        float prod[rows_per_lane];
#pragma unroll
        for (int r = 0; r < rows_per_lane; r++) {
            prod[r] = s_shard[r] * k_reg[r];
        }
        const float kv_col    = warp_reduce_sum<lpc>(gdn_tree_sum<rows_per_lane>(prod));
        const float delta_col = (v_col - g_val * kv_col) * beta_val;
#pragma unroll
        for (int r = 0; r < rows_per_lane; r++) {
            s_shard[r] = g_val * s_shard[r] + k_reg[r] * delta_col;
            prod[r]    = s_shard[r] * q_reg[r];
        }
        const float attn_col = warp_reduce_sum<lpc>(gdn_tree_sum<rows_per_lane>(prod));
        if (lane == 0) {
            attn_base[(int64_t) t * S_v * H + col] = attn_col * scale;
        }
        if (sl >= 0) {
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                gdn_tree_stk[((size_t) sl * rows_per_lane + r) * warp_size + threadIdx.x] = s_shard[r];
            }
        }
        t = tn;
    }
    if (K >= 0) {
#pragma unroll
        for (int r = 0; r < rows_per_lane; r++) {
            state[col * S_v + r * lpc + lane] = s_shard[r];
        }
    }
}

template <int S_v, int lpc, int MAXL>   // daily4b gdn_tree_fast: the kernel above, the saved states in registers (MAXL levels)
__global__ void __launch_bounds__(ggml_cuda_get_physical_warp_size() < S_v ? ggml_cuda_get_physical_warp_size() : S_v)
gated_delta_net_tree_reg_cuda(const float * q, const float * k, const float * v, const float * g, const float * beta,
                          const float * curr_state, const int32_t * s_ids, const int64_t s_row, float * dst, float * state,
                          const int32_t * trav, int n_trav, int64_t H, int64_t sq1, int64_t sq2, int64_t sv1, int64_t sv2,
                          int64_t sb1, int64_t sb2, const uint3 neqk1_magic, float scale, int K) {
    float gdn_tree_reg_stk[MAXL][S_v / lpc];   // [level][row of this lane]
    constexpr int warp_size     = ggml_cuda_get_physical_warp_size() < S_v ? ggml_cuda_get_physical_warp_size() : S_v;
    constexpr int cols_per_warp = warp_size / lpc;
    constexpr int rows_per_lane = S_v / lpc;
    static_assert(warp_size % lpc == 0 && S_v % lpc == 0, "bad lanes per column");
    const uint32_t h_idx = blockIdx.x;
    const int      lane  = threadIdx.x % lpc;
    const int      col   = blockIdx.z * cols_per_warp + threadIdx.x / lpc;
    const uint32_t iq1   = fastmodulo(h_idx, neqk1_magic);

    curr_state += (s_ids != nullptr ? (int64_t) s_ids[0] * s_row : 0) + h_idx * S_v * S_v + col * S_v;
    state      += h_idx * S_v * S_v;
    float * attn_base = dst + h_idx * S_v;

    float s_shard[rows_per_lane];
    ggml_cuda_pdl_sync();
#pragma unroll
    for (int r = 0; r < rows_per_lane; r++) {
        s_shard[r] = curr_state[r * lpc + lane];
    }
    for (int j = 0; j < n_trav; j++) {
        const int t = trav[j];
        if (t < 0) {
            break;
        }
        const int rl = trav[n_trav + j];
        if (rl >= 0) {
#pragma unroll
            for (int l = 0; l < MAXL; l++) {
                if (l == rl) {
#pragma unroll
                    for (int r = 0; r < rows_per_lane; r++) {
                        s_shard[r] = gdn_tree_reg_stk[l][r];
                    }
                }
            }
        }
        const float * q_t = q + t * sq2 + iq1 * sq1;
        const float * k_t = k + t * sq2 + iq1 * sq1;
        const float * v_t = v + t * sv2 + h_idx * sv1;
        const int64_t gb_offset = t * sb2 + h_idx * sb1;
        const float beta_val = beta[gb_offset];

        float k_reg[rows_per_lane];
        float q_reg[rows_per_lane];
#pragma unroll
        for (int r = 0; r < rows_per_lane; r++) {
            const int i = r * lpc + lane;
            k_reg[r] = k_t[i];
            q_reg[r] = q_t[i];
        }
        const float g_val = expf(g[gb_offset]);
        float prod[rows_per_lane];
#pragma unroll
        for (int r = 0; r < rows_per_lane; r++) {
            prod[r] = s_shard[r] * k_reg[r];
        }
        const float kv_col    = warp_reduce_sum<lpc>(gdn_tree_sum<rows_per_lane>(prod));
        const float delta_col = (v_t[col] - g_val * kv_col) * beta_val;
#pragma unroll
        for (int r = 0; r < rows_per_lane; r++) {
            s_shard[r] = g_val * s_shard[r] + k_reg[r] * delta_col;
            prod[r]    = s_shard[r] * q_reg[r];
        }
        const float attn_col = warp_reduce_sum<lpc>(gdn_tree_sum<rows_per_lane>(prod));
        if (lane == 0) {
            attn_base[(int64_t) t * S_v * H + col] = attn_col * scale;
        }
        const int sl = trav[2 * n_trav + j];
        if (sl >= 0) {
#pragma unroll
            for (int l = 0; l < MAXL; l++) {
                if (l == sl) {
#pragma unroll
                    for (int r = 0; r < rows_per_lane; r++) {
                        gdn_tree_reg_stk[l][r] = s_shard[r];
                    }
                }
            }
        }
    }
    if (K >= 0) {
#pragma unroll
        for (int r = 0; r < rows_per_lane; r++) {
            state[col * S_v + r * lpc + lane] = s_shard[r];
        }
    }
}

template <int S_v, int lpc, int MAXR>   // daily4b gdn_occ: gated_delta_net_tree_reg_cuda, its saved states in MAXR register slots used as a stack
__global__ void __launch_bounds__(ggml_cuda_get_physical_warp_size() < S_v ? ggml_cuda_get_physical_warp_size() : S_v)
gated_delta_net_tree_stk_cuda(const float * q, const float * k, const float * v, const float * g, const float * beta,
                          const float * curr_state, const int32_t * s_ids, const int64_t s_row, float * dst, float * state,
                          const int32_t * trav, int n_trav, int64_t H, int64_t sq1, int64_t sq2, int64_t sv1, int64_t sv2,
                          int64_t sb1, int64_t sb2, const uint3 neqk1_magic, float scale, int K) {
    float gdn_tree_stk[MAXR][S_v / lpc];   // [slot][row of this lane]
    constexpr int warp_size     = ggml_cuda_get_physical_warp_size() < S_v ? ggml_cuda_get_physical_warp_size() : S_v;
    constexpr int cols_per_warp = warp_size / lpc;
    constexpr int rows_per_lane = S_v / lpc;
    static_assert(warp_size % lpc == 0 && S_v % lpc == 0, "bad lanes per column");
    static_assert(MAXR <= 8, "4 bits per slot in lev");
    const uint32_t h_idx = blockIdx.x;
    const int      lane  = threadIdx.x % lpc;
    const int      col   = blockIdx.z * cols_per_warp + threadIdx.x / lpc;
    const uint32_t iq1   = fastmodulo(h_idx, neqk1_magic);

    curr_state += (s_ids != nullptr ? (int64_t) s_ids[0] * s_row : 0) + h_idx * S_v * S_v + col * S_v;
    state      += h_idx * S_v * S_v;
    float * attn_base = dst + h_idx * S_v;

    float s_shard[rows_per_lane];
    ggml_cuda_pdl_sync();
#pragma unroll
    for (int r = 0; r < rows_per_lane; r++) {
        s_shard[r] = curr_state[r * lpc + lane];
    }
    uint32_t lev = 0;   // the level (tree depth) each occupied slot was saved at, 4 bits per slot
    int      nst = 0;   // occupied slots
    for (int j = 0; j < n_trav; j++) {
        const int t = trav[j];
        if (t < 0) {
            break;
        }
        const int rl = trav[n_trav + j];
        if (rl >= 0) {   // the saves deeper than rl belong to finished subtrees; the top one is level rl
            while (nst > 0 && (int) ((lev >> (4 * (nst - 1))) & 15u) > rl) {
                nst--;
            }
#pragma unroll
            for (int l = 0; l < MAXR; l++) {
                if (l == nst - 1) {
#pragma unroll
                    for (int r = 0; r < rows_per_lane; r++) {
                        s_shard[r] = gdn_tree_stk[l][r];
                    }
                }
            }
        }
        const float * q_t = q + t * sq2 + iq1 * sq1;
        const float * k_t = k + t * sq2 + iq1 * sq1;
        const float * v_t = v + t * sv2 + h_idx * sv1;
        const int64_t gb_offset = t * sb2 + h_idx * sb1;
        const float beta_val = beta[gb_offset];

        float k_reg[rows_per_lane];
        float q_reg[rows_per_lane];
#pragma unroll
        for (int r = 0; r < rows_per_lane; r++) {
            const int i = r * lpc + lane;
            k_reg[r] = k_t[i];
            q_reg[r] = q_t[i];
        }
        const float g_val = expf(g[gb_offset]);
        float prod[rows_per_lane];
#pragma unroll
        for (int r = 0; r < rows_per_lane; r++) {
            prod[r] = s_shard[r] * k_reg[r];
        }
        const float kv_col    = warp_reduce_sum<lpc>(gdn_tree_sum<rows_per_lane>(prod));
        const float delta_col = (v_t[col] - g_val * kv_col) * beta_val;
#pragma unroll
        for (int r = 0; r < rows_per_lane; r++) {
            s_shard[r] = g_val * s_shard[r] + k_reg[r] * delta_col;
            prod[r]    = s_shard[r] * q_reg[r];
        }
        const float attn_col = warp_reduce_sum<lpc>(gdn_tree_sum<rows_per_lane>(prod));
        if (lane == 0) {
            attn_base[(int64_t) t * S_v * H + col] = attn_col * scale;
        }
        const int sl = trav[2 * n_trav + j];
        if (sl >= 0) {   // push (dropping finished saves at sl or deeper first)
            while (nst > 0 && (int) ((lev >> (4 * (nst - 1))) & 15u) >= sl) {
                nst--;
            }
            lev = (lev & ~(15u << (4 * nst))) | ((uint32_t) sl << (4 * nst));
#pragma unroll
            for (int l = 0; l < MAXR; l++) {
                if (l == nst) {
#pragma unroll
                    for (int r = 0; r < rows_per_lane; r++) {
                        gdn_tree_stk[l][r] = s_shard[r];
                    }
                }
            }
            nst++;
        }
    }
    if (K >= 0) {
#pragma unroll
        for (int r = 0; r < rows_per_lane; r++) {
            state[col * S_v + r * lpc + lane] = s_shard[r];
        }
    }
}

template <int S_v, int lpc, int MAXR>   // daily4b gdn16: gated_delta_net_tree_stk_cuda + slots MAXR.. in a per-wave area of card memory
__global__ void __launch_bounds__(ggml_cuda_get_physical_warp_size() < S_v ? ggml_cuda_get_physical_warp_size() : S_v)
gated_delta_net_tree_stks_cuda(const float * q, const float * k, const float * v, const float * g, const float * beta,
                          const float * curr_state, const int32_t * s_ids, const int64_t s_row, float * dst, float * state,
                          const int32_t * trav, int n_trav, int64_t H, int64_t sq1, int64_t sq2, int64_t sv1, int64_t sv2,
                          int64_t sb1, int64_t sb2, const uint3 neqk1_magic, float scale, int K, float * __restrict__ spill) {
    float gdn_tree_stk[MAXR][S_v / lpc];   // [slot][row of this lane]
    constexpr int warp_size     = ggml_cuda_get_physical_warp_size() < S_v ? ggml_cuda_get_physical_warp_size() : S_v;
    constexpr int cols_per_warp = warp_size / lpc;
    constexpr int rows_per_lane = S_v / lpc;
    static_assert(warp_size % lpc == 0 && S_v % lpc == 0, "bad lanes per column");
    static_assert(MAXR <= 8, "4 bits per slot in lev");
    const uint32_t h_idx = blockIdx.x;
    const int      lane  = threadIdx.x % lpc;
    const int      col   = blockIdx.z * cols_per_warp + threadIdx.x / lpc;
    const uint32_t iq1   = fastmodulo(h_idx, neqk1_magic);

    curr_state += (s_ids != nullptr ? (int64_t) s_ids[0] * s_row : 0) + h_idx * S_v * S_v + col * S_v;
    state      += h_idx * S_v * S_v;
    float * attn_base = dst + h_idx * S_v;
    // this wave's spill area: 3 slots x rows_per_lane x warp_size floats (slots MAXR .. MAXR + 2)
    float * spw = spill + ((int64_t) blockIdx.x * gridDim.z + blockIdx.z) * (3 * rows_per_lane * warp_size);

    float s_shard[rows_per_lane];
    ggml_cuda_pdl_sync();
#pragma unroll
    for (int r = 0; r < rows_per_lane; r++) {
        s_shard[r] = curr_state[r * lpc + lane];
    }
    uint32_t lev = 0;   // the level (tree depth) each occupied slot was saved at, 4 bits per slot
    int      nst = 0;   // occupied slots
    for (int j = 0; j < n_trav; j++) {
        const int t = trav[j];
        if (t < 0) {
            break;
        }
        const int rl = trav[n_trav + j];
        if (rl >= 0) {   // the saves deeper than rl belong to finished subtrees; the top one is level rl
            while (nst > 0 && (int) ((lev >> (4 * (nst - 1))) & 15u) > rl) {
                nst--;
            }
#pragma unroll
            for (int l = 0; l < MAXR; l++) {
                if (l == nst - 1) {
#pragma unroll
                    for (int r = 0; r < rows_per_lane; r++) {
                        s_shard[r] = gdn_tree_stk[l][r];
                    }
                }
            }
            if (nst - 1 >= MAXR) {   // daily4b gdn16: a slot beyond the registers
                const float * sp = spw + (nst - 1 - MAXR) * (rows_per_lane * warp_size);
#pragma unroll
                for (int r = 0; r < rows_per_lane; r++) {
                    s_shard[r] = sp[r * warp_size + threadIdx.x];
                }
            }
        }
        const float * q_t = q + t * sq2 + iq1 * sq1;
        const float * k_t = k + t * sq2 + iq1 * sq1;
        const float * v_t = v + t * sv2 + h_idx * sv1;
        const int64_t gb_offset = t * sb2 + h_idx * sb1;
        const float beta_val = beta[gb_offset];

        float k_reg[rows_per_lane];
        float q_reg[rows_per_lane];
#pragma unroll
        for (int r = 0; r < rows_per_lane; r++) {
            const int i = r * lpc + lane;
            k_reg[r] = k_t[i];
            q_reg[r] = q_t[i];
        }
        const float g_val = expf(g[gb_offset]);
        float prod[rows_per_lane];
#pragma unroll
        for (int r = 0; r < rows_per_lane; r++) {
            prod[r] = s_shard[r] * k_reg[r];
        }
        const float kv_col    = warp_reduce_sum<lpc>(gdn_tree_sum<rows_per_lane>(prod));
        const float delta_col = (v_t[col] - g_val * kv_col) * beta_val;
#pragma unroll
        for (int r = 0; r < rows_per_lane; r++) {
            s_shard[r] = g_val * s_shard[r] + k_reg[r] * delta_col;
            prod[r]    = s_shard[r] * q_reg[r];
        }
        const float attn_col = warp_reduce_sum<lpc>(gdn_tree_sum<rows_per_lane>(prod));
        if (lane == 0) {
            attn_base[(int64_t) t * S_v * H + col] = attn_col * scale;
        }
        const int sl = trav[2 * n_trav + j];
        if (sl >= 0) {   // push (dropping finished saves at sl or deeper first)
            while (nst > 0 && (int) ((lev >> (4 * (nst - 1))) & 15u) >= sl) {
                nst--;
            }
            lev = (lev & ~(15u << (4 * nst))) | ((uint32_t) sl << (4 * nst));
#pragma unroll
            for (int l = 0; l < MAXR; l++) {
                if (l == nst) {
#pragma unroll
                    for (int r = 0; r < rows_per_lane; r++) {
                        gdn_tree_stk[l][r] = s_shard[r];
                    }
                }
            }
            if (nst >= MAXR) {   // daily4b gdn16: a slot beyond the registers
                float * sp = spw + (nst - MAXR) * (rows_per_lane * warp_size);
#pragma unroll
                for (int r = 0; r < rows_per_lane; r++) {
                    sp[r * warp_size + threadIdx.x] = s_shard[r];
                }
            }
            nst++;
        }
    }
    if (K >= 0) {
#pragma unroll
        for (int r = 0; r < rows_per_lane; r++) {
            state[col * S_v + r * lpc + lane] = s_shard[r];
        }
    }
}

static __global__ void gdn16_count(unsigned long long * c, const unsigned long long n) { *c += n; }   // daily4b gdn16
static __global__ void gdn_occ_cmp(const uint32_t * __restrict__ a, const uint32_t * __restrict__ b, const int64_t n, unsigned long long * bad) {
    for (int64_t i = blockIdx.x * (int64_t) blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x) {
        if (a[i] != b[i]) {
            atomicAdd(bad, 1ull);
        }
    }
}

template <bool KDA, bool keep_rs_t>
static void launch_gated_delta_net(
        const float * q_d, const float * k_d, const float * v_d,
        const float * g_d, const float * b_d, const float * s_d, const int32_t * s_ids, int64_t s_row,
        float * dst_d, float * state_d,
        int64_t S_v,   int64_t H, int64_t n_tokens, int64_t n_seqs,
        int64_t sq1,   int64_t sq2, int64_t sq3,
        int64_t sv1,   int64_t sv2, int64_t sv3,
        int64_t sb1,   int64_t sb2, int64_t sb3,
        int64_t neqk1, int64_t rq3,
        float scale, int64_t state_slot_stride, int K, cudaStream_t stream) {
    //TODO: Add chunked kernel for even faster pre-fill
    const int warp_size = ggml_cuda_info().devices[ggml_cuda_get_device()].warp_size;
    // 16 warps per block when many answers decode at once (AMD measured 785 -> 382 us at 48, results identical);
    // the original 4 for a single answer. GGML_GDN_WARPS overrides (4 / 8 / 16).
    static const int nw_env = [] { const char * e = getenv("GGML_GDN_WARPS"); const int v = e ? atoi(e) : 0; return (v == 4 || v == 8 || v == 16) ? v : 0; }();
    const int num_warps = (S_v != 128) ? 4 : nw_env ? nw_env : (n_seqs >= 8 ? 16 : 4);
    dim3      grid_dims(H, n_seqs, (S_v + num_warps - 1) / num_warps);
    dim3      block_dims(warp_size <= S_v ? warp_size : S_v, num_warps, 1);

    const uint3 neqk1_magic = init_fastdiv_values(neqk1);
    const uint3 rq3_magic   = init_fastdiv_values(rq3);

    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, stream);
    switch (S_v) {
        case 16:
            ggml_cuda_kernel_launch(gated_delta_net_cuda<16, KDA, keep_rs_t>, launch_params,
                q_d, k_d, v_d, g_d, b_d, s_d, s_ids, s_row, dst_d, state_d, H,
                n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                sb1, sb2, sb3, neqk1_magic, rq3_magic, scale, state_slot_stride, K);
            break;
        case 32:
            ggml_cuda_kernel_launch(gated_delta_net_cuda<32, KDA, keep_rs_t>, launch_params,
                q_d, k_d, v_d, g_d, b_d, s_d, s_ids, s_row, dst_d, state_d, H,
                n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                sb1, sb2, sb3, neqk1_magic, rq3_magic, scale, state_slot_stride, K);
            break;
        case 64: {
            ggml_cuda_kernel_launch(gated_delta_net_cuda<64, KDA, keep_rs_t>, launch_params,
                q_d, k_d, v_d, g_d, b_d, s_d, s_ids, s_row, dst_d, state_d, H,
                n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                sb1, sb2, sb3, neqk1_magic, rq3_magic, scale, state_slot_stride, K);
            break;
        }
        case 128: {
            if (gdn_mode() == 1 || gdn_mode() == 3 || (gdn_mode() == 0 && n_tokens > 1)) {
                const int lpc_cols = 4 * (warp_size / 8);
                const ggml_cuda_kernel_launch_params lp = ggml_cuda_kernel_launch_params(
                    dim3(H, n_seqs, (S_v + lpc_cols - 1) / lpc_cols), dim3(warp_size, 4, 1), 0, stream);
                ggml_cuda_kernel_launch(gdn_mode() != 1 ? gated_delta_net_lpct_cuda<128, 8, KDA, keep_rs_t> : gated_delta_net_lpc_cuda<128, 8, KDA, keep_rs_t>, lp,
                    q_d, k_d, v_d, g_d, b_d, s_d, s_ids, s_row, dst_d, state_d, H,
                    n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                    sb1, sb2, sb3, neqk1_magic, rq3_magic, scale, state_slot_stride, K);
                break;
            }
            if (gdn_mode() == 6) {
                const ggml_cuda_kernel_launch_params lp = ggml_cuda_kernel_launch_params(
                    dim3(H, n_seqs, S_v / 4), dim3(warp_size, 4, 1), 0, stream);
                ggml_cuda_kernel_launch(gated_delta_net_v41r_cuda<128, KDA, keep_rs_t>, lp,
                    q_d, k_d, v_d, g_d, b_d, s_d, s_ids, s_row, dst_d, state_d, H,
                    n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                    sb1, sb2, sb3, neqk1_magic, rq3_magic, scale, state_slot_stride, K);
                break;
            }
            if (gdn_mode() == 5) {
                const ggml_cuda_kernel_launch_params lp = ggml_cuda_kernel_launch_params(
                    dim3(H, n_seqs, S_v / 4), dim3(warp_size, 4, 1), 0, stream);
                ggml_cuda_kernel_launch(gated_delta_net_v41p_cuda<128, KDA, keep_rs_t>, lp,
                    q_d, k_d, v_d, g_d, b_d, s_d, s_ids, s_row, dst_d, state_d, H,
                    n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                    sb1, sb2, sb3, neqk1_magic, rq3_magic, scale, state_slot_stride, K);
                break;
            }
            if (gdn_mode() == 2 && !KDA) {
                const ggml_cuda_kernel_launch_params lp = ggml_cuda_kernel_launch_params(
                    dim3(H, n_seqs, S_v / 4), dim3(warp_size, 4, 1), 0, stream);
                ggml_cuda_kernel_launch(gated_delta_net_f64_cuda<128, keep_rs_t>, lp,
                    q_d, k_d, v_d, g_d, b_d, s_d, s_ids, s_row, dst_d, state_d, H,
                    n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                    sb1, sb2, sb3, neqk1_magic, rq3_magic, scale, state_slot_stride, K);
                break;
            }
            if (num_warps == 16) {
            ggml_cuda_kernel_launch(gated_delta_net_cuda<128, KDA, keep_rs_t, 16>, launch_params,
                q_d, k_d, v_d, g_d, b_d, s_d, s_ids, s_row, dst_d, state_d, H,
                n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                sb1, sb2, sb3, neqk1_magic, rq3_magic, scale, state_slot_stride, K);
            } else if (num_warps == 8) {
            ggml_cuda_kernel_launch(gated_delta_net_cuda<128, KDA, keep_rs_t, 8>, launch_params,
                q_d, k_d, v_d, g_d, b_d, s_d, s_ids, s_row, dst_d, state_d, H,
                n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                sb1, sb2, sb3, neqk1_magic, rq3_magic, scale, state_slot_stride, K);
            } else {
            ggml_cuda_kernel_launch(gated_delta_net_cuda<128, KDA, keep_rs_t>, launch_params,
                q_d, k_d, v_d, g_d, b_d, s_d, s_ids, s_row, dst_d, state_d, H,
                n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                sb1, sb2, sb3, neqk1_magic, rq3_magic, scale, state_slot_stride, K);
            }
            break;
        }
        default:
            GGML_ABORT("fatal error");
            break;
    }
}


// checkspeed error meter (GGML_GDN_ERR=1): sum of squared differences vs the 64-bit kernel, and sum of squares of it
static __global__ void gdn_err_acc(const float * a, const float * ref, int64_t n, double * acc) {
    __shared__ double s1[256];
    __shared__ double s2[256];
    double d2 = 0.0, r2 = 0.0;
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x) {
        const double d = (double) a[i] - (double) ref[i];
        d2 += d * d;
        r2 += (double) ref[i] * (double) ref[i];
    }
    s1[threadIdx.x] = d2;
    s2[threadIdx.x] = r2;
    __syncthreads();
    for (int w = 128; w > 0; w >>= 1) {
        if ((int) threadIdx.x < w) {
            s1[threadIdx.x] += s1[threadIdx.x + w];
            s2[threadIdx.x] += s2[threadIdx.x + w];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        atomicAdd(acc + 0, s1[0]);
        atomicAdd(acc + 1, s2[0]);
    }
}

static double gdn_err_host[4] = {0, 0, 0, 0};
static int    gdn_err_calls   = 0;
static void gdn_err_print() {
    const char * m = getenv("GGML_GDN_MODE");
    fprintf(stderr, "GDN_ERR mode=%s calls=%d attn_rel_rms=%.4e state_rel_rms=%.4e\n", m ? m : "v41", gdn_err_calls,
            sqrt(gdn_err_host[0] / gdn_err_host[1]), sqrt(gdn_err_host[2] / gdn_err_host[3]));
}

static void ggml_cuda_op_gated_delta_net_impl(
        ggml_backend_cuda_context & ctx, ggml_tensor * dst, const ggml_cuda_gated_delta_net_fused_cache * cache) {
    ggml_tensor * src_q     = dst->src[0];
    ggml_tensor * src_k     = dst->src[1];
    ggml_tensor * src_v     = dst->src[2];
    ggml_tensor * src_g     = dst->src[3];
    ggml_tensor * src_beta  = dst->src[4];
    ggml_tensor * src_state = dst->src[5];

    GGML_TENSOR_LOCALS(int64_t, neq, src_q, ne);
    GGML_TENSOR_LOCALS(size_t , nbq, src_q, nb);
    GGML_TENSOR_LOCALS(int64_t, nek, src_k, ne);
    GGML_TENSOR_LOCALS(size_t , nbk, src_k, nb);
    GGML_TENSOR_LOCALS(int64_t, nev, src_v, ne);
    GGML_TENSOR_LOCALS(size_t,  nbv, src_v, nb);
    GGML_TENSOR_LOCALS(size_t,  nbb, src_beta, nb);

    const int64_t S_v      = nev0;
    const int64_t H        = nev1;
    const int64_t n_tokens = nev2;
    const int64_t n_seqs   = nev3;

    const bool kda = (src_g->ne[0] == S_v);

    GGML_ASSERT(neq1 == nek1);
    const int64_t neqk1 = neq1;

    const int64_t rq3 = nev3 / neq3;

    const float * q_d = (const float *) src_q->data;
    const float * k_d = (const float *) src_k->data;
    const float * v_d = (const float *) src_v->data;
    const float * g_d = (const float *) src_g->data;
    const float * b_d = (const float *) src_beta->data;

    const float * s_d   = (const float *) src_state->data;

    // daily4b rs_direct: if the state's copy out of the cache was not launched, read its row in the cache
    const int32_t * s_ids = nullptr;
    int64_t         s_row = 0;
    {
        const ggml_tensor * sb = src_state;
        while (sb->view_src) sb = sb->view_src;
        ggml_cuda_rs_direct_take(sb, &s_d, &s_ids, &s_row);
    }
    float *       dst_d = (float *) dst->data;

    GGML_ASSERT(ggml_is_contiguous_rows(src_q));
    GGML_ASSERT(ggml_is_contiguous_rows(src_k));
    GGML_ASSERT(ggml_is_contiguous_rows(src_v));
    GGML_ASSERT(ggml_are_same_stride(src_q, src_k));
    GGML_ASSERT(src_g->ne[0] == 1 || kda);
    GGML_ASSERT(ggml_is_contiguous(src_g));
    GGML_ASSERT(ggml_is_contiguous(src_beta));
    GGML_ASSERT(ggml_is_contiguous(src_state));

    // strides in floats (beta strides used for both g and beta offset computation)
    const int64_t sq1 = nbq1 / sizeof(float);
    const int64_t sq2 = nbq2 / sizeof(float);
    const int64_t sq3 = nbq3 / sizeof(float);
    const int64_t sv1 = nbv1 / sizeof(float);
    const int64_t sv2 = nbv2 / sizeof(float);
    const int64_t sv3 = nbv3 / sizeof(float);
    const int64_t sb1 = nbb1 / sizeof(float);
    const int64_t sb2 = nbb2 / sizeof(float);
    const int64_t sb3 = nbb3 / sizeof(float);

    const float scale = 1.0f / sqrtf((float) S_v);

    cudaStream_t stream = ctx.stream();

    // K (snapshot slot count) is an op param; state holds s0 only [S_v, S_v, H, n_seqs].
    const int K = ggml_get_op_params_i32(dst, 0);
    const bool keep_rs = K > 1;

    // recurrent state -> gdn_out tail (after attention scores), or the cache when fusing
    float * state_d           = dst_d + S_v * H * n_tokens * n_seqs;
    int64_t state_slot_stride = S_v * S_v * H * n_seqs;
    if (cache != nullptr) {
        state_d           = cache->data;
        state_slot_stride = cache->slot_stride;
    }

    if (dst->src[6] != nullptr) {   // daily4b tree: one pass over a tree of tokens (gated_delta_net_tree_cuda); src[6] = the walk
        GGML_ASSERT(!kda && S_v == 128 && n_seqs == 1 && dst->src[6]->type == GGML_TYPE_I32);
        constexpr int lpc = 8;
        const int    n_trav = (int) (ggml_nelements(dst->src[6]) / 3);
        const int    levels = std::max(1, (int) dst->op_params[1]);
        const int    ws     = ggml_cuda_info().devices[ggml_cuda_get_device()].warp_size;
        const size_t shmem  = (size_t) levels * (128 / lpc) * ws * sizeof(float);
        static const bool reg = [] { const char * e = getenv("DAILY4B_GDN_TREE_REG"); return e && atoi(e) == 1; }();   // daily4b gdn_tree_fast
        static const int occ = [] { const char * e = getenv("DAILY4B_GDN_OCC"); return e ? atoi(e) : 0; }();   // daily4b gdn_occ
        static const int g16 = [] { const char * e = getenv("DAILY4B_GDN16"); return e ? atoi(e) : 0; }();   // daily4b gdn16
        if (reg && occ == 1 && g16 >= 1 && g16 <= 2 && n_trav > 8 && n_trav <= 16) {
            const int zb = 128 / (ws / lpc);
            const ggml_cuda_kernel_launch_params lpr = ggml_cuda_kernel_launch_params(dim3(H, 1, zb), dim3(ws, 1, 1), 0, stream);
            ggml_cuda_pool_alloc<float> spill(ctx.pool(), (size_t) H * zb * 3 * (128 / lpc) * ws);
            if (g16 == 1) {
                ggml_cuda_kernel_launch(gated_delta_net_tree_stks_cuda<128, lpc, 4>, lpr, q_d, k_d, v_d, g_d, b_d, s_d, s_ids, s_row, dst_d, state_d,
                    (const int32_t *) dst->src[6]->data, n_trav, H, sq1, sq2, sv1, sv2, sb1, sb2, init_fastdiv_values(neqk1), scale, K, spill.get());
                return;
            }
            // check: the new kernel into scratch, then the shared-memory kernel as before, every float compared
            static float * sc = nullptr; static size_t scap2 = 0; static unsigned long long * sbad = nullptr;
            const size_t n_attn = (size_t) S_v * H * n_tokens * n_seqs, n_st = K >= 0 ? (size_t) S_v * S_v * H : 0;
            if (scap2 < n_attn + (size_t) S_v * S_v * H) {
                if (sc) { CUDA_CHECK(cudaFree(sc)); }
                scap2 = n_attn + (size_t) S_v * S_v * H; CUDA_CHECK(cudaMalloc((void **) &sc, scap2 * sizeof(float)));
            }
            if (sbad == nullptr) {
                CUDA_CHECK(hipHostMalloc((void **) &sbad, 2 * sizeof(unsigned long long), hipHostMallocCoherent));
                ((volatile unsigned long long *) sbad)[0] = 0; ((volatile unsigned long long *) sbad)[1] = 0;
                std::thread([] { for (int s2 = 0; ; ++s2) { std::this_thread::sleep_for(std::chrono::seconds(2));
                    GGML_LOG_WARN("daily4b gdn16 check: %d s, %llu floats differ of %llu compared\n", 2 * (s2 + 1), ((volatile unsigned long long *) sbad)[0], ((volatile unsigned long long *) sbad)[1]); } }).detach();
            }
            ggml_cuda_kernel_launch(gated_delta_net_tree_stks_cuda<128, lpc, 4>, lpr, q_d, k_d, v_d, g_d, b_d, s_d, s_ids, s_row, sc, sc + n_attn,
                (const int32_t *) dst->src[6]->data, n_trav, H, sq1, sq2, sv1, sv2, sb1, sb2, init_fastdiv_values(neqk1), scale, K, spill.get());
            const ggml_cuda_kernel_launch_params lpl = ggml_cuda_kernel_launch_params(dim3(H, 1, zb), dim3(ws, 1, 1), shmem, stream);
            ggml_cuda_kernel_launch(gated_delta_net_tree_cuda<128, lpc>, lpl, q_d, k_d, v_d, g_d, b_d, s_d, s_ids, s_row, dst_d, state_d,
                (const int32_t *) dst->src[6]->data, n_trav, H, sq1, sq2, sv1, sv2, sb1, sb2, init_fastdiv_values(neqk1), scale, K);
            gdn_occ_cmp<<<64, 256, 0, stream>>>((const uint32_t *) dst_d, (const uint32_t *) sc, (int64_t) n_attn, sbad);
            if (n_st) { gdn_occ_cmp<<<64, 256, 0, stream>>>((const uint32_t *) state_d, (const uint32_t *) (sc + n_attn), (int64_t) n_st, sbad); }
            gdn16_count<<<1, 1, 0, stream>>>(sbad + 1, (unsigned long long) (n_attn + n_st));
            CUDA_CHECK(cudaGetLastError());
            return;
        }
        if (reg && levels <= 8 && occ >= 1 && occ <= 3 && (n_trav - 1) / 2 <= (occ == 3 ? 4 : 3)) {
            const ggml_cuda_kernel_launch_params lpr = ggml_cuda_kernel_launch_params(dim3(H, 1, 128 / (ws / lpc)), dim3(ws, 1, 1), 0, stream);
            if (occ != 2) {
                if (occ == 3) {
                    ggml_cuda_kernel_launch(gated_delta_net_tree_stk_cuda<128, lpc, 4>, lpr, q_d, k_d, v_d, g_d, b_d, s_d, s_ids, s_row, dst_d, state_d,
                        (const int32_t *) dst->src[6]->data, n_trav, H, sq1, sq2, sv1, sv2, sb1, sb2, init_fastdiv_values(neqk1), scale, K);
                } else {
                    ggml_cuda_kernel_launch(gated_delta_net_tree_stk_cuda<128, lpc, 3>, lpr, q_d, k_d, v_d, g_d, b_d, s_d, s_ids, s_row, dst_d, state_d,
                        (const int32_t *) dst->src[6]->data, n_trav, H, sq1, sq2, sv1, sv2, sb1, sb2, init_fastdiv_values(neqk1), scale, K);
                }
                return;
            }
            // check: the stack kernel into scratch, then the register kernel as before, every attention float (and state float) compared
            static float * scr = nullptr; static size_t scap = 0; static unsigned long long * bad = nullptr; static long long n_chk = 0;
            const size_t n_attn = (size_t) S_v * H * n_tokens * n_seqs, n_st = K >= 0 ? (size_t) S_v * S_v * H : 0;
            if (scap < n_attn + (size_t) S_v * S_v * H) {
                if (scr) { CUDA_CHECK(cudaFree(scr)); }
                scap = n_attn + (size_t) S_v * S_v * H; CUDA_CHECK(cudaMalloc((void **) &scr, scap * sizeof(float)));
            }
            if (bad == nullptr) {
                CUDA_CHECK(hipHostMalloc((void **) &bad, sizeof(unsigned long long), hipHostMallocCoherent));
                *(volatile unsigned long long *) bad = 0;
                // graph replays skip this host code: a thread prints the running count (pinned memory the compare kernels add to)
                std::thread([] { for (int s = 0; ; ++s) { std::this_thread::sleep_for(std::chrono::seconds(2));
                    GGML_LOG_WARN("daily4b gdn_occ check: %d s, %llu floats differ\n", 2 * (s + 1), *(volatile unsigned long long *) bad); } }).detach();
            }
            CUDA_CHECK(cudaMemsetAsync(scr, 0, n_attn * sizeof(float), stream));
            ggml_cuda_kernel_launch(gated_delta_net_tree_stk_cuda<128, lpc, 3>, lpr, q_d, k_d, v_d, g_d, b_d, s_d, s_ids, s_row, scr, scr + n_attn,
                (const int32_t *) dst->src[6]->data, n_trav, H, sq1, sq2, sv1, sv2, sb1, sb2, init_fastdiv_values(neqk1), scale, K);
            ggml_cuda_kernel_launch(gated_delta_net_tree_reg_cuda<128, lpc, 8>, lpr, q_d, k_d, v_d, g_d, b_d, s_d, s_ids, s_row, dst_d, state_d,
                (const int32_t *) dst->src[6]->data, n_trav, H, sq1, sq2, sv1, sv2, sb1, sb2, init_fastdiv_values(neqk1), scale, K);
            // rows the walk does not visit stay 0 in scratch: compare only the rows it writes = every row (the walk covers the tree)
            gdn_occ_cmp<<<64, 256, 0, stream>>>((const uint32_t *) dst_d, (const uint32_t *) scr, (int64_t) n_attn, bad);
            if (n_st) { gdn_occ_cmp<<<64, 256, 0, stream>>>((const uint32_t *) state_d, (const uint32_t *) (scr + n_attn), (int64_t) n_st, bad); }
            CUDA_CHECK(cudaGetLastError());
            if (++n_chk == 1 || n_chk % 2000 == 0) {
                GGML_LOG_WARN("daily4b gdn_occ check: %lld runs (rows %d, K %d), %llu floats differ\n", n_chk, n_trav, K, *(volatile unsigned long long *) bad);
            }
            return;
        }
        if (reg && levels <= 8) {
            const ggml_cuda_kernel_launch_params lpr = ggml_cuda_kernel_launch_params(dim3(H, 1, 128 / (ws / lpc)), dim3(ws, 1, 1), 0, stream);
            ggml_cuda_kernel_launch(gated_delta_net_tree_reg_cuda<128, lpc, 8>, lpr, q_d, k_d, v_d, g_d, b_d, s_d, s_ids, s_row, dst_d, state_d,
                (const int32_t *) dst->src[6]->data, n_trav, H, sq1, sq2, sv1, sv2, sb1, sb2, init_fastdiv_values(neqk1), scale, K);
            return;
        }
        const ggml_cuda_kernel_launch_params lp = ggml_cuda_kernel_launch_params(dim3(H, 1, 128 / (ws / lpc)), dim3(ws, 1, 1), shmem, stream);
        ggml_cuda_kernel_launch(gated_delta_net_tree_cuda<128, lpc>, lp, q_d, k_d, v_d, g_d, b_d, s_d, s_ids, s_row, dst_d, state_d,
            (const int32_t *) dst->src[6]->data, n_trav, H, sq1, sq2, sv1, sv2, sb1, sb2, init_fastdiv_values(neqk1), scale, K);
        return;
    }

    static const bool err_on = getenv("GGML_GDN_ERR") != nullptr;
    const bool measure = err_on && !kda && !keep_rs && S_v == 128;
    ggml_cuda_pool_alloc<float> scr_attn(ctx.pool());
    ggml_cuda_pool_alloc<float> scr_state(ctx.pool());
    if (measure) {
        scr_attn.alloc(S_v * H * n_tokens * n_seqs);
        scr_state.alloc(S_v * S_v * H * n_seqs);
        const int ws = ggml_cuda_info().devices[ggml_cuda_get_device()].warp_size;
        const ggml_cuda_kernel_launch_params lp = ggml_cuda_kernel_launch_params(dim3(H, n_seqs, S_v / 4), dim3(ws, 4, 1), 0, stream);
        ggml_cuda_kernel_launch(gated_delta_net_f64_cuda<128, false>, lp,
            q_d, k_d, v_d, g_d, b_d, s_d, s_ids, s_row, scr_attn.ptr, scr_state.ptr, H, n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
            sb1, sb2, sb3, init_fastdiv_values(neqk1), init_fastdiv_values(rq3), scale, S_v * S_v * H * n_seqs, K);
    }

    if (kda) {
        if (keep_rs) {
            launch_gated_delta_net<true, true>(q_d, k_d, v_d, g_d, b_d, s_d, s_ids, s_row, dst_d, state_d,
                S_v, H, n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                sb1, sb2, sb3, neqk1, rq3, scale, state_slot_stride, K, stream);
        } else {
            launch_gated_delta_net<true, false>(q_d, k_d, v_d, g_d, b_d, s_d, s_ids, s_row, dst_d, state_d,
                S_v, H, n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                sb1, sb2, sb3, neqk1, rq3, scale, state_slot_stride, K, stream);
        }
    } else {
        if (keep_rs) {
            launch_gated_delta_net<false, true>(q_d, k_d, v_d, g_d, b_d, s_d, s_ids, s_row, dst_d, state_d,
                S_v, H, n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                sb1, sb2, sb3, neqk1, rq3, scale, state_slot_stride, K, stream);
        } else {
            launch_gated_delta_net<false, false>(q_d, k_d, v_d, g_d, b_d, s_d, s_ids, s_row, dst_d, state_d,
                S_v, H, n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                sb1, sb2, sb3, neqk1, rq3, scale, state_slot_stride, K, stream);
        }
    }

    if (measure) {
        static double * acc_d = nullptr;
        if (acc_d == nullptr) {
            CUDA_CHECK(cudaMalloc((void **) &acc_d, 4 * sizeof(double)));
            CUDA_CHECK(cudaMemset(acc_d, 0, 4 * sizeof(double)));
            atexit(gdn_err_print);
        }
        gdn_err_acc<<<256, 256, 0, stream>>>(dst_d, scr_attn.ptr, S_v * H * n_tokens * n_seqs, acc_d + 0);
        gdn_err_acc<<<256, 256, 0, stream>>>(state_d, scr_state.ptr, S_v * S_v * H * n_seqs, acc_d + 2);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        CUDA_CHECK(cudaMemcpy(gdn_err_host, acc_d, 4 * sizeof(double), cudaMemcpyDeviceToHost));
        {
            static FILE * ef = [] { const char * p = getenv("GGML_GDN_ERR_FILE"); return p ? fopen(p, "w") : (FILE *) nullptr; }();
            static double prev[4] = {0, 0, 0, 0};
            if (ef != nullptr) {
                fprintf(ef, "%d %lld %lld %.9e %.9e %.9e %.9e\n", gdn_err_calls, (long long) n_tokens, (long long) n_seqs,
                        gdn_err_host[0] - prev[0], gdn_err_host[1] - prev[1], gdn_err_host[2] - prev[2], gdn_err_host[3] - prev[3]);
                fflush(ef);
            }
            for (int i = 0; i < 4; i++) { prev[i] = gdn_err_host[i]; }
        }
        gdn_err_calls++;
    }
}

void ggml_cuda_op_gated_delta_net(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_op_gated_delta_net_impl(ctx, dst, nullptr);
}

void ggml_cuda_op_gated_delta_net_fused_cache(
        ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_cuda_gated_delta_net_fused_cache cache) {
    ggml_cuda_op_gated_delta_net_impl(ctx, dst, &cache);
}


// daily4b tree_bcommit (2026-10-17): the commit of every recurrent layer in one launch - per layer and column exactly the tree kernel's
// walk (gated_delta_net_tree_cuda) over one path with no saved levels, writing the state after the path straight into the cache row;
// the attention outputs (unused) are skipped. Then one launch for every layer's conv state (a choice of rows).
#include "ggml-daily4b.h"
template <int S_v, int lpc>
__global__ void __launch_bounds__(ggml_cuda_get_physical_warp_size() < S_v ? ggml_cuda_get_physical_warp_size() : S_v, 4)
d4b_tree_commit_cuda(const ggml_d4b_commit_layer * layers, const ggml_d4b_commit_args a) {
    constexpr int warp_size     = ggml_cuda_get_physical_warp_size() < S_v ? ggml_cuda_get_physical_warp_size() : S_v;
    constexpr int cols_per_warp = warp_size / lpc;
    constexpr int rows_per_lane = S_v / lpc;
    static_assert(warp_size % lpc == 0 && S_v % lpc == 0, "bad lanes per column");
    const ggml_d4b_commit_layer L = layers[blockIdx.y];
    const uint32_t h_idx = blockIdx.x;
    const int      lane  = threadIdx.x % lpc;
    const int      col   = blockIdx.z * cols_per_warp + threadIdx.x / lpc;
    const uint32_t iq1   = h_idx % (uint32_t) a.neqk1;

    const float * curr_state = L.s0 + h_idx * S_v * S_v + col * S_v;
    float *       state      = L.s1 + h_idx * S_v * S_v;

    float s_shard[rows_per_lane];
#pragma unroll
    for (int r = 0; r < rows_per_lane; r++) {
        s_shard[r] = curr_state[r * lpc + lane];
    }
    for (int j = 0; j < a.n_path; j++) {
        const int t = a.path[j];
        const float * k_t = L.k + t * L.sq2 + iq1 * L.sq1;
        const float * v_t = L.v + t * L.sv2 + h_idx * L.sv1;
        const int64_t gb_offset = t * L.sb2 + h_idx * L.sb1;
        const float beta_val = L.b[gb_offset];

        float k_reg[rows_per_lane];
#pragma unroll
        for (int r = 0; r < rows_per_lane; r++) {
            const int i = r * lpc + lane;
            k_reg[r] = k_t[i];
        }
        const float g_val = expf(L.g[gb_offset]);
        float prod[rows_per_lane];
#pragma unroll
        for (int r = 0; r < rows_per_lane; r++) {
            prod[r] = s_shard[r] * k_reg[r];
        }
        const float kv_col    = warp_reduce_sum<lpc>(gdn_tree_sum<rows_per_lane>(prod));
        const float delta_col = (v_t[col] - g_val * kv_col) * beta_val;
#pragma unroll
        for (int r = 0; r < rows_per_lane; r++) {
            s_shard[r] = g_val * s_shard[r] + k_reg[r] * delta_col;
        }
    }
#pragma unroll
    for (int r = 0; r < rows_per_lane; r++) {
        state[col * S_v + r * lpc + lane] = s_shard[r];
    }
}

template <int S_v, int lpc, int W>   // daily4b commit_fast: the kernel above with W warps per block (same arithmetic per column)
__global__ void __launch_bounds__((ggml_cuda_get_physical_warp_size() < S_v ? ggml_cuda_get_physical_warp_size() : S_v) * W)
d4b_tree_commit4_cuda(const ggml_d4b_commit_layer * layers, const ggml_d4b_commit_args a) {
    constexpr int warp_size     = ggml_cuda_get_physical_warp_size() < S_v ? ggml_cuda_get_physical_warp_size() : S_v;
    constexpr int cols_per_warp = warp_size / lpc;
    constexpr int rows_per_lane = S_v / lpc;
    static_assert(warp_size % lpc == 0 && S_v % lpc == 0, "bad lanes per column");
    const ggml_d4b_commit_layer L = layers[blockIdx.y];
    const uint32_t h_idx = blockIdx.x;
    const int      lane  = threadIdx.x % lpc;
    const int      col   = blockIdx.z * cols_per_warp * W + threadIdx.x / lpc;
    const uint32_t iq1   = h_idx % (uint32_t) a.neqk1;

    const float * curr_state = L.s0 + h_idx * S_v * S_v + col * S_v;
    float *       state      = L.s1 + h_idx * S_v * S_v;

    float s_shard[rows_per_lane];
#pragma unroll
    for (int r = 0; r < rows_per_lane; r++) {
        s_shard[r] = curr_state[r * lpc + lane];
    }
    for (int j = 0; j < a.n_path; j++) {
        const int t = a.path[j];
        const float * k_t = L.k + t * L.sq2 + iq1 * L.sq1;
        const float * v_t = L.v + t * L.sv2 + h_idx * L.sv1;
        const int64_t gb_offset = t * L.sb2 + h_idx * L.sb1;
        const float beta_val = L.b[gb_offset];

        float k_reg[rows_per_lane];
#pragma unroll
        for (int r = 0; r < rows_per_lane; r++) {
            const int i = r * lpc + lane;
            k_reg[r] = k_t[i];
        }
        const float g_val = expf(L.g[gb_offset]);
        float prod[rows_per_lane];
#pragma unroll
        for (int r = 0; r < rows_per_lane; r++) {
            prod[r] = s_shard[r] * k_reg[r];
        }
        const float kv_col    = warp_reduce_sum<lpc>(gdn_tree_sum<rows_per_lane>(prod));
        const float delta_col = (v_t[col] - g_val * kv_col) * beta_val;
#pragma unroll
        for (int r = 0; r < rows_per_lane; r++) {
            s_shard[r] = g_val * s_shard[r] + k_reg[r] * delta_col;
        }
    }
#pragma unroll
    for (int r = 0; r < rows_per_lane; r++) {
        state[col * S_v + r * lpc + lane] = s_shard[r];
    }
}

static __global__ void d4b_tree_commit_conv_cuda(const ggml_d4b_commit_layer * layers, const ggml_d4b_commit_args a) {
    const ggml_d4b_commit_layer L = layers[blockIdx.y];
    const int64_t n = a.C * a.n_cidx;
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x) {
        const int64_t c = i / a.n_cidx, kk = i % a.n_cidx;
        L.cdst[c * a.n_cidx + kk] = L.cx[(int64_t) a.cidx[kk] * L.ccx + c];
    }
}

void ggml_cuda_d4b_tree_commit(cudaStream_t stream, const ggml_d4b_commit_layer * layers_dev, const ggml_d4b_commit_args & a) {
    constexpr int lpc = 8;
    const int ws = ggml_cuda_info().devices[ggml_cuda_get_device()].warp_size;
    static const bool w4 = [] { const char * v = getenv("DAILY4B_COMMIT_W4"); return v && atoi(v) == 1; }();   // daily4b commit_fast
    if (w4 && ws == 32) {
        d4b_tree_commit4_cuda<128, lpc, 4><<<dim3(a.H, a.n_layers, 128 / (ws / lpc * 4)), dim3(ws * 4, 1, 1), 0, stream>>>(layers_dev, a);
    } else {
        d4b_tree_commit_cuda<128, lpc><<<dim3(a.H, a.n_layers, 128 / (ws / lpc)), dim3(ws, 1, 1), 0, stream>>>(layers_dev, a);
    }
    d4b_tree_commit_conv_cuda<<<dim3(16, a.n_layers), 256, 0, stream>>>(layers_dev, a);
}

// daily4b card_walk (2026-10-18, DAILY4B_CARD_WALK=1): 17a's tree walk on the card right behind the check - the same rule as
// common_sampler_sample_and_accept_tree (from the root: stop at an end-of-generation pick, else go to the first child, in node order,
// whose guess is the pick) - then the commit above reading the path the walk wrote (kernel bodies copied verbatim), so the commit is
// queued before the check ends. The walk also writes the path to pinned host memory, seq last (the processor waits for it and checks it).
#include "d4b-walk.h"
static __global__ void d4b_tree_walk_cuda(const ggml_d4b_walk_args w, ggml_d4b_commit_args a, ggml_d4b_commit_args * a_dev,
                                          ggml_d4b_walk_result * res, int32_t seq) {
    if (threadIdx.x != 0 || blockIdx.x != 0) {
        return;
    }
    int32_t cur = 0, np = 1;
    a.path[0] = 0;
    while (true) {
        const int32_t id = *w.picks[cur];
        bool eog = false;
        for (int32_t k = 0; k < w.n_eog; ++k) {
            eog = eog || w.eog[k] == id;
        }
        if (eog) {
            break;
        }
        int32_t next = -1;
        for (int32_t j = cur + 1; j < w.n; ++j) {
            if (w.parent[j] == cur && w.tok[j] == id) {
                next = j;
                break;
            }
        }
        if (next < 0 || np >= GGML_D4B_WALK_MAX_NODES) {
            break;
        }
        a.path[np++] = next;
        cur = next;
    }
    a.n_path = np;
    for (int32_t kk = 0; kk < a.n_cidx; ++kk) {   // the last d_conv-1 rows of [conv state | the path's nodes] (as llama_tree_commit)
        const int32_t e = np + kk;
        a.cidx[kk] = e < a.n_cidx ? e : a.n_cidx + a.path[e - a.n_cidx];
    }
    *a_dev = a;
    res->n_path = np;
    for (int32_t i = 0; i < np; ++i) {
        res->path[i] = a.path[i];
    }
    __threadfence_system();
    res->seq = seq;
    __threadfence_system();
}

template <int S_v, int lpc>
__global__ void __launch_bounds__(ggml_cuda_get_physical_warp_size() < S_v ? ggml_cuda_get_physical_warp_size() : S_v, 4)
d4b_tree_commit_dev_cuda(const ggml_d4b_commit_layer * layers, const ggml_d4b_commit_args * ap) {
    const ggml_d4b_commit_args a = *ap;   // daily4b card_walk: the path the walk kernel wrote
    constexpr int warp_size     = ggml_cuda_get_physical_warp_size() < S_v ? ggml_cuda_get_physical_warp_size() : S_v;
    constexpr int cols_per_warp = warp_size / lpc;
    constexpr int rows_per_lane = S_v / lpc;
    static_assert(warp_size % lpc == 0 && S_v % lpc == 0, "bad lanes per column");
    const ggml_d4b_commit_layer L = layers[blockIdx.y];
    const uint32_t h_idx = blockIdx.x;
    const int      lane  = threadIdx.x % lpc;
    const int      col   = blockIdx.z * cols_per_warp + threadIdx.x / lpc;
    const uint32_t iq1   = h_idx % (uint32_t) a.neqk1;

    const float * curr_state = L.s0 + h_idx * S_v * S_v + col * S_v;
    float *       state      = L.s1 + h_idx * S_v * S_v;

    float s_shard[rows_per_lane];
#pragma unroll
    for (int r = 0; r < rows_per_lane; r++) {
        s_shard[r] = curr_state[r * lpc + lane];
    }
    for (int j = 0; j < a.n_path; j++) {
        const int t = a.path[j];
        const float * k_t = L.k + t * L.sq2 + iq1 * L.sq1;
        const float * v_t = L.v + t * L.sv2 + h_idx * L.sv1;
        const int64_t gb_offset = t * L.sb2 + h_idx * L.sb1;
        const float beta_val = L.b[gb_offset];

        float k_reg[rows_per_lane];
#pragma unroll
        for (int r = 0; r < rows_per_lane; r++) {
            const int i = r * lpc + lane;
            k_reg[r] = k_t[i];
        }
        const float g_val = expf(L.g[gb_offset]);
        float prod[rows_per_lane];
#pragma unroll
        for (int r = 0; r < rows_per_lane; r++) {
            prod[r] = s_shard[r] * k_reg[r];
        }
        const float kv_col    = warp_reduce_sum<lpc>(gdn_tree_sum<rows_per_lane>(prod));
        const float delta_col = (v_t[col] - g_val * kv_col) * beta_val;
#pragma unroll
        for (int r = 0; r < rows_per_lane; r++) {
            s_shard[r] = g_val * s_shard[r] + k_reg[r] * delta_col;
        }
    }
#pragma unroll
    for (int r = 0; r < rows_per_lane; r++) {
        state[col * S_v + r * lpc + lane] = s_shard[r];
    }
}

static __global__ void d4b_tree_commit_conv_dev_cuda(const ggml_d4b_commit_layer * layers, const ggml_d4b_commit_args * ap) {
    const ggml_d4b_commit_args a = *ap;   // daily4b card_walk: the path the walk kernel wrote
    const ggml_d4b_commit_layer L = layers[blockIdx.y];
    const int64_t n = a.C * a.n_cidx;
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x) {
        const int64_t c = i / a.n_cidx, kk = i % a.n_cidx;
        L.cdst[c * a.n_cidx + kk] = L.cx[(int64_t) a.cidx[kk] * L.ccx + c];
    }
}

void ggml_cuda_d4b_tree_walk_commit(cudaStream_t stream, const ggml_d4b_commit_layer * layers_dev, const ggml_d4b_commit_args & a,
                                    const ggml_d4b_walk_args & w, ggml_d4b_commit_args * a_dev, ggml_d4b_walk_result * res, int32_t seq) {
    constexpr int lpc = 8;
    const int ws = ggml_cuda_info().devices[ggml_cuda_get_device()].warp_size;
    d4b_tree_walk_cuda<<<1, 32, 0, stream>>>(w, a, a_dev, res, seq);
    d4b_tree_commit_dev_cuda<128, lpc><<<dim3(a.H, a.n_layers, 128 / (ws / lpc)), dim3(ws, 1, 1), 0, stream>>>(layers_dev, a_dev);
    d4b_tree_commit_conv_dev_cuda<<<dim3(16, a.n_layers), 256, 0, stream>>>(layers_dev, a_dev);
}
