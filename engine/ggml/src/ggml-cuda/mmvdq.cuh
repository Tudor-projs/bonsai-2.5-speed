#pragma once

#include "common.cuh"

// Prototype: dequantize-to-float matvec for K-quant weights (decode, n=1).
// Skips the q8_1 activation quantization pass that mul_mat_vec_q requires.
// On by default where arch_default is true (RDNA3.5); GGML_CUDA_DQ_MMV overrides
// (unset = arch default, 0 = force off, non-zero = force on).

bool ggml_cuda_dq_mmv_enabled(bool arch_default);

// Q6_K dequant-float matvec (bandwidth-bound, ~neutral vs mmvq). Same override
// semantics via GGML_CUDA_DQ_Q6K (unset = arch default, 0 = off, non-zero = on).
bool ggml_cuda_dq_q6k_enabled(bool arch_default);

void ggml_cuda_mul_mat_vec_dq_q4_K(
    ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst);

void ggml_cuda_mul_mat_vec_dq_q5_K(
    ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst);

void ggml_cuda_mul_mat_vec_dq_q6_K(
    ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst);

// Fused gate+up SwiGLU dequant matvec (up = src0, gate = separate weight, shared
// activation src1). Writes silu(gate)*up. Handles Q4_K/Q5_K/Q6_K (dispatch on up->type).
void ggml_cuda_mul_mat_vec_dq_glu(
    ggml_backend_cuda_context & ctx, const ggml_tensor * up, const ggml_tensor * gate,
    const ggml_tensor * src1, ggml_tensor * dst);

// daily4b dq_mc: the dequant matvec for 2..ggml_cuda_dq_mc_max() tokens at once (Q4_K, Q6_K).
// GGML_CUDA_DQ_MC = max tokens (0/unset = off), GGML_CUDA_DQ_MC_ROWS = rows per warp (1/2/4, default 2).
int ggml_cuda_dq_mc_max();
int ggml_cuda_dq_mc_maxrows();   // GGML_CUDA_DQ_MC_MAXROWS: only matrices with at most this many output rows

void ggml_cuda_mul_mat_vec_dq_mc(
    ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst);

// daily4b dq_wmma: Q4_K/Q6_K/Q8_0 x 2..16 tokens on the RDNA4 matrix units. GGML_CUDA_DQ_WMMA = smallest token count (0/unset = off).
int ggml_cuda_dq_wmma_min();
// v9: start of a graph evaluation (the shared activation conversion forgets what it holds)
void ggml_cuda_dqw_new_graph();
// daily4b norm_prep: claim the shared f16 conversion buffer for src1 (filled by the caller); nullptr = sharing off / too big
void * ggml_cuda_dqw_share_claim(ggml_backend_cuda_context & ctx, const ggml_tensor * src1, int K, int ncols, int64_t sy);
// engine q8act (2026-11-27, Bonsai Q2_0; DAILY4B_Q8ACT=1): 1..16-token Q2_0 matrices on the int8 matrix units. Activation buffer layout:
// qa (DQW_Q8_QA_BYTES): 64-block b, step s (0..3), lane (token + 16 h), byte j (0..7) = int8 of K = 64b + 4*(8h + 4*(s/2) + j%4) + 2*(s%2) + j/4;
// then sc: float2 [b*16 + token] = {d, d * sum(q)} (d = absmax/127 of the 64 values). claim = the producer fills it; nullptr = off / too big.
#define DQW_Q8_QA_BYTES ((size_t) 32768 * 16)
int ggml_cuda_q8act_mode();
void * ggml_cuda_dqw_q8_claim(ggml_backend_cuda_context & ctx, const ggml_tensor * src1, int K, int ncols, int64_t sy);

void ggml_cuda_mul_mat_dq_wmma(
    ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst);
// v8: + residual add (dst = src0 x src1 + bias)
void ggml_cuda_mul_mat_dq_wmma_bias(
    ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * bias, ggml_tensor * dst);

// daily4b dq_wmma v7: gate + up + SwiGLU fused for 3..16 tokens (GGML_CUDA_DQ_WMMA_GLU=0 = off)
bool ggml_cuda_dq_wmma_glu_ok(const ggml_tensor * up, const ggml_tensor * gate, const ggml_tensor * glu);
void ggml_cuda_mul_mat_dq_wmma_glu(
    ggml_backend_cuda_context & ctx, const ggml_tensor * up, const ggml_tensor * gate, ggml_tensor * glu);

// daily4b gdn_fuse: recurrent-layer gates of one token in one launch (bit-identical to the separate ops)
void ggml_cuda_dq_gdn_gates(ggml_backend_cuda_context & ctx, const ggml_tensor * wa, const ggml_tensor * wb, const ggml_tensor * y,
                            const ggml_tensor * dt, const ggml_tensor * A, ggml_tensor * gate, ggml_tensor * beta);
bool ggml_cuda_dq_gdn_rows_ok();
void ggml_cuda_gdn_conv_step(ggml_backend_cuda_context & ctx, const ggml_tensor * st, const ggml_tensor * xn, const ggml_tensor * w,
                             ggml_tensor * out, ggml_tensor * st_new);
void ggml_cuda_dq_gdn_gates_wmma(ggml_backend_cuda_context & ctx, const ggml_tensor * wa, const ggml_tensor * wb, const ggml_tensor * y,
                                 const ggml_tensor * dt, const ggml_tensor * A, ggml_tensor * gate, ggml_tensor * beta);
