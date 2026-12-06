#include "common.cuh"

bool ggml_cuda_op_mul_mat_use_fwht(const struct ggml_tensor * op);

// Returns whether the Fast Walsh-Hadamard transform could be used.
// engine cont_fold (2026-11-26): the rotation's input read through a 4-D view of another tensor (a PERMUTE whose CONT was skipped):
// element f of the contiguous row-major input = base[i0 + i1*nb1 + i2*nb2 + i3*nb3] with f unravelled by ne0..ne2 (ne0 % 32 == 0, unit stride on dim 0)
struct d4b_gather { const float * base; int ne0, ne1, ne2; long long nb1, nb2, nb3; };
// engine fwht_signs (2026-11-26): sx != nullptr -> the input is sx * sg (sg: sign vector of sl floats, repeating every sl elements, sl % 1024 == 0),
// applied on load as (x * s) * scale - the values the separate MUL node + this FWHT give. 1024-wide F32 only (false otherwise).
bool ggml_cuda_op_fwht(ggml_backend_cuda_context & ctx, const ggml_tensor * src, ggml_tensor * dst, const float * sx = nullptr, const float * sg = nullptr, int sl = 0,
                       const d4b_gather * gx = nullptr);
// engine fwht_prep: the 1024-wide FWHT of src -> dst plus the dq_wmma f16 layout of dst (as [K][n_tok]) into yf; false = not done
bool ggml_cuda_fwht_prep(ggml_backend_cuda_context & ctx, const ggml_tensor * src, ggml_tensor * dst, void * yf, int K, int n_tok,
                         const float * sx = nullptr, const float * sg = nullptr, int sl = 0, const d4b_gather * gx = nullptr, void * q8 = nullptr);

// engine norm_fwht (2026-11-26, Bonsai): RMS_NORM -> MUL(w) -> MUL(signs) -> 1024-wide FWHT + dq_wmma f16 layout in one launch (one token row per
// block): writes nw (the weighted norm), f (the rotation) and yf; every value as the separate kernels give it. ncols 5120 only; false = not done.
bool ggml_cuda_norm_fwht_prep(ggml_backend_cuda_context & ctx, const float * x, const float * w, const float * sg, float * nw, float * f, void * yf,
                              int ncols, int n_tok, float eps, void * q8 = nullptr);   // q8: engine q8act buffer (nullptr = none)
