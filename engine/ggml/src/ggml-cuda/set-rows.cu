#include "set-rows.cuh"
#include "cpy-utils.cuh"

typedef void (*set_rows_kernel_t)(const char * src, char * dst);

// Generic quantized set_rows kernel template
template <typename idx_t, typename block_type, int qk, void (*quantize_func)(const float *, block_type *)>
static __global__ void k_set_rows_quant(const float * __restrict__ src0,
                                        const idx_t * __restrict__ src1,
                                        block_type * __restrict__ dst,
                                        const int64_t ne_total,
                                        const int64_t ne10,
                                        const int64_t ne11,
                                        const int64_t ne12,
                                        const int64_t ne13,
                                        const int64_t s01,
                                        const int64_t s02,
                                        const int64_t s03,
                                        const int64_t s10,
                                        const int64_t s11,
                                        const int64_t s12,
                                        const int64_t s1,
                                        const int64_t s2,
                                        const int64_t s3,
                                        const uint3   ne00,
                                        const uint3   ne01,
                                        const uint3   ne02,
                                        const uint3   ne11_fd,
                                        const uint3   ne12_fd) {
    const int64_t i = int64_t(blockDim.x) * blockIdx.x + threadIdx.x;

    if (i >= ne_total) {
        return;
    }

    const int64_t i_base = i * qk;
    uint32_t      tmp    = (uint32_t) i_base;
    uint2         div_mod;

    div_mod           = fast_div_modulo(tmp, ne00);
    const int64_t i00 = div_mod.y;
    tmp               = div_mod.x;

    div_mod           = fast_div_modulo(tmp, ne01);
    const int64_t i01 = div_mod.y;
    tmp               = div_mod.x;

    div_mod           = fast_div_modulo(tmp, ne02);
    const int64_t i02 = div_mod.y;
    const int64_t i03 = div_mod.x;

    const int64_t i12 = fastmodulo((uint32_t) i03, ne12_fd);
    const int64_t i11 = fastmodulo((uint32_t) i02, ne11_fd);
    const int64_t i10 = i01;

    ggml_cuda_pdl_sync();
    const int64_t dst_row = *(src1 + i10*s10 + i11*s11 + i12*s12);

    const float * src0_row = src0 + i01*s01 + i02*s02 + i03*s03;
    block_type * dst_row_ptr = dst + (dst_row*s1 + i02*s2 + i03*s3) / sizeof(block_type);

    const float * src_block = src0_row + i00;
    block_type * dst_block = dst_row_ptr + i00 / qk;

    quantize_func(src_block, dst_block);

    GGML_UNUSED(ne10);
    GGML_UNUSED(ne11);
    GGML_UNUSED(ne12);
    GGML_UNUSED(ne13);
}

// Template dispatch function for quantized set_rows
template<typename idx_t, typename block_type, int qk, void (*quantize_func)(const float*, block_type*)>
static void set_rows_cuda_quant(
        const float * src0_d, const idx_t * src1_d, block_type * dst_d,
        const int64_t ne00, const int64_t ne01, const int64_t ne02, const int64_t ne03,
        const int64_t ne10, const int64_t ne11, const int64_t ne12, const int64_t ne13,
        const size_t nb01, const size_t nb02, const size_t nb03,
        const size_t nb10, const size_t nb11, const size_t nb12,
        const size_t nb1, const size_t nb2, const size_t nb3,
        cudaStream_t stream) {

    GGML_ASSERT(ne00 % qk == 0);
    const int64_t ne_total = (ne00 * ne01 * ne02 * ne03) / qk;
    const int num_blocks = (ne_total + CUDA_SET_ROWS_BLOCK_SIZE - 1) / CUDA_SET_ROWS_BLOCK_SIZE;
    const dim3 block_size(CUDA_SET_ROWS_BLOCK_SIZE);
    const dim3 grid_size(num_blocks);

    const int64_t s01 = nb01/sizeof(float);
    const int64_t s02 = nb02/sizeof(float);
    const int64_t s03 = nb03/sizeof(float);
    const int64_t s10 = nb10/sizeof(idx_t);
    const int64_t s11 = nb11/sizeof(idx_t);
    const int64_t s12 = nb12/sizeof(idx_t);
    const int64_t s1  = nb1;
    const int64_t s2  = nb2;
    const int64_t s3  = nb3;

    if (ne_total > 0 && ne00 > 0 && ne01 > 0 && ne02 > 0 && ne11 > 0 && ne12 > 0) {
        const uint3 ne00_fd = init_fastdiv_values((uint32_t) ne00);
        const uint3 ne01_fd = init_fastdiv_values((uint32_t) ne01);
        const uint3 ne02_fd = init_fastdiv_values((uint32_t) ne02);
        const uint3 ne11_fd = init_fastdiv_values((uint32_t) ne11);
        const uint3 ne12_fd = init_fastdiv_values((uint32_t) ne12);

        k_set_rows_quant<idx_t, block_type, qk, quantize_func><<<grid_size, block_size, 0, stream>>>(
            src0_d, src1_d, dst_d, ne_total, ne10, ne11, ne12, ne13, s01, s02, s03, s10, s11, s12, s1, s2, s3, ne00_fd,
            ne01_fd, ne02_fd, ne11_fd, ne12_fd);
    }
}

template <typename src_t, typename idx_t, typename dst_t>
static __global__ void k_set_rows(const src_t * src0_ptr,
                                  const idx_t * src1_ptr,
                                  dst_t * dst_ptr,
                                  const int64_t ne_total,
                                  const int64_t ne10,
                                  const int64_t ne11,
                                  const int64_t ne12,
                                  const int64_t ne13,
                                  const int64_t s01,
                                  const int64_t s02,
                                  const int64_t s03,
                                  const int64_t s10,
                                  const int64_t s11,
                                  const int64_t s12,
                                  const int64_t s1,
                                  const int64_t s2,
                                  const int64_t s3,
                                  const uint3   ne00,
                                  const uint3   ne01,
                                  const uint3   ne02,
                                  const uint3   ne11_fd,
                                  const uint3   ne12_fd) {
    const src_t * GGML_CUDA_RESTRICT src0 = src0_ptr;
    const idx_t * GGML_CUDA_RESTRICT src1 = src1_ptr;
    dst_t       * GGML_CUDA_RESTRICT dst  = dst_ptr;
    const int64_t i = int64_t(blockDim.x) * blockIdx.x + threadIdx.x;

    if (i >= ne_total) {
        return;
    }

    uint32_t tmp = (uint32_t) i;
    uint2    div_mod;

    div_mod           = fast_div_modulo(tmp, ne00);
    const int64_t i00 = div_mod.y;
    tmp               = div_mod.x;

    div_mod           = fast_div_modulo(tmp, ne01);
    const int64_t i01 = div_mod.y;
    tmp               = div_mod.x;

    div_mod           = fast_div_modulo(tmp, ne02);
    const int64_t i02 = div_mod.y;
    const int64_t i03 = div_mod.x;

    const int64_t i12 = fastmodulo((uint32_t) i03, ne12_fd);
    const int64_t i11 = fastmodulo((uint32_t) i02, ne11_fd);
    const int64_t i10 = i01;

    ggml_cuda_pdl_sync();
    const int64_t dst_row = *(src1 + i10*s10 + i11*s11 + i12*s12);
    ggml_cuda_pdl_lc();

    const src_t * src0_row = src0 + i01*s01 + i02*s02 + i03*s03;
    dst_t * dst_row_ptr    = dst + dst_row*s1 + i02*s2 + i03*s3;

    dst_row_ptr[i00] = ggml_cuda_cast<dst_t>(src0_row[i00]);

    GGML_UNUSED(ne10);
    GGML_UNUSED(ne11);
    GGML_UNUSED(ne12);
    GGML_UNUSED(ne13);
}

template<typename src_t, typename idx_t, typename dst_t>
static void set_rows_cuda(
        const src_t * src0_d, const idx_t * src1_d, dst_t * dst_d,
        const int64_t ne00, const int64_t ne01, const int64_t ne02, const int64_t ne03,
        const int64_t ne10, const int64_t ne11, const int64_t ne12, const int64_t ne13,
        const size_t nb01, const size_t nb02, const size_t nb03,
        const size_t nb10, const size_t nb11, const size_t nb12,
        const size_t nb1, const size_t nb2, const size_t nb3,
        cudaStream_t stream) {

    const int64_t ne_total = ne00 * ne01 * ne02 * ne03;
    const int num_blocks = (ne_total + CUDA_SET_ROWS_BLOCK_SIZE - 1) / CUDA_SET_ROWS_BLOCK_SIZE;
    const dim3 block_size(CUDA_SET_ROWS_BLOCK_SIZE);
    const dim3 grid_size(num_blocks);


    const int64_t s01 = nb01/sizeof(src_t);
    const int64_t s02 = nb02/sizeof(src_t);
    const int64_t s03 = nb03/sizeof(src_t);
    const int64_t s10 = nb10/sizeof(idx_t);
    const int64_t s11 = nb11/sizeof(idx_t);
    const int64_t s12 = nb12/sizeof(idx_t);
    const int64_t s1  = nb1/sizeof(dst_t);
    const int64_t s2  = nb2/sizeof(dst_t);
    const int64_t s3  = nb3/sizeof(dst_t);

    if (ne_total > 0 && ne00 > 0 && ne01 > 0 && ne02 > 0 && ne11 > 0 && ne12 > 0) {
        const uint3 ne00_fd = init_fastdiv_values((uint32_t) ne00);
        const uint3 ne01_fd = init_fastdiv_values((uint32_t) ne01);
        const uint3 ne02_fd = init_fastdiv_values((uint32_t) ne02);
        const uint3 ne11_fd = init_fastdiv_values((uint32_t) ne11);
        const uint3 ne12_fd = init_fastdiv_values((uint32_t) ne12);

        const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_size, block_size, 0, stream);
        ggml_cuda_kernel_launch(k_set_rows<src_t, idx_t, dst_t>, launch_params,
            src0_d, src1_d, dst_d, ne_total, ne10, ne11, ne12, ne13, s01,
            s02, s03, s10, s11, s12, s1, s2, s3, ne00_fd, ne01_fd, ne02_fd,
            ne11_fd, ne12_fd);
    }
}

template<typename src_t, typename idx_t>
static void set_rows_cuda(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    const src_t * src0_d = (const src_t *)src0->data;
    const idx_t * src1_d = (const idx_t *)src1->data;

    GGML_TENSOR_BINARY_OP_LOCALS

    cudaStream_t stream = ctx.stream();


    if (dst->type == GGML_TYPE_F32) {
        set_rows_cuda(
            src0_d, src1_d, (float*)dst->data,
            ne00, ne01, ne02, ne03,
            ne10, ne11, ne12, ne13,
            nb01, nb02, nb03,
            nb10, nb11, nb12,
            nb1, nb2, nb3,
            stream
        );
    } else if (dst->type == GGML_TYPE_F16) {
        set_rows_cuda(
            src0_d, src1_d, (half*)dst->data,
            ne00, ne01, ne02, ne03,
            ne10, ne11, ne12, ne13,
            nb01, nb02, nb03,
            nb10, nb11, nb12,
            nb1, nb2, nb3,
            stream
        );
    } else if (dst->type == GGML_TYPE_BF16) {
        set_rows_cuda(
            src0_d, src1_d, (nv_bfloat16*)dst->data,
            ne00, ne01, ne02, ne03,
            ne10, ne11, ne12, ne13,
            nb01, nb02, nb03,
            nb10, nb11, nb12,
            nb1, nb2, nb3,
            stream
        );
    } else if (dst->type == GGML_TYPE_Q4_0) {
        set_rows_cuda_quant<idx_t, block_q4_0, QK4_0, quantize_f32_q4_0_block>(
            src0_d, src1_d, (block_q4_0*)dst->data,
            ne00, ne01, ne02, ne03,
            ne10, ne11, ne12, ne13,
            nb01, nb02, nb03,
            nb10, nb11, nb12,
            nb1, nb2, nb3,
            stream
        );
    } else if (dst->type == GGML_TYPE_Q4_1) {
        set_rows_cuda_quant<idx_t, block_q4_1, QK4_1, quantize_f32_q4_1_block>(
            src0_d, src1_d, (block_q4_1*)dst->data,
            ne00, ne01, ne02, ne03,
            ne10, ne11, ne12, ne13,
            nb01, nb02, nb03,
            nb10, nb11, nb12,
            nb1, nb2, nb3,
            stream
        );
    } else if (dst->type == GGML_TYPE_Q5_0) {
        set_rows_cuda_quant<idx_t, block_q5_0, QK5_0, quantize_f32_q5_0_block>(
            src0_d, src1_d, (block_q5_0*)dst->data,
            ne00, ne01, ne02, ne03,
            ne10, ne11, ne12, ne13,
            nb01, nb02, nb03,
            nb10, nb11, nb12,
            nb1, nb2, nb3,
            stream
        );
    } else if (dst->type == GGML_TYPE_Q5_1) {
        set_rows_cuda_quant<idx_t, block_q5_1, QK5_1, quantize_f32_q5_1_block>(
            src0_d, src1_d, (block_q5_1*)dst->data,
            ne00, ne01, ne02, ne03,
            ne10, ne11, ne12, ne13,
            nb01, nb02, nb03,
            nb10, nb11, nb12,
            nb1, nb2, nb3,
            stream
        );
    } else if (dst->type == GGML_TYPE_Q8_0) {
        set_rows_cuda_quant<idx_t, block_q8_0, QK8_0, quantize_f32_q8_0_block>(
            src0_d, src1_d, (block_q8_0*)dst->data,
            ne00, ne01, ne02, ne03,
            ne10, ne11, ne12, ne13,
            nb01, nb02, nb03,
            nb10, nb11, nb12,
            nb1, nb2, nb3,
            stream
        );
    } else if (dst->type == GGML_TYPE_IQ4_NL) {
        set_rows_cuda_quant<idx_t, block_iq4_nl, QK4_NL, quantize_f32_iq4_nl_block>(
            src0_d, src1_d, (block_iq4_nl*)dst->data,
            ne00, ne01, ne02, ne03,
            ne10, ne11, ne12, ne13,
            nb01, nb02, nb03,
            nb10, nb11, nb12,
            nb1, nb2, nb3,
            stream
        );
    } else {
        GGML_ABORT("unsupported type %s", ggml_type_name(dst->type));
    }
}

template<>
void set_rows_cuda<half, int32_t>(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    const half    * src0_d = (const half *)src0->data;
    const int32_t * src1_d = (const int32_t *)src1->data;

    GGML_TENSOR_BINARY_OP_LOCALS

    cudaStream_t stream = ctx.stream();


    if (dst->type == GGML_TYPE_F16) {
        set_rows_cuda(
            src0_d, src1_d, (half*)dst->data,
            ne00, ne01, ne02, ne03,
            ne10, ne11, ne12, ne13,
            nb01, nb02, nb03,
            nb10, nb11, nb12,
            nb1, nb2, nb3,
            stream
        );
    } else {
        GGML_ABORT("unsupported type %s", ggml_type_name(dst->type));
    }
}

template<>
void set_rows_cuda<half, int64_t>(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    const half    * src0_d = (const half *)src0->data;
    const int64_t * src1_d = (const int64_t *)src1->data;

    GGML_TENSOR_BINARY_OP_LOCALS

    cudaStream_t stream = ctx.stream();


    if (dst->type == GGML_TYPE_F16) {
        set_rows_cuda(
            src0_d, src1_d, (half*)dst->data,
            ne00, ne01, ne02, ne03,
            ne10, ne11, ne12, ne13,
            nb01, nb02, nb03,
            nb10, nb11, nb12,
            nb1, nb2, nb3,
            stream
        );
    } else {
        GGML_ABORT("unsupported type %s", ggml_type_name(dst->type));
    }
}


void ggml_cuda_op_set_rows(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    GGML_ASSERT(src0->type == GGML_TYPE_F32 || (src0->type == GGML_TYPE_F16 && dst->type == GGML_TYPE_F16));
    GGML_ASSERT(src1->type == GGML_TYPE_I64 || src1->type == GGML_TYPE_I32);

    if (src0->type == GGML_TYPE_F32) {
        if (src1->type == GGML_TYPE_I64) {
            set_rows_cuda<float, int64_t>(ctx, src0, src1, dst);
        } else {
            set_rows_cuda<float, int32_t>(ctx, src0, src1, dst);
        }
    } else if (src0->type == GGML_TYPE_F16) {
        if (src1->type == GGML_TYPE_I64) {
            set_rows_cuda<half, int64_t>(ctx, src0, src1, dst);
        } else {
            set_rows_cuda<half, int32_t>(ctx, src0, src1, dst);
        }
    } else {
        GGML_ABORT("unsupported type %s", ggml_type_name(src0->type));
    }
}

// ---- daily4b small_fuse (2026-10-14) ----
// M6: two quantized SET_ROWS (17a's K and V cache rows, q8_0) in one launch; each 32-value block runs k_set_rows_quant's code.
struct sf_set_rows_args {
    const float * src0; const int64_t * src1; block_q8_0 * dst; int64_t ne_total;
    int64_t s01, s02, s03, s10, s11, s12, s1, s2, s3;
    uint3 ne00, ne01, ne02, ne11_fd, ne12_fd;
};

static __device__ __forceinline__ void sf_set_rows_one(const sf_set_rows_args & a, const int64_t i) {
    const int64_t i_base = i * QK8_0;
    uint32_t      tmp    = (uint32_t) i_base;
    uint2         div_mod;

    div_mod           = fast_div_modulo(tmp, a.ne00);
    const int64_t i00 = div_mod.y;
    tmp               = div_mod.x;

    div_mod           = fast_div_modulo(tmp, a.ne01);
    const int64_t i01 = div_mod.y;
    tmp               = div_mod.x;

    div_mod           = fast_div_modulo(tmp, a.ne02);
    const int64_t i02 = div_mod.y;
    const int64_t i03 = div_mod.x;

    const int64_t i12 = fastmodulo((uint32_t) i03, a.ne12_fd);
    const int64_t i11 = fastmodulo((uint32_t) i02, a.ne11_fd);
    const int64_t i10 = i01;

    const int64_t dst_row = *(a.src1 + i10*a.s10 + i11*a.s11 + i12*a.s12);

    const float * src0_row = a.src0 + i01*a.s01 + i02*a.s02 + i03*a.s03;
    block_q8_0 * dst_row_ptr = a.dst + (dst_row*a.s1 + i02*a.s2 + i03*a.s3) / sizeof(block_q8_0);

    const float * src_block = src0_row + i00;
    block_q8_0 * dst_block = dst_row_ptr + i00 / QK8_0;

    quantize_f32_q8_0_block(src_block, dst_block);
}

// daily4b attn_fuse: sf_set_rows_one with the block's source taken as the Hadamard rotation (n = 64) of raw rows at the same offsets
static __device__ __forceinline__ void sf_set_rows_one_vhd(const sf_set_rows_args & a, const int64_t i, const float * hv_base, const float * raw_base,
                                                           const float scale) {
    const int64_t i_base = i * QK8_0;
    uint32_t      tmp    = (uint32_t) i_base;
    uint2         div_mod;

    div_mod           = fast_div_modulo(tmp, a.ne00);
    const int64_t i00 = div_mod.y;
    tmp               = div_mod.x;

    div_mod           = fast_div_modulo(tmp, a.ne01);
    const int64_t i01 = div_mod.y;
    tmp               = div_mod.x;

    div_mod           = fast_div_modulo(tmp, a.ne02);
    const int64_t i02 = div_mod.y;
    const int64_t i03 = div_mod.x;

    const int64_t i12 = fastmodulo((uint32_t) i03, a.ne12_fd);
    const int64_t i11 = fastmodulo((uint32_t) i02, a.ne11_fd);
    const int64_t i10 = i01;

    const int64_t dst_row = *(a.src1 + i10*a.s10 + i11*a.s11 + i12*a.s12);

    const float * src0_row = a.src0 + i01*a.s01 + i02*a.s02 + i03*a.s03;
    block_q8_0 * dst_row_ptr = a.dst + (dst_row*a.s1 + i02*a.s2 + i03*a.s3) / sizeof(block_q8_0);

    const float * src_block = src0_row + i00;
    block_q8_0 * dst_block = dst_row_ptr + i00 / QK8_0;

    const int64_t off = src_block - hv_base;   // this block's place in the Hadamard node's output = in its input
    const float * raw = raw_base + (off & ~(int64_t) 63);
    float r[64];
#pragma unroll
    for (int e = 0; e < 64; ++e) { r[e] = raw[e] * scale; }
#pragma unroll
    for (int h = 1; h < 64; h <<= 1) {
#pragma unroll
        for (int e = 0; e < 64; ++e) {
            if ((e & h) == 0) { const float x = r[e], y = r[e + h]; r[e] = x + y; r[e + h] = x - y; }
        }
    }
    if ((off & 63) == 0) { quantize_f32_q8_0_block(r, dst_block); }
    else                 { quantize_f32_q8_0_block(r + 32, dst_block); }
}
static __global__ void sf_set_rows_q8_0_pair_vhd(const sf_set_rows_args a, const sf_set_rows_args b, const float * hv_base, const float * raw_base,
                                                 const float scale) {
    const int64_t i = int64_t(blockDim.x) * blockIdx.x + threadIdx.x;
    if (i < a.ne_total) {
        sf_set_rows_one(a, i);
    } else if (i - a.ne_total < b.ne_total) {
        sf_set_rows_one_vhd(b, i - a.ne_total, hv_base, raw_base, scale);
    }
}
static __global__ void sf_set_rows_q8_0_pair(const sf_set_rows_args a, const sf_set_rows_args b) {
    const int64_t i = int64_t(blockDim.x) * blockIdx.x + threadIdx.x;
    if (i < a.ne_total) {
        sf_set_rows_one(a, i);
    } else if (i - a.ne_total < b.ne_total) {
        sf_set_rows_one(b, i - a.ne_total);
    }
}

static sf_set_rows_args sf_set_rows_make(const ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0], * src1 = dst->src[1];
    sf_set_rows_args a;
    a.src0 = (const float *) src0->data; a.src1 = (const int64_t *) src1->data; a.dst = (block_q8_0 *) dst->data;
    a.ne_total = (src0->ne[0] * src0->ne[1] * src0->ne[2] * src0->ne[3]) / QK8_0;
    a.s01 = src0->nb[1] / sizeof(float); a.s02 = src0->nb[2] / sizeof(float); a.s03 = src0->nb[3] / sizeof(float);
    a.s10 = src1->nb[0] / sizeof(int64_t); a.s11 = src1->nb[1] / sizeof(int64_t); a.s12 = src1->nb[2] / sizeof(int64_t);
    a.s1 = dst->nb[1]; a.s2 = dst->nb[2]; a.s3 = dst->nb[3];
    a.ne00 = init_fastdiv_values((uint32_t) src0->ne[0]); a.ne01 = init_fastdiv_values((uint32_t) src0->ne[1]);
    a.ne02 = init_fastdiv_values((uint32_t) src0->ne[2]);
    a.ne11_fd = init_fastdiv_values((uint32_t) src1->ne[1]); a.ne12_fd = init_fastdiv_values((uint32_t) src1->ne[2]);
    return a;
}

// the stock launch skips a SET_ROWS with any empty dimension; the matcher only pairs two non-empty ones (sf_set_rows_ok)
bool ggml_cuda_sf_set_rows_ok(const ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0], * src1 = dst->src[1];
    return dst->type == GGML_TYPE_Q8_0 && src0 && src1 && src0->type == GGML_TYPE_F32 && src1->type == GGML_TYPE_I64
        && src0->ne[0] % QK8_0 == 0 && src0->ne[0] > 0 && src0->ne[1] > 0 && src0->ne[2] > 0 && src0->ne[3] > 0
        && src1->ne[1] > 0 && src1->ne[2] > 0;
}

void ggml_cuda_sf_set_rows_q8_0_pair(ggml_backend_cuda_context & ctx, const ggml_tensor * a, const ggml_tensor * b) {
    const sf_set_rows_args aa = sf_set_rows_make(a), bb = sf_set_rows_make(b);
    const int64_t n = aa.ne_total + bb.ne_total;
    const int num_blocks = (n + CUDA_SET_ROWS_BLOCK_SIZE - 1) / CUDA_SET_ROWS_BLOCK_SIZE;
    sf_set_rows_q8_0_pair<<<num_blocks, CUDA_SET_ROWS_BLOCK_SIZE, 0, ctx.stream()>>>(aa, bb);
}

// ---- daily4b small_more (2026-10-14) ----
// M7: two float SET_ROWS (a float K and V cache, e.g. the DFlash helper's) in one launch; each element exactly as k_set_rows.
template <typename dst_t>
struct sf_set_rows_fargs {
    const float * src0; const int64_t * src1; dst_t * dst; int64_t ne_total;
    int64_t s01, s02, s03, s10, s11, s12, s1, s2, s3;
    uint3 ne00, ne01, ne02, ne11_fd, ne12_fd;
};

template <typename dst_t>
static __device__ __forceinline__ void sf_set_rows_fone(const sf_set_rows_fargs<dst_t> & a, const int64_t i) {
    uint32_t tmp = (uint32_t) i;
    uint2    div_mod;

    div_mod           = fast_div_modulo(tmp, a.ne00);
    const int64_t i00 = div_mod.y;
    tmp               = div_mod.x;

    div_mod           = fast_div_modulo(tmp, a.ne01);
    const int64_t i01 = div_mod.y;
    tmp               = div_mod.x;

    div_mod           = fast_div_modulo(tmp, a.ne02);
    const int64_t i02 = div_mod.y;
    const int64_t i03 = div_mod.x;

    const int64_t i12 = fastmodulo((uint32_t) i03, a.ne12_fd);
    const int64_t i11 = fastmodulo((uint32_t) i02, a.ne11_fd);
    const int64_t i10 = i01;

    const int64_t dst_row = *(a.src1 + i10*a.s10 + i11*a.s11 + i12*a.s12);

    const float * src0_row    = a.src0 + i01*a.s01 + i02*a.s02 + i03*a.s03;
    dst_t       * dst_row_ptr = a.dst + dst_row*a.s1 + i02*a.s2 + i03*a.s3;

    dst_row_ptr[i00] = ggml_cuda_cast<dst_t>(src0_row[i00]);
}

template <typename dst_t>
static __global__ void sf_set_rows_fpair(const sf_set_rows_fargs<dst_t> a, const sf_set_rows_fargs<dst_t> b) {
    const int64_t i = int64_t(blockDim.x) * blockIdx.x + threadIdx.x;
    if (i < a.ne_total) {
        sf_set_rows_fone(a, i);
    } else if (i - a.ne_total < b.ne_total) {
        sf_set_rows_fone(b, i - a.ne_total);
    }
}

template <typename dst_t>
static sf_set_rows_fargs<dst_t> sf_set_rows_fmake(const ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0], * src1 = dst->src[1];
    sf_set_rows_fargs<dst_t> a;
    a.src0 = (const float *) src0->data; a.src1 = (const int64_t *) src1->data; a.dst = (dst_t *) dst->data;
    a.ne_total = src0->ne[0] * src0->ne[1] * src0->ne[2] * src0->ne[3];
    a.s01 = src0->nb[1] / sizeof(float); a.s02 = src0->nb[2] / sizeof(float); a.s03 = src0->nb[3] / sizeof(float);
    a.s10 = src1->nb[0] / sizeof(int64_t); a.s11 = src1->nb[1] / sizeof(int64_t); a.s12 = src1->nb[2] / sizeof(int64_t);
    a.s1 = dst->nb[1] / sizeof(dst_t); a.s2 = dst->nb[2] / sizeof(dst_t); a.s3 = dst->nb[3] / sizeof(dst_t);
    a.ne00 = init_fastdiv_values((uint32_t) src0->ne[0]); a.ne01 = init_fastdiv_values((uint32_t) src0->ne[1]);
    a.ne02 = init_fastdiv_values((uint32_t) src0->ne[2]);
    a.ne11_fd = init_fastdiv_values((uint32_t) src1->ne[1]); a.ne12_fd = init_fastdiv_values((uint32_t) src1->ne[2]);
    return a;
}

bool ggml_cuda_sf_set_rows_fok(const ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0], * src1 = dst->src[1];
    return (dst->type == GGML_TYPE_F32 || dst->type == GGML_TYPE_F16) && src0 && src1 && src0->type == GGML_TYPE_F32 &&
        src1->type == GGML_TYPE_I64 && src0->ne[0] > 0 && src0->ne[1] > 0 && src0->ne[2] > 0 && src0->ne[3] > 0 &&
        src1->ne[1] > 0 && src1->ne[2] > 0 && dst->nb[1] % ggml_type_size(dst->type) == 0;
}

void ggml_cuda_sf_set_rows_fpair(ggml_backend_cuda_context & ctx, const ggml_tensor * a, const ggml_tensor * b) {
    if (a->type == GGML_TYPE_F16) {
        const auto aa = sf_set_rows_fmake<half>(a), bb = sf_set_rows_fmake<half>(b);
        const int64_t n = aa.ne_total + bb.ne_total;
        sf_set_rows_fpair<half><<<(n + CUDA_SET_ROWS_BLOCK_SIZE - 1) / CUDA_SET_ROWS_BLOCK_SIZE, CUDA_SET_ROWS_BLOCK_SIZE, 0, ctx.stream()>>>(aa, bb);
    } else {
        const auto aa = sf_set_rows_fmake<float>(a), bb = sf_set_rows_fmake<float>(b);
        const int64_t n = aa.ne_total + bb.ne_total;
        sf_set_rows_fpair<float><<<(n + CUDA_SET_ROWS_BLOCK_SIZE - 1) / CUDA_SET_ROWS_BLOCK_SIZE, CUDA_SET_ROWS_BLOCK_SIZE, 0, ctx.stream()>>>(aa, bb);
    }
}

// daily4b attn_fuse: a = the K SET_ROWS as M6, b = the V SET_ROWS whose source (a view of the Hadamard node's output at hv_base) is worked
// out from raw_base (the node's input, same layout); n = 64
void ggml_cuda_sf_set_rows_q8_0_pair_vhd(ggml_backend_cuda_context & ctx, const ggml_tensor * a, const ggml_tensor * b, const float * hv_base,
                                         const float * raw_base) {
    const sf_set_rows_args aa = sf_set_rows_make(a), bb = sf_set_rows_make(b);
    const int64_t n = aa.ne_total + bb.ne_total;
    const int num_blocks = (n + CUDA_SET_ROWS_BLOCK_SIZE - 1) / CUDA_SET_ROWS_BLOCK_SIZE;
    const float scale = 1 / sqrtf(64);   // as fwht.cu
    sf_set_rows_q8_0_pair_vhd<<<num_blocks, CUDA_SET_ROWS_BLOCK_SIZE, 0, ctx.stream()>>>(aa, bb, hv_base, raw_base, scale);
}
