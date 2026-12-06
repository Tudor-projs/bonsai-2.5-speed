#pragma once
// daily4b check_prequeue tree mode (2026-10-19, DAILY4B_PQ_TREE=1): what llama hands the card for 17a's next tree check
// (ggml_backend_cuda_pq what = 6). The card builds the tree from the helper's top guesses right after its guess block (the same
// steps as tree_draft + llama_tree_build), the check's own inputs from it, and releases the check; the processor checks every input.
#include <stdint.h>
#define GGML_D4B_PQT_MAX_DEPTH 16
#define GGML_D4B_PQT_MAX_ROWS  16
#define GGML_D4B_PQT_MAX_UNI   64
struct ggml_d4b_pq_tree {
    int32_t n_rows;      // rows of the check (root + guesses)
    int32_t n_depth;     // block positions the helper guessed
    int32_t id_last;     // the root's token
    int32_t pos0;        // the root's position
    int32_t d_conv;      // short conv window
    int32_t n_kv;        // cache window of the check's mask
    const int32_t * cand_ids[GGML_D4B_PQT_MAX_DEPTH];     // card memory: the helper's top candidates per depth, in its order
    const float   * cand_logits[GGML_D4B_PQT_MAX_DEPTH];
    int32_t cand_n[GGML_D4B_PQT_MAX_DEPTH];
    int64_t cells[GGML_D4B_PQT_MAX_ROWS];                 // the cache cells the check's rows will get
    const uint16_t * mask_row;                            // host memory: n_kv mask values (f16 bits) every row has outside its own cells
    int32_t n_uniforms;
    float   uniforms[GGML_D4B_PQT_MAX_UNI];               // the sampler's next draws
};
