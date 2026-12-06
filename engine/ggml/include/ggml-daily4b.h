#pragma once
// daily4b dflash_c2 (2026-10-14): parameters of the card step before a DFlash guess block that was queued before the CPU knew how
// many of the target's guesses were accepted (llama_dflash_c2_arm). Shared by llama and the CUDA/HIP backend.
#include <stdint.h>

#define GGML_D4B_C2_MAX_CAND  64
#define GGML_D4B_C2_MAX_GUESS 15
#define GGML_D4B_C2_DBG_N     32    // debug dump: a, picks[0..15], guesses[0..14]

struct ggml_d4b_c2_mask {
    void *  data;                           // the mask's card copy, [n_kv, n_tok] (row i = block token i), F16 or F32
    int32_t n_kv;
    int32_t is_f16;
    int32_t causal;                         // drop cells after the query position
    int32_t swa;                            // standard sliding window: drop when q - p >= n_swa (unless span_full and p >= block start)
    int32_t n_swa;
    int32_t span_full;
    int32_t n_cand;
    int32_t col [GGML_D4B_C2_MAX_CAND];     // mask columns (cells) whose value can depend on a
    int32_t cpos[GGML_D4B_C2_MAX_CAND];     // their stored positions (block cells: at the all-accepted positions)
};

struct ggml_d4b_c2_params {
    const int32_t * picks[GGML_D4B_C2_MAX_GUESS + 1];   // the target's pick per checked row (one int each, card memory)
    int32_t   guess[GGML_D4B_C2_MAX_GUESS]; // the guesses the target checked (its tokens 1 .. n_guess), from the CPU
    int32_t   n_guess;                      // guesses checked; the block has n_guess + 1 tokens
    int32_t   pos0;                         // position of the target's first checked token
    int32_t * tok;                          // the block's token input (card copy); row 0 = the target's pick at row a
    int32_t * pos;                          // the block's position input (card copy), n_pos_sect sections of n_tok
    int32_t   n_tok;
    int32_t   n_pos_sect;
    int32_t   n_mask;
    struct ggml_d4b_c2_mask m[2];
};

// daily4b tree_bcommit (2026-10-17): the tree commit of every recurrent layer at once (llama_tree_commit -> "ggml_backend_cuda_tree_commit_batch")
struct ggml_d4b_commit_layer {
    const float * k, * v, * g, * b;   // the tree pass's per-node inputs (k uses q's strides)
    const float * s0;                 // the starting state (the cache row the tree pass read)
    float *       s1;                 // the state after the path (the cache row it goes to)
    const float * cx;                 // conv rows [C, dc-1+n]: the committed conv state, then every node
    float *       cdst;               // the conv state after the path [dc-1, C]
    int64_t sq1, sq2, sv1, sv2, sb1, sb2, ccx;   // strides in floats
};
struct ggml_d4b_commit_args {
    int32_t path[16];   // the kept nodes, root first
    int32_t n_path;
    int32_t cidx[8];    // the conv rows that make the state after the path
    int32_t n_cidx;     // d_conv - 1
    int32_t H;          // value heads
    int32_t neqk1;      // key heads
    int64_t C;          // conv channels
    int32_t n_layers;
};
