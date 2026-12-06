#pragma once
// daily4b card_walk (2026-10-18, DAILY4B_CARD_WALK=1): 17a's tree walk on the card, right behind the tree check, so the commit is
// queued before the check ends (not after the processor walked). Shared by llama and the CUDA/HIP backend.
#include <stdint.h>
#define GGML_D4B_WALK_MAX_NODES 16
#define GGML_D4B_WALK_MAX_EOG   32
struct ggml_d4b_walk_args {
    const int32_t * picks[GGML_D4B_WALK_MAX_NODES];   // 17a's pick at each node's row (card memory, one int each)
    int32_t parent[GGML_D4B_WALK_MAX_NODES];          // each node's parent (node 0 = the root)
    int32_t tok[GGML_D4B_WALK_MAX_NODES];             // each node's guess (node 0 unused)
    int32_t n;                                        // nodes
    int32_t n_eog;
    int32_t eog[GGML_D4B_WALK_MAX_EOG];               // end-of-generation tokens: the walk stops at one (as the processor's walk)
};
// the walk's result in pinned host memory (seq written last)
struct ggml_d4b_walk_result {
    volatile int32_t seq;
    volatile int32_t n_path;
    volatile int32_t path[GGML_D4B_WALK_MAX_NODES];
};
