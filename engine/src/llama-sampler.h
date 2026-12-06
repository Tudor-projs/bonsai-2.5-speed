#pragma once

#include "llama.h"

#include <vector>

struct llama_vocab;
struct llama_grammar;

// sampler chain

struct llama_sampler_chain {
    llama_sampler_chain_params params;

    // has .backend_init() been called?
    bool is_init = false;

    uint32_t n_nodes = 0;

    struct info {
        bool is_backend;

        llama_sampler * ptr;
    };

    std::vector<info> samplers;

    // pre-allocated buffer for llama_sampler_sample to avoid repeated allocations
    std::vector<llama_token_data> cur;

    // timing

    mutable int64_t t_sample_us;

    mutable int32_t n_sample;
};

uint32_t llama_sampler_backend_n_nodes(const llama_sampler * sampler);

// checkspeed (2026-10-11): row-batched backend sampling for the common chain (top_k -> top_p -> min_p -> temp -> dist)
struct llama_sampler_group_spec {
    int32_t k        = 0;
    float   p        = -1.0f; // < 0: no top_p
    float   min_p    = -1.0f; // < 0: no min_p
    float   temp     = 1.0f;
    bool    has_temp = false;
    bool    greedy   = false; // daily4b greedy_group: top_k -> greedy (no dist)
    const struct llama_sampler * bias = nullptr;   // daily4b bias_group: the chain's leading logit_bias sampler (the same object = the same biases)

    bool operator==(const llama_sampler_group_spec & o) const {
        return k == o.k && p == o.p && min_p == o.min_p && temp == o.temp && has_temp == o.has_temp && greedy == o.greedy && bias == o.bias;
    }
};

struct llama_sampler_group_out {
    struct ggml_tensor * sampled    = nullptr; // [1, n] i32
    struct ggml_tensor * probs      = nullptr; // [k, n]
    struct ggml_tensor * logits     = nullptr; // [k, n]
    struct ggml_tensor * candidates = nullptr; // [k, n] i32
};

// true if the chain is fully on the backend and has exactly the common form (empty samplers ignored)
bool llama_sampler_group_spec_get(const struct llama_sampler * chain, llama_sampler_group_spec & spec);

// the chains' ops once on logits [n_vocab, n] (one row per chain); registers each chain's dist random number row
void llama_sampler_group_apply(const std::vector<struct llama_sampler *> & chains, const llama_sampler_group_spec & spec,
                               struct ggml_context * ctx, struct ggml_tensor * logits, llama_sampler_group_out & out);
void llama_sampler_backend_begin(llama_sampler * sampler);

struct llama_sampler * llama_sampler_init_dry_testing(
        float   dry_multiplier,
        float   dry_base,
        int32_t dry_allowed_length,
        int32_t dry_penalty_last_n,
        const std::vector<std::vector<llama_token>> & seq_breakers);
