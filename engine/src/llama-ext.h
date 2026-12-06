#pragma once

// this is a staging header for new llama.cpp API
// breaking changes and C++ are allowed. everything here should be considered WIP
// try as much as possible to not include this header in the rest of the codebase

#include "llama.h"

#include <cstdint>
#include <map>

// Reserve a new compute graph. It is valid until the next call to llama_graph_reserve.
LLAMA_API struct ggml_cgraph * llama_graph_reserve(
        struct llama_context * ctx,
        uint32_t n_tokens,
        uint32_t n_seqs,
        uint32_t n_outputs);

// Get the default ggml_type for a given ftype.
LLAMA_API ggml_type llama_ftype_get_default_type(llama_ftype ftype);

struct quantize_state_impl;

LLAMA_API quantize_state_impl * llama_quant_init(
        const llama_model * model,
        const llama_model_quantize_params * params);

LLAMA_API void llama_quant_free(quantize_state_impl * qs);

// Descriptor for constructing a mock model for quantization testing.
struct llama_quant_model_desc {
    const char * architecture;
    uint32_t n_embd;
    uint32_t n_ff;
    uint32_t n_layer;
    uint32_t n_head;
    uint32_t n_head_kv;
    uint32_t n_expert;
    uint32_t n_embd_head_k;
    uint32_t n_embd_head_v;
};

// Create a mock model from a metadata descriptor (for testing).
// The returned model must be freed with llama_model_free().
LLAMA_API llama_model * llama_quant_model_from_metadata(const llama_quant_model_desc * desc);

// Returns true if this tensor should be quantized (based on name, dims, params).
LLAMA_API bool llama_quant_tensor_allows_quantization(
        const quantize_state_impl * qs,
        const ggml_tensor * tensor);

// Compute quantization type assignments for a list of tensors.
// All tensors should be quantizable (use llama_quant_tensor_allows_quantization to filter).
// result_types: caller-allocated array of n_tensors elements, filled with assigned types.
LLAMA_API void llama_quant_compute_types(
        quantize_state_impl * qs,
        llama_ftype ftype,
        ggml_tensor ** tensors,
        ggml_type * result_types,
        size_t n_tensors);

//
// device memory querying
//

// "memory" as in physical memory for a buffer type, in bytes
struct llama_memory_breakdown_data {
    size_t model   = 0; // memory allocated for the model
    size_t context = 0; // memory allocated for the context
    size_t compute = 0; // memory allocated for temporary compute buffers

    size_t total() const {
        return model + context + compute;
    }
};

struct llama_device_memory_data {
    int64_t total;
    int64_t free;
    llama_memory_breakdown_data mb;
};

// TODO: convert to C-style data structure
using llama_memory_breakdown = std::map<ggml_backend_buffer_type_t, llama_memory_breakdown_data>;

LLAMA_API int32_t llama_model_n_expert (const struct llama_model * model);
LLAMA_API int32_t llama_model_n_devices(const struct llama_model * model);

LLAMA_API ggml_backend_dev_t llama_model_get_device(const struct llama_model * model, int i);

LLAMA_API llama_memory_breakdown llama_get_memory_breakdown(const struct llama_context * ctx);

// Set whether the context outputs nextn embeddings or not
// If masked == true,  output the embeddings only for the tokens with batch.logits != 0
// If masked == false, output the embeddings for all tokens in the batch regardless of batch.logits
LLAMA_API void llama_set_embeddings_nextn(struct llama_context * ctx, bool value, bool masked);

// Select which appended NextN block the DECODER_MTP graph runs (offset past
// the trunk: il = n_layer() + offset). Used by the speculative NextN driver to
// chain multiple trained NextN heads. Default 0 (first head).
LLAMA_API void llama_set_nextn_layer_offset(struct llama_context * ctx, int32_t offset);

// mirrors:
// LLAMA_API float * llama_get_embeddings(struct llama_context * ctx);
LLAMA_API float * llama_get_embeddings_nextn(struct llama_context * ctx);

// LLAMA_API float * llama_get_embeddings_ith(struct llama_context * ctx, int32_t i);
LLAMA_API float * llama_get_embeddings_nextn_ith(struct llama_context * ctx, int32_t i);

// Set whether the context outputs the input embeddings of a specific layer
LLAMA_API void llama_set_embeddings_layer_inp(struct llama_context * ctx, uint32_t lid, bool value);

// mirrors:
// LLAMA_API float * llama_get_embeddings(struct llama_context * ctx);
LLAMA_API float * llama_get_embeddings_layer_inp(struct llama_context * ctx, uint32_t lid);

LLAMA_API llama_context * llama_get_ctx_other(struct llama_context * ctx);

// daily4b dflash_oncard: the next decode of ctx takes its input token slots [first, first + n) (single-ubatch decodes) from the
// token ids that ctx_src's card-side sampler picked in ctx_src's last decode (output rows src_first .. src_first + n - 1), card
// to card, without waiting for ctx_src. The batch holds `placeholder` in those slots. Falls back to waiting for ctx_src and
// copying through the processor when that is not possible. ctx_src == NULL clears a pending hand-off.
LLAMA_API void llama_set_next_tokens_from_sampled(struct llama_context * ctx, struct llama_context * ctx_src,
                                                  int32_t first, int32_t src_first, int32_t n, llama_token placeholder);

// daily4b dflash_takein: the next decode of ctx (an embedding batch of n_rows rows, each n_layers * n_embd(ctx_src) wide) takes
// its rows from ctx_src's last decode: row r = [input of layer layer_ids[0] at ctx_src's token src_row0 + r | layer_ids[1] | ...],
// card to card (ordered behind ctx_src's queued work). Falls back to ctx_src's extracted layer inputs through the processor.
LLAMA_API void llama_set_next_embd_from_layer_inp(struct llama_context * ctx, struct llama_context * ctx_src,
                                                  const int32_t * layer_ids, int32_t n_layers, int32_t src_row0, int32_t n_rows);
// daily4b tree_fast: the same, row r taken from ctx_src's token rows[r] (e.g. a tree's kept path)
LLAMA_API void llama_set_next_embd_from_layer_inp_rows(struct llama_context * ctx, struct llama_context * ctx_src,
                                                       const int32_t * layer_ids, int32_t n_layers, const int32_t * rows, int32_t n_rows);

// daily4b dflash_c2: ctx (a DFlash helper) is about to decode a guess block of n_guess + 1 tokens for seq_id at positions
// pos0 + n_guess + 1 + i, i.e. as if all n_guess guesses that ctx_tgt's last decode checked (from pos0, picks made on the card)
// were accepted. On the card, right before that decode's graph: a = how many guesses ctx_tgt accepted, the block's first token
// = ctx_tgt's pick at row a, positions moved to pos0 + a + 1 + i, KQ masks fixed (cells of guesses not accepted hidden). Also
// keeps the cache from reusing cells the real positions still see. Needs DAILY4B_SHARED_QUEUE=1. false = nothing armed.
// After the decode call llama_dflash_c2_done: true = the card step was set up for it (else the block is not usable).
LLAMA_API bool    llama_dflash_c2_arm   (struct llama_context * ctx, struct llama_context * ctx_tgt, llama_seq_id seq_id, llama_pos pos0, int32_t n_guess,
                                         const llama_token * guesses);   // the n_guess guesses ctx_tgt checked (its tokens 1 .. n_guess)
LLAMA_API bool    llama_dflash_c2_done  (struct llama_context * ctx);
// debug (DAILY4B_DFLASH_C2_DEBUG): the last card step's dump [a, picks[0..15], guesses[0..14]] (waits for the card); -1 if unknown
LLAMA_API int32_t llama_dflash_c2_dbg   (struct llama_context * ctx, int32_t * out, int32_t n);

//
// model/context data extraction
//

LLAMA_API int32_t llama_model_dflash_selector_top_k(const struct llama_model * model);

// returns pointer to the target-model layer indices
LLAMA_API const int32_t * llama_model_target_layer_ids  (const struct llama_model * model);
// returns the number of extracted layers from target model
LLAMA_API uint32_t        llama_model_target_layer_ids_n(const struct llama_model * model);

// retrieves the whole token embedding matrix in F32 format (n_embd * n_vocab)
// returns total number of elements or 0 on error
// if out is nullptr, returns the number of tokens without writing to out
// caller must allocate enough memory for out before calling
LLAMA_API uint32_t llama_model_get_tok_embd(const struct llama_model * model, float * out);

// daily4b card_walk (DAILY4B_CARD_WALK=1): right after a tree check's decode (llama_set_tree), queue 17a's tree walk (its picks
// made on the card; the same rule as common_sampler_sample_and_accept_tree) and the commit behind it on the card, so the commit
// does not wait for the processor. idxs / draft as for the walk (n nodes, n - 1 guesses). The next reads of this context's outputs
// wait for the walk only; llama_tree_commit then checks the processor's path against the card's (abort if different) and only
// updates the cache's bookkeeping. 0 = queued, 1 = off, < 0 = not possible (the processor commits as before).
LLAMA_API int32_t llama_tree_commit_prequeue(llama_context * ctx, llama_seq_id seq_id, const int32_t * idxs, const llama_token * draft, int32_t n);
// daily4b check_prequeue (DAILY4B_CHECK_PREQUEUE=1): queue 17a's next tree check (n_rows rows) on the card now, released when its
// tree is built (its decode); 0 = queued. _cancel: a queued check that will not come (released with harmless inputs)
LLAMA_API int32_t llama_check_prequeue(llama_context * ctx, int32_t n_rows);
LLAMA_API void    llama_check_prequeue_cancel(llama_context * ctx);
// daily4b check_prequeue tree mode (DAILY4B_PQ_TREE=1): the same, released by the card's tree of ctx_dft's last guess block (output
// rows beg + 1 .. beg + n_depth), the root id_last at pos0
// daily4b path_sel (DAILY4B_PATH_SEL): the tree's path selector scores for ctx_dft's last guess block, [depth][parent rank][child rank]
LLAMA_API int32_t llama_d4b_sel_inc(llama_context * ctx_dft, llama_token id_last, int32_t beg, int32_t n_depth, float * out);
LLAMA_API int32_t llama_check_prequeue_tree(llama_context * ctx, llama_context * ctx_dft, int32_t n_rows, int32_t n_depth,
                                            llama_token id_last, llama_pos pos0, int32_t beg);
