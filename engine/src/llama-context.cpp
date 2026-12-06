#include <atomic>
#include <cstdio>
#include <atomic>
#include <cstdio>
#include "llama-context.h"
#include "llama-tree.h"   // daily4b tree
#include "ggml-daily4b.h"   // daily4b tree_bcommit
#include "llama-memory-hybrid.h"
#include "llama-memory-recurrent.h"
#include "llama-kv-cache.h"
#include "ggml-alloc.h"

#include <algorithm>

#include "ggml.h"
#include "llama-arch.h"
#include "llama-graph.h"
#include "llama-impl.h"
#include "llama-batch.h"
#include "llama-io.h"
#include "llama-memory.h"
#include "llama-mmap.h"
#include "llama-model.h"
#include "llama-ext.h"
#include "llama-sampler.h"
#include "llama.h"

#include <cinttypes>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <unordered_map>
// codex_r4: eligibility is per decoding thread; ordinary and target paths stay off.
thread_local int g_d4b_helper_replay_scope = 0;
static int d4b_helper_replay_mode() {
    static const int mode = [] { const char * s=getenv("DAILY4B_HELPER_REPLAY"); return s ? atoi(s) : 0; }();
    return mode == 1 || mode == 2 ? mode : 0;
}
struct d4b_helper_replay_scope_guard {
    int saved;
    d4b_helper_replay_scope_guard(int mode) : saved(g_d4b_helper_replay_scope) { g_d4b_helper_replay_scope=mode; }
    ~d4b_helper_replay_scope_guard() { g_d4b_helper_replay_scope=saved; }
};
// daily4b hip_rt cpu_tl: timeline marks into ggml-hip's recorder (DAILY4B_CPU_TL=1)
typedef void (*d4b_tl_mark_fn)(const char *, long long);
static d4b_tl_mark_fn d4b_tl_mark_get() {
    static const d4b_tl_mark_fn fn = []() -> d4b_tl_mark_fn {
        const char * v = getenv("DAILY4B_CPU_TL");
        if (!v || atoi(v) != 1) { return nullptr; }
        ggml_backend_reg_t r = ggml_backend_reg_by_name("ROCm");
        if (!r) { r = ggml_backend_reg_by_name("CUDA"); }
        return r ? (d4b_tl_mark_fn) ggml_backend_reg_get_proc_address(r, "ggml_backend_d4b_tl_mark") : nullptr;
    }();
    return fn;
}
#define D4B_TL(name, a) do { if (d4b_tl_mark_fn f_ = d4b_tl_mark_get()) { f_(name, (long long) (a)); } } while (0)
struct d4b_tl_end { const char * n; ~d4b_tl_end() { D4B_TL(n, 0); } };
// daily4b path_sel: which helper guess block the card's tree scored last (llama_check_prequeue_tree; a helper decode clears it)
struct d4b_sel_tag_t { const llama_context * ctx_dft = nullptr; int32_t id_last = -1, beg = 0, n_depth = 0; bool valid = false; };
static d4b_sel_tag_t & d4b_sel_tag() { static d4b_sel_tag_t t; return t; }
int g_d4b_embd_dead = 0;   // daily4b embd_skip: this decode's feature rows are placeholders the card overwrites (llama-batch.cpp, llama-graph.cpp)

//
// llama_context
//

// check that each folded weight in the graph gets its Hadamard transform, and each latent lookup gets the inverse
// without this check, an arch that skips the transform helpers loads and computes wrong results
static void llama_verify_hadamard_graph(
        ggml_cgraph * gf,
        const llama_hadamard_rotations & rotations,
        const llama_hadamard_rotations & inverses) {
    // daily4b_bonsai: this engine has no MoE expert cache, so the folded weights are the matmul sources themselves
    const llama_hadamard_rotations & forward = rotations;

    auto unwrap = [](const ggml_tensor * t) {
        while (t && (t->op == GGML_OP_RESHAPE || t->op == GGML_OP_VIEW)) {
            t = t->src[0];
        }
        return t;
    };

    std::map<const ggml_tensor *, bool> lookups; // get_rows results of latent tables

    for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) {
        const ggml_tensor * node = ggml_graph_node(gf, i);

        if (node->op == GGML_OP_GET_ROWS && inverses.count(node->src[0])) {
            lookups.emplace(node, false);
            continue;
        }

        if (node->op != GGML_OP_MUL_MAT && node->op != GGML_OP_MUL_MAT_ID) {
            continue;
        }

        if (node->op == GGML_OP_MUL_MAT && ((const int32_t *) node->op_params)[1] == GGML_HINT_SRC0_IS_HADAMARD) {
            const auto lk = lookups.find(unwrap(node->src[1]));
            if (lk != lookups.end()) {
                lk->second = true;
            }
            continue;
        }

        const auto it = forward.find(node->src[0]);
        if (it == forward.end()) {
            if (inverses.count(node->src[0])) {
                throw std::runtime_error(format(
                    "Hadamard-latent table '%s' is used as a head without a forward transform", node->src[0]->name));
            }
            continue;
        }
        const ggml_tensor * src = unwrap(node->src[1]);
        const bool transformed = src && src->op == GGML_OP_MUL_MAT &&
            ((const int32_t *) src->op_params)[1] == GGML_HINT_SRC0_IS_HADAMARD &&
            src->src[0] == it->second.rot;
        if (!transformed) {
            throw std::runtime_error(format(
                "Hadamard-folded weight '%s' is consumed without its activation transform; "
                "this graph's matmul path does not support prism.hadamard folding",
                node->src[0]->name));
        }
    }

    for (const auto & [node, ok] : lookups) {
        if (!ok) {
            for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) {
                const ggml_tensor * n2 = ggml_graph_node(gf, i);
                for (int s = 0; s < GGML_MAX_SRC && n2->src[s]; ++s) {
                    if (unwrap(n2->src[s]) == node) {
                        LLAMA_LOG_WARN("%s: latent lookup '%s' consumed by op=%s name='%s' src%d hint=%d\n",
                                __func__, node->name, ggml_op_name(n2->op), n2->name, s,
                                ((const int32_t *) n2->op_params)[1]);
                    }
                }
            }
            throw std::runtime_error(format(
                "Hadamard-latent table '%s' is read without the inverse transform",
                node->src[0]->name));
        }
    }
}

static llm_graph_type ctx_type_to_graph_type(llama_context_type ctx_type) {
    switch (ctx_type) {
        case LLAMA_CONTEXT_TYPE_DEFAULT: return LLM_GRAPH_TYPE_DEFAULT;
        case LLAMA_CONTEXT_TYPE_MTP    : return LLM_GRAPH_TYPE_DECODER_MTP;
    }
    throw std::runtime_error("Unsupported ctx type");
}

struct llm_fused_op_probe {
    llm_fused_op op;
    const char * name;
    uint32_t n_tokens_per_seq;
};

static const llm_fused_op_probe llm_fused_op_flash_attn_probe = {
    /*.op               =*/ LLM_FUSED_OP_FLASH_ATTN,
    /*.name             =*/ "Flash Attention",
    /*.n_tokens_per_seq =*/ 1,
};

static const llm_fused_op_probe llm_fused_op_gdn_ar_probe = {
    /*.op               =*/ LLM_FUSED_OP_GDN_AR,
    /*.name             =*/ "fused Gated Delta Net (autoregressive)",
    /*.n_tokens_per_seq =*/ 1,
};

static const llm_fused_op_probe llm_fused_op_gdn_ch_probe = {
    /*.op               =*/ LLM_FUSED_OP_GDN_CH,
    /*.name             =*/ "fused Gated Delta Net (chunked)",
    /*.n_tokens_per_seq =*/ 16,
};

static const llm_fused_op_probe llm_fused_op_lid_probe = {
    /*.op               =*/ LLM_FUSED_OP_LIGHTNING_INDEXER,
    /*.name             =*/ "Lightning Indexer",
    /*.n_tokens_per_seq =*/ 1,
};

static const llm_fused_op_probe llm_fused_op_dsv4_hc_pre_probe = {
    /*.op               =*/ LLM_FUSED_OP_DSV4_HC_PRE,
    /*.name             =*/ "fused DeepSeek V4 HC pre",
    /*.n_tokens_per_seq =*/ 1,
};

static const llm_fused_op_probe llm_fused_op_dsv4_hc_comb_probe = {
    /*.op               =*/ LLM_FUSED_OP_DSV4_HC_COMB,
    /*.name             =*/ "fused DeepSeek V4 HC comb",
    /*.n_tokens_per_seq =*/ 1,
};

static const llm_fused_op_probe llm_fused_op_dsv4_hc_post_probe = {
    /*.op               =*/ LLM_FUSED_OP_DSV4_HC_POST,
    /*.name             =*/ "fused DeepSeek V4 HC post",
    /*.n_tokens_per_seq =*/ 1,
};

llama_context::llama_context(
        const llama_model & model,
              llama_context_params params) :
    model(model),
    cvec(std::make_unique<llama_adapter_cvec>()),
    loras(std::make_unique<llama_adapter_loras>()),
    balloc(std::make_unique<llama_batch_allocr>(model.hparams.n_pos_per_embd())) {
    // TODO warning when creating llama_context with awkward ctx size that is not a power of 2,
    //     may need to be backend-dependent
    LLAMA_LOG_INFO("%s: constructing llama_context\n", __func__);

    t_start_us = model.t_start_us;
    t_load_us  = model.t_load_us;

    const auto & hparams = model.hparams;

    cparams.n_seq_max = std::max(1u, params.n_seq_max);
    if (cparams.n_seq_max > LLAMA_MAX_SEQ) {
        throw std::runtime_error("n_seq_max must be <= " + std::to_string(LLAMA_MAX_SEQ));
    }

    cparams.n_rs_seq = params.n_rs_seq;
    if (cparams.n_rs_seq > 0 && !llm_arch_supports_rs_rollback(model.arch)) {
        LLAMA_LOG_DEBUG("%s: n_rs_seq=%u requested but model does not support recurrent partial rollback; clamping to 0\n",
                        __func__, cparams.n_rs_seq);
        cparams.n_rs_seq = 0;
    }

    cparams.n_threads               = params.n_threads;
    cparams.n_threads_batch         = params.n_threads_batch;
    cparams.yarn_ext_factor         = params.yarn_ext_factor  >= 0.0f ? params.yarn_ext_factor  : hparams.yarn_ext_factor;
    cparams.yarn_attn_factor        = params.yarn_attn_factor >= 0.0f ? params.yarn_attn_factor : hparams.yarn_attn_factor;
    cparams.yarn_beta_fast          = params.yarn_beta_fast   >= 0.0f ? params.yarn_beta_fast   : hparams.yarn_beta_fast;
    cparams.yarn_beta_slow          = params.yarn_beta_slow   >= 0.0f ? params.yarn_beta_slow   : hparams.yarn_beta_slow;
    cparams.embeddings              = params.embeddings;
    cparams.embeddings_nextn        = false;
    cparams.embeddings_nextn_masked = false;
    cparams.offload_kqv             = params.offload_kqv;
    cparams.no_perf                 = params.no_perf;
    cparams.warmup                  = false;

    // +1: id n_layer() taps the output of the last layer ("input" of the head)
    cparams.embeddings_layer_inp.resize(hparams.n_layer() + 1, false);
    embd_layer_inp.resize(hparams.n_layer() + 1);

    cparams.ctx_type          = params.ctx_type;
    cparams.rope_scaling_type = params.rope_scaling_type;
    cparams.pooling_type      = params.pooling_type;

    cparams.n_ctx            = params.n_ctx           == 0    ? hparams.n_ctx_train           : params.n_ctx;
    cparams.rope_freq_base   = params.rope_freq_base  == 0.0f ? hparams.rope_freq_base_train  : params.rope_freq_base;
    cparams.rope_freq_scale  = params.rope_freq_scale == 0.0f ? hparams.rope_freq_scale_train : params.rope_freq_scale;

    cparams.n_ctx_orig_yarn  = params.yarn_orig_ctx    != 0 ? params.yarn_orig_ctx    :
                               hparams.n_ctx_orig_yarn != 0 ? hparams.n_ctx_orig_yarn :
                                                              hparams.n_ctx_train;

    cparams.cb_eval           = params.cb_eval;
    cparams.cb_eval_user_data = params.cb_eval_user_data;

    cparams.ctx_other = nullptr;

    // TODO: more generic
    if (model.arch == LLM_ARCH_GEMMA4_ASSISTANT) {
        if (params.ctx_other == nullptr) {
            // TODO: change from runtime_error to llama_exception to avoid printing error message
            throw std::runtime_error("Gemma4Assistant requires ctx_other to be set (this warning is normal during memory fitting)");
        }

        cparams.ctx_other = params.ctx_other;
    }

    if (model.arch == LLM_ARCH_EAGLE3 || model.arch == LLM_ARCH_DFLASH) {
        if (model.tok_embd == nullptr || model.output == nullptr) {
            if (params.ctx_other == nullptr) {
                throw std::runtime_error(model.arch_name() + " requires ctx_other to be set (this warning is normal during memory fitting)");
            }
            cparams.ctx_other = params.ctx_other;
        }
    }

    hdmd_ctx = model.hdmd;
    if (cparams.ctx_other) {
        // transform entries are keyed by tensor pointer, so the borrowed target tensors stay distinct
        const auto & other = llama_get_model(cparams.ctx_other)->hdmd;
        hdmd_ctx.rot.insert(other.rot.begin(), other.rot.end());
        hdmd_ctx.inv.insert(other.inv.begin(), other.inv.end());
    }

    if (cparams.rope_scaling_type == LLAMA_ROPE_SCALING_TYPE_UNSPECIFIED) {
        cparams.rope_scaling_type = hparams.rope_scaling_type_train;
    }

    if (cparams.rope_scaling_type == LLAMA_ROPE_SCALING_TYPE_NONE) {
        cparams.rope_freq_scale = 1.0f; // never scale if scaling type is none
    }

    if (cparams.yarn_ext_factor < 0.0f) { // negative indicates 'not set'
        cparams.yarn_ext_factor = cparams.rope_scaling_type == LLAMA_ROPE_SCALING_TYPE_YARN ? 1.0f : 0.0f;
    }

    if (cparams.yarn_ext_factor != 0) {
        static auto get_mscale = [](float scale, float mscale) {
            return scale <= 1.0f ? 1.0f : (0.1f * mscale * logf(scale) + 1.0f);
        };

        const float factor = 1.0f / cparams.rope_freq_scale;

        // ref: https://github.com/huggingface/transformers/blob/6d00f6b0a5679c36510f203e4226e36f517c3032/src/transformers/modeling_rope_utils.py#L336-L348
        if (hparams.rope_yarn_log_mul != 0.0f) {
            // note: here we assume `mscale == 1.0f`
            // TODO: start reading the actual value of mscale and handle the case where it is not 1.0f
                  float mscale          = 1.0f;
            const float mscale_all_dims = hparams.rope_yarn_log_mul;

            // [TAG_DEEPSEEK2_YARN_LOG_MUL_FIX]
            // special-case DEEPSEEK v2:
            // https://huggingface.co/deepseek-ai/DeepSeek-V2-Lite-Chat/blob/main/config.json#L42-L43
            if (model.arch == LLM_ARCH_DEEPSEEK2 && mscale_all_dims != 1.0f) {
                mscale = mscale_all_dims;
            }

            cparams.yarn_attn_factor = get_mscale(factor, mscale) / get_mscale(factor, mscale_all_dims);

            LLAMA_LOG_WARN("%s: setting new yarn_attn_factor = %.4f (mscale == %.1f, mscale_all_dim = %.1f)\n",
                    __func__, cparams.yarn_attn_factor, mscale, mscale_all_dims);
        } else {
            cparams.yarn_attn_factor = get_mscale(factor, 1.0f);
        }

        // when YARN is applied with yarn_ext_factor != 0.0f, we need to cancel this factor:
        // https://github.com/ggml-org/llama.cpp/blob/a81a569577cc38b32558958b048228150be63eae/ggml/src/ggml-cpu/ops.cpp#L5541-L5544
        //
        // ref: https://github.com/ggml-org/llama.cpp/discussions/7416
        //      https://github.com/ggml-org/llama.cpp/pull/17945
        cparams.yarn_attn_factor *= 1.0f / (1.0f + 0.1f * logf(factor));
    }

    cparams.yarn_attn_factor *= hparams.rope_attn_factor;

    if (cparams.pooling_type == LLAMA_POOLING_TYPE_UNSPECIFIED) {
        if (hparams.pooling_type == LLAMA_POOLING_TYPE_UNSPECIFIED) {
            cparams.pooling_type = LLAMA_POOLING_TYPE_NONE;
        } else {
            cparams.pooling_type = hparams.pooling_type;
        }
    }

    if (params.attention_type == LLAMA_ATTENTION_TYPE_UNSPECIFIED) {
        cparams.causal_attn = hparams.causal_attn;
    } else {
        cparams.causal_attn = params.attention_type == LLAMA_ATTENTION_TYPE_CAUSAL;
    }

    cparams.flash_attn = params.flash_attn_type != LLAMA_FLASH_ATTN_TYPE_DISABLED;
    cparams.auto_fa    = params.flash_attn_type == LLAMA_FLASH_ATTN_TYPE_AUTO;

    cparams.fused_gdn_ar = true;
    cparams.fused_gdn_ch = true;
    cparams.auto_fgdn    = false;

    cparams.fused_lid = true;
    cparams.auto_flid = false;

    cparams.fused_dsv4_hc_pre  = true;
    cparams.fused_dsv4_hc_comb = true;
    cparams.fused_dsv4_hc_post = true;
    cparams.auto_fhc           = true;

    // with causal attention, the batch size is limited by the context size
    cparams.n_batch = cparams.causal_attn ? std::min(cparams.n_ctx, params.n_batch) : params.n_batch;

    cparams.n_ubatch = std::min(cparams.n_batch, params.n_ubatch == 0 ? params.n_batch : params.n_ubatch);

    cparams.n_outputs_max = params.n_outputs_max == 0 || llama_model_has_encoder(&model) ? cparams.n_batch : params.n_outputs_max;
    cparams.n_outputs_max_per_seq = params.n_outputs_max_per_seq == 0 ?
            cparams.n_outputs_max : std::min(params.n_outputs_max_per_seq, cparams.n_outputs_max);

    // Initialize backend samplers here so they are part of the sampling graph
    // before the reserve passes run later in this function. This avoids a later
    // re-reserve when graph nodes change.
    if (params.samplers != nullptr && params.n_samplers > 0) {
        for (size_t i = 0; i < params.n_samplers; ++i) {
            const auto & config = params.samplers[i];

            if (llama_sampler_chain_get(config.sampler, -1) == nullptr) {
                throw std::runtime_error("the backend samplers must be of type llama_sampler_chain");
            }

            if (set_sampler(config.seq_id, config.sampler)) {
                const int n_samplers = llama_sampler_chain_n(config.sampler);

                LLAMA_LOG_INFO("%s: setting backend sampler for seq_id %d (n = %d)\n", __func__, config.seq_id, n_samplers);
            }
        }
    }

    cparams.op_offload = params.op_offload;
    cparams.kv_unified = params.kv_unified;

    // initialized later
    cparams.pipeline_parallel = false;
    cparams.training = false;

    {
        const char * LLAMA_GRAPH_REUSE_DISABLE = getenv("LLAMA_GRAPH_REUSE_DISABLE");
        graph_reuse_disable = LLAMA_GRAPH_REUSE_DISABLE ? (atoi(LLAMA_GRAPH_REUSE_DISABLE) != 0) : graph_reuse_disable;

        if (graph_reuse_disable) {
            LLAMA_LOG_WARN("%s: graph reuse disabled\n", __func__);
        }
    }

    // ref: https://github.com/ggml-org/llama.cpp/pull/17046#discussion_r2503085732
    cparams.n_ctx = GGML_PAD(cparams.n_ctx, 256);

    if (cparams.kv_unified) {
        cparams.n_ctx_seq = cparams.n_ctx;
    } else {
        cparams.n_ctx_seq = cparams.n_ctx / cparams.n_seq_max;
        cparams.n_ctx_seq = GGML_PAD(cparams.n_ctx_seq, 256);

        if (cparams.n_ctx_seq == 0) {
            throw std::runtime_error("n_ctx_seq == 0");
        }

        if (cparams.n_ctx != cparams.n_ctx_seq * cparams.n_seq_max) {
            cparams.n_ctx =  cparams.n_ctx_seq * cparams.n_seq_max;
            LLAMA_LOG_WARN("%s: n_ctx is not divisible by n_seq_max - rounding down to %u\n", __func__, cparams.n_ctx);
        }
    }

    LLAMA_LOG_INFO("%s: n_seq_max             = %u\n",   __func__, cparams.n_seq_max);
    LLAMA_LOG_INFO("%s: n_ctx                 = %u\n",   __func__, cparams.n_ctx);
    LLAMA_LOG_INFO("%s: n_ctx_seq             = %u\n",   __func__, cparams.n_ctx_seq);
    LLAMA_LOG_INFO("%s: n_batch               = %u\n",   __func__, cparams.n_batch);
    LLAMA_LOG_INFO("%s: n_ubatch              = %u\n",   __func__, cparams.n_ubatch);
    LLAMA_LOG_INFO("%s: causal_attn           = %d\n",   __func__, cparams.causal_attn);
    LLAMA_LOG_INFO("%s: flash_attn            = %s\n",   __func__, llama_flash_attn_type_name(params.flash_attn_type));
    LLAMA_LOG_INFO("%s: kv_unified            = %s\n",   __func__, cparams.kv_unified ? "true" : "false");
    LLAMA_LOG_INFO("%s: freq_base             = %.1f\n", __func__, cparams.rope_freq_base);
    LLAMA_LOG_INFO("%s: freq_scale            = %g\n",   __func__, cparams.rope_freq_scale);
    LLAMA_LOG_INFO("%s: n_rs_seq              = %u\n",   __func__, cparams.n_rs_seq);
    LLAMA_LOG_INFO("%s: n_outputs_max         = %u\n",   __func__, cparams.n_outputs_max);
    LLAMA_LOG_INFO("%s: n_outputs_max_per_seq = %u\n",   __func__, cparams.n_outputs_max_per_seq);

    if (cparams.n_ctx_seq < hparams.n_ctx_train) {
        LLAMA_LOG_INFO("%s: n_ctx_seq (%u) < n_ctx_train (%u) -- the full capacity of the model will not be utilized\n",
                __func__, cparams.n_ctx_seq, hparams.n_ctx_train);
    }

    if (cparams.n_ctx_seq > hparams.n_ctx_train) {
        LLAMA_LOG_WARN("%s: n_ctx_seq (%u) > n_ctx_train (%u) -- possible training context overflow\n",
                __func__, cparams.n_ctx_seq, hparams.n_ctx_train);
    }

    if (!hparams.vocab_only) {
        // GPU backends
        for (const auto & dev : model.devices) {
            ggml_backend_t backend = ggml_backend_dev_init(dev.dev, nullptr);
            if (backend == nullptr) {
                throw std::runtime_error(format("failed to initialize %s backend", ggml_backend_dev_name(dev.dev)));
            }
            backends.emplace_back(backend);
        }

        // add ACCEL backends (such as BLAS)
        for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
            ggml_backend_dev_t dev = ggml_backend_dev_get(i);
            if (ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_ACCEL) {
                ggml_backend_t backend = ggml_backend_dev_init(dev, nullptr);
                if (backend == nullptr) {
                    throw std::runtime_error(format("failed to initialize %s backend", ggml_backend_dev_name(dev)));
                }
                backends.emplace_back(backend);
            }
        }

        // add CPU backend
        backend_cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
        if (backend_cpu == nullptr) {
            throw std::runtime_error("failed to initialize CPU backend");
        }
        backends.emplace_back(backend_cpu);

        // create a list of the set_n_threads functions in the backends
        for (auto & backend : backends) {
            ggml_backend_dev_t dev = ggml_backend_get_device(backend.get());
            ggml_backend_reg_t reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
            if (reg) {
                auto ggml_backend_set_n_threads_fn = (ggml_backend_set_n_threads_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_set_n_threads");
                if (ggml_backend_set_n_threads_fn) {
                    set_n_threads_fns.emplace_back(backend.get(), ggml_backend_set_n_threads_fn);
                }
            }
        }

        llama_set_abort_callback(this, params.abort_callback, params.abort_callback_data);

        // graph outputs buffer
        {
            if (output_reserve(params.n_seq_max) < params.n_seq_max) {
                throw std::runtime_error("failed to reserve initial output buffer");
            }

            LLAMA_LOG_INFO("%s: %10s  output buffer size = %8.2f MiB\n", __func__,
                    ggml_backend_buffer_name    (buf_output.get()),
                    ggml_backend_buffer_get_size(buf_output.get()) / 1024.0 / 1024.0);
        }
    }

    // init the memory module
    if (!hparams.vocab_only) {
        llama_memory_params params_mem = {
            /*.type_k    =*/ params.type_k,
            /*.type_v    =*/ params.type_v,
            /*.swa_full  =*/ params.swa_full,
            /*.ctx_type  =*/ cparams.ctx_type,
            /*.mem_other =*/ llama_get_memory(cparams.ctx_other),
        };

        memory.reset(model.create_memory(params_mem, cparams));
    }

    // init backends
    if (!hparams.vocab_only) {
        LLAMA_LOG_DEBUG("%s: enumerating backends\n", __func__);

        backend_buft.clear();
        backend_ptrs.clear();
        backend_buf_exp_size.clear();

        for (auto & backend : backends) {
            auto * buft = ggml_backend_get_default_buffer_type(backend.get());
            auto backend_type = ggml_backend_dev_type(ggml_backend_get_device(backend.get()));

            if (backend_type == GGML_BACKEND_DEVICE_TYPE_CPU && !model.devices.empty()) {
                // use the host buffer of the first device CPU for faster transfer of the intermediate state
                const auto & dev = model.devices[0];
                auto * host_buft = ggml_backend_dev_host_buffer_type(dev.dev);
                if (host_buft) {
                    buft = host_buft;
                }
            }

            backend_buft.push_back(buft);
            backend_ptrs.push_back(backend.get());
            backend_buf_exp_size.push_back(0);
        }

        LLAMA_LOG_DEBUG("%s: backend_ptrs.size() = %zu\n", __func__, backend_ptrs.size());

        // TODO: move these checks to ggml_backend_sched
        // enabling pipeline parallelism in the scheduler increases memory usage, so it is only done when necessary
        bool pipeline_parallel =
            model.n_devices() > 1 &&
            model.n_gpu_layers() > model.hparams.n_layer_all &&
            model.split_mode() == LLAMA_SPLIT_MODE_LAYER &&
            cparams.offload_kqv &&
            !model.has_tensor_overrides();

        // pipeline parallelism requires support for async compute and events in all devices
        if (pipeline_parallel) {
            for (auto & backend : backends) {
                auto dev_type = ggml_backend_dev_type(ggml_backend_get_device(backend.get()));
                if (dev_type == GGML_BACKEND_DEVICE_TYPE_CPU) {
                    // ignore CPU backend
                    // TODO: should we ignore ACCEL types too?
                    continue;
                }
                auto * dev = ggml_backend_get_device(backend.get());
                ggml_backend_dev_props props;
                ggml_backend_dev_get_props(dev, &props);
                if (!props.caps.async || !props.caps.events) {
                    // device does not support async compute or events
                    pipeline_parallel = false;
                    break;
                }
            }
        }

        cparams.pipeline_parallel = pipeline_parallel;

        if (cparams.pipeline_parallel) {
            LLAMA_LOG_INFO("%s: pipeline parallelism enabled\n", __func__);
        }

        sched_reserve();

        if (!cparams.flash_attn) {
            if (ggml_is_quantized(params.type_v)) {
                throw std::runtime_error("quantized V cache was requested, but this requires Flash Attention");
            }
        }
    }

    // Initialize the full vocabulary token ids for backend samplers.
    {
        const int n_vocab = model.vocab.n_tokens();

        sampling.token_ids_full_vocab.resize(n_vocab);
        for (int i = 0; i < n_vocab; ++i) {
            sampling.token_ids_full_vocab[i] = i;
        }
    }
}

llama_context::~llama_context() {
    // wait for any pending asynchronous copies into the output buffers before they are freed
    synchronize();

    // when training, ggml_opt allocates extra buffers through the scheduler, so the sizes no longer match the expectation
    if (!model.hparams.no_alloc && !opt_ctx) {
        for (size_t i = 0; i < backend_ptrs.size(); ++i) {
            ggml_backend_t             backend = backend_ptrs[i];
            ggml_backend_buffer_type_t buft    = backend_buft[i];

            const size_t size_exp = backend_buf_exp_size[i];
            const size_t size_act = ggml_backend_sched_get_buffer_size(sched.get(), backend);
            if (size_exp == size_act) {
                LLAMA_LOG_DEBUG("%s: %10s compute buffer size is %8.4f MiB, matches expectation of %8.4f MiB\n",
                    __func__, ggml_backend_buft_name(buft), size_act / (1024.0*1024.0), size_exp / (1024.0*1024.0));
            } else {
                LLAMA_LOG_WARN("%s: %10s compute buffer size of %8.4f MiB, does not match expectation of %8.4f MiB\n",
                    __func__, ggml_backend_buft_name(buft), size_act / (1024.0*1024.0), size_exp / (1024.0*1024.0));
            }
        }
    }
    ggml_opt_free(opt_ctx);
}

void llama_context::resolve_fused_ops(const llama_memory_context_i * mctx, uint32_t n_seqs) {
    const char * func = __func__;
    auto resolve = [&](const llm_fused_op_probe & probe, bool & enabled) {
        if (!enabled) {
            return;
        }

        const uint32_t n_tokens_probe = probe.n_tokens_per_seq*n_seqs;

        auto * gf = graph_reserve(n_tokens_probe, n_seqs, n_tokens_probe, mctx, true);
        if (!gf) {
            throw std::runtime_error(std::string("failed to reserve graph for ") + probe.name + " check");
        }

        bool device_mismatch = false;
        for (const auto & node : get_gf_res_reserve()->get_fused_nodes()) {
            if (node.op != probe.op) {
                continue;
            }

            GGML_ASSERT(node.il >= 0);

            ggml_backend_t backend_fused = ggml_backend_sched_get_tensor_backend(sched.get(), node.tensor);
            ggml_backend_dev_t device_fused = backend_fused ? ggml_backend_get_device(backend_fused) : nullptr;

            // TODO: make this descriptor-specific; model.dev_layer() preserves the current behavior,
            // but is still wrong for cases like --no-kv-offload.
            ggml_backend_dev_t device_layer = model.dev_layer(node.il);

            if (device_fused != device_layer) {
                LLAMA_LOG_WARN("%s: layer %d is assigned to device %s but %s "
                        "is assigned to device %s (usually due to missing support)\n",
                        func, node.il,
                        device_layer ? ggml_backend_dev_name(device_layer) : "none",
                        probe.name,
                        device_fused ? ggml_backend_dev_name(device_fused) : "none");
                device_mismatch = true;
                break;
            }
        }

        if (device_mismatch) {
            enabled = false;
            LLAMA_LOG_WARN("%s: %s not supported, set to disabled\n", func, probe.name);
        } else {
            enabled = true;
            LLAMA_LOG_INFO("%s: %s enabled\n", func, probe.name);
        }
    };

    if (cparams.auto_fa) {
        resolve(llm_fused_op_flash_attn_probe, cparams.flash_attn);
        cparams.auto_fa = false;
    }

    if (cparams.auto_fgdn) {
        LLAMA_LOG_INFO("%s: resolving fused Gated Delta Net support:\n", func);
        resolve(llm_fused_op_gdn_ar_probe, cparams.fused_gdn_ar);
        resolve(llm_fused_op_gdn_ch_probe, cparams.fused_gdn_ch);
        cparams.auto_fgdn = false;
    }

    if (cparams.auto_flid) {
        LLAMA_LOG_INFO("%s: resolving fused Lightning Indexer support:\n", func);
        resolve(llm_fused_op_lid_probe, cparams.fused_lid);
        cparams.auto_flid = false;
    }

    if (cparams.auto_fhc) {
        LLAMA_LOG_INFO("%s: resolving fused DeepSeek V4 HC support:\n", func);
        resolve(llm_fused_op_dsv4_hc_pre_probe,  cparams.fused_dsv4_hc_pre);
        resolve(llm_fused_op_dsv4_hc_comb_probe, cparams.fused_dsv4_hc_comb);
        resolve(llm_fused_op_dsv4_hc_post_probe, cparams.fused_dsv4_hc_post);
        cparams.auto_fhc = false;
    }

    // The KV cache types that are not supported by the FA kernels on the layer device would fall
    // back to the CPU, which breaks the split state consistency of tensor-parallel graphs.
    fa_kv_f16.assign(model.hparams.n_layer_all, false);
    if (cparams.flash_attn) {
        const uint32_t n_tokens_probe = n_seqs;

        auto * gf = graph_reserve(n_tokens_probe, n_seqs, n_tokens_probe, mctx, true);
        if (!gf) {
            throw std::runtime_error(std::string("failed to reserve graph for flash attention KV type check"));
        }

        for (const auto & node : get_gf_res_reserve()->get_fused_nodes()) {
            if (node.op != LLM_FUSED_OP_FLASH_ATTN) {
                continue;
            }

            GGML_ASSERT(node.il >= 0);
            GGML_ASSERT(node.il < (int) fa_kv_f16.size());

            ggml_backend_t backend_fused = ggml_backend_sched_get_tensor_backend(sched.get(), node.tensor);
            ggml_backend_dev_t device_fused = backend_fused ? ggml_backend_get_device(backend_fused) : nullptr;
            ggml_backend_dev_t device_layer = model.dev_layer(node.il);

            if (device_fused != device_layer) {
                fa_kv_f16[node.il] = true;
            }
        }
    }
}

static int llama_graph_n_input_tensors(ggml_cgraph * gf) {
    std::unordered_map<const ggml_tensor *, std::vector<ggml_tensor *>> users;
    for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) {
        ggml_tensor * node = ggml_graph_node(gf, i);
        if (node->flags & GGML_TENSOR_FLAG_INPUT) {
            users[node].push_back(node);
        }
        for (int j = 0; j < GGML_MAX_SRC; ++j) {
            ggml_tensor * src = node->src[j];
            if (!src) {
                break;
            }
            if (src->flags & GGML_TENSOR_FLAG_INPUT) {
                users[src].push_back(node);
            }
        }
    }

    for (const auto & [tensor, nodes] : users) {
        GGML_ASSERT(tensor->op == GGML_OP_NONE);
        for (const ggml_tensor * node : nodes) {
            LLAMA_LOG_DEBUG("%s: input tensor '%32s' [%s, ne = { %5" PRId64 ", %5" PRId64 ", %5" PRId64 ", %5" PRId64 " }] is used by node '%s' (%s)\n",
                    __func__, tensor->name, ggml_type_name(tensor->type),
                    tensor->ne[0], tensor->ne[1], tensor->ne[2], tensor->ne[3],
                    node->name, ggml_op_name(node->op));
        }
    }

    return (int) users.size();
}

static void ubatch_prepare_reserve(llama_ubatch & ubatch, uint32_t n_outputs, const std::map<llama_seq_id, llama_sampler *> & samplers,
                                   uint32_t n_outputs_max_per_seq);   // daily4b helper_vram: defined below
void llama_context::sched_reserve() {
    if (!sched_need_reserve) {
        return;
    }

    sched_need_reserve = false;

    if (in_tree_slot) {   // daily4b tree_adapt: reserve with the main scheduler; the tree slot starts over
        std::swap(sched, sched_tree);
        std::swap(gf_res_prev_active, gf_res_tree_active);
        in_tree_slot = false;
    }
    sched_tree.reset();
    gf_res_tree_active = nullptr;

    LLAMA_LOG_INFO("%s: reserving ...\n", __func__);

    synchronize();

    const int64_t t_start_us = ggml_time_us();

    const uint32_t n_seqs = cparams.n_seq_max;
    uint32_t n_tokens = std::min(cparams.n_ctx, cparams.n_ubatch);

    const size_t max_nodes = this->graph_max_nodes(n_tokens);   // daily4b helper_vram: from the full token count
    {   // daily4b helper_vram (DAILY4B_HELPER_RESERVE=N): the DFlash helper's work buffer reserved for N-token graphs. Its guess graph
        // scores every token of its batch over the 248K target words ([248320 x n] + [65536 x n] f32 = 2.4 GB at n = 2048) while a guess
        // is 8 tokens; a graph that needs more (a long take-in) still makes the scheduler grow the buffer when it runs
        static const int hr = [] { const char * e = getenv("DAILY4B_HELPER_RESERVE"); return e ? atoi(e) : 0; }();
        if (hr > 0 && model.arch == LLM_ARCH_DFLASH && (uint32_t) hr < n_tokens) {
            LLAMA_LOG_INFO("%s: daily4b helper_vram: work buffer reserved for %d-token graphs (was %u)\n", __func__, hr, n_tokens);
            n_tokens = (uint32_t) hr;
        }
    }

    LLAMA_LOG_DEBUG("%s: max_nodes = %zu\n", __func__, max_nodes);

    for (auto & res : gf_res_prev) {
        res.reset();
    }
    gf_res_reserve.reset(new llm_graph_result(max_nodes));
    gf_res_prev_active = nullptr; gf_res_alt_active = nullptr; gf_res_tree_active = nullptr;

    // daily4b sched slots: start over with one scheduler; the second is made on first use
    sched_alt.reset();
    sched_slot      = -1;
    sched_max_nodes = max_nodes;
    {
        const char * env = getenv("DAILY4B_SCHED_SLOTS");
        sched_slots = env && atoi(env) != 0 && model.arch == LLM_ARCH_DFLASH && !cparams.pipeline_parallel;
    }

    sched.reset(ggml_backend_sched_new(backend_ptrs.data(), backend_buft.data(), backend_ptrs.size(), max_nodes, cparams.pipeline_parallel, cparams.op_offload));

    llama_memory_context_ptr mctx;
    if (memory) {
        LLAMA_LOG_DEBUG("%s: reserving full memory module\n", __func__);
        mctx = memory->init_full();
        if (!mctx) {
            throw std::runtime_error("failed to initialize memory module");
        }
    }

    // avoid reserving graphs with zero outputs - assume one output per sequence
    const int n_outputs = n_seqs;

    LLAMA_LOG_DEBUG("%s: worst-case: n_tokens = %d, n_seqs = %d, n_outputs = %d\n", __func__, n_tokens, n_seqs, n_outputs);

    resolve_fused_ops(mctx.get(), n_seqs);

    // reserve worst-case graph
    int n_splits_pp        = -1;
    int n_nodes_pp         = -1;
    int n_inputs_pp        = -1;
    int n_input_tensors_pp = -1;

    int n_splits_tg        = -1;
    int n_nodes_tg         = -1;
    int n_inputs_tg        = -1;
    int n_input_tensors_tg = -1;

    const uint32_t n_outputs_pp = std::min(n_tokens, cparams.n_outputs_max);

    // reserve pp (prompt processing) graph first so that buffers are only allocated once
    {
        auto * gf = graph_reserve(n_tokens, n_seqs, n_outputs_pp, mctx.get(),
                model.hparams.no_alloc, model.hparams.no_alloc ? backend_buf_exp_size.data() : nullptr);
        if (!gf) {
            if (cparams.pipeline_parallel) {
                LLAMA_LOG_WARN("%s: compute buffer allocation failed, retrying without pipeline parallelism\n", __func__);
                cparams.pipeline_parallel = false;
                sched.reset(ggml_backend_sched_new(backend_ptrs.data(), backend_buft.data(), backend_ptrs.size(), max_nodes, false, cparams.op_offload));
                gf = graph_reserve(n_tokens, n_seqs, n_outputs_pp, mctx.get());
            }
            if (!gf) {
                throw std::runtime_error("failed to allocate compute pp buffers");
            }
        }

        n_splits_pp        = ggml_backend_sched_get_n_splits(sched.get());
        n_nodes_pp         = ggml_graph_n_nodes(gf);
        n_inputs_pp        = get_gf_res_reserve()->inputs.size();
        n_input_tensors_pp = this->n_input_tensors;
    }

    // reserve with tg (token generation) graph to get the number of splits and nodes
    if (cparams.training) {
        // no tg graph for training
        n_splits_tg = n_splits_pp;
        n_nodes_tg  = n_nodes_pp;
    } else {
        auto * gf = graph_reserve(n_seqs, n_seqs, n_seqs, mctx.get(), model.hparams.no_alloc);
        if (!gf) {
            throw std::runtime_error("failed to allocate compute tg buffers");
        }

        n_splits_tg        = ggml_backend_sched_get_n_splits(sched.get());
        n_nodes_tg         = ggml_graph_n_nodes(gf);
        n_inputs_tg        = get_gf_res_reserve()->inputs.size();
        n_input_tensors_tg = this->n_input_tensors;
    }

    {   // daily4b helper_vram v3: the take-in (encoder) graph at the full batch too - it was never reserved; the old 2.4 GB reserve
        // happened to cover it. Reserving it here means the work buffer never grows (no reallocation) while the server runs.
        static const int hr2 = [] { const char * e = getenv("DAILY4B_HELPER_RESERVE"); return e ? atoi(e) : 0; }();
        if (hr2 > 0 && model.arch == LLM_ARCH_DFLASH && !cparams.training) {
            const uint32_t n_full = std::min(cparams.n_ctx, cparams.n_ubatch);
            llama_batch_allocr balloc(model.hparams.n_pos_per_embd());
            llama_ubatch ub = balloc.ubatch_reserve(n_full / n_seqs, n_seqs);
            ubatch_prepare_reserve(ub, n_seqs, sampling.samplers, cparams.n_outputs_max_per_seq);
            auto * res = gf_res_reserve.get();
            const auto gp = graph_params(res, ub, mctx.get(), LLM_GRAPH_TYPE_ENCODER);
            res->reset();
            auto * gfe = model.build_graph(gp);
            if (!ggml_backend_sched_reserve(sched.get(), gfe)) {
                throw std::runtime_error("daily4b helper_vram: failed to reserve the take-in graph");
            }
            size_t tot = 0;
            for (size_t i = 0; i < backend_ptrs.size(); ++i) { tot += ggml_backend_sched_get_buffer_size(sched.get(), backend_ptrs[i]); }
            LLAMA_LOG_INFO("%s: daily4b helper_vram: take-in graph reserved for %u tokens (%zu nodes), work buffers now %.2f MiB\n", __func__,
                           n_full, (size_t) ggml_graph_n_nodes(gfe), tot / 1024.0 / 1024.0);
        }
    }

    // reserve again with pp graph to avoid ggml-alloc reallocations during inference
    {
        // TODO: the worst case graph is not always reached for `n_seqs > 1`
        //       need to implement a more robust mechanism that tries a few different inputs and analyzes the results
        ggml_cgraph * gf = nullptr;
        switch (model.arch) {
            case LLM_ARCH_KIMI_LINEAR:
            case LLM_ARCH_MINIMAX_01:
                // [TAG_RESERVE_DIAG_DECAY]
                // the `inp_diag_decay` tensor size scales with `n_seq_tokens^2` which
                // makes `n_seqs == 1` use more memory for the compute graph compared to `n_seqs > 1`
                gf = graph_reserve(n_tokens, 1,      n_outputs_pp, mctx.get(), model.hparams.no_alloc);
                break;
            default:
                gf = graph_reserve(n_tokens, n_seqs, n_outputs_pp, mctx.get(), model.hparams.no_alloc);
        };

        if (!gf) {
            throw std::runtime_error("failed to allocate compute pp buffers");
        }
    }

    for (size_t i = 0; i < backend_ptrs.size(); ++i) {
        ggml_backend_t             backend = backend_ptrs[i];
        ggml_backend_buffer_type_t buft    = backend_buft[i];
        if (!model.hparams.no_alloc) {
            backend_buf_exp_size[i] = ggml_backend_sched_get_buffer_size(sched.get(), backend);
        }
        if (backend_buf_exp_size[i] > 1) {
            LLAMA_LOG_INFO("%s: %10s compute buffer size = %8.2f MiB\n", __func__,
                    ggml_backend_buft_name(buft),
                    backend_buf_exp_size[i] / 1024.0 / 1024.0);
        }
    }

    {
        const bool diff = n_nodes_pp != n_nodes_tg || n_splits_pp != n_splits_tg ||
                          n_inputs_pp != n_inputs_tg || n_input_tensors_pp != n_input_tensors_tg;

        const auto val = [diff](int v_pp, int v_tg) -> std::string {
            return diff ? format("%d / %d", v_pp, v_tg) : format("%d", v_pp);
        };

        LLAMA_LOG_INFO("%s: graph%s: nodes = %s, splits = %s, input objects = %s, input tensors = %s\n",
                __func__,
                diff ? format(" (pp bs=%d, tg bs=%d)", n_tokens, n_seqs).c_str() : "",
                val(n_nodes_pp, n_nodes_tg).c_str(),
                val(n_splits_pp, n_splits_tg).c_str(),
                val(n_inputs_pp, n_inputs_tg).c_str(),
                val(n_input_tensors_pp, n_input_tensors_tg).c_str());
    }

    const int64_t t_end_us = ggml_time_us();

    LLAMA_LOG_INFO("%s: reserve took %.2f ms, sched copies = %d\n",
            __func__, (t_end_us - t_start_us)/1000.0, ggml_backend_sched_get_n_copies(sched.get()));
}

// checkspeed: with LLAMA_DECODE_LOG set, time spent waiting for the card and the end of the last wait
static const bool g_dlog_on = getenv("LLAMA_DECODE_LOG") != nullptr;
static int64_t g_dlog_sync_end  = 0;
static int64_t g_dlog_sync_wait = 0;

// daily4b card_walk (2026-10-18, DAILY4B_CARD_WALK=1): 17a's tree walk + commit queued on the card right behind the tree check
// (llama_tree_commit_prequeue). Reads of the last decode's outputs wait for the walk only; every other wait also waits for the commit
// and first updates the cache's bookkeeping (as llama_tree_commit would, with the card's path). One target context, one host thread.
#include "d4b-walk.h"
struct d4b_cw_t {
    llama_context * ctx = nullptr;
    ggml_backend_t  be  = nullptr;
    bool (*launch)(ggml_backend_t, const ggml_d4b_commit_layer *, int, const ggml_d4b_commit_args *, const ggml_d4b_walk_args *) = nullptr;
    void (*wait)(ggml_backend_t) = nullptr;
    int  (*result)(ggml_backend_t, int32_t *, int) = nullptr;
    bool pending  = false;   // a commit was queued; the cache's bookkeeping not updated yet
    bool applied  = false;   // the bookkeeping was updated before llama_tree_commit (a wait for the cache came first)
    bool inflight = false;   // the commit may still run on the card
    llama_seq_id seq_id = 0;
    std::vector<int32_t> path;   // the card's path
    std::vector<int32_t> eog;
    int eog_state = 0;           // 0 not looked up, 1 ok, -1 too many
    int64_t n_ok = 0, n_no = 0, n_early = 0;
    int32_t last_no = 0;
};
static d4b_cw_t g_d4b_cw;
static bool d4b_cw_outputs = false;   // inside a read of the last decode's outputs: the commit may still run
static bool d4b_cw_card_path(std::vector<int32_t> & p) {
    int32_t buf[GGML_D4B_WALK_MAX_NODES];
    int n = g_d4b_cw.result(g_d4b_cw.be, buf, GGML_D4B_WALK_MAX_NODES);
    if (n < 0) {   // the walk not waited for yet
        ggml_backend_synchronize(g_d4b_cw.be);
        n = g_d4b_cw.result(g_d4b_cw.be, buf, GGML_D4B_WALK_MAX_NODES);
    }
    if (n < 1 || n > GGML_D4B_WALK_MAX_NODES) {
        return false;
    }
    p.assign(buf, buf + n);
    return true;
}
// the cache's bookkeeping for a committed path (llama_tree_commit without the card work)
static int32_t d4b_cw_apply(llama_memory_i * mem, uint64_t & tree_tag, llama_seq_id seq_id, const std::vector<int32_t> & path) {
    auto & t = llama_tree_get();
    t.active = false; tree_tag = 0;
    const int32_t n_path = (int32_t) path.size();
    if (n_path < 1 || n_path > t.Dmax || t.n < 1 || (int32_t) t.cells.size() != t.n) {
        return -1;
    }
    auto * hyb = dynamic_cast<llama_memory_hybrid *>(mem);
    if (!hyb) {
        return -2;
    }
    std::vector<char> keep(t.n, 0);
    for (int32_t i = 0; i < n_path; ++i) {
        if (path[i] < 0 || path[i] >= t.n || (i > 0 && t.parent[path[i]] != path[i - 1]) || (i == 0 && path[0] != 0)) {
            return -3;
        }
        keep[path[i]] = 1;
    }
    hyb->get_mem_attn()->tree_prune(seq_id, t.cells, keep);
    hyb->get_mem_recr()->tree_set(seq_id, t.pos0 + n_path - 1);
    return 0;
}
// before anything that reads or rewrites the cache: the bookkeeping of a queued commit done, the commit ended
static void d4b_cw_settle(llama_context * ctx, llama_memory_i * mem, uint64_t & tree_tag) {
    auto & cw = g_d4b_cw;
    if (cw.ctx != ctx) {
        return;
    }
    if (cw.pending) {
        cw.pending = false;
        if (!d4b_cw_card_path(cw.path) || d4b_cw_apply(mem, tree_tag, cw.seq_id, cw.path) != 0) {
            GGML_ABORT("daily4b card_walk: the card's path is unusable\n");
        }
        cw.applied = true;
    }
    if (cw.inflight) {
        cw.wait(cw.be);
        cw.inflight = false;
    }
}
static void d4b_cw_sync_outputs(llama_context * ctx) {
    d4b_cw_outputs = true;
    ctx->synchronize();
    d4b_cw_outputs = false;
}


// CA_SAMPLE_READ_BEGIN: internal, single-thread read-only sampling transaction.
// Public synchronization semantics stay unchanged outside these explicit scopes.
static int ca_sample_read_mode() {
    static const int m = [] { const char * e=getenv("DAILY4B_SAMPLE_READ"); const int n=e?atoi(e):0; return n==1||n==2?n:0; }();
    return m;
}
struct ca_sample_read_state {
    llama_context * ctx = nullptr;
    unsigned depth = 0;
    bool invalid = false;
};
static thread_local ca_sample_read_state ca_read_state;
static bool ca_read_active(llama_context * ctx) {
    return ca_read_state.ctx == ctx && ca_read_state.depth && !ca_read_state.invalid;
}
static void ca_read_mark_write(llama_context * ctx) {
    if (ca_read_state.ctx == ctx && ca_read_state.depth) {
        ca_read_state.invalid = true;  // the remainder of this pass uses ordinary waits
    }
}
extern "C" LLAMA_API bool llama_d4b_sample_read_begin(llama_context * ctx) {
    if (!ca_sample_read_mode() || !ctx || ctx->n_seq_max() != 1) { return false; }
    if (ca_read_state.depth) {
        if (!ca_read_active(ctx)) { return false; }
        ++ca_read_state.depth;
        return true;
    }
    d4b_cw_sync_outputs(ctx);  // real initial barrier, including queued-check completion
    (void)ctx->get_logits();  // public accessor performs output_reorder, without another synchronization
    ca_read_state.ctx=ctx; ca_read_state.depth=1; ca_read_state.invalid=false;
    return true;
}
extern "C" LLAMA_API void llama_d4b_sample_read_end(llama_context * ctx) {
    GGML_ASSERT(ca_read_state.ctx == ctx && ca_read_state.depth);
    if (--ca_read_state.depth == 0) { ca_read_state = {}; }
}
static void ca_read_report(const char * kind, uint64_t bytes, bool changed) {
    static std::atomic<uint64_t> reads{0}, total{0}, changes{0};
    const uint64_t n=++reads, b=total.fetch_add(bytes)+bytes, d=changes.fetch_add(changed?1:0)+(changed?1:0);
    if (changed || n <= 3 || n % 1024 == 0) {
        fprintf(stderr,"CA_SAMPLE_READ kind=%s reads=%llu bytes=%llu changed=%llu\n",
                kind,(unsigned long long)n,(unsigned long long)b,(unsigned long long)d);
    }
    GGML_ASSERT(!changed);
}
template<class Read>
static auto ca_read_scalar(llama_context * ctx, Read read) -> decltype(read()) {
    if (!ca_read_active(ctx)) { d4b_cw_sync_outputs(ctx); return read(); }
    const auto value=read();
    if (ca_sample_read_mode()==2) {
        d4b_cw_sync_outputs(ctx);
        const auto reference=read();
        ca_read_report("scalar",sizeof(value),memcmp(&value,&reference,sizeof(value))!=0);
    }
    return value;
}
template<class Read, class Size>
static auto ca_read_span(llama_context * ctx, Read read, Size size) -> decltype(read()) {
    if (!ca_read_active(ctx)) { d4b_cw_sync_outputs(ctx); return read(); }
    auto * value=read();
    if (ca_sample_read_mode()==2) {
        const size_t n=value?size():0;
        const size_t bytes=n*sizeof(*value);
        std::vector<unsigned char> saved(bytes);
        if (bytes) { memcpy(saved.data(),value,bytes); }
        d4b_cw_sync_outputs(ctx);
        auto * reference=read();
        const size_t rn=reference?size():0;
        const bool changed=(value==nullptr)!=(reference==nullptr) || rn!=n ||
                           (bytes && memcmp(saved.data(),reference,bytes)!=0);
        ca_read_report("span",bytes,changed);
    }
    return value;
}
// CA_SAMPLE_READ_END

void llama_context::synchronize() {
    if (!sched) {
        return;
    }
    if (!d4b_cw_outputs) {   // daily4b card_walk
        d4b_cw_settle(this, memory.get(), cparams.tree_tag);
    }

    const int64_t ts_sync0 = g_dlog_on ? ggml_time_us() : 0;
    ggml_backend_sched_synchronize(sched.get());
    if (g_dlog_on) {
        g_dlog_sync_end   = ggml_time_us();
        g_dlog_sync_wait += g_dlog_sync_end - ts_sync0;
    }

    // FIXME: if multiple single tokens are evaluated without a synchronization,
    // the stats will be added to the prompt evaluation stats
    // this should only happen when using batch size 1 to evaluate a batch

    // add the evaluation to the stats
    if (n_queued_tokens == 1) {
        if (!cparams.no_perf) {
            t_eval_us += ggml_time_us() - t_compute_start_us;
        }
        n_eval++;
    } else if (n_queued_tokens > 1) {
        if (!cparams.no_perf) {
            t_p_eval_us += ggml_time_us() - t_compute_start_us;
        }
        n_p_eval += n_queued_tokens;
    }

    // get a more accurate load time, upon first eval
    if (n_queued_tokens > 0 && !has_evaluated_once) {
        t_load_us = ggml_time_us() - t_start_us;
        has_evaluated_once = true;
    }

    n_queued_tokens = 0;
    t_compute_start_us = 0;
}

const llama_model & llama_context::get_model() const {
    return model;
}

const llama_cparams & llama_context::get_cparams() const {
    return cparams;
}

ggml_backend_sched_t llama_context::get_sched() const {
    return sched.get();
}

uint32_t llama_context::n_ctx() const {
    return cparams.n_ctx;
}

uint32_t llama_context::n_ctx_seq() const {
    return cparams.n_ctx_seq;
}

uint32_t llama_context::n_batch() const {
    return cparams.n_batch;
}

uint32_t llama_context::n_ubatch() const {
    return cparams.n_ubatch;
}

uint32_t llama_context::n_seq_max() const {
    return cparams.n_seq_max;
}

uint32_t llama_context::n_threads() const {
    return cparams.n_threads;
}

uint32_t llama_context::n_threads_batch() const {
    return cparams.n_threads_batch;
}

llama_memory_t llama_context::get_memory() const {
    return memory.get();
}

bool llama_context::memory_update(bool optimize) {
    if (!memory) {
        return false;
    }

    {
        const auto mctx = memory->init_update(this, optimize);
        switch (mctx->get_status()) {
            case LLAMA_MEMORY_STATUS_SUCCESS:
                {
                    // noop
                } break;
            case LLAMA_MEMORY_STATUS_NO_UPDATE:
                {
                    // no updates need to be performed
                    return false;
                }
            case LLAMA_MEMORY_STATUS_FAILED_PREPARE:
            case LLAMA_MEMORY_STATUS_FAILED_COMPUTE:
                {
                    LLAMA_LOG_ERROR("%s: failed to prepare memory update\n", __func__);
                    return false;
                }
        }

        // reset the previous graph results to make sure that they won't be reused
        // TODO: make mctx->apply() report if a graph reserve is needed, then reset graph results only if the memory module reset the scheduler
        for (auto & res : gf_res_prev) {
            if (res) {
                res->reset();
            }
        }
        gf_res_prev_active = nullptr; gf_res_alt_active = nullptr; gf_res_tree_active = nullptr;

        if (!mctx->apply()) {
            LLAMA_LOG_ERROR("%s: failed to apply memory update\n", __func__);
        }
    }

    // if the memory module did any computation, we have to reserve a new worst-case graph
    {
        const auto mctx = memory->init_full();
        if (!mctx) {
            throw std::runtime_error("failed to initialize memory context");
        }

        const uint32_t n_seqs = cparams.n_seq_max;
        const uint32_t n_tokens = std::min(cparams.n_ctx, cparams.n_ubatch);

        const uint32_t n_outputs_max = std::min(n_tokens, cparams.n_outputs_max);

        auto * gf = graph_reserve(n_tokens, n_seqs, n_outputs_max, mctx.get());
        if (!gf) {
            LLAMA_LOG_ERROR("%s: failed to reserve graph after the memory update\n", __func__);
        }
    }

    return true;
}

enum llama_pooling_type llama_context::pooling_type() const {
    return cparams.pooling_type;
}

float * llama_context::get_logits() {
    output_reorder();

    return logits.data;
}

int64_t llama_context::output_resolve_row(int32_t i) const {
    int64_t j = -1;

    // support negative indices (last output row)
    if (i < 0) {
        j = n_outputs + i;
        if (j < 0) {
            throw std::runtime_error(format("negative index out of range [0, %d)", n_outputs));
        }
    } else if ((size_t) i >= output_ids.size()) {
        throw std::runtime_error(format("out of range [0, %zu)", output_ids.size()));
    } else {
        // use output_ids to translate the batch token index into a row number
        // that holds this token's data.
        j = output_ids[i];
    }

    if (j < 0) {
        // the batch token was not configured to output anything
        throw std::runtime_error(format("batch.logits[%d] != true", i));
    }

    if (j >= n_outputs) {
        throw std::runtime_error(format("corrupt output buffer (j=%" PRId64 ", n_outputs=%d)", j, n_outputs));
    }

    return j;
}

float * llama_context::get_logits_ith(int32_t i) {
    output_reorder();

    try {
        if (logits.data == nullptr) {
            throw std::runtime_error("no logits");
        }

        const int64_t j = output_resolve_row(i);
        return logits.data + j*model.vocab.n_tokens();
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid logits id %d, reason: %s\n", __func__, i, err.what());
#ifndef NDEBUG
        GGML_ABORT("fatal error");
#else
        return nullptr;
#endif
    }
}

float * llama_context::get_embeddings() {
    output_reorder();

    return embd.data;
}

llama_token * llama_context::get_sampled_tokens()  const{
    return sampling.sampled.data;
}

float * llama_context::get_embeddings_ith(int32_t i) {
    output_reorder();

    try {
        if (embd.data == nullptr) {
            throw std::runtime_error("no embeddings");
        }

        const int64_t j = output_resolve_row(i);
        const uint32_t n_embd_out = model.hparams.n_embd_out();
        return embd.data + j*n_embd_out;
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid embeddings id %d, reason: %s\n", __func__, i, err.what());
#ifndef NDEBUG
        GGML_ABORT("fatal error");
#else
        return nullptr;
#endif
    }
}

float * llama_context::get_embeddings_seq(llama_seq_id seq_id) {
    auto it = embd_seq.find(seq_id);
    if (it == embd_seq.end()) {
        return nullptr;
    }

    return it->second.data();
}

float * llama_context::get_embeddings_nextn() {
    output_reorder();

    return embd_nextn.data;
}

float * llama_context::get_embeddings_nextn_ith(int32_t i) {
    output_reorder();

    try {
        if (embd_nextn.data == nullptr) {
            throw std::runtime_error("no nextn embeddings");
        }

        const uint32_t n_embd = model.hparams.n_embd_out();

        if (!cparams.embeddings_nextn_masked) {
            // unmasked: nextn rows are stored densely, indexed by raw token position.
            if (i < 0 || (size_t)(i + 1) * n_embd > embd_nextn.size) {
                throw std::runtime_error(format("out of range [0, %zu)", embd_nextn.size / n_embd));
            }
            return embd_nextn.data + (size_t) i * n_embd;
        }

        const int64_t j = output_resolve_row(i);
        return embd_nextn.data + j*n_embd;
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid nextn embeddings id %d, reason: %s\n", __func__, i, err.what());
#ifndef NDEBUG
        GGML_ABORT("fatal error");
#else
        return nullptr;
#endif
    }
}

float * llama_context::get_embeddings_layer_inp(uint32_t lid) {
    output_reorder();

    if (lazy_layer_inp.pending) {   // daily4b lazy_d2h: the copies the last decode skipped, now (and wait for them)
        lazy_layer_inp.pending = false;
        extract_layer_inputs(lazy_layer_inp.res, lazy_layer_inp.token_offset, lazy_layer_inp.n_tokens);
        synchronize();
    }

    GGML_ASSERT(lid < embd_layer_inp.size() && embd_layer_inp[lid].has_data());

    return embd_layer_inp[lid].data;
}

llama_token llama_context::get_sampled_token_ith(int32_t idx) {
    output_reorder();

    if (!sampling.sampled.has_data()) {
        return LLAMA_TOKEN_NULL;
    }

    try {
        const int64_t row = output_resolve_row(idx);
        GGML_ASSERT(row < (int64_t) sampling.sampled.size);
        return sampling.sampled.data[row];
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid backend sampled token id %d, reason: %s\n", __func__, idx, err.what());
        return LLAMA_TOKEN_NULL;
    }
}

float * llama_context::get_sampled_probs_ith(int32_t idx) {
    output_reorder();

    if (!sampling.probs.has_data()) {
        return nullptr;
    }

    try {
        const int64_t row = output_resolve_row(idx);
        if ((size_t) row >= sampling.probs_count.size() || sampling.probs_count[row] == 0) {
            return nullptr;
        }
        return sampling.probs.data + row*model.vocab.n_tokens();
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid backend sampled probs id %d, reason: %s\n", __func__, idx, err.what());
        return nullptr;
    }
}

float * llama_context::get_sampled_logits_ith(int32_t idx) {
    output_reorder();

    if (!sampling.logits.has_data()) {
        return nullptr;
    }

    try {
        const int64_t row = output_resolve_row(idx);
        if ((size_t) row >= sampling.logits_count.size() || sampling.logits_count[row] == 0) {
            return nullptr;
        }
        return sampling.logits.data + row*model.vocab.n_tokens();
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid backend sampled logits id %d, reason: %s\n", __func__, idx, err.what());
        return nullptr;
    }
}

const llama_token * llama_context::get_sampled_candidates_ith(int32_t idx) {
    output_reorder();

    try {
        const int64_t row = output_resolve_row(idx);
        if (sampling.candidates.has_data() &&
            (size_t) row < sampling.candidates_count.size() &&
            sampling.candidates_count[row] > 0) {
            return sampling.candidates.data + row*model.vocab.n_tokens();
        }
    } catch (const std::exception & err) {
        // fallback to full vocab list
        GGML_UNUSED(err);
    }

    return sampling.token_ids_full_vocab.data();
}

size_t llama_context::get_sampled_candidates_count(int32_t idx) {
    output_reorder();

    if (!sampling.candidates.has_data()) {
        return 0;
    }

    try {
        const int64_t row = output_resolve_row(idx);
        if ((size_t) row >= sampling.candidates_count.size()) {
            return 0;
        }
        return sampling.candidates_count[row];
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid backend sampled candidates count id %d, reason: %s\n", __func__, idx, err.what());
        return 0;
    }
}

size_t llama_context::get_sampled_logits_count(int32_t idx) {
    output_reorder();

    if (!sampling.logits.has_data()) {
        return model.vocab.n_tokens();
    }

    try {
        const int64_t row = output_resolve_row(idx);
        if ((size_t) row >= sampling.logits_count.size()) {
            return 0;
        }
        return sampling.logits_count[row];
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid backend sampled logits count id %d, reason: %s\n", __func__, idx, err.what());
        return 0;
    }
}

size_t llama_context::get_sampled_probs_count(int32_t idx) {
    output_reorder();

    if (!sampling.probs.has_data()) {
        return 0;
    }

    try {
        const int64_t row = output_resolve_row(idx);
        if ((size_t) row >= sampling.probs_count.size()) {
            return 0;
        }
        return sampling.probs_count[row];
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid backend sampled probs count id %d, reason: %s\n", __func__, idx, err.what());
        return 0;
    }
}


void llama_context::attach_threadpool(
           ggml_threadpool_t threadpool,
           ggml_threadpool_t threadpool_batch) {
    LLAMA_LOG_DEBUG("%s: call\n", __func__);

    this->threadpool       = threadpool;
    this->threadpool_batch = threadpool_batch ? threadpool_batch : threadpool;
}

void llama_context::detach_threadpool() {
    LLAMA_LOG_DEBUG("%s: call\n", __func__);

    this->threadpool       = nullptr;
    this->threadpool_batch = nullptr;
}

void llama_context::set_n_threads(int32_t n_threads, int32_t n_threads_batch) {
    LLAMA_LOG_DEBUG("%s: n_threads = %d, n_threads_batch = %d\n", __func__, n_threads, n_threads_batch);

    cparams.n_threads       = n_threads;
    cparams.n_threads_batch = n_threads_batch;
}

void llama_context::set_abort_callback(bool (*abort_callback)(void * data), void * abort_callback_data) {
    LLAMA_LOG_DEBUG("%s: call\n", __func__);

    this->abort_callback      = abort_callback;
    this->abort_callback_data = abort_callback_data;

    for (auto & backend : backends) {
        auto * reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(backend.get()));
        if (reg) {
            auto * set_abort_callback_fn = (ggml_backend_set_abort_callback_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_set_abort_callback");
            if (set_abort_callback_fn) {
                set_abort_callback_fn(backend.get(), this->abort_callback, this->abort_callback_data);
            }
        }
    }
}

void llama_context::set_embeddings(bool value) {
    LLAMA_LOG_DEBUG("%s: value = %d\n", __func__, value);

    cparams.embeddings = value;

    // TODO: not sure yet if we want to reserve here
    //sched_need_reserve = true;
}

void llama_context::set_embeddings_nextn(bool value, bool masked) {
    LLAMA_LOG_DEBUG("%s: value = %d, masked = %d\n", __func__, value, masked);

    cparams.embeddings_nextn        = value;
    cparams.embeddings_nextn_masked = masked;
}

void llama_context::set_embeddings_layer_inp(uint32_t lid, bool enable) {
    LLAMA_LOG_DEBUG("%s: lid = %d, enable = %d\n", __func__, lid, enable);

    GGML_ASSERT(lid <= model.hparams.n_layer());

    cparams.embeddings_layer_inp[lid] = enable;

    // note: without this reserve, the draft acceptance drops to zero. not sure why - this is unexpected
    sched_need_reserve = true;
}

void llama_context::set_nextn_layer_offset(int32_t offset) {
    cparams.nextn_layer_offset = offset;
}

void llama_context::set_causal_attn(bool value) {
    LLAMA_LOG_DEBUG("%s: value = %d\n", __func__, value);

    if (cparams.causal_attn == value) {
        return;
    }

    cparams.causal_attn = value;

    // no scheduler reserve needed because graph shapes must not depend on causal_attn, a flip only rebuilds the graph
    //sched_need_reserve = true;
}

bool llama_context::get_causal_attn() const {
    return cparams.causal_attn;
}

void llama_context::set_warmup(bool value) {
    LLAMA_LOG_DEBUG("%s: value = %d\n", __func__, value);

    if (cparams.warmup == value) {
        return;
    }

    cparams.warmup = value;

    // warmups are usually with small batches, so no need to reserve
    //sched_need_reserve = true;
}

// checkspeed: attaching/detaching a request's sampler no longer forces a full re-reserve (new scheduler + worst-case
// graphs): with backend sampling the server did that twice per request. Memory planning still grows on demand.
// LLAMA_SAMPLER_RESERVE=1 restores the old behaviour.
static bool sampler_reserve_on() {
    static const bool on = [] { const char * e = getenv("LLAMA_SAMPLER_RESERVE"); return e != nullptr && atoi(e) != 0; }();
    return on;
}

bool llama_context::set_sampler(llama_seq_id seq_id, llama_sampler * sampler) {
    if (!sampler && sampling.samplers.count(seq_id) == 0) {
        return true;
    }

    LLAMA_LOG_DEBUG("%s: seq_id = %d, sampler = %p\n", __func__, (int) seq_id, (void *) sampler);

    if (sampler && model.split_mode() == LLAMA_SPLIT_MODE_TENSOR) {
        static bool warned = false;
        if (!warned) {
            LLAMA_LOG_WARN("%s: backend sampling not supported with SPLIT_MODE_TENSOR; using CPU\n", __func__);
            warned = true;
        }
        if (sampling.samplers.count(seq_id) > 0) {
            if (sampler_reserve_on()) { sched_need_reserve = true; }
        }
        sampling.samplers.erase(seq_id);
        return false;
    }

    const bool can_offload =
        sampler &&
        sampler->iface->backend_init &&
        sampler->iface->backend_apply &&
        llama_sampler_chain_n(sampler) > 0;

    if (sampler && can_offload) {
        auto * buft = ggml_backend_dev_buffer_type(model.dev_output());

        // checkspeed (2026-10-11): a chain that can't run fully on the backend with a top_k first runs on the CPU
        if (!sampler->iface->backend_init(sampler, buft, cparams.n_outputs_max_per_seq)) {
            static bool warned = false;
            if (!warned) {
                LLAMA_LOG_WARN("%s: sampler chain not fully offloadable with a top_k first - sampling on the CPU\n", __func__);
                warned = true;
            }
            if (sampling.samplers.count(seq_id) > 0) {
                if (sampler_reserve_on()) { sched_need_reserve = true; }
            }
            sampling.samplers.erase(seq_id);
            return false;
        }

        sampling.samplers[seq_id] = sampler;

        if (sampler_reserve_on()) { sched_need_reserve = true; }

        return true;
    }

    if (sampler && !can_offload) {
        LLAMA_LOG_WARN("%s: sampler '%s' for seq_id = %d, cannot be offloaded to the backend\n", __func__, llama_sampler_name(sampler), seq_id);

        if (sampling.samplers.count(seq_id) > 0) {
            if (sampler_reserve_on()) { sched_need_reserve = true; }
        }

        sampling.samplers.erase(seq_id);

        return false;
    }

    sampling.samplers.erase(seq_id);

    if (sampler_reserve_on()) { sched_need_reserve = true; }

    return true;
}

void llama_context::set_adapters_lora(llama_adapter_lora ** adapters, size_t n_adapters, float * scales) {
    LLAMA_LOG_DEBUG("%s: adapters = %p\n", __func__, (void *) adapters);

    if (adapters_lora_are_same(adapters, n_adapters, scales)) {
        return;
    }

    loras.reset(new llama_adapter_loras());

    for (size_t i = 0; i < n_adapters; i ++) {
        if (scales[i] != 0.0f) {
            loras->insert({adapters[i], scales[i]});
        }
    }

    sched_need_reserve = true;
}

bool llama_context::adapters_lora_are_same(llama_adapter_lora ** adapters, size_t n_adapters, float * scales) {
    LLAMA_LOG_DEBUG("%s: adapters = %p\n", __func__, (void *) adapters);

    // Adapters with a zero scale are never added to `loras`, so also ignore them for the comparison.
    size_t n_non_zero = 0;

    for (size_t i = 0; i < n_adapters; i ++) {
        if (scales[i] == 0.0f) {
            continue;
        }
        n_non_zero++;

        auto it = loras->find(adapters[i]);

        if (it == loras->end() || it->second != scales[i]) {
            return false;
        }
    }

    if (n_non_zero != loras->size()) {
        return false;
    }

    return true;
}

bool llama_context::set_adapter_cvec(
            const float * data,
                 size_t   len,
                int32_t   n_embd,
                int32_t   il_start,
                int32_t   il_end) {
    LLAMA_LOG_DEBUG("%s: il_start = %d, il_end = %d\n", __func__, il_start, il_end);

    bool res = cvec->apply(model, data, len, n_embd, il_start, il_end);

    sched_need_reserve = true;

    return res;
}

// checkspeed: per-part processor time of the current decode call (LLAMA_DECODE_LOG .parts file)
static int64_t g_parts[6] = {0, 0, 0, 0, 0, 0};   // prep, apply, graph, inputs, compute, reused pieces
static int64_t g_parts_build = 0, g_parts_alloc = 0;   // checkspeed: graph = build + alloc (+ reuse check)

llm_graph_result * llama_context::process_ubatch(const llama_ubatch & ubatch, llm_graph_type gtype, llama_memory_context_i * mctx, ggml_status & ret) {
    int64_t tp = ggml_time_us();
    if (mctx && !mctx->apply()) {
        LLAMA_LOG_ERROR("%s: failed to apply memory context\n", __func__);
        ret = GGML_STATUS_FAILED;
        return nullptr;
    }

    { const int64_t t = ggml_time_us(); g_parts[1] += t - tp; tp = t; }
    D4B_TL("ub.applied", 0);
    // daily4b sched slots: each output slot gets its own scheduler, so alternating graphs stay allocated and can be reused
    // daily4b slot_tok (2026-11-27, Bonsai): DAILY4B_SLOT_TOK=1 - a token-only helper batch (the DFlash2 guess block, which has no output rows)
    // gets slot 1 too, so it no longer shares slot 0 with the take-in (feature rows) and both graphs stay allocated and reused
    static const bool d4b_slot_tok = [] { const char * v = getenv("DAILY4B_SLOT_TOK"); return v && atoi(v) == 1; }();
    const int d4b_slot = (n_outputs > 0 || (d4b_slot_tok && ubatch.token != nullptr && ubatch.embd == nullptr)) ? 1 : 0;
    if (sched_slots) {
        const int slot = d4b_slot;
        if (sched_slot < 0) {
            sched_slot = slot;
        } else if (slot != sched_slot) {
            if (!sched_alt) {
                sched_alt.reset(ggml_backend_sched_new(backend_ptrs.data(), backend_buft.data(), backend_ptrs.size(), sched_max_nodes, false, cparams.op_offload));
            }
            std::swap(sched, sched_alt);
            std::swap(gf_res_prev_active, gf_res_alt_active);
            sched_slot = slot;
        }
    }

    // daily4b tree_adapt (DAILY4B_TREE_SLOT=1): a tree decode runs in its own scheduler + graph arena
    static const bool tree_slot_on = [] { const char * v = getenv("DAILY4B_TREE_SLOT"); return v && atoi(v) == 1; }();
    const bool want_tree_slot = tree_slot_on && cparams.tree_tag != 0;
    if (want_tree_slot != in_tree_slot) {
        if (!sched_tree) {
            sched_tree.reset(ggml_backend_sched_new(backend_ptrs.data(), backend_buft.data(), backend_ptrs.size(), sched_max_nodes, false, cparams.op_offload));
        }
        std::swap(sched, sched_tree);
        std::swap(gf_res_prev_active, gf_res_tree_active);
        in_tree_slot = want_tree_slot;
    }
    if (in_tree_slot && !gf_res_tree) {
        gf_res_tree.reset(new llm_graph_result(gf_res_reserve->get_max_nodes()));
    }

    llm_graph_result * res = nullptr;
    if (in_tree_slot) {
        res = gf_res_tree.get();
    } else if (d4b_slot_tok && sched_slots) {   // daily4b slot_tok: the slot's own graph result (get_gf_res_prev keys on n_outputs only)
        auto & r = gf_res_prev[d4b_slot];
        if (!r) { r.reset(new llm_graph_result(gf_res_reserve->get_max_nodes())); }
        res = r.get();
    } else {
        res = get_gf_res_prev();
    }
    auto * gf  = res->get_gf();

    // the new graph parameters
    // in order to correctly reuse a graph, it's full topology has to be uniquely determined by these parameters
    const auto gparams = graph_params(res, ubatch, mctx, gtype);

    if (!graph_reuse_disable && gf_res_prev_active == res && res->can_reuse(gparams)) {
        //LLAMA_LOG_DEBUG("%s: reusing previous graph\n", __func__);

        // with pipeline parallelism, the previous graph_compute_async may still be running
        // on the GPU. we must synchronize before set_inputs to avoid overwriting input tensors
        // that the previous compute is still reading.
        if (cparams.pipeline_parallel) {
            ggml_backend_sched_synchronize(sched.get());
        }

        n_reused++;
        g_parts[5]++;
    } else {
        gf_res_prev_active = nullptr;
        res->reset();

        ggml_backend_sched_reset(sched.get());
        ggml_backend_sched_set_eval_callback(sched.get(), cparams.cb_eval, cparams.cb_eval_user_data);

        //const auto t_start_us = ggml_time_us();

        const int64_t tb0 = ggml_time_us();
        gf = model.build_graph(gparams);
        g_parts_build += ggml_time_us() - tb0;

        //LLAMA_LOG_INFO("graph build time: %.3f ms\n", (ggml_time_us() - t_start_us)/1000.0);

        if (!gf) {
            LLAMA_LOG_ERROR("%s: failed to initialize graph\n", __func__);
            ret = GGML_STATUS_FAILED;
            return nullptr;
        }

        const int64_t ta0 = ggml_time_us();
        const bool alloc_ok = ggml_backend_sched_alloc_graph(sched.get(), gf);
        g_parts_alloc += ggml_time_us() - ta0;
        if (!alloc_ok) {
            LLAMA_LOG_ERROR("%s: failed to allocate graph\n", __func__);
            ret = GGML_STATUS_ALLOC_FAILED;
            return nullptr;
        }

        gf_res_prev_active = res;
    }

    { const int64_t t = ggml_time_us(); g_parts[2] += t - tp; tp = t; }
    D4B_TL("ub.graph", 0);
    // set the input data for the input tensors
    {
        //const auto t_start_us = ggml_time_us();

        // FIXME this call causes a crash if any model inputs were not used in the graph and were therefore not allocated
        res->set_inputs(&ubatch);

        //LLAMA_LOG_INFO("graph set inputs time: %.3f ms\n", (ggml_time_us() - t_start_us)/1000.0);
    }

    const int dev_tok = next_tokens_dev.src != nullptr ? apply_next_tokens_dev(res, ubatch) : 0;   // daily4b dflash_oncard
    const int dev_embd = next_embd_dev.src != nullptr ? apply_next_embd_dev(res, ubatch) : 0;      // daily4b dflash_takein
    if (c2.tgt != nullptr) {   // daily4b dflash_c2
        c2_applied = apply_c2(res, ubatch) != 0;
    }
    { const int64_t t = ggml_time_us(); g_parts[3] += t - tp; tp = t; }
    D4B_TL("ub.inputs_set", 0);
    const auto status = graph_compute(res->get_gf(), ubatch.n_tokens > 1);
    if (dev_tok + dev_embd > 0 && ggml_backend_sched_device_sources_applied(sched.get()) != dev_tok + dev_embd) {   // daily4b dflash_takein
        GGML_ABORT("daily4b dflash_oncard: the card-to-card token hand-off was not applied");
    }
    last_res   = res;          // daily4b dflash_oncard
    last_sched = sched.get();
    g_parts[4] += ggml_time_us() - tp;
    D4B_TL("ub.computed", 0);
    if (status != GGML_STATUS_SUCCESS) {
        LLAMA_LOG_ERROR("%s: failed to compute graph, compute status: %d\n", __func__, status);
        ret = status;
        return nullptr;
    }

    ret = GGML_STATUS_SUCCESS;

    return res;
}

int llama_context::encode(const llama_batch_ext & batch_inp) {
    ca_read_mark_write(this);
    D4B_TL(model.arch == LLM_ARCH_DFLASH ? "h.encode" : "m.encode", 0);   // daily4b hip_rt cpu_tl
    d4b_tl_end d4b_tl_e_{model.arch == LLM_ARCH_DFLASH ? "h.enc_end" : "m.enc_end"};
    if (batch_inp.tokens.empty()) {
        LLAMA_LOG_ERROR("%s: n_tokens == 0\n", __func__);
        return -1;
    }

    const auto & hparams = model.hparams;

    if (batch_inp.n_embd > 0 && batch_inp.n_embd != hparams.n_embd_inp_enc()) {
        LLAMA_LOG_ERROR("%s: embd row width %zu does not match the encoder input %u\n",
                __func__, batch_inp.n_embd, hparams.n_embd_inp_enc());
        return -1;
    }

    // eagle3/DFlash: features as encoder input, and non-draft paths fall back to model's input dim
    const int64_t n_vocab = model.vocab.n_tokens();

    // note: during encode, we always output all tokens and skip position continuity checks (output_all=true)
    if (!balloc->init(batch_inp, model.vocab, true)) {
        LLAMA_LOG_ERROR("%s: failed to initialize batch\n", __func__);
        return -1;
    }

    const uint32_t n_tokens = balloc->get_n_tokens();

    // [TAG_NO_CACHE_PAD]
    // TODO: add new split mode where we pad the input sequences so that ubatch.equal_seqs == true
    const llama_ubatch ubatch = balloc->split_simple(n_tokens);

    // micro-batching is not possible for non-causal encoding, so we process the batch in a single shot
    GGML_ASSERT(cparams.n_ubatch >= n_tokens && "encoder requires n_ubatch >= n_tokens");

    // TODO: this clear of the buffer can easily be forgotten - need something better
    // sync first so any in-flight async copies into embd_seq complete before it is freed
    if (!embd_seq.empty()) {
        synchronize();
    }
    embd_seq.clear();

    if (t_compute_start_us == 0) {
        t_compute_start_us = ggml_time_us();
    }

    sched_reserve();

    n_queued_tokens += n_tokens;

    // reserve output buffer
    if (output_reserve(n_tokens) < n_tokens) {
        LLAMA_LOG_ERROR("%s: could not reserve space for batch with %u outputs\n", __func__, n_tokens);
        return -2;
    };

    for (uint32_t i = 0; i < n_tokens; ++i) {
        output_ids[i] = i;
    }

    n_outputs = n_tokens;

    const auto causal_attn_org = cparams.causal_attn;

    // always use non-causal attention for encoder graphs
    // TODO: this is a tmp solution until we have a proper way to support enc-dec models
    //       ref: https://github.com/ggml-org/llama.cpp/pull/12181#issuecomment-2730451223
    cparams.causal_attn = false;

    ggml_status status;
    const auto * res = process_ubatch(ubatch, LLM_GRAPH_TYPE_ENCODER, nullptr, status);

    cparams.causal_attn = causal_attn_org;

    if (!res) {
        switch (status) {
            case GGML_STATUS_ABORTED:      return  2;
            case GGML_STATUS_ALLOC_FAILED: return -2;
            case GGML_STATUS_FAILED:       return -3;
            case GGML_STATUS_SUCCESS:      GGML_ABORT("should not happen");
        }
    }

    auto * t_logits  = res->get_logits();
    auto * t_embd    = res->get_embd_pooled() ? res->get_embd_pooled() : res->get_embd();
    auto * t_h_nextn = cparams.embeddings_nextn ? res->get_h_nextn() : nullptr;

    // extract logits
    if (logits.data && t_logits) {
        ggml_backend_t backend_res = ggml_backend_sched_get_tensor_backend(sched.get(), t_logits);
        GGML_ASSERT(backend_res != nullptr);
        GGML_ASSERT(logits.data != nullptr);

        ggml_backend_tensor_get_async(backend_res, t_logits, logits.data, 0, n_tokens*n_vocab*sizeof(float));
    }

    // extract embeddings
    if (embd.data && t_embd) {
        ggml_backend_t backend_embd = ggml_backend_sched_get_tensor_backend(sched.get(), t_embd);
        GGML_ASSERT(backend_embd != nullptr);

        switch (cparams.pooling_type) {
            case LLAMA_POOLING_TYPE_NONE:
                {
                    // extract token embeddings
                    GGML_ASSERT(embd.data != nullptr);
                    const uint32_t n_embd_out = hparams.n_embd_out();

                    GGML_ASSERT(n_tokens*n_embd_out <= (int64_t) embd.size);
                    ggml_backend_tensor_get_async(backend_embd, t_embd, embd.data, 0, n_tokens*n_embd_out*sizeof(float));
                } break;
            case LLAMA_POOLING_TYPE_MEAN:
            case LLAMA_POOLING_TYPE_CLS:
            case LLAMA_POOLING_TYPE_LAST:
                {
                    // extract sequence embeddings
                    auto & embd_seq_out = embd_seq;

                    for (uint32_t s = 0; s < ubatch.n_seqs_unq; ++s) {
                        const llama_seq_id seq_id  = ubatch.seq_id_unq[s];
                        const int32_t      seq_idx = ubatch.seq_idx[seq_id];

                        // use n_embd_out (not n_embd_inp) - the pooled embedding has the model's
                        // output dimension, which differs from input dimension for deepstack models (e.g. qwen3vl)
                        const uint32_t n_embd_out = hparams.n_embd_out();
                        embd_seq_out[seq_id].resize(n_embd_out);
                        ggml_backend_tensor_get_async(backend_embd, t_embd, embd_seq_out[seq_id].data(), (n_embd_out*seq_idx)*sizeof(float), n_embd_out*sizeof(float));
                    }
                } break;
            case LLAMA_POOLING_TYPE_RANK:
                {
                    // extract the rerank score - n_cls_out floats per sequence
                    auto & embd_seq_out = embd_seq;

                    const uint32_t n_cls_out = hparams.n_cls_out;

                    for (uint32_t s = 0; s < ubatch.n_seqs_unq; ++s) {
                        const llama_seq_id seq_id  = ubatch.seq_id_unq[s];
                        const int32_t      seq_idx = ubatch.seq_idx[seq_id];

                        embd_seq_out[seq_id].resize(n_cls_out);
                        ggml_backend_tensor_get_async(backend_embd, t_embd, embd_seq_out[seq_id].data(), (n_cls_out*seq_idx)*sizeof(float), n_cls_out*sizeof(float));
                    }
                } break;
            case LLAMA_POOLING_TYPE_UNSPECIFIED:
                {
                    GGML_ABORT("unknown pooling type");
                }
        }
    }

    // extract nextn embeddings (hidden state before the final output norm)
    if (embd_nextn.data && t_h_nextn && cparams.pooling_type == LLAMA_POOLING_TYPE_NONE) {
        ggml_backend_t backend_h = ggml_backend_sched_get_tensor_backend(sched.get(), t_h_nextn);
        GGML_ASSERT(backend_h != nullptr);

        const uint32_t n_embd = hparams.n_embd_out();
        GGML_ASSERT(n_tokens*n_embd <= (int64_t) embd_nextn.size);
        ggml_backend_tensor_get_async(backend_h, t_h_nextn, embd_nextn.data, 0, n_tokens*n_embd*sizeof(float));
    }

    // TODO: hacky solution
    if (model.arch == LLM_ARCH_T5 && t_embd) {
        //cross.t_embd = t_embd;

        synchronize();

        cross.n_embd = t_embd->ne[0];
        cross.n_enc  = t_embd->ne[1];
        cross.v_embd.resize(cross.n_embd*cross.n_enc);
        memcpy(cross.v_embd.data(), embd.data, ggml_nbytes(t_embd));

        const auto & batch = balloc->get_batch();

        // remember the sequence ids used during the encoding - needed for cross attention later
        cross.seq_ids_enc.resize(n_tokens);
        for (uint32_t i = 0; i < n_tokens; i++) {
            cross.seq_ids_enc[i].clear();

            for (int s = 0; s < batch.n_seq_id[i]; s++) {
                const llama_seq_id seq_id = batch.seq_id[i][s];

                cross.seq_ids_enc[i].insert(seq_id);
            }
        }
    }

    return 0;
}

template<typename T>
static void copy_tensor_async_rows(
    const std::vector<ggml_tensor *> & tensors,
    const buffer_view<T> & dst,
    size_t stride,
    uint32_t row_offset,
    ggml_backend_sched_t sched,
    std::vector<uint32_t> * counts = nullptr) {
    if (!dst.has_data()) {
        return;
    }

    for (size_t i = 0; i < tensors.size(); ++i) {
        auto * tensor = tensors[i];
        if (tensor == nullptr) {
            continue;
        }

        const uint32_t row = row_offset + i;
        const size_t n_elements = ggml_nelements(tensor);
        GGML_ASSERT(ggml_is_contiguous(tensor) && "sampling tensor must be contiguous for async copy");
        GGML_ASSERT(n_elements <= stride);
        GGML_ASSERT((size_t) row * stride + n_elements <= dst.size);

        ggml_backend_t backend = ggml_backend_sched_get_tensor_backend(sched, tensor);
        T * row_ptr = dst.data + (size_t) row * stride;
        ggml_backend_tensor_get_async(backend, tensor, row_ptr, 0, ggml_nbytes(tensor));

        if (counts) {
            GGML_ASSERT(row < counts->size());
            (*counts)[row] = n_elements;
        }
    }
}

static bool needs_raw_logits(const llama_ubatch & ubatch, const std::map<llama_seq_id, llama_sampler *> & samplers) {
    for (uint32_t i = 0; i < ubatch.n_tokens; i++) {
        if (!ubatch.output[i]) {
            continue;
        }

        // Check if the output token has at least one sequence without a backend sampler.
        for (int32_t j = 0; j < ubatch.n_seq_id[i]; ++j) {
            llama_seq_id seq_id = ubatch.seq_id[i][j];
            if (samplers.find(seq_id) == samplers.end()) {
                return true;
            }
        }
    }
    return false; // all sequences use backend sampling
}

// daily4b check_prequeue (2026-10-19, DAILY4B_CHECK_PREQUEUE=1): 17a's next tree check queued on the card right after the helper's
// guess block, released when its tree is built (ggml-cuda: ggml_backend_cuda_pq). A tree check's decode is one unit for the card
// (begin / end); the server queues the next check (llama_check_prequeue) when it will have the same graph: the same rows and the
// same cache window (n_kv, padded to 256 cells).
typedef bool (*d4b_pq_fn_t)(ggml_backend_t, int, int64_t);
static bool d4b_pq_llama_on() {
    static const bool on = [] { const char * v = getenv("DAILY4B_CHECK_PREQUEUE"); return v && atoi(v) == 1; }();
    return on;
}
struct d4b_pq_llama_t {
    const llama_context * ctx = nullptr;   // the target (the first context with a tree check)
    ggml_backend_t be = nullptr;
    d4b_pq_fn_t fn = nullptr;
    uint32_t last_nkv = 0;
    unsigned long long n_call = 0, n_queued = 0, n_skip_nkv = 0, n_skip_cell = 0, n_fail = 0;
};
static d4b_pq_llama_t g_d4b_pq_l;
static uint32_t d4b_pq_nkv(uint32_t used, uint32_t size) {
    const uint32_t p = 256;
    return std::min(size, std::max(p, (used + p - 1) / p * p));
}
static d4b_pq_fn_t d4b_pq_find(const llama_context * ctx, const std::vector<ggml_backend_ptr> & bes) {
    auto & g = g_d4b_pq_l;
    if (g.ctx == ctx) {
        return g.fn;
    }
    if (g.ctx != nullptr) {
        return nullptr;
    }
    for (const auto & b : bes) {
        ggml_backend_dev_t dev = ggml_backend_get_device(b.get());
        if (dev == nullptr || ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_GPU) {
            continue;
        }
        ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
        d4b_pq_fn_t fn = reg ? (d4b_pq_fn_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_pq") : nullptr;
        if (fn) {
            g.ctx = ctx;
            g.be = b.get();
            g.fn = fn;
            return fn;
        }
    }
    return nullptr;
}
static void d4b_pq_note_nkv(llama_memory_i * mem) {   // the cache window the check just used
    auto * hyb = dynamic_cast<llama_memory_hybrid *>(mem);
    if (hyb) {
        const auto & cells = hyb->get_mem_attn()->get_cells(0);
        g_d4b_pq_l.last_nkv = d4b_pq_nkv(cells.used_max_p1(), cells.size());
    }
}

int llama_context::decode(const llama_batch_ext & batch_inp) {
    ca_read_mark_write(this);
    d4b_helper_replay_scope_guard replay_scope(
        model.arch == LLM_ARCH_DFLASH && batch_inp.n_seq_max == 1 &&
        (batch_inp.n_pos_per_embd == 1 ||
         (batch_inp.n_pos_per_embd == GGML_MROPE_SECTIONS && model.hparams.rope_type == LLAMA_ROPE_TYPE_MROPE &&
          model.hparams.rope_sections[0]>0 && model.hparams.rope_sections[1]==0 &&
          model.hparams.rope_sections[2]==0 && model.hparams.rope_sections[3]==0)) &&
        !batch_inp.tokens.empty() &&
        batch_inp.tokens.size() <= 16 ? d4b_helper_replay_mode() : 0);
    D4B_TL(model.arch == LLM_ARCH_DFLASH ? "h.decode" : "m.decode", 0);   // daily4b hip_rt cpu_tl
    d4b_tl_end d4b_tl_e_{model.arch == LLM_ARCH_DFLASH ? "h.dec_end" : "m.dec_end"};
    // checkspeed: LLAMA_DECODE_LOG=<file> - one line per call: start us, us inside the call, tokens, pieces (seqs x tokens)
    static FILE * dlog = [] { const char * p = getenv("LLAMA_DECODE_LOG"); return p ? fopen(p, "w") : (FILE *) nullptr; }();
    static FILE * dlog_sync = [] { const char * p = getenv("LLAMA_DECODE_LOG"); return p ? fopen((std::string(p) + ".sync").c_str(), "w") : (FILE *) nullptr; }();
    if (dlog_sync) {
        const int64_t now = ggml_time_us();
        fprintf(dlog_sync, "%lld %lld %lld\n", (long long) now, (long long) (g_dlog_sync_end ? now - g_dlog_sync_end : -1), (long long) g_dlog_sync_wait);
        g_dlog_sync_wait = 0;
    }
    const int64_t dlog_t0 = dlog ? ggml_time_us() : 0;
    lazy_layer_inp.pending = false;   // daily4b lazy_d2h: the last decode's tensors are about to be replaced
    struct d4b_pq_unit_t {   // daily4b check_prequeue: a tree check's decode is one unit for the card (begins here, ends on every return)
        d4b_pq_fn_t fn = nullptr;
        llama_memory_i * mem = nullptr;
        ~d4b_pq_unit_t() {
            if (fn) {
                fn(g_d4b_pq_l.be, 2, 0);
                d4b_pq_note_nkv(mem);
            }
        }
    } d4b_pq_unit;
    if (d4b_pq_llama_on() && cparams.tree_tag != 0) {
        d4b_pq_unit.fn = d4b_pq_find(this, backends);
        if (d4b_pq_unit.fn) {
            d4b_pq_unit.mem = memory.get();
            d4b_pq_unit.fn(g_d4b_pq_l.be, 1, 0);
        }
    }
    {   // daily4b path_sel tag fix (DAILY4B_SEL_TAGFIX=1): new helper outputs (the decodes llama_process runs); off = as 1018ad
        static const bool tagfix = [] { const char * v = getenv("DAILY4B_SEL_TAGFIX"); return v && atoi(v) == 1; }();
        if (tagfix && model.arch == LLM_ARCH_DFLASH) { d4b_sel_tag().valid = false; }
    }
    struct d4b_embd_dead_t { ~d4b_embd_dead_t() { g_d4b_embd_dead = 0; } } d4b_embd_dead_guard;   // daily4b embd_skip (cleared on every return)
    {
        static const bool on = [] { const char * v = getenv("DAILY4B_EMBD_SKIP"); return v && atoi(v) == 1; }();
        g_d4b_embd_dead = 0;
        if (on && next_embd_dev.src != nullptr && batch_inp.n_embd > 0 && next_embd_dev.n_rows > 0 && batch_inp.tokens.size() == (size_t) next_embd_dev.n_rows) {
            bool all_embd = true;
            for (const auto & tk : batch_inp.tokens) { all_embd = all_embd && tk.has_embd; }
            g_d4b_embd_dead = all_embd ? 1 : 0;
        }
    }
    std::string dlog_shapes;
    if (!memory) {
        LLAMA_LOG_DEBUG("%s: cannot decode batches with this context (calling encode() instead)\n", __func__);
        return encode(batch_inp);
    }

    if (batch_inp.tokens.empty()) {
        LLAMA_LOG_ERROR("%s: n_tokens == 0\n", __func__);
        return -1;
    }

    if (batch_inp.n_embd > 0 && batch_inp.n_embd != batch_inp.n_embd_inp) {
        LLAMA_LOG_ERROR("%s: embd row width %zu does not match the decoder input %zu\n",
                __func__, batch_inp.n_embd, batch_inp.n_embd_inp);
        return -1;
    }

    const auto & vocab   = model.vocab;
    const auto & hparams = model.hparams;

    const int64_t n_vocab = vocab.n_tokens();

    // when computing embeddings, all tokens are output
    const bool output_all   = cparams.embeddings;
    const bool has_samplers = !sampling.samplers.empty();

    const uint32_t n_seq_max = cparams.kv_unified ? LLAMA_MAX_SEQ : cparams.n_seq_max;

    // checkspeed: prep timers (LLAMA_DECODE_LOG .prep file)
    int64_t g_prep[7] = {0, 0, 0, 0, 0, 0, 0}; int64_t tq = dlog ? ggml_time_us() : 0;
    auto prep_mark = [&](int k) { D4B_TL("prep", k); if (dlog) { const int64_t t = ggml_time_us(); g_prep[k] += t - tq; tq = t; } };

    // TODO: avoid this workaround in the future
    // embedding contexts output every token even when no token is explicitly marked as output
    if (has_samplers) {
        std::vector<int32_t> seq_output_count(n_seq_max, 0);

        for (const auto & tok : batch_inp.tokens) {
            if (!output_all && !tok.output) {
                continue;
            }

            for (auto seq_id : tok.seq_ids) {
                if (seq_id < 0 || (uint32_t) seq_id >= n_seq_max) {
                    continue;
                }

                seq_output_count[seq_id]++;
                auto sampler = sampling.samplers.find(seq_id);
                if (sampler != sampling.samplers.end() &&
                        seq_output_count[seq_id] > (int32_t) cparams.n_outputs_max_per_seq) {
                    LLAMA_LOG_ERROR("%s: backend sampling supports at most %u outputs per sequence "
                            "(seq_id %d had %d)\n", __func__, cparams.n_outputs_max_per_seq,
                            seq_id, seq_output_count[seq_id]);
                    return -1;
                }
            }
        }
    }

    prep_mark(0);
    if (!balloc->init(batch_inp, vocab, output_all)) {
        LLAMA_LOG_ERROR("%s: failed to initialize batch\n", __func__);
        return -1;
    }

    const uint32_t n_tokens_all  = balloc->get_n_tokens();
    const uint32_t n_outputs_all = balloc->get_n_outputs();

    if (output_all) {
        // require that all tokens are output
        if (n_outputs_all != n_tokens_all) {
            LLAMA_LOG_ERROR("%s: pooled embedding requires that all tokens are output (n_outputs_all = %d, n_tokens_all = %d)\n",
                    __func__, n_outputs_all, n_tokens_all);
            return -1;
        }
    }

    GGML_ASSERT(n_tokens_all <= cparams.n_batch);

    GGML_ASSERT((cparams.causal_attn || cparams.n_ubatch >= n_tokens_all) && "non-causal attention requires n_ubatch >= n_tokens");

    // TODO: this clear of the buffer can easily be forgotten - need something better
    // sync first so any in-flight async copies into embd_seq complete before it is freed
    if (!embd_seq.empty()) {
        synchronize();
    }
    embd_seq.clear();

    if (t_compute_start_us == 0) {
        t_compute_start_us = ggml_time_us();
    }
    n_queued_tokens += n_tokens_all;

    output_swaps.clear();
    embd_batch_idxs.clear();

    prep_mark(1);
    sched_reserve();
    prep_mark(2);

    bool did_optimize = false;

    // handle any pending shifts/copies
    memory_update(false);
    prep_mark(3);

    llama_memory_context_ptr mctx;

    while (true) {
        mctx = memory->init_batch(*balloc, cparams.n_ubatch, output_all);
        if (!mctx) {
            return -2;
        }

        switch (mctx->get_status()) {
            case LLAMA_MEMORY_STATUS_SUCCESS:
                {
                } break;
            case LLAMA_MEMORY_STATUS_NO_UPDATE:
                {
                    LLAMA_LOG_ERROR("%s: unexpected memory context status: %d\n", __func__, mctx->get_status());

                    return -2;
                }
            case LLAMA_MEMORY_STATUS_FAILED_PREPARE:
                {
                    if (!did_optimize) {
                        did_optimize = true;

                        if (memory_update(true)) {
                            LLAMA_LOG_DEBUG("%s: retrying batch size %d after cache optimization\n", __func__, balloc->get_n_tokens());

                            continue;
                        }
                    }

                    LLAMA_LOG_WARN("%s: failed to find a memory slot for batch of size %d\n", __func__, balloc->get_n_tokens());

                    return 1;
                }
            case LLAMA_MEMORY_STATUS_FAILED_COMPUTE:
                {
                    LLAMA_LOG_ERROR("%s: compute failed while preparing batch of size %d\n", __func__, balloc->get_n_tokens());

                    return -2;
                }
        }

        break;
    }

    prep_mark(4);
    // reserve output buffer
    if (output_reserve(n_outputs_all) < n_outputs_all) {
        LLAMA_LOG_ERROR("%s: could not reserve space for batch with %d outputs\n", __func__, n_outputs_all);
        return -2;
    };

    // start a new sampling transaction for this logical batch
    prep_mark(5);
    for (const auto & entry : sampling.samplers) {
        llama_sampler_backend_begin(entry.second);
    }
    prep_mark(6);
    if (dlog) {
        static FILE * dlog_prep = [] { const char * p = getenv("LLAMA_DECODE_LOG"); return p ? fopen((std::string(p) + ".prep").c_str(), "w") : (FILE *) nullptr; }();
        if (dlog_prep) { fprintf(dlog_prep, "%lld %lld %lld %lld %lld %lld %lld\n", (long long) g_prep[0], (long long) g_prep[1], (long long) g_prep[2], (long long) g_prep[3], (long long) g_prep[4], (long long) g_prep[5], (long long) g_prep[6]); }
    }

    g_parts[0] = dlog_t0 ? ggml_time_us() - dlog_t0 : 0;
    raw_logits_filled = false;   // checkspeed: set again if a ubatch copies raw logits back
    int64_t n_outputs_prev = 0;
    int64_t n_tokens_prev  = 0;

    do {
        const auto & ubatch = mctx->get_ubatch();
        if (dlog) {
            dlog_shapes += std::to_string(ubatch.n_seqs) + "x" + std::to_string(ubatch.n_seq_tokens) + " ";
        }

        // count the outputs in this ubatch
        {
            int32_t n_outputs_new = 0;

            if (n_outputs_all == n_tokens_all) {
                n_outputs_new = ubatch.n_tokens;
            } else {
                for (uint32_t i = 0; i < ubatch.n_tokens; i++) {
                    n_outputs_new += (int32_t) (ubatch.output[i] != 0);
                }
            }

            // needs to happen before the graph is built
            n_outputs = n_outputs_new;
        }

        ggml_status status;

        const auto * res = process_ubatch(ubatch, ctx_type_to_graph_type(cparams.ctx_type), mctx.get(), status);

        if (!res) {
            // the last ubatch failed or was aborted -> remove all positions of that ubatch from the memory module
            llama_pos pos_min[LLAMA_MAX_SEQ];
            for (int s = 0; s < LLAMA_MAX_SEQ; ++s) {
                pos_min[s] = std::numeric_limits<llama_pos>::max();
            }

            for (uint32_t i = 0; i < ubatch.n_tokens; ++i) {
                const auto & seq_id = ubatch.seq_id[i][0];

                pos_min[seq_id] = std::min(pos_min[seq_id], ubatch.pos[i]);
            }

            for (int s = 0; s < LLAMA_MAX_SEQ; ++s) {
                if (pos_min[s] == std::numeric_limits<llama_pos>::max()) {
                    continue;
                }

                LLAMA_LOG_WARN("%s: removing memory module entries for seq_id = %d, pos = [%d, +inf)\n", __func__, s, pos_min[s]);

                memory->seq_rm(s, pos_min[s], -1);
            }

            switch (status) {
                case GGML_STATUS_ABORTED:      return  2;
                case GGML_STATUS_ALLOC_FAILED: return -2;
                case GGML_STATUS_FAILED:       return -3;
                case GGML_STATUS_SUCCESS:      GGML_ABORT("should not happen");
            }
        }

        // plot the computation graph in dot format (for debugging purposes)
        //if (n_past%100 == 0) {
        //    ggml_graph_dump_dot(gf, NULL, "llama.dot");
        //}

        auto * t_logits  = res->get_logits();
        auto * t_embd    = cparams.embeddings       ? res->get_embd()     : nullptr;
        auto * t_h_nextn = cparams.embeddings_nextn ? res->get_h_nextn()  : nullptr;

        if (t_embd && res->get_embd_pooled()) {
            t_embd = res->get_embd_pooled();
        }

        // extract logits
        if (logits.data && t_logits && n_outputs > 0 && needs_raw_logits(ubatch, sampling.samplers)) {
            raw_logits_filled = true;
            ggml_backend_t backend_res = ggml_backend_sched_get_tensor_backend(sched.get(), t_logits);
            GGML_ASSERT(backend_res != nullptr);
            GGML_ASSERT(logits.data != nullptr);

            float * logits_out = logits.data + n_outputs_prev*n_vocab;

            if (n_outputs) {
                GGML_ASSERT( n_outputs_prev + n_outputs <= n_outputs_all);
                GGML_ASSERT((n_outputs_prev + n_outputs)*n_vocab <= (int64_t) logits.size);
                ggml_backend_tensor_get_async(backend_res, t_logits, logits_out, 0, n_outputs*n_vocab*sizeof(float));
            }
        }

        // extract embeddings
        if (embd.data && t_embd && n_outputs > 0) {
            ggml_backend_t backend_embd = ggml_backend_sched_get_tensor_backend(sched.get(), t_embd);
            GGML_ASSERT(backend_embd != nullptr);

            switch (cparams.pooling_type) {
                case LLAMA_POOLING_TYPE_NONE:
                    {
                        // extract token embeddings
                        GGML_ASSERT(embd.data != nullptr);
                        const uint32_t n_embd_out = hparams.n_embd_out();
                        float * embd_out = embd.data + n_outputs_prev*n_embd_out;

                        if (n_outputs) {
                            GGML_ASSERT( n_outputs_prev + n_outputs <= n_outputs_all);
                            GGML_ASSERT((n_outputs_prev + n_outputs)*n_embd_out <= (int64_t) embd.size);
                            ggml_backend_tensor_get_async(backend_embd, t_embd, embd_out, 0, n_outputs*n_embd_out*sizeof(float));
                        }
                    } break;
                case LLAMA_POOLING_TYPE_MEAN:
                case LLAMA_POOLING_TYPE_CLS:
                case LLAMA_POOLING_TYPE_LAST:
                    {
                        // extract sequence embeddings (cleared before processing each batch)
                        auto & embd_seq_out = embd_seq;

                        // use n_embd_out (not n_embd_inp) - the pooled embedding has the model's
                        // output dimension, which differs from input dimension for deepstack models (e.g. qwen3vl)
                        const uint32_t n_embd_out = hparams.n_embd_out();

                        for (uint32_t s = 0; s < ubatch.n_seqs_unq; ++s) {
                            const llama_seq_id seq_id  = ubatch.seq_id_unq[s];
                            const int32_t      seq_idx = ubatch.seq_idx[seq_id];

                            embd_seq_out[seq_id].resize(n_embd_out);
                            ggml_backend_tensor_get_async(backend_embd, t_embd, embd_seq_out[seq_id].data(), (n_embd_out*seq_idx)*sizeof(float), n_embd_out*sizeof(float));
                        }
                    } break;
                case LLAMA_POOLING_TYPE_RANK:
                    {
                        // extract the rerank score - n_cls_out floats per sequence
                        auto & embd_seq_out = embd_seq;

                        const uint32_t n_cls_out = hparams.n_cls_out;

                        for (uint32_t s = 0; s < ubatch.n_seqs_unq; ++s) {
                            const llama_seq_id seq_id  = ubatch.seq_id_unq[s];
                            const int32_t      seq_idx = ubatch.seq_idx[seq_id];

                            embd_seq_out[seq_id].resize(n_cls_out);
                            ggml_backend_tensor_get_async(backend_embd, t_embd, embd_seq_out[seq_id].data(), (n_cls_out*seq_idx)*sizeof(float), n_cls_out*sizeof(float));
                        }
                    } break;
                case LLAMA_POOLING_TYPE_UNSPECIFIED:
                    {
                        GGML_ABORT("unknown pooling type");
                    }
            }
        }

        // [TAG_EXTRACT_TARGET_EMBEDDINGS]
        // daily4b lazy_d2h: a one-ubatch decode notes the copy; llama_get_embeddings_layer_inp does it when read
        static const bool lazy_li = [] { const char * v = getenv("DAILY4B_LAZY_LAYER_INP"); return v && atoi(v) == 1; }();
        bool extract_all_idxs = false;
        if (lazy_li && n_tokens_prev == 0 && ubatch.n_tokens == n_tokens_all) {
            for (uint32_t il = 0; il < cparams.embeddings_layer_inp.size(); ++il) {
                extract_all_idxs = extract_all_idxs || cparams.embeddings_layer_inp[il];
            }
            lazy_layer_inp.res          = res;
            lazy_layer_inp.token_offset = 0;
            lazy_layer_inp.n_tokens     = ubatch.n_tokens;
            lazy_layer_inp.pending      = extract_all_idxs;
        } else {
            lazy_layer_inp.pending = false;
            extract_all_idxs = extract_layer_inputs(res, n_tokens_prev, ubatch.n_tokens);
        }

        // extract nextn embeddings before
        // only meaningful in LLAMA_POOLING_TYPE_NONE (per-token); other pooling modes are ignored.
        {
            const bool masked    = cparams.embeddings_nextn_masked;
            const int64_t n_rows = masked ? n_outputs       : (int64_t) ubatch.n_tokens;
            const int64_t offset = masked ? n_outputs_prev  : n_tokens_prev;

            if (embd_nextn.data && t_h_nextn && n_rows > 0 && cparams.pooling_type == LLAMA_POOLING_TYPE_NONE) {
                ggml_backend_t backend_h = ggml_backend_sched_get_tensor_backend(sched.get(), t_h_nextn);
                GGML_ASSERT(backend_h != nullptr);

                const uint32_t n_embd  = hparams.n_embd_out();
                float * embd_nextn_out = embd_nextn.data + offset*n_embd;

                GGML_ASSERT((offset + n_rows)*n_embd <= (int64_t) embd_nextn.size);
                ggml_backend_tensor_get_async(backend_h, t_h_nextn, embd_nextn_out, 0, n_rows*n_embd*sizeof(float));
                extract_all_idxs = extract_all_idxs || !masked;
            }
        }

        if (extract_all_idxs) {
            GGML_ASSERT(ubatch.data && ubatch.data->batch_idxs.size() == ubatch.n_tokens);
            GGML_ASSERT(embd_batch_idxs.size() == (size_t) n_tokens_prev);
            const auto & batch_idxs = ubatch.data->batch_idxs;
            embd_batch_idxs.insert(embd_batch_idxs.end(), batch_idxs.begin(), batch_idxs.end());
        }

        if (has_samplers) {
            const auto stride = n_vocab;

            // async copy the sampling data from the backend to the host
            // daily4b d2h_batch (2026-10-14): all rows' small sampled outputs in one backend call ("ggml_backend_get_tensors_batch":
            // one kernel writing into the pinned output buffer) instead of one copy each; else the copies below
            bool d2h_done = false;
            {
                static const int ca_plan_mode = [] {
                    const char * p = getenv("DAILY4B_COPY_PLAN");
                    const int m = p ? atoi(p) : 0;
                    return m == 1 || m == 2 ? m : 0;
                }();
                struct ca_copy_lists {
                    std::vector<const ggml_tensor *> bs;
                    std::vector<void *> bd;
                    std::vector<size_t> bn;
                    std::vector<std::pair<std::vector<uint32_t> *, std::pair<uint32_t, uint32_t>>> bc;
                    bool busy = false;
                    void clear() { bs.clear(); bd.clear(); bn.clear(); bc.clear(); }
                };
                ca_copy_lists ca_local;
                static thread_local ca_copy_lists ca_saved;
                const bool ca_reuse = ca_plan_mode && !ca_saved.busy;
                auto & ca_plan = ca_reuse ? ca_saved : ca_local;
                struct ca_copy_release { bool * p; ~ca_copy_release() { if (p) { *p = false; } } };
                ca_copy_release ca_release{ca_reuse ? &ca_saved.busy : nullptr};
                if (ca_reuse) { ca_saved.busy = true; }
                ca_plan.clear(); // no binding survives; only vector capacity does
                auto & bs = ca_plan.bs; auto & bd = ca_plan.bd;
                auto & bn = ca_plan.bn; auto & bc = ca_plan.bc;
                ggml_backend_t bk = nullptr;
                bool ok = true;
                auto add = [&](const std::vector<ggml_tensor *> & ts, auto & dv, size_t str, std::vector<uint32_t> * counts) {
                    if (!ok || !dv.has_data()) {
                        return;
                    }
                    for (size_t i = 0; i < ts.size(); ++i) {
                        ggml_tensor * t = ts[i];
                        if (t == nullptr) {
                            continue;
                        }
                        const uint32_t row = n_outputs_prev + i;
                        const size_t ne = ggml_nelements(t);
                        ggml_backend_t b = ggml_backend_sched_get_tensor_backend(sched.get(), t);
                        if (!ggml_is_contiguous(t) || ne > str || (size_t) row * str + ne > dv.size || b == nullptr ||
                            (bk != nullptr && b != bk) || (counts && row >= counts->size())) {
                            ok = false;
                            return;
                        }
                        bk = b;
                        bs.push_back(t);
                        bd.push_back(dv.data + (size_t) row * str);
                        bn.push_back(ggml_nbytes(t));
                        if (counts) {
                            bc.push_back({ counts, { row, (uint32_t) ne } });
                        }
                    }
                };
                add(res->t_sampled,        sampling.sampled,    1,      nullptr);
                add(res->t_sampled_logits, sampling.logits,     stride, &sampling.logits_count);
                add(res->t_sampled_probs,  sampling.probs,      stride, &sampling.probs_count);
                add(res->t_candidates,     sampling.candidates, stride, &sampling.candidates_count);
                if (ca_plan_mode == 2) {
                    const auto ca_expected_backend = bk;
                    const bool ca_expected_ok = ok;
                std::vector<const ggml_tensor *> bs;
                std::vector<void *> bd;
                std::vector<size_t> bn;
                std::vector<std::pair<std::vector<uint32_t> *, std::pair<uint32_t, uint32_t>>> bc;   // counts to set after success
                ggml_backend_t bk = nullptr;
                bool ok = true;
                auto add = [&](const std::vector<ggml_tensor *> & ts, auto & dv, size_t str, std::vector<uint32_t> * counts) {
                    if (!ok || !dv.has_data()) {
                        return;
                    }
                    for (size_t i = 0; i < ts.size(); ++i) {
                        ggml_tensor * t = ts[i];
                        if (t == nullptr) {
                            continue;
                        }
                        const uint32_t row = n_outputs_prev + i;
                        const size_t ne = ggml_nelements(t);
                        ggml_backend_t b = ggml_backend_sched_get_tensor_backend(sched.get(), t);
                        if (!ggml_is_contiguous(t) || ne > str || (size_t) row * str + ne > dv.size || b == nullptr ||
                            (bk != nullptr && b != bk) || (counts && row >= counts->size())) {
                            ok = false;
                            return;
                        }
                        bk = b;
                        bs.push_back(t);
                        bd.push_back(dv.data + (size_t) row * str);
                        bn.push_back(ggml_nbytes(t));
                        if (counts) {
                            bc.push_back({ counts, { row, (uint32_t) ne } });
                        }
                    }
                };
                add(res->t_sampled,        sampling.sampled,    1,      nullptr);
                add(res->t_sampled_logits, sampling.logits,     stride, &sampling.logits_count);
                add(res->t_sampled_probs,  sampling.probs,      stride, &sampling.probs_count);
                add(res->t_candidates,     sampling.candidates, stride, &sampling.candidates_count);
                    uint64_t diff = bs != ca_plan.bs;
                    diff += bd != ca_plan.bd; diff += bn != ca_plan.bn; diff += bc != ca_plan.bc;
                    diff += bk != ca_expected_backend; diff += ok != ca_expected_ok;
                    static std::atomic<uint64_t> checks{0}, entries{0};
                    const uint64_t n = ++checks, count = (entries += bs.size());
                    if (diff || n <= 3 || n % 128 == 0) {
                        fprintf(stderr, "CA_COPY_D2H checks=%llu entries=%llu changed=%llu reused=%d\n",
                                (unsigned long long) n, (unsigned long long) count,
                                (unsigned long long) diff, (int) ca_reuse);
                    }
                    GGML_ASSERT(diff == 0);
                }
                if (ok && bk != nullptr && bs.size() > 1) {
                    typedef bool (*d2h_fn_t)(ggml_backend_t, const ggml_tensor * const *, void * const *, const size_t *, int);
                    ggml_backend_dev_t dev = ggml_backend_get_device(bk);
                    ggml_backend_reg_t reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
                    d2h_fn_t fn = reg ? (d2h_fn_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_get_tensors_batch") : nullptr;
                    if (fn && fn(bk, bs.data(), bd.data(), bn.data(), (int) bs.size())) {
                        for (auto & c : bc) {
                            (*c.first)[c.second.first] = c.second.second;
                        }
                        d2h_done = true;
                    }
                }
            }
            if (!d2h_done) {
            copy_tensor_async_rows(res->t_sampled,        sampling.sampled,    1,      n_outputs_prev, sched.get());
            copy_tensor_async_rows(res->t_sampled_logits, sampling.logits,     stride, n_outputs_prev, sched.get(), &sampling.logits_count);
            copy_tensor_async_rows(res->t_sampled_probs,  sampling.probs,      stride, n_outputs_prev, sched.get(), &sampling.probs_count);
            copy_tensor_async_rows(res->t_candidates,     sampling.candidates, stride, n_outputs_prev, sched.get(), &sampling.candidates_count);
            }
        }

        n_outputs_prev += n_outputs;
        n_tokens_prev  += ubatch.n_tokens;
    } while (mctx->next());
    if (dlog) {
        fprintf(dlog, "%lld %lld %d %s\n", (long long) dlog_t0, (long long) (ggml_time_us() - dlog_t0), (int) n_tokens_all, dlog_shapes.c_str());
        static FILE * dlog_parts = [] { const char * p = getenv("LLAMA_DECODE_LOG"); return p ? fopen((std::string(p) + ".parts").c_str(), "w") : (FILE *) nullptr; }();
        if (dlog_parts) {
            fprintf(dlog_parts, "%lld %lld %lld %lld %lld %lld %lld %lld\n", (long long) g_parts[0], (long long) g_parts[1], (long long) g_parts[2], (long long) g_parts[3], (long long) g_parts[4], (long long) g_parts[5], (long long) g_parts_build, (long long) g_parts_alloc);
        }
        for (auto & x : g_parts) { x = 0; }
        g_parts_build = 0; g_parts_alloc = 0;
        fflush(dlog);
    }

    // set to total number of outputs in the batch, for use in llama_get_logits_ith
    n_outputs = n_outputs_all;

    // set output mappings
    if (n_outputs > 0) {
        bool sorted_output = true;

        auto & out_ids = balloc->get_out_ids();

        GGML_ASSERT(out_ids.size() == (size_t) n_outputs);

        for (int64_t i = 0; i < n_outputs; ++i) {
            int64_t out_id = out_ids[i];
            output_ids[out_id] = i;
            if (out_id != i) {
                sorted_output = false;
            }
        }

        // make the outputs have the same order they had in the user-provided batch
        // note: this is mostly relevant for recurrent models atm
        if (!sorted_output && n_outputs > 1) {
            GGML_ASSERT((size_t) n_outputs == out_ids.size());

            // TODO: is there something more efficient which also minimizes swaps?
            // selection sort, to minimize swaps (from https://en.wikipedia.org/wiki/Selection_sort)
            for (uint32_t i = 0; i < n_outputs - 1; ++i) {
                uint32_t j_min = i;
                for (uint32_t j = i + 1; j < n_outputs; ++j) {
                    if (out_ids[j] < out_ids[j_min]) {
                        j_min = j;
                    }
                }
                if (j_min == i) {
                    continue;
                }
                std::swap(out_ids[i], out_ids[j_min]);

                // remember the swaps and apply them lazily upon logits/embeddings access
                output_swaps.push_back({ i, j_min });
            }

            std::fill(output_ids.begin(), output_ids.end(), -1);

            for (uint32_t i = 0; i < n_outputs; ++i) {
                output_ids[out_ids[i]] = i;
            }
        }
    }

    // wait for the computation to finish (automatically done when obtaining the model output)
    //synchronize();

    return 0;
}

//
// output
//

uint32_t llama_context::output_reserve(int32_t n_outputs) {
    const auto & hparams = model.hparams;
    const auto & vocab   = model.vocab;

    const int64_t n_outputs_max = std::max<int64_t>(n_outputs, n_seq_max());

    const auto n_batch    = cparams.n_batch;
    const auto n_vocab    = vocab.n_tokens();
    const auto n_embd     = hparams.n_embd;
    const auto n_embd_out = hparams.n_embd_out();

    bool has_logits     = true;
    bool has_embd       = cparams.embeddings;
    bool has_embd_nextn = cparams.embeddings_nextn;

    // TODO: hacky enc-dec support
    if (model.arch == LLM_ARCH_T5) {
        has_logits = true;
        has_embd   = true;
    }

    size_t backend_float_count = 0;
    size_t backend_token_count = 0;
    size_t embd_layer_inp_float_count = 0;

    logits.size     = has_logits     ? n_vocab*n_outputs_max     : 0;
    embd.size       = has_embd       ? n_embd_out*n_outputs_max  : 0;
    embd_nextn.size = has_embd_nextn ? n_embd_out*n_outputs_max  : 0;

    if (has_embd_nextn && !cparams.embeddings_nextn_masked) {
        // unmasked: nextn row exists for every token in the batch, not just
        // those flagged via batch.logits[i] -> size by token count instead.
        embd_nextn.size = (size_t) n_embd_out * n_batch;
    }

    for (bool enabled : cparams.embeddings_layer_inp) {
        if (enabled) {
            embd_layer_inp_float_count += (size_t) n_embd * n_batch;
        }
    }

    // Allocate backend sampling output buffers if there are backend samplers configured.
    const bool has_sampling = !sampling.samplers.empty();
    if (has_sampling) {
        backend_float_count = 2 * n_vocab * n_outputs_max;      // logits + probs
        backend_token_count = (1 + n_vocab) * n_outputs_max;    // sampled + candidates
    }

    if (output_ids.empty()) {
        // init, never resized afterwards
        output_ids.resize(n_batch);
    }

    const size_t prev_size = buf_output ? ggml_backend_buffer_get_size(buf_output.get()) : 0;
    const size_t new_size  =
        (logits.size + embd.size + embd_nextn.size + embd_layer_inp_float_count + backend_float_count) * sizeof(float) +
        (                                                                         backend_token_count) * sizeof(llama_token);

    // alloc only when more than the current capacity is required
    // TODO: also consider shrinking the buffer
    if (!buf_output || prev_size < new_size) {
        if (buf_output) {
#ifndef NDEBUG
            // This doesn't happen often, but may be annoying in some cases (like the HellaSwag benchmark)
            LLAMA_LOG_DEBUG("%s: reallocating output buffer from size %.02f MiB to %.02f MiB\n", __func__, prev_size / 1024.0 / 1024.0, new_size / 1024.0 / 1024.0);
#endif
            synchronize();

            // TODO: not needed?
            buf_output = nullptr;
            logits.data = nullptr;
            embd.data = nullptr;
            embd_nextn.data = nullptr;
            for (auto & layer_inp : embd_layer_inp) {
                layer_inp = {nullptr, 0};
            }
        }

        auto * buft = ggml_backend_cpu_buffer_type();
        // try to use the host buffer of the device where the output tensor is allocated for faster transfer to system memory
        auto * output_dev = model.dev_output();
        auto * output_dev_host_buft = output_dev ? ggml_backend_dev_host_buffer_type(output_dev) : nullptr;
        if (output_dev_host_buft) {
            buft = output_dev_host_buft;
        }
        buf_output.reset(ggml_backend_buft_alloc_buffer(buft, new_size));
        if (buf_output == nullptr) {
            LLAMA_LOG_ERROR("%s: failed to allocate output buffer of size %.2f MiB\n", __func__, new_size / (1024.0 * 1024.0));
            return 0;
        }
        ggml_backend_buffer_clear(buf_output.get(), 0);
    }

    float * output_base = (float *) ggml_backend_buffer_get_base(buf_output.get());

    size_t offset = 0;
    uint8_t * base = (uint8_t *) output_base;

    logits = has_logits ? buffer_view<float>{output_base, logits.size} : buffer_view<float>{nullptr, 0};
    offset += logits.size * sizeof(float);

    embd = has_embd ? buffer_view<float>{(float *) (base + offset), embd.size} : buffer_view<float>{nullptr, 0};
    offset += embd.size * sizeof(float);

    embd_nextn = has_embd_nextn ? buffer_view<float>{(float *) (base + offset), embd_nextn.size} : buffer_view<float>{nullptr, 0};
    offset += embd_nextn.size * sizeof(float);

    for (uint32_t il = 0; il < embd_layer_inp.size(); ++il) {
        if (cparams.embeddings_layer_inp[il]) {
            embd_layer_inp[il] = buffer_view<float>{(float *) (base + offset), (size_t) n_embd * n_batch};
            offset += embd_layer_inp[il].size * sizeof(float);
        } else {
            embd_layer_inp[il] = buffer_view<float>{nullptr, 0};
        }
    }

    if (has_sampling) {
        sampling.logits = {(float *) (base + offset), (size_t)(n_vocab*n_outputs_max)};
        offset += sampling.logits.size * sizeof(float);

        sampling.probs = {(float *) (base + offset), (size_t)(n_vocab*n_outputs_max)};
        offset += sampling.probs.size * sizeof(float);

        sampling.sampled = {(llama_token *) (base + offset), (size_t)n_outputs_max};
        offset += sampling.sampled.size * sizeof(llama_token);

        sampling.candidates = {(llama_token *) (base + offset), (size_t)(n_vocab*n_outputs_max)};
        offset += sampling.candidates.size * sizeof(llama_token);

        // The count vectors keep track of the actual number of logits/probs/candidates
        // copied from the backend for each output row.

        sampling.logits_count.resize(n_outputs_max);
        sampling.probs_count.resize(n_outputs_max);
        sampling.candidates_count.resize(n_outputs_max);

        std::fill(sampling.logits_count.begin(),     sampling.logits_count.end(),     0);
        std::fill(sampling.probs_count.begin(),      sampling.probs_count.end(),      0);
        std::fill(sampling.candidates_count.begin(), sampling.candidates_count.end(), 0);

        std::fill_n(sampling.sampled.data, sampling.sampled.size, LLAMA_TOKEN_NULL);
    } else {
        sampling.logits     = {nullptr, 0};
        sampling.probs      = {nullptr, 0};
        sampling.sampled    = {nullptr, 0};
        sampling.candidates = {nullptr, 0};

        sampling.logits_count.clear();
        sampling.probs_count.clear();
        sampling.candidates_count.clear();
    }

    // set all ids as invalid (negative)
    std::fill(output_ids.begin(), output_ids.end(), -1);

    this->n_outputs = 0;

    GGML_ASSERT(n_outputs_max <= cparams.n_outputs_max);

    return n_outputs_max;
}

bool llama_context::extract_layer_inputs(const llm_graph_result * res, size_t token_offset, size_t n_tokens) {
    bool extracted = false;
    for (uint32_t il = 0; il < cparams.embeddings_layer_inp.size(); ++il) {
        if (!cparams.embeddings_layer_inp[il]) {
            continue;
        }
        if (!embd_layer_inp[il].has_data()) {
            GGML_ABORT("output layer input buffer not allocated");
        }
        ggml_tensor * t = res->get_layer_inp((int) il);
        if (!t) {
            GGML_ABORT("layer input tensor not found");
        }

        const size_t nbytes = ggml_nbytes(t);
        const size_t nfloats = nbytes / sizeof(float);
        GGML_ASSERT(n_tokens > 0);
        GGML_ASSERT(nfloats % n_tokens == 0);

        const size_t row_floats = nfloats / n_tokens;
        GGML_ASSERT(row_floats == model.hparams.n_embd);
        const size_t dst_offset = token_offset * row_floats;
        GGML_ASSERT(dst_offset + nfloats <= embd_layer_inp[il].size);

        ggml_backend_t backend = ggml_backend_sched_get_tensor_backend(sched.get(), t);
        GGML_ASSERT(backend != nullptr);
        // Tensor-split backends require a zero source offset.
        ggml_backend_tensor_get_async(backend, t, embd_layer_inp[il].data + dst_offset, 0, nbytes);
        extracted = true;
    }
    return extracted;
}

void llama_context::output_reorder() {
    const uint64_t n_vocab     = model.vocab.n_tokens();
    const uint64_t n_embd      = model.hparams.n_embd;
    const uint64_t n_embd_out  = model.hparams.n_embd_out();

    for (size_t s = 0; s < output_swaps.size(); ++s) {
        const uint64_t i0 = output_swaps[s].i0;
        const uint64_t i1 = output_swaps[s].i1;

        if (logits.size > 0 && raw_logits_filled) {   // checkspeed: skip rows this batch never filled
            for (uint64_t k = 0; k < n_vocab; k++) {
                std::swap(logits.data[i0*n_vocab + k], logits.data[i1*n_vocab + k]);
            }
        }

        if (embd.size > 0) {
            for (uint64_t k = 0; k < n_embd_out; k++) {
                std::swap(embd.data[i0*n_embd_out + k], embd.data[i1*n_embd_out + k]);
            }
        }

        if (embd_nextn.size > 0 && cparams.embeddings_nextn_masked) {
            for (uint64_t k = 0; k < n_embd_out; k++) {
                std::swap(embd_nextn.data[i0*n_embd_out + k], embd_nextn.data[i1*n_embd_out + k]);
            }
        }

        if (!sampling.samplers.empty()) {
            assert(sampling.logits.size > 0);
            assert(sampling.probs.size > 0);
            assert(sampling.candidates.size > 0);
            assert(sampling.sampled.size > 0);
            assert(sampling.logits_count.size() > 0);
            assert(sampling.probs_count.size() > 0);
            assert(sampling.candidates_count.size() > 0);

            // checkspeed: swap only the filled part of each row (the getters never read past the counts)
            const uint64_t nl = std::max(sampling.logits_count[i0],     sampling.logits_count[i1]);
            const uint64_t np = std::max(sampling.probs_count[i0],      sampling.probs_count[i1]);
            const uint64_t nc = std::max(sampling.candidates_count[i0], sampling.candidates_count[i1]);
            std::swap_ranges(sampling.logits.data     + i0*n_vocab, sampling.logits.data     + i0*n_vocab + nl, sampling.logits.data     + i1*n_vocab);
            std::swap_ranges(sampling.probs.data      + i0*n_vocab, sampling.probs.data      + i0*n_vocab + np, sampling.probs.data      + i1*n_vocab);
            std::swap_ranges(sampling.candidates.data + i0*n_vocab, sampling.candidates.data + i0*n_vocab + nc, sampling.candidates.data + i1*n_vocab);

            std::swap(sampling.sampled.data[i0],     sampling.sampled.data[i1]);
            std::swap(sampling.logits_count[i0],     sampling.logits_count[i1]);
            std::swap(sampling.probs_count[i0],      sampling.probs_count[i1]);
            std::swap(sampling.candidates_count[i0], sampling.candidates_count[i1]);
        }
    }

    output_swaps.clear();

    // [TAG_EXTRACT_TARGET_EMBEDDINGS]
    // Layer inputs and unmasked NextN embeddings contain all token rows, independent of logits selection.
    for (size_t i = 0; i < embd_batch_idxs.size(); ++i) {
        while (embd_batch_idxs[i] != (int32_t) i) {
            const int32_t j = embd_batch_idxs[i];
            GGML_ASSERT(j >= 0 && (size_t) j < embd_batch_idxs.size());
            if (embd_nextn.has_data() && !cparams.embeddings_nextn_masked) {
                for (size_t k = 0; k < n_embd_out; ++k) {
                    std::swap(embd_nextn.data[i*n_embd_out + k], embd_nextn.data[j*n_embd_out + k]);
                }
            }
            for (auto & layer : embd_layer_inp) {
                if (layer.has_data()) {
                    for (size_t k = 0; k < n_embd; ++k) {
                        std::swap(layer.data[i*n_embd + k], layer.data[j*n_embd + k]);
                    }
                }
            }
            std::swap(embd_batch_idxs[i], embd_batch_idxs[j]);
        }
    }
    embd_batch_idxs.clear();
}

//
// graph
//

uint32_t llama_context::graph_max_nodes(uint32_t n_tokens) const {
    uint32_t res;
    if (model.arch == LLM_ARCH_KIMI_K3 || model.arch == LLM_ARCH_GLM5_NEXT) {
        // the n_tokens*40 budget below is exhausted at ubatch 3840
        res = std::max<uint32_t>(n_tokens * 160, 64u * model.n_tensors());
    } else if (model.arch == LLM_ARCH_HRM_TEXT) {
        // the 128-slot looped graph needs roughly one stack per token budget
        res = std::max<uint32_t>(n_tokens * 80, 64u * model.n_tensors());
    } else if (model.arch == LLM_ARCH_QWEN3NEXT ||
        model.arch == LLM_ARCH_KIMI_LINEAR ||
        model.arch == LLM_ARCH_BAILINGMOE3 ||
        model.arch == LLM_ARCH_QWEN35 ||
        model.arch == LLM_ARCH_QWEN35MOE ||
        model.arch == LLM_ARCH_QWEN4EXP ||
        model.arch == LLM_ARCH_DEEPSEEK4 ||
        (model.arch == LLM_ARCH_DFLASH && model.hparams.dsv4_hc_mult > 0) ||
        model.arch == LLM_ARCH_NANBEIGE ||
        model.arch == LLM_ARCH_MINIMAX_01 ||
        model.arch == LLM_ARCH_MINIMAX_M3 ||
        model.arch == LLM_ARCH_HY_V4) {
        res = std::max<uint32_t>(n_tokens * 40, 32u * model.n_tensors());
    } else if (model.arch == LLM_ARCH_DFLASH && model.hparams.dflash_selector_rank > 0) {
        // DFlash2's convolutions and selector are shape work rather than matmuls,
        // so they cost ~8.6 nodes per tensor against ~5.9 for a plain DFlash draft
        res = std::max<uint32_t>(1024u, 12u*model.n_tensors());
    } else {
        res = std::max<uint32_t>(1024u, 8u*model.n_tensors());
        for (const auto & lora : model.loras) {
            res += lora->get_n_nodes();
        }
    }

    uint32_t n_sampling_nodes = 0;
    uint32_t n_sampling_nodes_max = 0;
    for (const auto & [seq_id, sampler] : sampling.samplers) {
        const uint32_t n_nodes = llama_sampler_backend_n_nodes(sampler);
        n_sampling_nodes += n_nodes;
        if (cparams.n_outputs_max_per_seq > 1) {
            n_sampling_nodes_max = std::max(n_sampling_nodes_max, n_nodes);
        }
    }

    const uint32_t n_sampling_outputs_max = std::min<uint64_t>(
            std::min(n_tokens, cparams.n_outputs_max),
            (uint64_t) cparams.n_seq_max * cparams.n_outputs_max_per_seq);

    res += n_sampling_nodes;
    if (n_sampling_outputs_max > 1) {
        res += (n_sampling_outputs_max - 1) * n_sampling_nodes_max;
    }

    if (cparams.training) {
        res *= 4;
    }

    return res;
}

llm_graph_result * llama_context::get_gf_res_reserve() const {
    return static_cast<llm_graph_result *>(gf_res_reserve.get());
}

llm_graph_result * llama_context::get_gf_res_prev() {
    auto & res = gf_res_prev[n_outputs > 0];
    if (!res) {
        res.reset(new llm_graph_result(gf_res_reserve->get_max_nodes()));
    }
    return res.get();
}

// pack sampler outputs into as few sequences as possible before using sequences without samplers
static void ubatch_prepare_reserve(
              llama_ubatch                            & ubatch,
              uint32_t                                  n_outputs,
        const std::map<llama_seq_id, llama_sampler *> & samplers,
              uint32_t                                  n_outputs_max_per_seq) {
    const uint32_t n_seqs       = ubatch.n_seqs;
    const uint32_t n_seq_tokens = ubatch.n_seq_tokens;

    for (uint32_t s = 0; s < n_seqs; ++s) {
        for (uint32_t t = 0; t < n_seq_tokens; ++t) {
            const uint32_t i = s * n_seq_tokens + t;
            ubatch.n_seq_id[i] = 1;
            ubatch.seq_id[i] = &ubatch.seq_id_unq[s];
        }
    }

    // sequences with a sampler that fit in this ubatch
    std::vector<uint32_t> sampler_seqs;
    std::vector<bool> has_sampler(n_seqs, false);
    for (const auto & entry : samplers) {
        const llama_seq_id seq_id = entry.first;
        if (seq_id < 0 || (uint32_t) seq_id >= n_seqs) {
            continue;
        }

        sampler_seqs.push_back(seq_id);
        has_sampler[seq_id] = true;
    }

    uint32_t n_outputs_set = 0;

    const uint32_t n_outputs_per_seq = std::min(n_seq_tokens, n_outputs_max_per_seq);
    for (uint32_t s : sampler_seqs) {
        if (n_outputs_set >= n_outputs) {
            break;
        }

        for (uint32_t t = 0; t < n_outputs_per_seq && n_outputs_set < n_outputs; ++t) {
            ubatch.output[s * n_seq_tokens + t] = true;
            ++n_outputs_set;
        }
    }

    // use sequences without samplers for any remaining outputs
    for (uint32_t t = 0; t < n_seq_tokens && n_outputs_set < n_outputs; ++t) {
        for (uint32_t s = 0; s < n_seqs && n_outputs_set < n_outputs; ++s) {
            if (has_sampler[s]) {
                continue;
            }

            ubatch.output[s * n_seq_tokens + t] = true;
            ++n_outputs_set;
        }
    }
}

ggml_cgraph * llama_context::graph_reserve(
        uint32_t n_tokens, uint32_t n_seqs, uint32_t n_outputs, const llama_memory_context_i * mctx, bool split_only, size_t * sizes) {
    LLAMA_LOG_DEBUG("%s: reserving a graph for ubatch with n_tokens = %4u, n_seqs = %2u, n_outputs = %4u\n", __func__, n_tokens, n_seqs, n_outputs);
    GGML_ASSERT(n_outputs >= 1);

    if (n_tokens % n_seqs != 0) {
        n_tokens = ((n_tokens + (n_seqs - 1)) / n_seqs) * n_seqs; // round to next multiple of n_seqs
        LLAMA_LOG_DEBUG("%s: making n_tokens a multiple of n_seqs - n_tokens = %u, n_seqs = %u, n_outputs = %u\n", __func__, n_tokens, n_seqs, n_outputs);
    }

    ggml_backend_sched_reset(sched.get());

    // when the scheduler is reset, we cannot reuse old graphs, so we reset the previous graph results
    for (auto & res : gf_res_prev) {
        if (res) {
            res->reset();
        }
    }
    gf_res_prev_active = nullptr; gf_res_alt_active = nullptr; gf_res_tree_active = nullptr;

    // store the n_outputs as it is, and restore it afterwards
    // TODO: not sure if needed, might simplify in the future by removing this
    const auto save_n_outputs = this->n_outputs;

    this->n_outputs = n_outputs;

    llama_batch_allocr balloc(model.hparams.n_pos_per_embd());
    llama_ubatch ubatch = balloc.ubatch_reserve(n_tokens/n_seqs, n_seqs);

    ubatch_prepare_reserve(ubatch, n_outputs, sampling.samplers, cparams.n_outputs_max_per_seq);

    auto * res = gf_res_reserve.get();

    const auto gparams = graph_params(res, ubatch, mctx, ctx_type_to_graph_type(cparams.ctx_type));

    res->reset();

    auto * gf = model.build_graph(gparams);

    // check the graph before scheduling: cross-backend copies break the producer chain that the check follows
    if (!hadamard_verified && gf && (!hdmd_ctx.rot.empty() || !hdmd_ctx.inv.empty())) {
        llama_verify_hadamard_graph(gf, hdmd_ctx.rot, hdmd_ctx.inv);
        hadamard_verified = true;
    }

    this->n_input_tensors = llama_graph_n_input_tensors(gf);
    this->n_outputs = save_n_outputs;

    // initialize scheduler with the specified graph
    if (split_only) {
        if (sizes) {
            ggml_backend_sched_reserve_size(sched.get(), gf, sizes);
        } else {
            ggml_backend_sched_split_graph(sched.get(), gf);
        }
    } else if (!ggml_backend_sched_reserve(sched.get(), gf)) {
        GGML_ASSERT(!sizes);
        LLAMA_LOG_ERROR("%s: failed to allocate compute buffers\n", __func__);
        return nullptr;
    }

    return gf;
}

llm_graph_params llama_context::graph_params(
                        llm_graph_result * res,
                      const llama_ubatch & ubatch,
            const llama_memory_context_i * mctx,
                          llm_graph_type   gtype) const {
    return {
        /*.arch        =*/ model.arch,
        /*.hparams     =*/ model.hparams,
        /*.cparams     =*/ cparams,
        /*.ubatch      =*/ ubatch,
        /*.gtype       =*/ gtype,
        /*.sched       =*/ sched.get(),
        /*.backend_cpu =*/ backend_cpu,
        /*.fa_kv_f16   =*/ &fa_kv_f16,
        /*.cvec        =*/ cvec.get(),
        /*.loras       =*/ loras.get(),
        /*.mctx        =*/ mctx,
        /*.cross       =*/ &cross,
        /*.prec_policy =*/ &model.prec_policy,
        /*.hdmd        =*/ (hdmd_ctx.rot.empty() && hdmd_ctx.inv.empty()) ? nullptr : &hdmd_ctx,
        /*.samplers    =*/ sampling.samplers,
        /*.n_outputs   =*/ n_outputs,
        /*.cb          =*/ graph_get_cb(),
        /*.res         =*/ res,
    };
}

ggml_status llama_context::graph_compute(
            ggml_cgraph * gf,
                   bool   batched) {
    int n_threads        = batched ? cparams.n_threads_batch : cparams.n_threads;
    ggml_threadpool_t tp = batched ? threadpool_batch        : threadpool;

    if (backend_cpu != nullptr) {
        auto * reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(backend_cpu));
        auto * set_threadpool_fn = (decltype(ggml_backend_cpu_set_threadpool) *) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cpu_set_threadpool");
        if (set_threadpool_fn) {
            set_threadpool_fn(backend_cpu, tp);
        }
    }

    // set the number of threads for all the backends
    for (const auto & set_n_threads_fn : set_n_threads_fns) {
        set_n_threads_fn.second(set_n_threads_fn.first, n_threads);
    }

    auto status = ggml_backend_sched_graph_compute_async(sched.get(), gf);
    if (status != GGML_STATUS_SUCCESS) {
        LLAMA_LOG_ERROR("%s: ggml_backend_sched_graph_compute_async failed with error %d\n", __func__, status);
    }

    // fprintf(stderr, "splits: %d\n", ggml_backend_sched_get_n_splits(sched));

    return status;
}

llm_graph_cb llama_context::graph_get_cb() const {
    return [&](const llama_ubatch & ubatch, ggml_tensor * cur, const char * name, int il) {
        if (il >= 0) {
            ggml_format_name(cur, "%s-%d", name, il);
        } else {
            ggml_set_name(cur, name);
        }

        // - norm may be automatically assigned to the backend of the previous layer, increasing data transfer between backends
        // - force the last op of the layer on the specified backend to avoid running it on the backend of the next layer due to scheduling
        // FIXME: fix in ggml_backend_sched
        const bool full_offload = model.n_gpu_layers() > model.hparams.n_layer_all;
        if (ubatch.n_tokens < 32 || full_offload) {
            if (il != -1 && (strcmp(name, "norm") == 0 || strcmp(name, "l_last") == 0)) {
                const auto & dev_layer = model.dev_layer(il);
                for (const auto & backend : backends) {
                    if (ggml_backend_get_device(backend.get()) == dev_layer) {
                        if (ggml_backend_supports_op(backend.get(), cur)) {
                            ggml_backend_sched_set_tensor_backend(sched.get(), cur, backend.get());
                        }
                    }
                }
            }
        }
    };
}

//
// state save/load
//

class llama_io_write_dummy : public llama_io_write_i {
public:
    llama_io_write_dummy(bool skip_tensors) : skip_tensors(skip_tensors) {}

    void write(const void * /* src */, size_t size) override {
        size_written += size;
    }

    void write_tensor(ggml_tensor * /* tensor */, size_t /* offset */, size_t size) override {
        if (skip_tensors) {
            return;
        }

        size_written += size;
    }

    size_t n_bytes() override {
        return size_written;
    }

private:
    const bool skip_tensors;

    size_t size_written = 0;
};

class llama_io_write_host : public llama_io_write_i {
public:
    llama_io_write_host(
            uint8_t * p, size_t len) : ptr(p), buf_size(len) {}

    ~llama_io_write_host() {
        // TODO: add backend support to batch tensor_get? or some other way to speed this up
        for (const auto & winfo : winfos) {
            ggml_backend_tensor_get(winfo.tensor, winfo.ptr, winfo.offset, winfo.size);
        }
    }

    void write(const void * src, size_t size) override {
        if (size > buf_size) {
            throw std::runtime_error("unexpectedly reached end of buffer");
        }
        memcpy(ptr, src, size);
        ptr += size;
        size_written += size;
        buf_size -= size;
    }

    void write_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
        if (size > buf_size) {
            throw std::runtime_error("unexpectedly reached end of buffer");
        }

        // save the write for later during destruction
        winfos.push_back({tensor, ptr, size, offset});

        ptr += size;
        size_written += size;
        buf_size -= size;
    }

    size_t n_bytes() override {
        return size_written;
    }

private:
    uint8_t * ptr;
    size_t buf_size = 0;
    size_t size_written = 0;

    struct write_info {
        ggml_tensor * tensor;
        uint8_t * ptr;
        size_t size;
        size_t offset;
    };
    std::vector<write_info> winfos;
};

class llama_io_read_host : public llama_io_read_i {
public:
    llama_io_read_host(const uint8_t * p, size_t len) : ptr(p), buf_size(len) {}

    ~llama_io_read_host() {
        // flush the reads
        for (const auto & rinfo : rinfos) {
            ggml_backend_tensor_set(rinfo.tensor, rinfo.ptr, rinfo.offset, rinfo.size);
        }
    }

    void read(void * dst, size_t size) override {
        if (size > buf_size) {
            throw std::runtime_error("unexpectedly reached end of buffer");
        }
        memcpy(dst, ptr, size);
        ptr += size;
        size_read += size;
        buf_size -= size;
    }

    void read_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
        if (size > buf_size) {
            throw std::runtime_error("unexpectedly reached end of buffer");
        }

        // save for later during destruction
        rinfos.push_back({tensor, ptr, size, offset});

        ptr += size;
        size_read += size;
        buf_size -= size;
    }

    void discard() override {
        rinfos.clear();
    }

    size_t n_bytes() override {
        return size_read;
    }

private:
    const uint8_t * ptr;
    size_t buf_size = 0;
    size_t size_read = 0;

    struct read_info {
        ggml_tensor * tensor;
        const uint8_t * ptr;
        size_t size;
        size_t offset;
    };
    std::vector<read_info> rinfos;
};

class llama_io_write_file : public llama_io_write_i {
public:
    llama_io_write_file(llama_file * f) : file(f) {}

    void write(const void * src, size_t size) override {
        file->write_raw(src, size);
        size_written += size;
    }

    void write_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
        temp_buffer.resize(size);
        ggml_backend_tensor_get(tensor, temp_buffer.data(), offset, size);
        write(temp_buffer.data(), temp_buffer.size());
    }

    size_t n_bytes() override {
        return size_written;
    }

private:
    llama_file * file;
    size_t size_written = 0;
    std::vector<uint8_t> temp_buffer;
};

class llama_io_read_file : public llama_io_read_i {
public:
    llama_io_read_file(llama_file * f) : file(f) {}

    void read(void * dst, size_t size) override {
        file->read_raw(dst, size);
        size_read += size;
    }

    void read_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
        temp_buffer.resize(size);
        read(temp_buffer.data(), size);
        ggml_backend_tensor_set(tensor, temp_buffer.data(), offset, size);
    }

    size_t n_bytes() override {
        return size_read;
    }

private:
    llama_file * file;
    size_t size_read = 0;
    std::vector<uint8_t> temp_buffer;
};

class llama_io_write_device : public llama_io_write_i {
public:
    llama_io_write_device(uint8_t * p, size_t len, llama_memory_buffers & mbufs) : ptr(p), buf_size(len), mbufs(mbufs)  {
    }

    ~llama_io_write_device() {
        llama_memory_buffers mbufs_new;

        for (const auto & winfo : winfos) {
            auto * buft = ggml_backend_buffer_get_type(winfo.tensor->buffer);

            mbufs_new[buft].n_tensors++;
            mbufs_new[buft].total_size += winfo.size;
        }

        for (auto & [buft, mbuf] : mbufs_new) {
            ggml_init_params params = {
                /*.mem_size   =*/ 2*mbuf.n_tensors*ggml_tensor_overhead(),
                /*.mem_buffer =*/ NULL,
                /*.no_alloc   =*/ true,
            };

            mbuf.ctx.reset(ggml_init(params));

            mbuf.org.reserve(mbuf.n_tensors);
            mbuf.cpy.reserve(mbuf.n_tensors);
        }

        for (const auto & winfo : winfos) {
            auto * buft = ggml_backend_buffer_get_type(winfo.tensor->buffer);

            GGML_ASSERT(winfo.size % ggml_type_size(winfo.tensor->type) == 0);
            const int64_t n = winfo.size/ggml_type_size(winfo.tensor->type)*ggml_blck_size(winfo.tensor->type);

            auto & mbuf = mbufs_new[buft];

            mbuf.org.push_back(ggml_view_1d      (mbuf.ctx.get(), winfo.tensor, n, winfo.offset));
            mbuf.cpy.push_back(ggml_new_tensor_1d(mbuf.ctx.get(), winfo.tensor->type, n));
        }

        for (auto & [buft, mbuf] : mbufs_new) {
            auto & mbuf_cur = mbufs[buft];

            bool need_alloc = false;

            need_alloc = need_alloc || (!mbuf_cur.buf);
            need_alloc = need_alloc || (mbuf_cur.org.size() != mbuf.org.size());
            need_alloc = need_alloc || (mbuf_cur.total_size != mbuf.total_size);

            if (!need_alloc) {
                for (size_t i = 0; i < mbuf_cur.org.size(); ++i) {
                    auto * org0 = mbuf_cur.org[i];
                    auto * org1 = mbuf.org[i];

                    if (!ggml_are_same_shape(org0, org1)) {
                        need_alloc = true;
                        break;
                    }

                    if (org0->view_src != org1->view_src || org0->view_offs != org1->view_offs) {
                        need_alloc = true;
                        break;
                    }
                }
            }

            if (need_alloc) {
                if (!mbuf_cur.buf || mbuf_cur.total_size != mbuf.total_size) {
                    mbuf_cur = std::move(mbuf);

                    mbuf_cur.buf.reset(ggml_backend_alloc_ctx_tensors_from_buft(mbuf_cur.ctx.get(), buft));

                    LLAMA_LOG_INFO("%s: allocated '%s' buffer %.3f MiB\n", __func__, ggml_backend_buft_name(buft), mbuf.total_size/1024.0/1024.0);
                } else {
                    //LLAMA_LOG_INFO("%s: reallocating tensors in '%s' buffer %.3f MiB\n", __func__, ggml_backend_buft_name(buft), mbuf.total_size/1024.0/1024.0);

                    // save the old buffer and allocate the new tensors in it
                    auto buf = std::move(mbuf_cur.buf);

                    mbuf_cur = std::move(mbuf);

                    ggml_tallocr talloc = ggml_tallocr_new(buf.get());

                    for (size_t i = 0; i < mbuf_cur.org.size(); ++i) {
                        ggml_backend_view_init(mbuf_cur.org[i]);
                        ggml_tallocr_alloc(&talloc, mbuf_cur.cpy[i]);
                    }

                    mbuf_cur.buf = std::move(buf);
                }
            }

            for (size_t i = 0; i < mbuf_cur.org.size(); ++i) {
                ggml_backend_tensor_copy(mbuf_cur.org[i], mbuf_cur.cpy[i]);
            }
        }
    }

    void write(const void * src, size_t size) override {
        if (size > buf_size) {
            throw std::runtime_error("unexpectedly reached end of buffer");
        }
        memcpy(ptr, src, size);
        ptr += size;
        size_written += size;
        buf_size -= size;
    }

    void write_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
        // save the write for later during destruction
        winfos.push_back({tensor, ptr, size, offset});
    }

    size_t n_bytes() override {
        return size_written;
    }

private:
    uint8_t * ptr;
    size_t buf_size = 0;
    size_t size_written = 0;

    struct write_info {
        ggml_tensor * tensor;
        uint8_t * ptr;
        size_t size;
        size_t offset;
    };
    std::vector<write_info> winfos;

    llama_memory_buffers & mbufs;
};

class llama_io_read_device : public llama_io_read_i {
public:
    llama_io_read_device(const uint8_t * p, size_t len, const llama_memory_buffers & mbufs) : ptr(p), buf_size(len), mbufs(mbufs) {
    }

    ~llama_io_read_device() {
        llama_memory_buffers mbufs_new;

        for (const auto & rinfo : rinfos) {
            auto * buft = ggml_backend_buffer_get_type(rinfo.tensor->buffer);

            mbufs_new[buft].n_tensors++;
            mbufs_new[buft].total_size += rinfo.size;
        }

        for (auto & [buft, mbuf] : mbufs_new) {
            ggml_init_params params = {
                /*.mem_size   =*/ mbuf.n_tensors*ggml_tensor_overhead(),
                /*.mem_buffer =*/ NULL,
                /*.no_alloc   =*/ true,
            };

            mbuf.ctx.reset(ggml_init(params));

            mbuf.org.reserve(mbuf.n_tensors);
        }

        for (const auto & rinfo : rinfos) {
            auto * buft = ggml_backend_buffer_get_type(rinfo.tensor->buffer);

            GGML_ASSERT(rinfo.size % ggml_type_size(rinfo.tensor->type) == 0);
            const int64_t n = rinfo.size/ggml_type_size(rinfo.tensor->type)*ggml_blck_size(rinfo.tensor->type);

            auto & mbuf = mbufs_new[buft];

            mbuf.org.push_back(ggml_view_1d(mbuf.ctx.get(), rinfo.tensor, n, rinfo.offset));

            ggml_backend_view_init(mbuf.org.back());
        }

        for (auto & [buft, mbuf] : mbufs_new) {
            const auto & mbuf_cur = mbufs.at(buft);

            if (!mbuf_cur.buf || mbuf_cur.total_size != mbuf.total_size) {
                GGML_ABORT("%s: memory buffer mismatch\n", __func__);
            }

            if (mbuf_cur.n_tensors == mbuf.n_tensors) {
                // an equal tensor count does not imply the same chunking, e.g. save ranges [2,1] vs restore runs [1,2]
                bool same_chunking = true;
                for (size_t i = 0; i < mbuf_cur.org.size(); ++i) {
                    if (ggml_nbytes(mbuf_cur.cpy[i]) != ggml_nbytes(mbuf.org[i])) {
                        same_chunking = false;
                        break;
                    }
                }

                if (same_chunking) {
                    // same chunking: copy 1:1 by index
                    for (size_t i = 0; i < mbuf_cur.org.size(); ++i) {
                        ggml_backend_tensor_copy(mbuf_cur.cpy[i], mbuf.org[i]);
                    }
                    continue;
                }
            }

            // different chunking: copy the write-side data (mbuf_cur.cpy) into the read-side targets (mbuf.org)
            // with a byte cursor. Write and read enumerate the same logical data in the same order but may chunk
            // it differently (even with an equal number of tensors), so copy across tensor boundaries rather than
            // 1:1 by index.
            const size_t total = mbuf_cur.total_size;

            ggml_init_params params_scratch = {
                /*.mem_size   =*/ 2*(mbuf_cur.cpy.size() + mbuf.org.size())*ggml_tensor_overhead(),
                /*.mem_buffer =*/ NULL,
                /*.no_alloc   =*/ true,
            };
            ggml_context * ctx_scratch = ggml_init(params_scratch);

            size_t src_pos  = 0;
            size_t dst_pos  = 0;
            size_t src_j    = 0;
            size_t dst_i    = 0;
            size_t src_base = 0;
            size_t dst_base = 0;

            while (src_pos < total) {
                const auto & src_t = mbuf_cur.cpy[src_j];
                const auto & dst_t = mbuf.org[dst_i];

                const size_t src_size = ggml_nbytes(src_t);
                const size_t dst_size = ggml_nbytes(dst_t);

                const size_t src_off  = src_pos - src_base;
                const size_t dst_off  = dst_pos - dst_base;

                const size_t n_copy = std::min(src_size - src_off, dst_size - dst_off);

                GGML_ASSERT(n_copy % ggml_type_size(src_t->type) == 0);
                const int64_t n_el = n_copy / ggml_type_size(src_t->type) * ggml_blck_size(src_t->type);

                auto * src_v = ggml_view_1d(ctx_scratch, src_t, n_el, src_off);
                ggml_backend_view_init(src_v);
                auto * dst_v = ggml_view_1d(ctx_scratch, dst_t, n_el, dst_off);
                ggml_backend_view_init(dst_v);

                ggml_backend_tensor_copy(src_v, dst_v);

                src_pos += n_copy;
                dst_pos += n_copy;

                if (src_pos - src_base == src_size) {
                    src_base = src_pos;
                    ++src_j;
                }
                if (dst_pos - dst_base == dst_size) {
                    dst_base = dst_pos;
                    ++dst_i;
                }
            }

            GGML_ASSERT(src_pos == total && dst_pos == total);
            // any tensors left unvisited hold no data
            for (size_t i = src_j; i < mbuf_cur.cpy.size(); ++i) {
                GGML_ASSERT(ggml_nbytes(mbuf_cur.cpy[i]) == 0);
            }
            for (size_t i = dst_i; i < mbuf.org.size(); ++i) {
                GGML_ASSERT(ggml_nbytes(mbuf.org[i]) == 0);
            }

            ggml_free(ctx_scratch);
        }

        GGML_ASSERT(buf_size == 0);
    }

    void read(void * dst, size_t size) override {
        if (size > buf_size) {
            throw std::runtime_error("unexpectedly reached end of buffer");
        }
        memcpy(dst, ptr, size);
        ptr += size;
        size_read += size;
        buf_size -= size;
    }

    void read_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
        // save for later during destruction
        rinfos.push_back({tensor, ptr, size, offset});
    }

    void discard() override {
        rinfos.clear();
        buf_size = 0;
    }

    size_t n_bytes() override {
        return size_read;
    }

private:
    const uint8_t * ptr;
    size_t buf_size = 0;
    size_t size_read = 0;

    struct read_info {
        ggml_tensor * tensor;
        const uint8_t * ptr;
        size_t size;
        size_t offset;
    };
    std::vector<read_info> rinfos;

    const llama_memory_buffers & mbufs;
};

size_t llama_context::state_get_size() {
    llama_io_write_dummy io(false);
    try {
        return state_write_data(io);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error getting state size: %s\n", __func__, err.what());
        return 0;
    }
}

size_t llama_context::state_get_data(uint8_t * dst, size_t size) {
    llama_io_write_host io(dst, size);
    try {
        return state_write_data(io);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error saving state: %s\n", __func__, err.what());
        return 0;
    }
}

size_t llama_context::state_set_data(const uint8_t * src, size_t size) {
    llama_io_read_host io(src, size);
    try {
        return state_read_data(io);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error loading state: %s\n", __func__, err.what());
        io.discard();
        return 0;
    }
}

static constexpr uint32_t io_magic = 0xaf143cd8;

size_t llama_context::state_seq_get_size(llama_seq_id seq_id, llama_state_seq_flags flags) {
    llama_io_write_dummy io(flags & LLAMA_STATE_SEQ_FLAGS_ON_DEVICE);
    try {
        io.write(&io_magic, sizeof(io_magic));
        io.write(&seq_id, sizeof(seq_id));

        return state_seq_write_data(io, seq_id, flags);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error getting state size: %s\n", __func__, err.what());
        return 0;
    }
}

size_t llama_context::state_seq_get_data(llama_seq_id seq_id, uint8_t * dst, size_t size, llama_state_seq_flags flags) {
    std::unique_ptr<llama_io_write_i> io;
    if (flags & LLAMA_STATE_SEQ_FLAGS_ON_DEVICE) {
        io = std::make_unique<llama_io_write_device>(dst, size, mem_storage[seq_id]);
    } else {
        io = std::make_unique<llama_io_write_host>(dst, size);
    }

    try {
        io->write(&io_magic, sizeof(io_magic));
        io->write(&seq_id, sizeof(seq_id));

        return state_seq_write_data(*io, seq_id, flags);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error saving state: %s\n", __func__, err.what());
        return 0;
    }
}

size_t llama_context::state_seq_set_data(llama_seq_id seq_id, const uint8_t * src, size_t size, llama_state_seq_flags flags) {
    std::unique_ptr<llama_io_read_i> io;
    if (flags & LLAMA_STATE_SEQ_FLAGS_ON_DEVICE) {
        // create a temporary io to read the magic and the src seq_id
        io = std::make_unique<llama_io_read_host>(src, size);

        uint32_t magic_read;
        io->read(&magic_read, sizeof(magic_read));
        if (io_magic != magic_read) {
            throw std::runtime_error("wrong sequence state magic");
        }

        llama_seq_id seq_id_read;
        io->read(&seq_id_read, sizeof(seq_id_read));

        GGML_ASSERT(mem_storage.find(seq_id_read) != mem_storage.end());

        io = std::make_unique<llama_io_read_device>(src, size, mem_storage[seq_id_read]);
    } else {
        io = std::make_unique<llama_io_read_host>(src, size);
    }

    try {
        uint32_t magic_read;
        io->read(&magic_read, sizeof(magic_read));
        if (io_magic != magic_read) {
            throw std::runtime_error("wrong sequence state magic");
        }

        llama_seq_id seq_id_read;
        io->read(&seq_id_read, sizeof(seq_id_read));

        return state_seq_read_data(*io, seq_id, flags);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error loading state: %s\n", __func__, err.what());
        io->discard();
        return 0;
    }
}

bool llama_context::state_load_file(const char * filepath, llama_token * tokens_out, size_t n_token_capacity, size_t * n_token_count_out) {
    llama_file file(filepath, "rb");

    // sanity checks
    {
        const uint32_t magic   = file.read_u32();
        const uint32_t version = file.read_u32();

        if (magic != LLAMA_SESSION_MAGIC || version != LLAMA_SESSION_VERSION) {
            LLAMA_LOG_ERROR("%s: unknown (magic, version) for session file: %08x, %08x\n", __func__, magic, version);
            return false;
        }
    }

    // load the prompt
    {
        const uint32_t n_token_count = file.read_u32();

        if (n_token_count > n_token_capacity) {
            LLAMA_LOG_ERROR("%s: token count in session file exceeded capacity! %u > %zu\n", __func__, n_token_count, n_token_capacity);
            return false;
        }

        file.read_raw(tokens_out, sizeof(llama_token) * n_token_count);
        *n_token_count_out = n_token_count;
    }

    // restore the context state
    {
        const size_t n_state_size_cur = file.size() - file.tell();

        llama_io_read_file io( &file);
        const size_t n_read = state_read_data(io);

        if (n_read != n_state_size_cur) {
            LLAMA_LOG_ERROR("%s: did not read all of the session file data! size %zu, got %zu\n", __func__, n_state_size_cur, n_read);
            return false;
        }
    }

    return true;
}

bool llama_context::state_save_file(const char * filepath, const llama_token * tokens, size_t n_token_count) {
    llama_file file(filepath, "wb");

    file.write_u32(LLAMA_SESSION_MAGIC);
    file.write_u32(LLAMA_SESSION_VERSION);

    // save the prompt
    file.write_u32((uint32_t) n_token_count);
    file.write_raw(tokens, sizeof(llama_token) * n_token_count);

    // save the context state using stream saving
    llama_io_write_file io(&file);
    state_write_data(io);

    return true;
}

size_t llama_context::state_seq_load_file(llama_seq_id seq_id, const char * filepath, llama_token * tokens_out, size_t n_token_capacity, size_t * n_token_count_out) {
    llama_file file(filepath, "rb");

    // version checks
    {
        const uint32_t magic   = file.read_u32();
        const uint32_t version = file.read_u32();

        if (magic != LLAMA_STATE_SEQ_MAGIC || version != LLAMA_STATE_SEQ_VERSION) {
            LLAMA_LOG_ERROR("%s: unknown (magic, version) for sequence state file: %08x, %08x\n", __func__, magic, version);
            return 0;
        }
    }

    // load the prompt
    {
        const uint32_t n_token_count = file.read_u32();

        if (tokens_out == nullptr) {
            const size_t n_token_max = (file.size() - file.tell()) / sizeof(llama_token);
            if (n_token_count > n_token_max) {
                LLAMA_LOG_ERROR("%s: token count in sequence state file exceeds the file size! %u > %zu\n", __func__, n_token_count, n_token_max);
                return 0;
            }

            *n_token_count_out = n_token_count;
            return file.tell();
        }

        if (n_token_count > n_token_capacity) {
            LLAMA_LOG_ERROR("%s: token count in sequence state file exceeded capacity! %u > %zu\n", __func__, n_token_count, n_token_capacity);
            return 0;
        }

        file.read_raw(tokens_out, sizeof(llama_token) * n_token_count);
        *n_token_count_out = n_token_count;
    }

    // restore the context state
    {
        const size_t state_size = file.size() - file.tell();
        llama_io_read_file io(&file);
        const size_t nread = state_seq_read_data(io, seq_id, 0);
        if (!nread) {
            LLAMA_LOG_ERROR("%s: failed to restore sequence state\n", __func__);
            return 0;
        }
        GGML_ASSERT(nread <= state_size);
        GGML_ASSERT(nread + sizeof(uint32_t) * 3 + sizeof(llama_token) * *n_token_count_out == file.tell());
    }

    return file.tell();
}

size_t llama_context::state_seq_save_file(llama_seq_id seq_id, const char * filepath, const llama_token * tokens, size_t n_token_count) {
    llama_file file(filepath, "wb");

    file.write_u32(LLAMA_STATE_SEQ_MAGIC);
    file.write_u32(LLAMA_STATE_SEQ_VERSION);

    // save the prompt
    file.write_u32((uint32_t) n_token_count);
    file.write_raw(tokens, sizeof(llama_token) * n_token_count);

    // save the context state using stream saving
    llama_io_write_file io(&file);
    state_seq_write_data(io, seq_id, 0);

    const size_t res = file.tell();
    GGML_ASSERT(res == sizeof(uint32_t) * 3 + sizeof(llama_token) * n_token_count + io.n_bytes());

    return res;
}

size_t llama_context::state_write_data(llama_io_write_i & io) {
    LLAMA_LOG_DEBUG("%s: writing state\n", __func__);

    // write model info
    {
        LLAMA_LOG_DEBUG("%s: - writing model info\n", __func__);

        const std::string arch_str = llm_arch_name(model.arch);
        io.write_string(arch_str);
        // TODO: add more model-specific info which should prevent loading the session file if not identical
    }

    if (memory != nullptr) {
        LLAMA_LOG_DEBUG("%s: - writing memory module\n", __func__);
        memory->state_write(io);
    }

    return io.n_bytes();
}

size_t llama_context::state_read_data(llama_io_read_i & io) {
    LLAMA_LOG_DEBUG("%s: reading state\n", __func__);

    // read model info
    {
        LLAMA_LOG_DEBUG("%s: - reading model info\n", __func__);

        const std::string cur_arch_str = llm_arch_name(model.arch);

        std::string arch_str;
        io.read_string(arch_str);
        if (cur_arch_str != arch_str) {
            throw std::runtime_error(format("wrong model arch: '%s' instead of '%s'", arch_str.c_str(), cur_arch_str.c_str()));
        }
        // TODO: add more info which needs to be identical but which is not verified otherwise
    }

    if (memory) {
        LLAMA_LOG_DEBUG("%s: - reading memory module\n", __func__);

        memory->state_read(io);
    }

    return io.n_bytes();
}

size_t llama_context::state_seq_write_data(llama_io_write_i & io, llama_seq_id seq_id, llama_state_seq_flags flags) {
    if (memory) {
        memory->state_write(io, seq_id, flags);
    }

    return io.n_bytes();
}

size_t llama_context::state_seq_read_data(llama_io_read_i & io, llama_seq_id seq_id, llama_state_seq_flags flags) {
    if (memory) {
        memory->state_read(io, seq_id, flags);
    }

    return io.n_bytes();
}

//
// perf
//

llama_perf_context_data llama_context::perf_get_data() const {
    llama_perf_context_data data = {};

    data.t_start_ms  = 1e-3 * t_start_us;
    data.t_load_ms   = 1e-3 * t_load_us;
    data.t_p_eval_ms = 1e-3 * t_p_eval_us;
    data.t_eval_ms   = 1e-3 * t_eval_us;
    data.n_p_eval    = std::max(1, n_p_eval);
    data.n_eval      = std::max(1, n_eval);
    data.n_reused    = std::max(0, n_reused);

    return data;
}

void llama_context::perf_reset() {
    t_start_us  = ggml_time_us();
    t_eval_us   = n_eval = 0;
    t_p_eval_us = n_p_eval = 0;
    n_reused    = 0;
}

llama_memory_breakdown llama_context::memory_breakdown() const {
    std::map<ggml_backend_buffer_type_t, llama_memory_breakdown_data> ret;
    for (const auto & [buft, size] : model.memory_breakdown()) {
        ret[buft].model += size;
    }
    if (memory) {
        for (const auto & [buft, size] : memory->memory_breakdown()) {
            ret[buft].context += size;
        }
    }
    if (model.hparams.no_alloc) {
        for (size_t i = 0; i < backends.size(); ++i) {
            ggml_backend_t             backend = backends[i].get();
            ggml_backend_buffer_type_t buft    = ggml_backend_sched_get_buffer_type(sched.get(), backend);
            ret[buft].compute += backend_buf_exp_size[i];
        }
    } else {
        for (const auto & backend_ptr : backends) {
            ggml_backend_t             backend = backend_ptr.get();
            ggml_backend_buffer_type_t buft    = ggml_backend_sched_get_buffer_type(sched.get(), backend);
            ret[buft].compute += ggml_backend_sched_get_buffer_size(sched.get(), backend);
        }
    }
    return ret;
}

//
// training
//

static void llama_set_param(struct ggml_tensor * tensor, llama_opt_param_filter param_filter, void * userdata) {
    if (!tensor || tensor->type != GGML_TYPE_F32) {
        return;
    }
    if (!param_filter(tensor, userdata)) {
        return;
    }
    if (strcmp(tensor->name, "token_embd.weight") == 0) {
        return; // FIXME
    }
    if (strcmp(tensor->name, "rope_freqs.weight") == 0) {
        return; // FIXME
    }
    ggml_set_param(tensor);
}

void llama_context::opt_init(struct llama_model * model, struct llama_opt_params lopt_params) {
    GGML_ASSERT(!opt_ctx);
    model->hparams.n_ctx_train = lopt_params.n_ctx_train > 0 ? lopt_params.n_ctx_train : n_ctx();
    const uint32_t n_batch     = std::min(this->n_batch(),  model->hparams.n_ctx_train);
    const uint32_t n_ubatch    = std::min(this->n_ubatch(), n_batch);
    GGML_ASSERT(model->hparams.n_ctx_train % n_batch  == 0);
    GGML_ASSERT(n_batch                    % n_ubatch == 0);

    if (cparams.flash_attn) {
        LLAMA_LOG_INFO("%s: disabling flash attention, FLASH_ATTN_EXT has no backward pass\n", __func__);
        cparams.flash_attn = false;
    }

    // gradients cannot flow through the KV cache, so the attention reads the K and V of the current ubatch directly
    if (n_ubatch == cparams.n_ctx) {
        cparams.training = true;
    } else {
        LLAMA_LOG_WARN("%s: n_ubatch (%u) != n_ctx (%u), the K and V projections will not receive gradients\n", __func__, n_ubatch, cparams.n_ctx);
    }

    // the training graph is different, need to reserve again
    sched_need_reserve = true;
    sched_reserve();

    ggml_opt_params opt_params = ggml_opt_default_params(sched.get(), GGML_OPT_LOSS_TYPE_CROSS_ENTROPY);
    opt_params.opt_period      = n_batch / n_ubatch;
    opt_params.get_opt_pars    = lopt_params.get_opt_pars;
    opt_params.get_opt_pars_ud = lopt_params.get_opt_pars_ud;
    opt_params.optimizer       = lopt_params.optimizer_type;
    opt_ctx = ggml_opt_init(opt_params);

    llama_opt_param_filter param_filter = lopt_params.param_filter;
    void * param_filter_ud              = lopt_params.param_filter_ud;

  //llama_set_param(model->tok_embd,        param_filter, param_filter_ud); // FIXME
    llama_set_param(model->type_embd,       param_filter, param_filter_ud);
    llama_set_param(model->pos_embd,        param_filter, param_filter_ud);
    llama_set_param(model->tok_norm,        param_filter, param_filter_ud);
    llama_set_param(model->tok_norm_b,      param_filter, param_filter_ud);
    llama_set_param(model->output_norm,     param_filter, param_filter_ud);
    llama_set_param(model->output_norm_b,   param_filter, param_filter_ud);
    llama_set_param(model->output,          param_filter, param_filter_ud);
    llama_set_param(model->output_b,        param_filter, param_filter_ud);
    llama_set_param(model->output_norm_enc, param_filter, param_filter_ud);
    llama_set_param(model->cls,             param_filter, param_filter_ud);
    llama_set_param(model->cls_b,           param_filter, param_filter_ud);
    llama_set_param(model->cls_out,         param_filter, param_filter_ud);
    llama_set_param(model->cls_out_b,       param_filter, param_filter_ud);
    llama_set_param(model->cls_norm,        param_filter, param_filter_ud);

    for (struct llama_layer & layer : model->layers) {
        for (size_t i = 0; i < sizeof(layer)/sizeof(struct ggml_tensor *); ++i) {
            llama_set_param(reinterpret_cast<struct ggml_tensor **>(&layer)[i], param_filter, param_filter_ud);
        }
    }
}

void llama_context::opt_epoch_iter(
        ggml_opt_dataset_t               dataset,
        ggml_opt_result_t                result,
        const std::vector<llama_token> & tokens,
        const std::vector<llama_token> & labels_sparse,
        llama_batch                    & batch,
        ggml_opt_epoch_callback          callback,
        bool                             train,
        int64_t                          idata_in_loop,
        int64_t                          ndata_in_loop,
        int64_t                          t_loop_start) {
    GGML_ASSERT(opt_ctx);
    const uint32_t n_ctx    = llama_model_n_ctx_train(&model);
    const uint32_t n_batch  = std::min(this->n_batch(),  n_ctx);
    const uint32_t n_ubatch = std::min(this->n_ubatch(), n_batch);

    memory->clear(true);

    for (uint32_t pos_ctx = 0; pos_ctx < n_ctx; pos_ctx += n_batch) {
        batch.n_tokens = n_batch;
        for (uint32_t pos_batch = 0; pos_batch < n_batch; ++pos_batch) {
            batch.token   [pos_batch]    = tokens[pos_ctx + pos_batch];
            batch.pos     [pos_batch]    = pos_ctx + pos_batch;
            batch.n_seq_id[pos_batch]    = 1;
            batch.seq_id  [pos_batch][0] = 0;
            batch.logits  [pos_batch]    = true;
        }

        // TODO: use llama_batch_ext here
        {
            llama_batch_compat compat(this, batch);
            if (!balloc->init(*compat.batch_ext, model.vocab, true)) {
                LLAMA_LOG_ERROR("%s: failed to initialize batch\n", __func__);
                return;
            }
        }

        const uint32_t n_tokens_all = balloc->get_n_tokens();

        n_queued_tokens += n_tokens_all;

        embd_seq.clear();

        uint32_t n_outputs_all = n_tokens_all;

        auto mctx = memory->init_batch(*balloc, cparams.n_ubatch, true);
        if (!mctx || mctx->get_status() != LLAMA_MEMORY_STATUS_SUCCESS) {
            LLAMA_LOG_ERROR("%s: could not initialize batch\n", __func__);
            break;
        }

        // reserve output buffer
        if (output_reserve(n_outputs_all) < n_outputs_all) {
            LLAMA_LOG_ERROR("%s: could not reserve space for batch with %d outputs\n", __func__, n_outputs_all);
            GGML_ABORT("TODO: handle this error");
        };

        uint32_t pos_batch = 0;
        do {
            const auto & ubatch = mctx->get_ubatch();

            n_outputs = ubatch.n_tokens;

            if (!mctx->apply()) {
                LLAMA_LOG_ERROR("%s: failed to update the memory context\n", __func__);
                break;
            }

            auto * res = get_gf_res_prev();

            const auto gparams = graph_params(res, ubatch, mctx.get(), ctx_type_to_graph_type(cparams.ctx_type));

            // the optimizer graph is allocated outside sched, so the next decode must rebuild
            gf_res_prev_active = nullptr; gf_res_alt_active = nullptr; gf_res_tree_active = nullptr;
            res->reset();

            auto * gf = model.build_graph(gparams);

            struct ggml_context * ctx_compute_opt;
            {
                const size_t size_gf = ggml_graph_size(gf);
                const size_t size_meta = 4*size_gf*ggml_tensor_overhead() + 2*ggml_graph_overhead_custom(size_gf, /*grads = */ true);
                struct ggml_init_params params = {
                    /*.mem_size   =*/ size_meta,
                    /*.mem_buffer =*/ nullptr,
                    /*.no_alloc   =*/ true,
                };
                ctx_compute_opt = ggml_init(params);
            }
            ggml_opt_prepare_alloc(opt_ctx, ctx_compute_opt, gf, res->get_inp_tokens(), res->get_logits());
            ggml_opt_alloc(opt_ctx, train);

            res->set_inputs(&ubatch);
            {
                struct ggml_tensor * labels = ggml_opt_labels(opt_ctx);
                GGML_ASSERT(labels->ne[1] == n_ubatch);
                ggml_set_zero(labels);
                const float onef = 1.0f;
                for (uint32_t pos_ubatch = 0; pos_ubatch < n_ubatch; ++pos_ubatch) {
                    const uint32_t ilabel = pos_ctx + pos_batch + pos_ubatch;
                    GGML_ASSERT(labels_sparse[ilabel] < labels->ne[0]);
                    ggml_backend_tensor_set(labels, &onef, (pos_ubatch*labels->ne[0] + labels_sparse[ilabel])*sizeof(float), sizeof(float));
                }
            }
            ggml_opt_eval(opt_ctx, result);
            if (callback) {
                callback(train, opt_ctx, dataset, result, idata_in_loop + (pos_ctx + pos_batch)/n_ubatch + 1, ndata_in_loop, t_loop_start);
            }
            ggml_free(ctx_compute_opt);

            pos_batch += ubatch.n_tokens;
        } while (mctx->next());
    }
}

void llama_context::opt_epoch(
        ggml_opt_dataset_t        dataset,
        ggml_opt_result_t         result_train,
        ggml_opt_result_t         result_eval,
        int64_t                   idata_split,
        ggml_opt_epoch_callback   callback_train,
        ggml_opt_epoch_callback   callback_eval) {
    const uint32_t n_ctx    = this->n_ctx();
    const uint32_t n_batch  = std::min(cparams.n_batch,  n_ctx);
    const uint32_t n_ubatch = std::min(cparams.n_ubatch, n_batch);
    const  int64_t ndata    = ggml_opt_dataset_ndata(dataset);

    GGML_ASSERT(idata_split >= 0);
    GGML_ASSERT(idata_split <= ndata);

    const uint32_t ubatch_per_ctx = n_ctx / n_ubatch;

    struct llama_batch batch = llama_batch_init(n_batch, 0, 1);
    std::vector<llama_token>        tokens(n_ctx);
    std::vector<llama_token> labels_sparse(n_ctx);

    int64_t idata = 0;

    int64_t t_loop_start = ggml_time_us();
    int64_t ndata_in_loop = idata_split*ubatch_per_ctx;
    for (; idata < idata_split; ++idata) {
        constexpr bool train = true;
        const int64_t idata_in_loop = idata*ubatch_per_ctx;

        ggml_opt_dataset_get_batch_host(dataset, tokens.data(), n_ctx*sizeof(llama_token), labels_sparse.data(), idata);
        opt_epoch_iter(dataset, result_train, tokens, labels_sparse, batch,
            callback_train, train, idata_in_loop, ndata_in_loop, t_loop_start);
    }

    t_loop_start = ggml_time_us();
    ndata_in_loop = (ndata - idata_split)*ubatch_per_ctx;
    for (; idata < ndata; ++idata) {
        constexpr bool train = false;
        const int64_t idata_in_loop = (idata - idata_split)*ubatch_per_ctx;

        ggml_opt_dataset_get_batch_host(dataset, tokens.data(), n_ctx*sizeof(llama_token), labels_sparse.data(), idata);
        opt_epoch_iter(dataset, result_eval, tokens, labels_sparse, batch,
            callback_eval, train, idata_in_loop, ndata_in_loop, t_loop_start);
    }

    llama_batch_free(batch);
}

//
// interface implementation
//

llama_context_params llama_context_default_params() {
    llama_context_params result = {
        /*.n_ctx                       =*/ 512,
        /*.n_batch                     =*/ 2048,
        /*.n_ubatch                    =*/ 512,
        /*.n_seq_max                   =*/ 1,
        /*.n_rs_seq                    =*/ 0,
        /*.n_outputs_max               =*/ 0,
        /*.n_outputs_max_per_seq       =*/ 1,
        /*.n_threads                   =*/ GGML_DEFAULT_N_THREADS, // TODO: better default
        /*.n_threads_batch             =*/ GGML_DEFAULT_N_THREADS,
        /*.ctx_type                    =*/ LLAMA_CONTEXT_TYPE_DEFAULT,
        /*.rope_scaling_type           =*/ LLAMA_ROPE_SCALING_TYPE_UNSPECIFIED,
        /*.pooling_type                =*/ LLAMA_POOLING_TYPE_UNSPECIFIED,
        /*.attention_type              =*/ LLAMA_ATTENTION_TYPE_UNSPECIFIED,
        /*.flash_attn_type             =*/ LLAMA_FLASH_ATTN_TYPE_AUTO,
        /*.rope_freq_base              =*/ 0.0f,
        /*.rope_freq_scale             =*/ 0.0f,
        /*.yarn_ext_factor             =*/ -1.0f,
        /*.yarn_attn_factor            =*/ -1.0f,
        /*.yarn_beta_fast              =*/ -1.0f,
        /*.yarn_beta_slow              =*/ -1.0f,
        /*.yarn_orig_ctx               =*/ 0,
        /*.defrag_thold                =*/ -1.0f,
        /*.cb_eval                     =*/ nullptr,
        /*.cb_eval_user_data           =*/ nullptr,
        /*.type_k                      =*/ GGML_TYPE_F16,
        /*.type_v                      =*/ GGML_TYPE_F16,
        /*.abort_callback              =*/ nullptr,
        /*.abort_callback_data         =*/ nullptr,
        /*.embeddings                  =*/ false,
        /*.offload_kqv                 =*/ true,
        /*.no_perf                     =*/ true,
        /*.op_offload                  =*/ true,
        /*.swa_full                    =*/ true,
        /*.kv_unified                  =*/ false,
        /*.sampler                     =*/ nullptr,
        /*.n_sampler                   =*/ 0,
        /*.ctx_other                   =*/ nullptr,
    };

    return result;
}

llama_context * llama_init_from_model(
                 llama_model * model,
        llama_context_params   params) {
    if (!model) {
        LLAMA_LOG_ERROR("%s: model cannot be NULL\n", __func__);
        return nullptr;
    }

    if (params.n_batch == 0 && params.n_ubatch == 0) {
        LLAMA_LOG_ERROR("%s: n_batch and n_ubatch cannot both be zero\n", __func__);
        return nullptr;
    }

    if (params.n_ctx == 0 && model->hparams.n_ctx_train == 0) {
        LLAMA_LOG_ERROR("%s: n_ctx and model->hparams.n_ctx_train cannot both be zero\n", __func__);
        return nullptr;
    }

    if (params.flash_attn_type != LLAMA_FLASH_ATTN_TYPE_DISABLED && model->arch == LLM_ARCH_GROK) {
        LLAMA_LOG_WARN("%s: flash_attn is not compatible with Grok - forcing off\n", __func__);
        params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    }

    if (model->split_mode() == LLAMA_SPLIT_MODE_TENSOR) {
        if (params.flash_attn_type == LLAMA_FLASH_ATTN_TYPE_AUTO) {
            LLAMA_LOG_INFO("%s: enabling flash_attn since it is required for SPLIT_MODE_TENSOR\n", __func__);
            params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        }
        if (params.flash_attn_type != LLAMA_FLASH_ATTN_TYPE_ENABLED) {
            LLAMA_LOG_ERROR("%s: SPLIT_MODE_TENSOR requires flash_attn to be enabled\n", __func__);
            return nullptr;
        }
        if (model->get_split_state_ud.n_devices == 1) {
            LLAMA_LOG_WARN("%s: SPLIT_MODE_TENSOR being used for a single device is not recommended\n", __func__);
        }
    }

    if ((model->hparams.is_mla() || model->arch == LLM_ARCH_DEEPSEEK4) && params.type_k != params.type_v) {
        LLAMA_LOG_ERROR("%s: model does not support different K (%s) and V (%s) cache types\n", __func__, ggml_type_name(params.type_k), ggml_type_name(params.type_v));
        return nullptr;
    }

    if (ggml_is_quantized(params.type_v) && params.flash_attn_type != LLAMA_FLASH_ATTN_TYPE_ENABLED) {
        if (params.flash_attn_type == LLAMA_FLASH_ATTN_TYPE_AUTO) {
            LLAMA_LOG_INFO("%s: enabling flash_attn since it is required for quantized V cache\n", __func__);
            params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        }
        if (params.flash_attn_type == LLAMA_FLASH_ATTN_TYPE_DISABLED) {
            LLAMA_LOG_ERROR("%s: quantized V cache requires flash_attn to be enabled\n", __func__);
            return nullptr;
        }
    }

    if (params.flash_attn_type != LLAMA_FLASH_ATTN_TYPE_DISABLED && ggml_is_quantized(params.type_k)) {
        const uint32_t blck_size = ggml_blck_size(params.type_k);
        for (uint32_t il = 0; il < model->hparams.n_layer(); ++il) {
            if (model->hparams.n_embd_head_k(il) % blck_size != 0) {
                LLAMA_LOG_ERROR("%s: K cache type %s with block size %u does not divide n_embd_head_k=%u\n",
                    __func__, ggml_type_name(params.type_k), blck_size, model->hparams.n_embd_head_k(il));
                return nullptr;
            }
        }
    }

    if (params.flash_attn_type != LLAMA_FLASH_ATTN_TYPE_DISABLED && ggml_is_quantized(params.type_v)) {
        const uint32_t blck_size = ggml_blck_size(params.type_v);
        for (uint32_t il = 0; il < model->hparams.n_layer(); ++il) {
            if (model->hparams.n_embd_head_v(il) % blck_size != 0) {
                LLAMA_LOG_ERROR("%s: V cache type %s with block size %u does not divide n_embd_head_v=%u\n",
                    __func__, ggml_type_name(params.type_v), blck_size, model->hparams.n_embd_head_v(il));
                return nullptr;
            }
        }
    }

    if (params.pooling_type != LLAMA_POOLING_TYPE_UNSPECIFIED &&
        params.pooling_type != model->hparams.pooling_type) {
        //user-specified pooling-type is different from the model default
        LLAMA_LOG_WARN("%s: model default pooling_type is [%d], but [%d] was specified\n", __func__,
                       model->hparams.pooling_type, params.pooling_type);
    }

    // router_layer >= 0 means n_layer_nextn is repurposed for a router layer, not real MTP
    if (params.ctx_type == LLAMA_CONTEXT_TYPE_MTP &&
        (model->hparams.n_layer_nextn == 0 || model->hparams.router_layer >= 0)) {
        LLAMA_LOG_WARN("%s: context type MTP requested but model doesn't contain MTP layers\n", __func__);
        return nullptr;
    }

    try {
        auto * ctx = new llama_context(*model, params);
        const auto & cparams = ctx->get_cparams();

        if (cparams.rope_scaling_type == LLAMA_ROPE_SCALING_TYPE_YARN && cparams.rope_freq_scale != model->hparams.rope_freq_scale_train) {
            LLAMA_LOG_INFO("%s: custom YaRN scaling detected, re-adjusting n_ctx_train(%u)...\n", __func__, model->hparams.n_ctx_train);
            model->hparams.n_ctx_train = cparams.n_ctx_orig_yarn / cparams.rope_freq_scale;
            LLAMA_LOG_INFO("%s: n_ctx_train adjusted to %u\n", __func__, model->hparams.n_ctx_train);
        }

        return ctx;
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: failed to initialize the context: %s\n", __func__, err.what());
    }

    return nullptr;
}

// deprecated
llama_context * llama_new_context_with_model(
                 llama_model * model,
        llama_context_params   params) {
    return llama_init_from_model(model, params);
}

void llama_free(llama_context * ctx) {
    delete ctx;
}

uint32_t llama_n_ctx(const llama_context * ctx) {
    return ctx->n_ctx();
}

uint32_t llama_n_ctx_seq(const llama_context * ctx) {
    return ctx->n_ctx_seq();
}

uint32_t llama_n_batch(const llama_context * ctx) {
    return ctx->n_batch();
}

uint32_t llama_n_ubatch(const llama_context * ctx) {
    return ctx->n_ubatch();
}

uint32_t llama_n_seq_max(const llama_context * ctx) {
    return ctx->n_seq_max();
}

uint32_t llama_n_rs_seq(const llama_context * ctx) {
    return ctx->get_cparams().n_rs_seq;
}

const llama_model * llama_get_model(const llama_context * ctx) {
    return &ctx->get_model();
}

enum llama_pooling_type llama_pooling_type(const llama_context * ctx) {
    return ctx->pooling_type();
}

void llama_attach_threadpool(
            llama_context * ctx,
        ggml_threadpool_t   threadpool,
        ggml_threadpool_t   threadpool_batch) {
    ctx->attach_threadpool(threadpool, threadpool_batch);
}

void llama_detach_threadpool(llama_context * ctx) {
    ctx->detach_threadpool();
}

void llama_set_n_threads(llama_context * ctx, int32_t n_threads, int32_t n_threads_batch) {
    ctx->set_n_threads(n_threads, n_threads_batch);
}

int32_t llama_n_threads(llama_context * ctx) {
    return ctx->n_threads();
}

int32_t llama_n_threads_batch(llama_context * ctx) {
    return ctx->n_threads_batch();
}

void llama_set_abort_callback(llama_context * ctx, bool (*abort_callback)(void * data), void * abort_callback_data) {
    ctx->set_abort_callback(abort_callback, abort_callback_data);
}

void llama_set_embeddings(llama_context * ctx, bool embeddings) {
    ctx->set_embeddings(embeddings);
}

void llama_set_causal_attn(llama_context * ctx, bool causal_attn) {
    ctx->set_causal_attn(causal_attn);
}

bool llama_get_causal_attn(const llama_context * ctx) {
    return ctx->get_causal_attn();
}

void llama_set_warmup(llama_context * ctx, bool warmup) {
    ctx->set_warmup(warmup);
}

void llama_synchronize(llama_context * ctx) {
    d4b_cw_sync_outputs(ctx);   // daily4b card_walk: the outputs only
}

float * llama_get_logits(llama_context * ctx) {
    d4b_cw_sync_outputs(ctx);   // daily4b card_walk: the outputs only

    return ctx->get_logits();
}

float * llama_get_logits_ith(llama_context * ctx, int32_t i) {
    return ca_read_span(ctx,[&] {
        float * result=ctx->get_sampled_logits_ith(i);
        return result?result:ctx->get_logits_ith(i);
    },[&] { return ctx->get_sampled_logits_count(i); });
}

float * llama_get_embeddings(llama_context * ctx) {
    d4b_cw_sync_outputs(ctx);   // daily4b card_walk: the outputs only

    return ctx->get_embeddings();
}

float * llama_get_embeddings_ith(llama_context * ctx, int32_t i) {
    d4b_cw_sync_outputs(ctx);   // daily4b card_walk: the outputs only

    return ctx->get_embeddings_ith(i);
}

float * llama_get_embeddings_seq(llama_context * ctx, llama_seq_id seq_id) {
    d4b_cw_sync_outputs(ctx);   // daily4b card_walk: the outputs only

    return ctx->get_embeddings_seq(seq_id);
}

void llama_set_embeddings_nextn(llama_context * ctx, bool value, bool masked) {
    ctx->set_embeddings_nextn(value, masked);
}

void llama_set_embeddings_layer_inp(llama_context * ctx, uint32_t lid, bool value) {
    ctx->set_embeddings_layer_inp(lid, value);
}

void llama_set_nextn_layer_offset(llama_context * ctx, int32_t offset) {
    ctx->set_nextn_layer_offset(offset);
}

llama_memory_t llama_get_memory(const struct llama_context * ctx) {
    if (!ctx) {
        return nullptr;
    }

    return ctx->get_memory();
}

float * llama_get_embeddings_nextn(llama_context * ctx) {
    d4b_cw_sync_outputs(ctx);   // daily4b card_walk: the outputs only

    return ctx->get_embeddings_nextn();
}

float * llama_get_embeddings_nextn_ith(llama_context * ctx, int32_t i) {
    d4b_cw_sync_outputs(ctx);   // daily4b card_walk: the outputs only

    return ctx->get_embeddings_nextn_ith(i);
}

float * llama_get_embeddings_layer_inp(llama_context * ctx, uint32_t lid) {
    d4b_cw_sync_outputs(ctx);   // daily4b card_walk: the outputs only

    return ctx->get_embeddings_layer_inp(lid);
}

bool llama_set_sampler(llama_context * ctx, llama_seq_id seq_id, llama_sampler * smpl) {
    return ctx->set_sampler(seq_id, smpl);
}

llama_token llama_get_sampled_token_ith(llama_context * ctx, int32_t i) {
    return ca_read_scalar(ctx,[&] { return ctx->get_sampled_token_ith(i); });
}

float * llama_get_sampled_probs_ith(llama_context * ctx, int32_t i) {
    return ca_read_span(ctx,[&] { return ctx->get_sampled_probs_ith(i); },[&] { return static_cast<size_t>(ctx->get_sampled_probs_count(i)); });
}

float * llama_get_sampled_logits_ith(llama_context * ctx, int32_t i) {
    return ca_read_span(ctx,[&] { return ctx->get_sampled_logits_ith(i); },[&] { return static_cast<size_t>(ctx->get_sampled_logits_count(i)); });
}

llama_token * llama_get_sampled_candidates_ith(llama_context * ctx, int32_t i) {
    return ca_read_span(ctx,[&] { return const_cast<llama_token *>(ctx->get_sampled_candidates_ith(i)); },[&] { return static_cast<size_t>(ctx->get_sampled_candidates_count(i) ? ctx->get_sampled_candidates_count(i) : ctx->get_model().vocab.n_tokens()); });
}

uint32_t llama_get_sampled_candidates_count_ith(llama_context * ctx, int32_t i) {
    return ca_read_scalar(ctx,[&] { return static_cast<uint32_t>(ctx->get_sampled_candidates_count(i)); });
}

uint32_t llama_get_sampled_logits_count_ith(llama_context * ctx, int32_t i) {
    return ca_read_scalar(ctx,[&] { return static_cast<uint32_t>(ctx->get_sampled_logits_count(i)); });
}

uint32_t llama_get_sampled_probs_count_ith(llama_context * ctx, int32_t i) {
    return ca_read_scalar(ctx,[&] { return static_cast<uint32_t>(ctx->get_sampled_probs_count(i)); });
}

struct ggml_cgraph * llama_graph_reserve(
        struct llama_context * ctx,
        uint32_t n_tokens,
        uint32_t n_seqs,
        uint32_t n_outputs) {
    auto memory = ctx->get_memory();
    llama_memory_context_ptr mctx;
    if (memory) {
        mctx = memory->init_full();
    }
    return ctx->graph_reserve(n_tokens, n_seqs, n_outputs, mctx.get());
}

// llama adapter API

int32_t llama_set_adapters_lora(
            llama_context * ctx,
            llama_adapter_lora ** adapters,
            size_t n_adapters,
            float * scales) {
    if (adapters == nullptr || scales == nullptr) {
        GGML_ASSERT(n_adapters == 0 && "invalid llama_set_adapters_lora call");
    }

    ctx->set_adapters_lora(adapters, n_adapters, scales);

    return 0;
}

int32_t llama_set_adapter_cvec(
        llama_context * ctx,
          const float * data,
               size_t   len,
              int32_t   n_embd,
              int32_t   il_start,
              int32_t   il_end) {
    bool res = ctx->set_adapter_cvec(data, len, n_embd, il_start, il_end);

    return res ? 0 : -1;
}

//
// memory
//

void llama_memory_clear(llama_memory_t mem, bool data) {
    if (!mem) {
        return;
    }

    mem->clear(data);
}

bool llama_memory_seq_rm(
        llama_memory_t mem,
          llama_seq_id seq_id,
             llama_pos p0,
             llama_pos p1) {
    if (!mem) {
        return true;
    }

    return mem->seq_rm(seq_id, p0, p1);
}

void llama_memory_seq_cp(
        llama_memory_t mem,
          llama_seq_id seq_id_src,
          llama_seq_id seq_id_dst,
             llama_pos p0,
             llama_pos p1) {
    if (!mem) {
        return;
    }

    mem->seq_cp(seq_id_src, seq_id_dst, p0, p1);
}

void llama_memory_seq_keep(
        llama_memory_t mem,
          llama_seq_id seq_id) {
    if (!mem) {
        return;
    }

    mem->seq_keep(seq_id);
}

void llama_memory_seq_add(
        llama_memory_t mem,
          llama_seq_id seq_id,
             llama_pos p0,
             llama_pos p1,
             llama_pos delta) {
    if (!mem) {
        return;
    }

    mem->seq_add(seq_id, p0, p1, delta);
}

void llama_memory_seq_div(
        llama_memory_t mem,
          llama_seq_id seq_id,
             llama_pos p0,
             llama_pos p1,
                   int d) {
    if (!mem) {
        return;
    }

    mem->seq_div(seq_id, p0, p1, d);
}

llama_pos llama_memory_seq_pos_min(
        llama_memory_t mem,
          llama_seq_id seq_id) {
    if (!mem) {
        return -1;
    }

    return mem->seq_pos_min(seq_id);
}

llama_pos llama_memory_seq_pos_max(
        llama_memory_t mem,
          llama_seq_id seq_id) {
    if (!mem) {
        return -1;
    }

    return mem->seq_pos_max(seq_id);
}

bool llama_memory_can_shift(llama_memory_t mem) {
    if (!mem) {
        return false;
    }

    return mem->get_can_shift();
}

// llama state API

// deprecated
size_t llama_get_state_size(llama_context * ctx) {
    return llama_state_get_size(ctx);
}

// deprecated
size_t llama_copy_state_data(llama_context * ctx, uint8_t * dst) {
    return llama_state_get_data(ctx, dst, -1);
}

// deprecated
size_t llama_set_state_data(llama_context * ctx, const uint8_t * src) {
    return llama_state_set_data(ctx, src, -1);
}

// deprecated
bool llama_load_session_file(llama_context * ctx, const char * path_session, llama_token * tokens_out, size_t n_token_capacity, size_t * n_token_count_out) {
    return llama_state_load_file(ctx, path_session, tokens_out, n_token_capacity, n_token_count_out);
}

// deprecated
bool llama_save_session_file(llama_context * ctx, const char * path_session, const llama_token * tokens, size_t n_token_count) {
    return llama_state_save_file(ctx, path_session, tokens, n_token_count);
}

// Returns the *actual* size of the state.
// Intended to be used when saving to state to a buffer.
size_t llama_state_get_size(llama_context * ctx) {
    return ctx->state_get_size();
}

size_t llama_state_get_data(llama_context * ctx, uint8_t * dst, size_t size) {
    ctx->synchronize();

    return ctx->state_get_data(dst, size);
}

// Sets the state reading from the specified source address
size_t llama_state_set_data(llama_context * ctx, const uint8_t * src, size_t size) {
    ctx->synchronize();

    return ctx->state_set_data(src, size);
}

bool llama_state_load_file(llama_context * ctx, const char * path_session, llama_token * tokens_out, size_t n_token_capacity, size_t * n_token_count_out) {
    ctx->synchronize();

    try {
        return ctx->state_load_file(path_session, tokens_out, n_token_capacity, n_token_count_out);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error loading session file: %s\n", __func__, err.what());
        return false;
    }
}

bool llama_state_save_file(llama_context * ctx, const char * path_session, const llama_token * tokens, size_t n_token_count) {
    ctx->synchronize();

    try {
        return ctx->state_save_file(path_session, tokens, n_token_count);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error saving session file: %s\n", __func__, err.what());
        return false;
    }
}

size_t llama_state_seq_get_size(llama_context * ctx, llama_seq_id seq_id) {
    return llama_state_seq_get_size_ext(ctx, seq_id, 0);
}

size_t llama_state_seq_get_data(llama_context * ctx, uint8_t * dst, size_t size, llama_seq_id seq_id) {
    return llama_state_seq_get_data_ext(ctx, dst, size, seq_id, 0);
}

size_t llama_state_seq_set_data(llama_context * ctx, const uint8_t * src, size_t size, llama_seq_id seq_id) {
    return llama_state_seq_set_data_ext(ctx, src, size, seq_id, 0);
}

size_t llama_state_seq_get_size_ext(llama_context * ctx, llama_seq_id seq_id, llama_state_seq_flags flags) {
    return ctx->state_seq_get_size(seq_id, flags);
}

size_t llama_state_seq_get_data_ext(llama_context * ctx, uint8_t * dst, size_t size, llama_seq_id seq_id, llama_state_seq_flags flags) {
    ctx->synchronize();

    return ctx->state_seq_get_data(seq_id, dst, size, flags);
}
size_t llama_state_seq_set_data_ext(llama_context * ctx, const uint8_t * src, size_t size, llama_seq_id seq_id, llama_state_seq_flags flags) {
    ctx->synchronize();

    return ctx->state_seq_set_data(seq_id, src, size, flags);
}

size_t llama_state_seq_save_file(llama_context * ctx, const char * filepath, llama_seq_id seq_id, const llama_token * tokens, size_t n_token_count) {
    ctx->synchronize();

    try {
        return ctx->state_seq_save_file(seq_id, filepath, tokens, n_token_count);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error saving sequence state file: %s\n", __func__, err.what());
        return 0;
    }
}

size_t llama_state_seq_load_file(llama_context * ctx, const char * filepath, llama_seq_id dest_seq_id, llama_token * tokens_out, size_t n_token_capacity, size_t * n_token_count_out) {
    ctx->synchronize();

    try {
        return ctx->state_seq_load_file(dest_seq_id, filepath, tokens_out, n_token_capacity, n_token_count_out);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error loading sequence state file: %s\n", __func__, err.what());
        return 0;
    }
}

// compat: llama_batch -> llama_batch_ext -> encode/decode

int llama_context::encode(const llama_batch & batch_inp) {
    llama_batch_compat compat(this, batch_inp, model.hparams.n_embd_inp_enc());
    return encode(*compat.batch_ext);
}

int llama_context::decode(const llama_batch & batch_inp) {
    if (model.arch == LLM_ARCH_DFLASH) { d4b_sel_tag().valid = false; }   // daily4b path_sel: new helper outputs
    llama_batch_compat compat(this, batch_inp);
    return decode(*compat.batch_ext);
}

///

int32_t llama_encode(
        llama_context * ctx,
          llama_batch   batch) {
    const int ret = ctx->encode(batch);
    if (ret != 0) {
        LLAMA_LOG_ERROR("%s: failed to encode, ret = %d\n", __func__, ret);
    }

    return ret;
}

int32_t llama_decode(
        llama_context * ctx,
          llama_batch   batch) {
    const int ret = ctx->decode(batch);
    if (ret != 0 && ret != 1) {
        LLAMA_LOG_ERROR("%s: failed to decode, ret = %d\n", __func__, ret);
    }

    return ret;
}

//
// perf
//

llama_perf_context_data llama_perf_context(const llama_context * ctx) {
    llama_perf_context_data data = {};

    if (ctx == nullptr) {
        return data;
    }

    data = ctx->perf_get_data();

    return data;
}

void llama_perf_context_print(const llama_context * ctx) {
    const auto data = llama_perf_context(ctx);

    const double t_end_ms = 1e-3 * ggml_time_us();

    LLAMA_LOG_INFO("%s:        load time = %10.2f ms\n", __func__, data.t_load_ms);
    LLAMA_LOG_INFO("%s: prompt eval time = %10.2f ms / %5d tokens (%8.2f ms per token, %8.2f tokens per second)\n",
            __func__, data.t_p_eval_ms, data.n_p_eval, data.t_p_eval_ms / data.n_p_eval, 1e3 / data.t_p_eval_ms * data.n_p_eval);
    LLAMA_LOG_INFO("%s:        eval time = %10.2f ms / %5d runs   (%8.2f ms per token, %8.2f tokens per second)\n",
            __func__, data.t_eval_ms, data.n_eval, data.t_eval_ms / data.n_eval, 1e3 / data.t_eval_ms * data.n_eval);
    LLAMA_LOG_INFO("%s:       total time = %10.2f ms / %5d tokens\n", __func__, (t_end_ms - data.t_start_ms), (data.n_p_eval + data.n_eval));
    LLAMA_LOG_INFO("%s:    graphs reused = %10d\n", __func__, data.n_reused);
}

void llama_perf_context_reset(llama_context * ctx) {
    ctx->perf_reset();
}

//
// training
//

bool llama_opt_param_filter_all(const struct ggml_tensor * tensor, void * userdata) {
    GGML_UNUSED(tensor);
    GGML_UNUSED(userdata);
    return true;
}

void llama_opt_init(struct llama_context * ctx, struct llama_model * model, struct llama_opt_params lopt_params) {
    ctx->opt_init(model, lopt_params);
}

void llama_opt_epoch(
        struct llama_context    * ctx,
        ggml_opt_dataset_t        dataset,
        ggml_opt_result_t         result_train,
        ggml_opt_result_t         result_eval,
        int64_t                   idata_split,
        ggml_opt_epoch_callback   callback_train,
        ggml_opt_epoch_callback   callback_eval) {
    ctx->opt_epoch(
        dataset,
        result_train,
        result_eval,
        idata_split,
        callback_train,
        callback_eval);
}

int32_t llama_process(llama_context * ctx, llama_process_type type, llama_batch_ext * batch) {
    switch (type) {
        case LLAMA_PROCESS_TYPE_ENCODE: return ctx->encode(*batch);
        case LLAMA_PROCESS_TYPE_DECODE: return ctx->decode(*batch);
    }
    return -1;
}

//
// ext
//

llama_memory_breakdown llama_get_memory_breakdown(const struct llama_context * ctx) {
    return ctx->memory_breakdown();
}

// daily4b dflash_oncard: register the pending hand-off for this ubatch (returns the number of card-to-card copies registered),
// or do it through the processor now (returns 0)
int llama_context::apply_next_tokens_dev(llm_graph_result * res, const llama_ubatch & ubatch) {
    const next_tokens_dev_t p = next_tokens_dev;
    next_tokens_dev.src = nullptr;
    ggml_tensor * inp = res->get_inp_tokens();
    bool ok = inp != nullptr && inp->type == GGML_TYPE_I32 && ubatch.token != nullptr && p.first >= 0 && p.n > 0
        && (uint32_t) (p.first + p.n) <= ubatch.n_tokens && model.tok_embd != nullptr && model.tok_embd->buffer != nullptr
        && !ggml_backend_buffer_is_host(model.tok_embd->buffer) && p.src->last_res != nullptr && p.src->last_sched != nullptr;
    for (int32_t i = 0; ok && i < p.n; ++i) {
        ok = ubatch.token[p.first + i] == p.placeholder;
    }
    // the helper's pick per output row: a 1-element I32 tensor (one chain per row, so usually one small tensor each)
    std::vector<ggml_tensor *> bases(ok ? p.n : 0, nullptr);
    std::vector<size_t>        offs (ok ? p.n : 0, 0);
    ggml_backend_t src_backend = nullptr;
    if (ok) {
        const auto & ts = p.src->last_res->t_sampled;
        ok = (size_t) (p.src_first + p.n) <= ts.size();
        for (int32_t i = 0; ok && i < p.n; ++i) {
            ggml_tensor * t = ts[p.src_first + i];
            ok = t != nullptr && t->type == GGML_TYPE_I32 && ggml_nelements(t) == 1 && t->data != nullptr;
            if (!ok) {
                break;
            }
            bases[i] = t->view_src ? t->view_src : t;
            offs[i]  = (size_t) ((const char *) t->data - (const char *) bases[i]->data);
            ggml_backend_t be = ggml_backend_sched_get_tensor_backend(p.src->last_sched, bases[i]);
            ok = be != nullptr && (src_backend == nullptr || be == src_backend);
            src_backend = be;
        }
    }
    {
        static const bool dbg = getenv("DAILY4B_DFLASH_ONCARD_DEBUG") != nullptr;
        static int n_dbg = 0;
        if (dbg && n_dbg++ < 40) {
            LLAMA_LOG_WARN("dflash_oncard: ok=%d inp=%d first=%d n=%d ub=%u tok0=%d ph=%d\n", (int) ok, (int) (inp != nullptr),
                p.first, p.n, ubatch.n_tokens, ubatch.token ? (int) ubatch.token[p.first] : -1, (int) p.placeholder);
        }
    }
    if (ok) {
        for (int32_t i = 0; i < p.n; ++i) {
            ggml_backend_sched_set_input_device_source(sched.get(), inp, (size_t) (p.first + i) * sizeof(int32_t), src_backend, bases[i],
                                                       offs[i], sizeof(int32_t));
        }
        return p.n;
    }
    // through the processor: wait for the helper and put its picks into the token input (copied by the scheduler as usual)
    static bool warned = false;
    if (!warned) {
        warned = true;
        LLAMA_LOG_WARN("%s: daily4b dflash_oncard: hand-off not lined up (token embedding on the card? card-side helper picks?) - "
                       "waiting for the helper instead\n", __func__);
    }
    GGML_ASSERT(inp != nullptr && "daily4b dflash_oncard: no token input to fill");
    p.src->synchronize();
    std::vector<int32_t> ids(p.n);
    for (int32_t i = 0; i < p.n; ++i) {
        ids[i] = p.src->get_sampled_token_ith(p.src_first + i);
        GGML_ASSERT(ids[i] != LLAMA_TOKEN_NULL && "daily4b dflash_oncard: helper guess missing");
    }
    ggml_backend_tensor_set(inp, ids.data(), (size_t) p.first * sizeof(int32_t), (size_t) p.n * sizeof(int32_t));
    return 0;
}

// daily4b dflash_takein: register the pending feature fill for this ubatch (returns the number of card-to-card copies), or fill
// the rows through the processor now (returns 0)
int llama_context::apply_next_embd_dev(llm_graph_result * res, const llama_ubatch & ubatch) {
    const next_embd_dev_t p = next_embd_dev;
    next_embd_dev.src = nullptr;
    ggml_tensor * inp = res->t_inp_embd;
    const int32_t nl = (int32_t) p.layers.size();
    llm_graph_result * sres = p.src->last_res;
    // daily4b tree_fast: row r comes from source token row_of(r); end = one past the last source row used
    auto row_of = [&](int32_t r) { return p.rows.empty() ? p.src_row0 + r : p.rows[r]; };
    int32_t row_end = p.src_row0 + p.n_rows, row_min = p.src_row0;
    if (!p.rows.empty()) {
        row_end = 0; row_min = 0;
        for (int32_t v : p.rows) { row_end = std::max(row_end, v + 1); row_min = std::min(row_min, v); }
    }
    bool ok = inp != nullptr && inp->type == GGML_TYPE_F32 && inp->nb[0] == sizeof(float) && sres != nullptr && p.src->last_sched != nullptr
        && nl > 0 && p.n_rows > 0 && row_min >= 0 && ubatch.n_tokens == (uint32_t) p.n_rows && inp->ne[1] >= p.n_rows   // daily4b tree_fast
        && (p.rows.empty() || (int32_t) p.rows.size() == p.n_rows);
    int64_t n_embd_src = 0;
    std::vector<ggml_tensor *> lt(nl, nullptr);
    ggml_backend_t src_backend = nullptr;
    for (int32_t k = 0; ok && k < nl; ++k) {
        ggml_tensor * t = p.layers[k] >= 0 && (size_t) p.layers[k] < sres->t_layer_inp.size() ? sres->get_layer_inp(p.layers[k]) : nullptr;
        ok = t != nullptr && t->type == GGML_TYPE_F32 && t->data != nullptr && t->nb[0] == sizeof(float)
            && t->ne[1] >= row_end && (k == 0 || t->ne[0] == n_embd_src);   // daily4b tree_fast
        if (!ok) {
            break;
        }
        n_embd_src = t->ne[0];
        lt[k] = t;
        ggml_backend_t be = ggml_backend_sched_get_tensor_backend(p.src->last_sched, t->view_src ? t->view_src : t);
        ok = be != nullptr && (src_backend == nullptr || be == src_backend);
        src_backend = be;
    }
    ok = ok && inp->ne[0] == nl * n_embd_src;
    {
        static const bool dbg = getenv("DAILY4B_DFLASH_ONCARD_DEBUG") != nullptr;
        static int n_dbg = 0;
        if (dbg && n_dbg++ < 20) {
            LLAMA_LOG_WARN("dflash_takein: ok=%d rows=%d layers=%d n_embd_src=%lld inp=%lld\n", (int) ok, p.n_rows, nl,
                (long long) n_embd_src, inp ? (long long) inp->ne[0] : -1LL);
        }
    }
    if (ok) {
        for (int32_t r = 0; r < p.n_rows; ++r) {
            for (int32_t k = 0; k < nl; ++k) {
                ggml_tensor * t = lt[k];
                ggml_tensor * b = t->view_src ? t->view_src : t;
                const size_t src_off = (size_t) ((const char *) t->data - (const char *) b->data) + (size_t) row_of(r) * t->nb[1];   // daily4b tree_fast
                ggml_backend_sched_set_input_device_source(sched.get(), inp, (size_t) r * inp->nb[1] + (size_t) k * n_embd_src * sizeof(float),
                                                           src_backend, b, src_off, (size_t) n_embd_src * sizeof(float));
            }
        }
        return nl * p.n_rows;
    }
    // through the processor: ctx_src's extracted layer inputs, interleaved into the rows (as common/speculative.cpp did)
    static bool warned = false;
    if (!warned) {
        warned = true;
        LLAMA_LOG_WARN("%s: daily4b dflash_takein: feature fill not lined up - copying through the processor\n", __func__);
    }
    GGML_ASSERT(inp != nullptr && nl > 0 && "daily4b dflash_takein: no feature input to fill");
    const int64_t n_src = inp->ne[0] / nl;
    std::vector<float> rows((size_t) p.n_rows * inp->ne[0]);
    for (int32_t k = 0; k < nl; ++k) {
        const float * src = p.src->get_embeddings_layer_inp((uint32_t) p.layers[k]);
        GGML_ASSERT(src != nullptr && "daily4b dflash_takein: layer input not extracted");
        for (int32_t r = 0; r < p.n_rows; ++r) {
            std::memcpy(rows.data() + (size_t) r * inp->ne[0] + (size_t) k * n_src, src + (size_t) row_of(r) * n_src, (size_t) n_src * sizeof(float));   // daily4b tree_fast
        }
    }
    for (int32_t r = 0; r < p.n_rows; ++r) {
        ggml_backend_tensor_set(inp, rows.data() + (size_t) r * inp->ne[0], (size_t) r * inp->nb[1], (size_t) inp->ne[0] * sizeof(float));
    }
    return 0;
}

// daily4b dflash_c2 (2026-10-14): see llama-ext.h
#include "ggml-daily4b.h"
#include "llama-kv-cache-iswa.h"
static void llama_c2_hook(void * ud, ggml_backend_t backend) {
    llama_context * ctx = (llama_context *) ud;
    typedef bool (*c2_fn_t)(ggml_backend_t, const ggml_d4b_c2_params *);
    ggml_backend_dev_t dev = ggml_backend_get_device(backend);
    ggml_backend_reg_t reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
    c2_fn_t fn = reg ? (c2_fn_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_dflash_c2") : nullptr;
    if (fn == nullptr || ctx->c2_params.size() != sizeof(ggml_d4b_c2_params) || !fn(backend, (const ggml_d4b_c2_params *) ctx->c2_params.data())) {
        GGML_ABORT("daily4b dflash_c2: the card step could not be launched");
    }
}

void llama_context::c2_set_reuse_cap(llama_pos cap) {
    if (auto * iswa = dynamic_cast<llama_kv_cache_iswa *>(memory.get())) {
        iswa->get_base()->swa_reuse_cap = cap;
        iswa->get_swa ()->swa_reuse_cap = cap;
    } else if (auto * kv = dynamic_cast<llama_kv_cache *>(memory.get())) {
        kv->swa_reuse_cap = cap;
    }
}

int llama_context::apply_c2(llm_graph_result * res, const llama_ubatch & ubatch) {
    const c2_t p = c2;
    c2.tgt = nullptr;
    c2.guesses.clear();
    llama_context * t = p.tgt;
    const int32_t   nb  = p.n_guess + 1;
    const llama_pos pm0 = p.pos0 + nb;   // the block's row 0 as queued (all guesses accepted)
    bool ok = p.n_guess >= 1 && p.n_guess <= GGML_D4B_C2_MAX_GUESS && ubatch.n_tokens == (uint32_t) nb && ubatch.token != nullptr &&
              t != nullptr && t->last_res != nullptr && t->last_sched != nullptr && ggml_backend_sched_get_n_splits(sched.get()) == 1;
    for (int32_t i = 0; ok && i < nb; ++i) {
        ok = ubatch.pos[i] == pm0 + i && ubatch.seq_id[i][0] == p.seq;
    }
    ggml_d4b_c2_params prm;
    memset(&prm, 0, sizeof(prm));
    // the target's picks (card-side sampler, one 1-element I32 tensor per checked row) and the tokens it checked (card copy)
    for (int32_t k = 0; ok && k < nb; ++k) {
        ggml_tensor * pk = k < (int32_t) t->last_res->t_sampled.size() ? t->last_res->t_sampled[k] : nullptr;
        ok = pk != nullptr && pk->type == GGML_TYPE_I32 && ggml_nelements(pk) == 1 && pk->data != nullptr && pk->buffer != nullptr &&
             !ggml_backend_buffer_is_host(pk->buffer);
        if (ok) {
            prm.picks[k] = (const int32_t *) pk->data;
        }
    }
    ok = ok && (int32_t) p.guesses.size() >= p.n_guess;   // v2: the checked guesses come from the CPU
    for (int32_t k = 0; ok && k < p.n_guess; ++k) {
        prm.guess[k] = p.guesses[k];
    }
    // this decode's inputs: tokens, positions, masks (card copies)
    ggml_tensor * tok = ok ? ggml_backend_sched_get_input_copy(sched.get(), res->get_inp_tokens()) : nullptr;
    ok = ok && tok != nullptr && tok->type == GGML_TYPE_I32 && tok->ne[0] == nb && tok->data != nullptr;
    llm_graph_input_pos          * ip  = nullptr;
    llm_graph_input_attn_kv_iswa * ia  = nullptr;
    llm_graph_input_attn_kv      * ia1 = nullptr;
    for (auto & in : res->inputs) {
        if (ip  == nullptr) { ip  = dynamic_cast<llm_graph_input_pos *>(in.get()); }
        if (ia  == nullptr) { ia  = dynamic_cast<llm_graph_input_attn_kv_iswa *>(in.get()); }
        if (ia1 == nullptr) { ia1 = dynamic_cast<llm_graph_input_attn_kv *>(in.get()); }
    }
    ggml_tensor * pos = (ok && ip != nullptr) ? ggml_backend_sched_get_input_copy(sched.get(), ip->pos) : nullptr;
    ok = ok && pos != nullptr && pos->type == GGML_TYPE_I32 && ip->n_pos_per_embd >= 1 && pos->ne[0] == (int64_t) nb * ip->n_pos_per_embd;
    std::vector<std::pair<ggml_tensor *, const llama_kv_cache *>> masks;
    if (ok && ia != nullptr) {
        auto * iswa = dynamic_cast<llama_kv_cache_iswa *>(memory.get());
        if (ia->self_kq_mask && ia->self_kq_mask->buffer) {
            masks.push_back({ ia->self_kq_mask, iswa ? iswa->get_base() : nullptr });
        }
        if (ia->self_kq_mask_swa && ia->self_kq_mask_swa->buffer) {
            masks.push_back({ ia->self_kq_mask_swa, iswa ? iswa->get_swa() : nullptr });
        }
    } else if (ok && ia1 != nullptr) {
        if (ia1->self_kq_mask && ia1->self_kq_mask->buffer) {
            masks.push_back({ ia1->self_kq_mask, dynamic_cast<llama_kv_cache *>(memory.get()) });
        }
    }
    ok = ok && !masks.empty() && masks.size() <= 2;
    for (size_t mi = 0; ok && mi < masks.size(); ++mi) {
        ggml_tensor * md = ggml_backend_sched_get_input_copy(sched.get(), masks[mi].first);
        ok = md != nullptr && masks[mi].second != nullptr && (md->type == GGML_TYPE_F16 || md->type == GGML_TYPE_F32) && md->ne[1] == nb &&
             md->ne[2] == 1 && md->ne[3] == 1 && ggml_is_contiguous(md) && md->data != nullptr;
        bool causal = false, swa = false, span = false;
        int32_t nsw = 0;
        std::vector<int32_t> cols, cps;
        ok = ok && masks[mi].second->c2_mask_info(p.seq, p.pos0, md->ne[0], cparams.causal_attn, GGML_D4B_C2_MAX_CAND, causal, swa, nsw, span, cols, cps);
        if (!ok) {
            break;
        }
        ggml_d4b_c2_mask & m = prm.m[prm.n_mask++];
        m.data      = md->data;
        m.n_kv      = (int32_t) md->ne[0];
        m.is_f16    = md->type == GGML_TYPE_F16;
        m.causal    = causal;
        m.swa       = swa;
        m.n_swa     = nsw;
        m.span_full = span;
        m.n_cand    = (int32_t) cols.size();
        for (size_t c = 0; c < cols.size(); ++c) {
            m.col [c] = cols[c];
            m.cpos[c] = cps[c];
        }
    }
    ggml_backend_dev_t dev = ok ? ggml_backend_buft_get_device(ggml_backend_buffer_get_type(tok->buffer)) : nullptr;
    ggml_backend_reg_t reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
    ok = ok && reg != nullptr && ggml_backend_reg_get_proc_address(reg, "ggml_backend_dflash_c2") != nullptr;
    {
        static const bool dbg = getenv("DAILY4B_DFLASH_C2_DEBUG") != nullptr;
        static int n_dbg = 0;
        if (dbg && n_dbg++ < 20) {
            LLAMA_LOG_WARN("dflash_c2: ok=%d pos0=%d n_guess=%d masks=%d cand=%d/%d sect=%d\n", (int) ok, (int) p.pos0, p.n_guess, prm.n_mask,
                prm.n_mask > 0 ? prm.m[0].n_cand : -1, prm.n_mask > 1 ? prm.m[1].n_cand : -1, ip ? (int) ip->n_pos_per_embd : -1);
        }
    }
    if (!ok) {
        return 0;
    }
    prm.n_guess    = p.n_guess;
    prm.pos0       = p.pos0;
    prm.tok        = (int32_t *) tok->data;
    prm.pos        = (int32_t *) pos->data;
    prm.n_tok      = nb;
    prm.n_pos_sect = (int32_t) ip->n_pos_per_embd;
    c2_params.assign((const uint8_t *) &prm, (const uint8_t *) &prm + sizeof(prm));
    ggml_backend_sched_set_pre_compute_hook(sched.get(), llama_c2_hook, this);
    return 1;
}

bool llama_dflash_c2_arm(llama_context * ctx, llama_context * ctx_tgt, llama_seq_id seq_id, llama_pos pos0, int32_t n_guess, const llama_token * guesses) {
    static const bool sq = [] { const char * v = getenv("DAILY4B_SHARED_QUEUE"); return v && atoi(v) == 1; }();
    if (!sq || ctx == nullptr || ctx_tgt == nullptr || guesses == nullptr || n_guess < 1 || n_guess > GGML_D4B_C2_MAX_GUESS || ctx_tgt->last_res == nullptr) {
        return false;   // the card step reads the target's results: both models must be on one card queue
    }
    const auto & ts = ctx_tgt->last_res->t_sampled;
    if ((int32_t) ts.size() < n_guess + 1) {
        return false;
    }
    for (int32_t k = 0; k <= n_guess; ++k) {
        if (ts[k] == nullptr) {
            return false;   // the target's picks were not made on the card
        }
    }
    ctx->c2.tgt     = ctx_tgt;
    ctx->c2.seq     = seq_id;
    ctx->c2.pos0    = pos0;
    ctx->c2.n_guess = n_guess;
    ctx->c2.guesses.assign(guesses, guesses + n_guess);
    ctx->c2_applied = false;
    ctx->c2_set_reuse_cap(pos0);
    return true;
}

bool llama_dflash_c2_done(llama_context * ctx) {
    if (ctx == nullptr) {
        return false;
    }
    ctx->c2.tgt = nullptr;
    ctx->c2_set_reuse_cap(-1);
    const bool applied = ctx->c2_applied;
    ctx->c2_applied = false;
    return applied;
}

int32_t llama_dflash_c2_dbg(llama_context * ctx, int32_t * out, int32_t n) {
    if (ctx == nullptr || ctx->last_sched == nullptr) {
        return -1;
    }
    ggml_backend_t be = ggml_backend_sched_get_backend(ctx->last_sched, 0);
    ggml_backend_dev_t dev = be ? ggml_backend_get_device(be) : nullptr;
    ggml_backend_reg_t reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
    typedef int (*fn_t)(ggml_backend_t, int32_t *, int);
    fn_t fn = reg ? (fn_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_dflash_c2_dbg") : nullptr;
    return fn ? fn(be, out, n) : -1;
}

void llama_set_next_embd_from_layer_inp(llama_context * ctx, llama_context * ctx_src, const int32_t * layer_ids, int32_t n_layers,
                                        int32_t src_row0, int32_t n_rows) {
    ctx->next_embd_dev.src      = ctx_src;
    ctx->next_embd_dev.layers.assign(layer_ids, layer_ids + (n_layers > 0 ? n_layers : 0));
    ctx->next_embd_dev.src_row0 = src_row0;
    ctx->next_embd_dev.n_rows   = n_rows;
    ctx->next_embd_dev.rows.clear();   // daily4b tree_fast
}

// daily4b tree_fast: see llama-ext.h
void llama_set_next_embd_from_layer_inp_rows(llama_context * ctx, llama_context * ctx_src, const int32_t * layer_ids, int32_t n_layers,
                                             const int32_t * rows, int32_t n_rows) {
    ctx->next_embd_dev.src      = ctx_src;
    ctx->next_embd_dev.layers.assign(layer_ids, layer_ids + (n_layers > 0 ? n_layers : 0));
    ctx->next_embd_dev.src_row0 = 0;
    ctx->next_embd_dev.n_rows   = n_rows;
    ctx->next_embd_dev.rows.assign(rows, rows + (n_rows > 0 ? n_rows : 0));
}

void llama_set_next_tokens_from_sampled(llama_context * ctx, llama_context * ctx_src, int32_t first, int32_t src_first, int32_t n,
                                        llama_token placeholder) {
    ctx->next_tokens_dev.src         = ctx_src;
    ctx->next_tokens_dev.first       = first;
    ctx->next_tokens_dev.src_first   = src_first;
    ctx->next_tokens_dev.n           = n;
    ctx->next_tokens_dev.placeholder = placeholder;
}

llama_context * llama_get_ctx_other(struct llama_context * ctx) {
    return ctx->get_cparams().ctx_other;
}

// daily4b tree (2026-10-15): see llama-tree.h
bool llama_tree_alloc(llama_context * ctx, int32_t cap) {
    auto & t = llama_tree_get();
    auto * hyb = dynamic_cast<llama_memory_hybrid *>(ctx->memory.get());
    if (!hyb) { return false; }
    auto * rec = hyb->get_mem_recr();
    const auto & hp = ctx->model.hparams;
    const int32_t L = (int32_t) hp.n_layer();
    if (t.st_buf) { ggml_backend_buffer_free(t.st_buf); t.st_buf = nullptr; }
    if (t.st_ctx) { ggml_free(t.st_ctx); t.st_ctx = nullptr; }
    ggml_init_params ip = { ggml_tensor_overhead() * (size_t) L * 8 + 1024, nullptr, true };
    t.st_ctx = ggml_init(ip);
    for (auto * v : { &t.st_q, &t.st_k, &t.st_v, &t.st_g, &t.st_b, &t.st_cx, &t.st_s0 }) { v->assign(L, nullptr); }
    for (auto * v : { &t.rf_q, &t.rf_k, &t.rf_v, &t.rf_g, &t.rf_b, &t.rf_cx }) { v->assign(L, nullptr); }   // daily4b tree_lean
    const int64_t d_inner = hp.ssm_d_inner, Hv = hp.ssm_dt_rank, Sk = hp.ssm_d_state, ng = hp.ssm_n_group;
    const int64_t C = d_inner + 2 * ng * Sk, dc = hp.ssm_d_conv;
    ggml_backend_buffer_type_t buft = nullptr;
    for (int32_t il = 0; il < L; ++il) {
        if (!hp.is_recr(il) || !rec->s_l[il]) { continue; }
        if (!buft) { buft = ggml_backend_buffer_get_type(rec->s_l[il]->buffer); }
        t.st_q[il]  = ggml_new_tensor_2d(t.st_ctx, GGML_TYPE_F32, Sk * Hv, cap);   // room for q/k repeated to Hv heads
        t.st_k[il]  = ggml_new_tensor_2d(t.st_ctx, GGML_TYPE_F32, Sk * Hv, cap);
        t.st_v[il]  = ggml_new_tensor_2d(t.st_ctx, GGML_TYPE_F32, d_inner, cap);
        t.st_g[il]  = ggml_new_tensor_2d(t.st_ctx, GGML_TYPE_F32, Hv, cap);        // scalar gates (the tree asserts it)
        t.st_b[il]  = ggml_new_tensor_2d(t.st_ctx, GGML_TYPE_F32, Hv, cap);
        t.st_cx[il] = ggml_new_tensor_2d(t.st_ctx, GGML_TYPE_F32, C, dc - 1 + cap);
        t.st_s0[il] = ggml_new_tensor_1d(t.st_ctx, GGML_TYPE_F32, hp.n_embd_s());
    }
    if (!buft) { return false; }
    t.st_buf = ggml_backend_alloc_ctx_tensors_from_buft(t.st_ctx, buft);
    if (!t.st_buf) { return false; }
    ggml_backend_buffer_clear(t.st_buf, 0);   // the last row stays zero: the commit's padding steps
    t.n_cap = cap;
    LLAMA_LOG_INFO("%s: daily4b tree: per-node stores for %d nodes, %.1f MB\n", __func__, cap, ggml_backend_buffer_get_size(t.st_buf) / 1048576.0);
    return true;
}

// daily4b card_walk: see llama-ext.h
int32_t llama_tree_commit_prequeue(llama_context * ctx, llama_seq_id seq_id, const int32_t * idxs, const llama_token * draft, int32_t n) {
    static const bool on = [] { const char * v = getenv("DAILY4B_CARD_WALK"); return v && atoi(v) == 1; }();
    static const bool bcommit = [] { const char * v = getenv("DAILY4B_TREE_BCOMMIT"); return v && atoi(v) == 1; }();
    if (!on) {
        return 1;
    }
    auto & cw = g_d4b_cw;
    auto & t = llama_tree_get();
    const int32_t rc = [&]() -> int32_t {
        if (ctx == nullptr || idxs == nullptr || cw.pending || (cw.ctx != nullptr && cw.ctx != ctx) || (n > 1 && draft == nullptr)) {
            return -1;
        }
        if (!t.active || n != t.n || n < 1 || n > GGML_D4B_WALK_MAX_NODES || (int32_t) t.cells.size() != t.n || (int32_t) t.parent.size() != n) {
            return -2;
        }
        if (!llama_tree_lean() || !bcommit || t.s0_row < 0 || t.g_ne0 != 1) {
            return -3;
        }
        auto * hyb = dynamic_cast<llama_memory_hybrid *>(ctx->memory.get());
        if (!hyb) {
            return -4;
        }
        auto * rec = hyb->get_mem_recr();
        int32_t row = -1;
        if (!rec->tree_row(seq_id, row)) {
            return -4;
        }
        const auto & hp = ctx->model.hparams;
        const int32_t L = (int32_t) hp.n_layer();
        const int64_t Hv = hp.ssm_dt_rank, dc = hp.ssm_d_conv;
        if (dc - 1 > 8 || dc < 1) {
            return -5;
        }
        if (cw.be == nullptr) {   // the card backend of the recurrent state and its entry points (once)
            ggml_backend_buffer_type_t buft = nullptr;
            for (int32_t il = 0; il < L && !buft; ++il) {
                if (t.st_s0[il] && rec->s_l[il]) { buft = ggml_backend_buffer_get_type(rec->s_l[il]->buffer); }
            }
            for (auto & b : ctx->backends) {
                if (buft && ggml_backend_supports_buft(b.get(), buft)) { cw.be = b.get(); break; }
            }
            ggml_backend_dev_t dev = cw.be ? ggml_backend_get_device(cw.be) : nullptr;
            ggml_backend_reg_t reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
            if (reg) {
                cw.launch = (decltype(cw.launch)) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_tree_walk_commit");
                cw.wait   = (decltype(cw.wait))   ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_tree_walk_wait_commit");
                cw.result = (decltype(cw.result)) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_tree_walk_result");
            }
        }
        if (!cw.be || !cw.launch || !cw.wait || !cw.result) {
            return -6;
        }
        if (cw.eog_state == 0) {
            const llama_vocab * vocab = llama_model_get_vocab(&ctx->model);
            const int32_t nv = llama_vocab_n_tokens(vocab);
            for (int32_t i = 0; i < nv; ++i) {
                if (llama_vocab_is_eog(vocab, i)) { cw.eog.push_back(i); }
            }
            cw.eog_state = cw.eog.size() <= GGML_D4B_WALK_MAX_EOG ? 1 : -1;
        }
        if (cw.eog_state < 0) {
            return -7;
        }
        // 17a's picks: the card-side sampler's 1-element I32 tensor of each node's output row (the values the processor reads)
        if (ctx->last_res == nullptr || !ctx->output_swaps.empty()) {
            return -8;
        }
        ggml_d4b_walk_args w;
        memset(&w, 0, sizeof(w));
        const auto & ts = ctx->last_res->t_sampled;
        for (int32_t i = 0; i < n; ++i) {
            const int32_t b = idxs[i];
            if (b < 0 || (size_t) b >= ctx->output_ids.size()) {
                return -9;
            }
            const int32_t r = ctx->output_ids[b];
            ggml_tensor * pk = r >= 0 && (size_t) r < ts.size() ? ts[r] : nullptr;
            if (pk == nullptr || pk->type != GGML_TYPE_I32 || ggml_nelements(pk) != 1 || pk->data == nullptr || pk->buffer == nullptr ||
                ggml_backend_buffer_is_host(pk->buffer) || !ggml_backend_supports_buft(cw.be, ggml_backend_buffer_get_type(pk->buffer))) {
                return -10;   // not picked on the card (e.g. a grammar): the processor walks and commits as before
            }
            w.picks[i]  = (const int32_t *) pk->data;
            w.parent[i] = t.parent[i];
            w.tok[i]    = i > 0 ? draft[i - 1] : 0;
        }
        w.n = n;
        w.n_eog = (int32_t) cw.eog.size();
        for (size_t k = 0; k < cw.eog.size(); ++k) {
            w.eog[k] = cw.eog[k];
        }
        // the commit's layer table and arguments (as llama_tree_commit's batched commit; the path comes from the walk)
        std::vector<ggml_d4b_commit_layer> layers;
        for (int32_t il = 0; il < L; ++il) {
            if (!t.st_s0[il]) { continue; }
            if (!t.rf_k[il] || !t.rf_v[il] || !t.rf_g[il] || !t.rf_b[il] || !t.rf_cx[il]) { return -11; }
            const ggml_tensor * k = t.rf_k[il], * v = t.rf_v[il], * b = t.rf_b[il];
            ggml_d4b_commit_layer x = {};
            x.k = (const float *) k->data; x.v = (const float *) v->data; x.g = (const float *) t.rf_g[il]->data; x.b = (const float *) b->data;
            const int64_t rs = (int64_t) (rec->s_l[il]->nb[1] / sizeof(float));
            x.s0 = (const float *) rec->s_l[il]->data + (int64_t) t.s0_row * rs;
            x.s1 = (float *) rec->s_l[il]->data + (int64_t) row * rs;
            x.cx = (const float *) t.rf_cx[il]->data;
            x.cdst = (float *) rec->r_l[il]->data + (int64_t) row * (int64_t) (rec->r_l[il]->nb[1] / sizeof(float));
            x.sq1 = (int64_t) (k->nb[1] / sizeof(float)); x.sq2 = (int64_t) (k->nb[2] / sizeof(float));
            x.sv1 = (int64_t) (v->nb[1] / sizeof(float)); x.sv2 = (int64_t) (v->nb[2] / sizeof(float));
            x.sb1 = (int64_t) (b->nb[1] / sizeof(float)); x.sb2 = (int64_t) (b->nb[2] / sizeof(float));
            x.ccx = (int64_t) (t.rf_cx[il]->nb[1] / sizeof(float));
            layers.push_back(x);
        }
        if (layers.empty()) {
            return -11;
        }
        ggml_d4b_commit_args a = {};
        a.n_cidx = (int32_t) (dc - 1); a.H = (int32_t) Hv; a.neqk1 = (int32_t) t.q_heads; a.C = t.conv_ch;
        if (!cw.launch(cw.be, layers.data(), (int) layers.size(), &a, &w)) {
            return -12;
        }
        return 0;
    }();
    if (rc == 0) {
        cw.ctx = ctx; cw.pending = true; cw.inflight = true; cw.applied = false; cw.seq_id = seq_id; cw.n_ok++;
    } else {
        cw.n_no++; cw.last_no = rc;
        if (rc != 1 && cw.n_no == 1) {
            LLAMA_LOG_WARN("%s: daily4b card_walk: a check not queued on the card (reason %d) - the processor commits it\n", __func__, (int) rc);
        }
    }
    if ((cw.n_ok + cw.n_no) % 500 == 0) {
        LLAMA_LOG_WARN("%s: daily4b card_walk: %lld checks walked + committed on the card, %lld not (last reason %d), %lld cache waits before the processor's walk\n",
                       __func__, (long long) cw.n_ok, (long long) cw.n_no, (int) cw.last_no, (long long) cw.n_early);
    }
    return rc;
}

int32_t llama_set_tree(llama_context * ctx, const int32_t * parent, int32_t n) {
    d4b_cw_settle(ctx, ctx->memory.get(), ctx->cparams.tree_tag);   // daily4b card_walk: a queued commit that was never walked
    g_d4b_cw.applied = false;
    auto & t = llama_tree_get();
    t.active = false; ctx->cparams.tree_tag = 0;
    if (!llama_tree_build(t, parent, n, (int32_t) ctx->model.hparams.ssm_d_conv)) { return -1; }
    if (n + 1 > t.n_cap && !llama_tree_alloc(ctx, std::max<int32_t>(n + 1, 32))) { return -2; }   // + a zero row (commit padding)
    t.active = true; ctx->cparams.tree_tag = t.tag;
    return 0;
}

int32_t llama_tree_commit(llama_context * ctx, llama_seq_id seq_id, const int32_t * path, int32_t n_path) {
    if (g_d4b_cw.ctx == ctx && (g_d4b_cw.pending || g_d4b_cw.applied)) {   // daily4b card_walk: the card committed - check its path
        auto & cw = g_d4b_cw;
        if (cw.pending && !d4b_cw_card_path(cw.path)) {
            GGML_ABORT("daily4b card_walk: the card's walk result is missing\n");
        }
        bool same = (int32_t) cw.path.size() == n_path && path != nullptr;
        for (int32_t i = 0; same && i < n_path; ++i) {
            same = cw.path[i] == path[i];
        }
        if (!same) {
            std::string pc, pp;
            for (int32_t x : cw.path) { pc += " " + std::to_string(x); }
            for (int32_t i = 0; path != nullptr && i < n_path; ++i) { pp += " " + std::to_string(path[i]); }
            LLAMA_LOG_ERROR("%s: daily4b card_walk: card path%s != processor path%s\n", __func__, pc.c_str(), pp.c_str());
            GGML_ABORT("daily4b card_walk: the card's walk differs from the processor's\n");
        }
        int32_t rc = 0;
        if (cw.pending) {
            rc = d4b_cw_apply(ctx->memory.get(), ctx->cparams.tree_tag, seq_id, cw.path);
            cw.pending = false;
        } else {
            cw.n_early++;
        }
        cw.applied = false;
        return rc;
    }
    auto & t = llama_tree_get();
    t.active = false; ctx->cparams.tree_tag = 0;
    if (n_path < 1 || t.n < 1 || (int32_t) t.cells.size() != t.n) { return -1; }
    auto * hyb = dynamic_cast<llama_memory_hybrid *>(ctx->memory.get());
    if (!hyb) { return -2; }
    // Only capacity persists. No tensor address, mask bit or descriptor is reused.
    static const int ca_commit_storage_mode = [] {
        const char * p = getenv("DAILY4B_COMMIT_STORAGE"); const int m = p ? atoi(p) : 0;
        return m == 1 || m == 2 ? m : 0;
    }();
    struct ca_commit_workspace {
        std::vector<char> keep;
        std::vector<ggml_d4b_commit_layer> layers;
        bool busy = false;
    };
    ca_commit_workspace ca_local;
    static thread_local ca_commit_workspace ca_saved;
    const bool ca_reuse = ca_commit_storage_mode && t.n <= 128 &&
                          ctx->model.hparams.n_layer() <= 128 && !ca_saved.busy;
    auto & ca_wk = ca_reuse ? ca_saved : ca_local;
    struct ca_commit_release { bool * p; ~ca_commit_release() { if (p) { *p = false; } } };
    ca_commit_release ca_release{ca_reuse ? &ca_saved.busy : nullptr};
    if (ca_reuse) { ca_saved.busy = true; }
    auto & keep = ca_wk.keep;
    const size_t ca_keep_capacity = keep.capacity();
    keep.assign(t.n, 0);
    for (int32_t i = 0; i < n_path; ++i) {
        if (path[i] < 0 || path[i] >= t.n || (i > 0 && t.parent[path[i]] != path[i - 1]) || (i == 0 && path[0] != 0)) { return -3; }
        keep[path[i]] = 1;
    }
    if (ca_commit_storage_mode == 2) {
        std::vector<char> expected(t.n, 0);
        for (int32_t i = 0; i < n_path; ++i) { expected[path[i]] = 1; }
        const uint64_t diff = keep != expected;
        static std::atomic<uint64_t> checks{0}, entries{0};
        const uint64_t n = ++checks, count = (entries += expected.size());
        if (diff || n <= 3 || n % 128 == 0) {
            fprintf(stderr, "CA_COMMIT_KEEP checks=%llu entries=%llu changed=%llu reused=%d grew=%d\n",
                    (unsigned long long) n, (unsigned long long) count, (unsigned long long) diff,
                    (int) ca_reuse, (int) (keep.capacity() != ca_keep_capacity));
        }
        GGML_ASSERT(diff == 0);
    }
    // 1) attention: the path's cells stay, the other tree cells are freed
    hyb->get_mem_attn()->tree_prune(seq_id, t.cells, keep);
    // 2) recurrent + conv state after the path, from the per-node inputs the tree pass kept
    auto * rec = hyb->get_mem_recr();
    int32_t row = -1;
    if (!rec->tree_row(seq_id, row)) { return -4; }
    const auto & hp = ctx->model.hparams;
    const int32_t L = (int32_t) hp.n_layer();
    const int64_t Hv = hp.ssm_dt_rank, Sk = hp.ssm_d_state, Sv = hp.ssm_d_inner / hp.ssm_dt_rank, dc = hp.ssm_d_conv;
    const int64_t Hq = t.q_heads, G0 = t.g_ne0, C = t.conv_ch;
    // the commit graph: the tree walk kernel over the path only (no gathers: it reads the kept rows by their index), from the kept
    // committed state, writing the state after the path; the conv state after the path is a choice of kept rows. Built once per
    // (destination row, Dmax, stores) and kept - later commits only set the path and run the same graph again.
    struct commit_graph_t {
        ggml_context * gc = nullptr; ggml_cgraph * gf = nullptr; ggml_gallocr_t galloc = nullptr; ggml_backend_t be = nullptr;
        ggml_tensor * trav = nullptr, * cidx = nullptr; int32_t row = -1, D = 0, cap = 0; ggml_backend_buffer * st_buf = nullptr;
        ggml_tensor * idx = nullptr; uint64_t lean_sig = 0;   // daily4b tree_lean: the starting-state row; where the tree pass's tensors were
    };
    static commit_graph_t cg;
    const int32_t D = t.Dmax;
    if (n_path > D) { return -8; }
    // daily4b tree_lean: the commit graph points at the tree pass's tensors - rebuilt when they moved (another tree graph was built)
    const bool lean = llama_tree_lean();
    if (lean && t.s0_row < 0) { return -9; } // keep the original rejection before BCOMMIT
    static const int ca_hash_mode = [] {
        const char * p = getenv("DAILY4B_COMMIT_HASH");
        const int m = p ? atoi(p) : 0;
        return m == 1 || m == 2 ? m : 0;
    }();
    const auto ca_make_lean_sig = [&]() {
        uint64_t sig = 0;
        if (lean) {
            for (int32_t il = 0; il < L && (size_t) il < t.rf_q.size(); ++il) {
                for (const ggml_tensor * x : { t.rf_q[il], t.rf_k[il], t.rf_v[il], t.rf_g[il], t.rf_b[il], t.rf_cx[il] }) {
                    sig = sig * 1099511628211ull ^ (uint64_t) (uintptr_t) (x ? x->data : nullptr);
                }
            }
            sig |= 1;
        }
        return sig;
    };
    uint64_t lean_sig = ca_hash_mode == 1 ? 0 : ca_make_lean_sig();
    const auto ca_check_lean_sig = [&]() {
        const uint64_t current = ca_make_lean_sig();
        static std::atomic<uint64_t> checks{0};
        const uint64_t n = ++checks;
        const unsigned diff = current != lean_sig;
        if (diff || n <= 3 || n % 128 == 0) {
            fprintf(stderr, "CA_COMMIT_HASH compare=%llu changed=%u\n",
                    (unsigned long long) n, diff);
        }
        GGML_ASSERT(diff == 0);
    };
    // daily4b tree_bcommit (DAILY4B_TREE_BCOMMIT=1, with lean): the whole commit in two launches instead of the commit graph
    static const bool bcommit = [] { const char * v = getenv("DAILY4B_TREE_BCOMMIT"); return v && atoi(v) == 1; }();
    if (lean && bcommit) {
        typedef bool (*bc_fn_t)(ggml_backend_t, const ggml_d4b_commit_layer *, int, const ggml_d4b_commit_args *);
        static ggml_backend_t bc_be = nullptr;
        static bc_fn_t bc_fn = nullptr;
        if (!bc_be) {
            ggml_backend_buffer_type_t buft = nullptr;
            for (int32_t il = 0; il < L && !buft; ++il) { if (t.st_s0[il]) { buft = ggml_backend_buffer_get_type(rec->s_l[il]->buffer); } }
            for (auto & b : ctx->backends) { if (buft && ggml_backend_supports_buft(b.get(), buft)) { bc_be = b.get(); break; } }
            ggml_backend_dev_t dev = bc_be ? ggml_backend_get_device(bc_be) : nullptr;
            ggml_backend_reg_t reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
            bc_fn = reg ? (bc_fn_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_tree_commit_batch") : nullptr;
        }
        auto & layers = ca_wk.layers;
        const size_t ca_layer_capacity = layers.capacity();
        layers.clear();
        for (int32_t il = 0; il < L; ++il) {
            if (!t.st_s0[il]) { continue; }
            if (!t.rf_k[il] || !t.rf_v[il] || !t.rf_g[il] || !t.rf_b[il] || !t.rf_cx[il] || G0 != 1) { return -11; }
            const ggml_tensor * k = t.rf_k[il], * v = t.rf_v[il], * b = t.rf_b[il];
            ggml_d4b_commit_layer x = {};
            x.k = (const float *) k->data; x.v = (const float *) v->data; x.g = (const float *) t.rf_g[il]->data; x.b = (const float *) b->data;
            const int64_t rs = (int64_t) (rec->s_l[il]->nb[1] / sizeof(float));
            x.s0 = (const float *) rec->s_l[il]->data + (int64_t) t.s0_row * rs;
            x.s1 = (float *) rec->s_l[il]->data + (int64_t) row * rs;
            x.cx = (const float *) t.rf_cx[il]->data;
            x.cdst = (float *) rec->r_l[il]->data + (int64_t) row * (int64_t) (rec->r_l[il]->nb[1] / sizeof(float));
            x.sq1 = (int64_t) (k->nb[1] / sizeof(float)); x.sq2 = (int64_t) (k->nb[2] / sizeof(float));
            x.sv1 = (int64_t) (v->nb[1] / sizeof(float)); x.sv2 = (int64_t) (v->nb[2] / sizeof(float));
            x.sb1 = (int64_t) (b->nb[1] / sizeof(float)); x.sb2 = (int64_t) (b->nb[2] / sizeof(float));
            x.ccx = (int64_t) (t.rf_cx[il]->nb[1] / sizeof(float));
            layers.push_back(x);
        }
        if (ca_commit_storage_mode == 2) {
            std::vector<ggml_d4b_commit_layer> expected;
        for (int32_t il = 0; il < L; ++il) {
            if (!t.st_s0[il]) { continue; }
            if (!t.rf_k[il] || !t.rf_v[il] || !t.rf_g[il] || !t.rf_b[il] || !t.rf_cx[il] || G0 != 1) { return -11; }
            const ggml_tensor * k = t.rf_k[il], * v = t.rf_v[il], * b = t.rf_b[il];
            ggml_d4b_commit_layer x = {};
            x.k = (const float *) k->data; x.v = (const float *) v->data; x.g = (const float *) t.rf_g[il]->data; x.b = (const float *) b->data;
            const int64_t rs = (int64_t) (rec->s_l[il]->nb[1] / sizeof(float));
            x.s0 = (const float *) rec->s_l[il]->data + (int64_t) t.s0_row * rs;
            x.s1 = (float *) rec->s_l[il]->data + (int64_t) row * rs;
            x.cx = (const float *) t.rf_cx[il]->data;
            x.cdst = (float *) rec->r_l[il]->data + (int64_t) row * (int64_t) (rec->r_l[il]->nb[1] / sizeof(float));
            x.sq1 = (int64_t) (k->nb[1] / sizeof(float)); x.sq2 = (int64_t) (k->nb[2] / sizeof(float));
            x.sv1 = (int64_t) (v->nb[1] / sizeof(float)); x.sv2 = (int64_t) (v->nb[2] / sizeof(float));
            x.sb1 = (int64_t) (b->nb[1] / sizeof(float)); x.sb2 = (int64_t) (b->nb[2] / sizeof(float));
            x.ccx = (int64_t) (t.rf_cx[il]->nb[1] / sizeof(float));
            expected.push_back(x);
        }
            uint64_t diff = layers.size() != expected.size();
            if (!diff) {
                for (size_t i = 0; i < layers.size(); ++i) {
                    const auto & x = layers[i]; const auto & y = expected[i];
                    diff += x.k != y.k;
                    diff += x.v != y.v;
                    diff += x.g != y.g;
                    diff += x.b != y.b;
                    diff += x.s0 != y.s0;
                    diff += x.s1 != y.s1;
                    diff += x.cx != y.cx;
                    diff += x.cdst != y.cdst;
                    diff += x.sq1 != y.sq1;
                    diff += x.sq2 != y.sq2;
                    diff += x.sv1 != y.sv1;
                    diff += x.sv2 != y.sv2;
                    diff += x.sb1 != y.sb1;
                    diff += x.sb2 != y.sb2;
                    diff += x.ccx != y.ccx;
                }
            }
            static std::atomic<uint64_t> checks{0}, entries{0};
            const uint64_t n = ++checks, count = (entries += expected.size());
            if (diff || n <= 3 || n % 128 == 0) {
                fprintf(stderr, "CA_COMMIT_LAYERS checks=%llu entries=%llu changed=%llu reused=%d grew=%d\n",
                        (unsigned long long) n, (unsigned long long) count, (unsigned long long) diff,
                        (int) ca_reuse, (int) (layers.capacity() != ca_layer_capacity));
            }
            GGML_ASSERT(diff == 0);
        }
        ggml_d4b_commit_args a = {};
        for (int32_t i = 0; i < n_path; ++i) { a.path[i] = path[i]; }
        a.n_path = n_path;
        // CA_COMMIT_CIDX_BEGIN
        static const int ca_cidx_mode = [] {
            const char * p = getenv("DAILY4B_COMMIT_CIDX"); const int m = p ? atoi(p) : 0;
            return m == 1 || m == 2 ? m : 0;
        }();
        const bool ca_cidx_direct = ca_cidx_mode && dc >= 1 && dc <= 9 && n_path >= 1 && n_path <= 16;
        if (ca_cidx_direct) {
            const int32_t width = (int32_t) (dc - 1);
            // Tail of [0..width-1, width+path...], without building the discarded prefix.
            for (int32_t i = 0; i < width; ++i) {
                const int32_t j = n_path + i;
                a.cidx[i] = j < width ? j : width + path[j - width];
            }
            if (ca_cidx_mode == 2) {
                int32_t ca_expected[8] = {};
        std::vector<int32_t> cvb;
        for (int64_t kk = 0; kk < dc - 1; ++kk) { cvb.push_back((int32_t) kk); }
        for (int32_t i = 0; i < n_path; ++i) { cvb.push_back((int32_t) (dc - 1) + path[i]); }
        cvb.erase(cvb.begin(), cvb.end() - (dc - 1));
        for (size_t i = 0; i < cvb.size() && i < 8; ++i) { ca_expected[i] = cvb[i]; }
                uint64_t diff = 0;
                for (int32_t i = 0; i < 8; ++i) { diff += a.cidx[i] != ca_expected[i]; }
                static std::atomic<uint64_t> checks{0};
                const uint64_t n = ++checks;
                if (diff || n <= 3 || n % 128 == 0) {
                    fprintf(stderr, "CA_COMMIT_CIDX checks=%llu entries=%llu changed=%llu\n",
                            (unsigned long long) n, (unsigned long long) (8 * n), (unsigned long long) diff);
                }
                GGML_ASSERT(diff == 0);
            }
        } else {
        std::vector<int32_t> cvb;
        for (int64_t kk = 0; kk < dc - 1; ++kk) { cvb.push_back((int32_t) kk); }
        for (int32_t i = 0; i < n_path; ++i) { cvb.push_back((int32_t) (dc - 1) + path[i]); }
        cvb.erase(cvb.begin(), cvb.end() - (dc - 1));
        for (size_t i = 0; i < cvb.size() && i < 8; ++i) { a.cidx[i] = cvb[i]; }
        }
        // CA_COMMIT_CIDX_END
        a.n_cidx = (int32_t) (dc - 1); a.H = (int32_t) Hv; a.neqk1 = (int32_t) Hq; a.C = C;
        if (bc_fn && n_path <= 16 && dc - 1 <= 8 && bc_fn(bc_be, layers.data(), (int) layers.size(), &a)) {
            if (ca_hash_mode == 2) { ca_check_lean_sig(); }
            rec->tree_set(seq_id, t.pos0 + n_path - 1);
            return 0;
        }
        static bool warned = false;
        if (!warned) { warned = true; LLAMA_LOG_WARN("%s: daily4b tree_bcommit: batched commit unavailable - using the commit graph\n", __func__); }
    }
    // codex_r4: only the fallback graph consumes this signature.
    if (ca_hash_mode == 1) { lean_sig = ca_make_lean_sig(); }
    if (ca_hash_mode == 2) { ca_check_lean_sig(); }
    if (!cg.gc || cg.row != row || cg.D != D || cg.cap != t.n_cap || cg.st_buf != t.st_buf || cg.lean_sig != lean_sig) {
        if (cg.gc) { ggml_free(cg.gc); cg.gc = nullptr; }
        ggml_init_params ip = { ggml_tensor_overhead() * 4096 + ggml_graph_overhead_custom(4096, false), nullptr, true };
        cg.gc = ggml_init(ip);
        cg.gf = ggml_new_graph_custom(cg.gc, 4096, false);
        ggml_context * gc = cg.gc;
        cg.trav = ggml_new_tensor_1d(gc, GGML_TYPE_I32, 3 * D);  ggml_set_input(cg.trav);
        cg.cidx = ggml_new_tensor_1d(gc, GGML_TYPE_I32, dc - 1); ggml_set_input(cg.cidx);
        cg.idx = nullptr;
        if (lean) { cg.idx = ggml_new_tensor_1d(gc, GGML_TYPE_I32, 1); ggml_set_input(cg.idx); }   // daily4b tree_lean
        // daily4b tree_lean: a leaf of gc at the same memory as a tree-pass tensor (same shape and strides, no parents)
        auto alias = [&](const ggml_tensor * s) {
            ggml_tensor * a = ggml_new_tensor(gc, s->type, GGML_MAX_DIMS, s->ne);
            for (int d = 0; d < GGML_MAX_DIMS; ++d) { a->nb[d] = s->nb[d]; }
            a->data   = s->data;
            a->buffer = s->buffer ? s->buffer : (s->view_src ? s->view_src->buffer : nullptr);
            return a;
        };
        const int64_t cap = t.n_cap;
        auto v4 = [&](ggml_tensor * st, int64_t a, int64_t b) {
            return ggml_view_4d(gc, st, a, b, cap, 1, a * sizeof(float), st->nb[1], st->nb[1] * cap, 0);
        };
        ggml_backend_buffer_type_t buft = nullptr;
        for (int32_t il = 0; il < L; ++il) {
            if (!t.st_s0[il]) { continue; }
            if (!buft) { buft = ggml_backend_buffer_get_type(rec->s_l[il]->buffer); }
            GGML_ASSERT(rec->s_l[il]->type == GGML_TYPE_F32 && rec->r_l[il]->type == GGML_TYPE_F32 && G0 == 1);
            ggml_tensor * o = nullptr, * cx = nullptr; int64_t n_tok = cap;
            if (lean) {   // daily4b tree_lean: the tree pass's tensors in place; the starting state from its cache row (rs_direct)
                if (!t.rf_q[il] || !t.rf_k[il] || !t.rf_v[il] || !t.rf_g[il] || !t.rf_b[il] || !t.rf_cx[il]) { ggml_free(cg.gc); cg.gc = nullptr; return -10; }
                n_tok = t.rf_v[il]->ne[2];
                const int64_t n_rows = ggml_nelements(rec->s_l[il]) / hp.n_embd_s();
                ggml_tensor * sall = ggml_view_2d(gc, rec->s_l[il], hp.n_embd_s(), n_rows, rec->s_l[il]->nb[1], 0);
                ggml_tensor * s0 = ggml_reshape_4d(gc, ggml_get_rows(gc, sall, cg.idx), Sv, Sv, Hv, 1);
                o  = ggml_gated_delta_net(gc, alias(t.rf_q[il]), alias(t.rf_k[il]), alias(t.rf_v[il]), alias(t.rf_g[il]), alias(t.rf_b[il]), s0, 1);
                cx = alias(t.rf_cx[il]);                                                                     // [C, dc-1+n]
            } else {
            ggml_tensor * s0 = ggml_reshape_4d(gc, t.st_s0[il], Sv, Sv, Hv, 1);
            o  = ggml_gated_delta_net(gc, v4(t.st_q[il], Sk, Hq), v4(t.st_k[il], Sk, Hq), v4(t.st_v[il], Sv, Hv),
                                                    v4(t.st_g[il], 1, Hv), v4(t.st_b[il], 1, Hv), s0, 1);
            cx = ggml_view_2d(gc, t.st_cx[il], C, dc - 1 + cap, t.st_cx[il]->nb[1], 0);       // [C, dc-1+cap]
            }
            o->src[6] = cg.trav; o->op_params[1] = 1;
            ggml_tensor * sN = ggml_view_1d(gc, o, hp.n_embd_s(), (size_t) Sv * Hv * n_tok * sizeof(float));
            ggml_build_forward_expand(cg.gf, ggml_cpy(gc, sN, ggml_view_1d(gc, rec->s_l[il], hp.n_embd_s(), (size_t) row * rec->s_l[il]->nb[1])));
            ggml_tensor * win = ggml_cont(gc, ggml_transpose(gc, ggml_get_rows(gc, cx, cg.cidx)));          // [dc-1, C]: after the path
            ggml_build_forward_expand(cg.gf, ggml_cpy(gc, win,
                ggml_view_2d(gc, rec->r_l[il], dc - 1, C, (size_t) (dc - 1) * sizeof(float), (size_t) row * rec->r_l[il]->nb[1])));
        }
        cg.be = nullptr;
        for (auto & b : ctx->backends) { if (buft && ggml_backend_supports_buft(b.get(), buft)) { cg.be = b.get(); break; } }
        if (!cg.be) { ggml_free(cg.gc); cg.gc = nullptr; return -5; }
        if (!cg.galloc) { cg.galloc = ggml_gallocr_new(buft); }
        if (!ggml_gallocr_alloc_graph(cg.galloc, cg.gf)) { ggml_free(cg.gc); cg.gc = nullptr; return -6; }
        cg.row = row; cg.D = D; cg.cap = t.n_cap; cg.st_buf = t.st_buf; cg.lean_sig = lean_sig;
    }
    std::vector<int32_t> tv((size_t) 3 * D, -1), cv;
    for (int32_t i = 0; i < n_path; ++i) { tv[i] = path[i]; }                         // the path in order, nothing saved or restored
    for (int64_t k = 0; k < dc - 1; ++k) { cv.push_back((int32_t) k); }               // rows: the committed conv state, then the path
    for (int32_t i = 0; i < n_path; ++i) { cv.push_back((int32_t) (dc - 1) + path[i]); }
    cv.erase(cv.begin(), cv.end() - (dc - 1));                                         // the last dc-1 of them
    // daily4b tree_fast (DAILY4B_TREE_ASYNC=1): inputs from pinned memory, the graph queued behind the check on the same card queue,
    // no wait (the next check reads the state behind it in queue order; the pinned inputs are rewritten only after the next check's
    // walk, which waited for the queue)
    static const bool tree_async = [] { const char * v = getenv("DAILY4B_TREE_ASYNC"); return v && atoi(v) == 1; }();
    ggml_status st = GGML_STATUS_SUCCESS;
    static ggml_backend_buffer_t pin_buf = nullptr;
    const size_t pin_need = (tv.size() + cv.size() + 1) * sizeof(int32_t);   // daily4b tree_lean: + the starting-state row
    if (tree_async && (!pin_buf || ggml_backend_buffer_get_size(pin_buf) < pin_need)) {
        if (pin_buf) { ggml_backend_buffer_free(pin_buf); pin_buf = nullptr; }
        ggml_backend_buffer_type_t hb = ggml_backend_dev_host_buffer_type(ggml_backend_get_device(cg.be));
        pin_buf = hb ? ggml_backend_buft_alloc_buffer(hb, std::max<size_t>(pin_need, 4096)) : nullptr;
        if (!pin_buf) { LLAMA_LOG_WARN("%s: daily4b tree_fast: no pinned buffer - commit waits as before\n", __func__); }
    }
    if (tree_async && pin_buf) {
        int32_t * hp = (int32_t *) ggml_backend_buffer_get_base(pin_buf);
        std::memcpy(hp, tv.data(), tv.size() * sizeof(int32_t));
        std::memcpy(hp + tv.size(), cv.data(), cv.size() * sizeof(int32_t));
        ggml_backend_tensor_set_async(cg.be, cg.trav, hp, 0, tv.size() * sizeof(int32_t));
        ggml_backend_tensor_set_async(cg.be, cg.cidx, hp + tv.size(), 0, cv.size() * sizeof(int32_t));
        if (cg.idx) {   // daily4b tree_lean
            hp[tv.size() + cv.size()] = t.s0_row;
            ggml_backend_tensor_set_async(cg.be, cg.idx, hp + tv.size() + cv.size(), 0, sizeof(int32_t));
        }
        st = ggml_backend_graph_compute_async(cg.be, cg.gf);
    } else {
    ggml_backend_tensor_set(cg.trav, tv.data(), 0, tv.size() * sizeof(int32_t));
    ggml_backend_tensor_set(cg.cidx, cv.data(), 0, cv.size() * sizeof(int32_t));
    if (cg.idx) { ggml_backend_tensor_set(cg.idx, &t.s0_row, 0, sizeof(int32_t)); }   // daily4b tree_lean
    st = ggml_backend_graph_compute(cg.be, cg.gf);
    }
    if (st != GGML_STATUS_SUCCESS) { return -7; }
    rec->tree_set(seq_id, t.pos0 + n_path - 1);
    return 0;
}

// daily4b check_prequeue: queue 17a's next tree check (n_rows rows) on the card now - only when it will have the last check's graph
int32_t llama_check_prequeue(llama_context * ctx, int32_t n_rows) {
    auto & g = g_d4b_pq_l;
    if (!d4b_pq_llama_on()) {
        return 1;
    }
    g.n_call++;
    const int32_t rc = [&]() -> int32_t {
        if (ctx == nullptr || g.fn == nullptr || g.ctx != ctx || n_rows < 1) {
            return -1;
        }
        auto * hyb = dynamic_cast<llama_memory_hybrid *>(ctx->memory.get());
        if (!hyb) {
            return -2;
        }
        const auto & cells = hyb->get_mem_attn()->get_cells(0);
        const uint32_t size = cells.size(), u = cells.used_max_p1(), nr = (uint32_t) n_rows;
        if (u + nr + 1 >= size) {
            g.n_skip_cell++;
            return -3;
        }
        if (d4b_pq_nkv(u + nr, size) != g.last_nkv) {   // the cache window grows: another graph
            g.n_skip_nkv++;
            return -4;
        }
        uint32_t trash = size - 1;   // a free cell for a harmless release (normally the last one)
        while (trash > u + nr && !cells.is_empty(trash)) {
            --trash;
        }
        if (trash <= u + nr || !cells.is_empty(trash)) {
            g.n_skip_cell++;
            return -5;
        }
        if (!g.fn(g.be, 3, (int64_t) trash)) {
            g.n_fail++;
            return -6;
        }
        g.n_queued++;
        return 0;
    }();
    if (g.n_call % 500 == 0) {
        LLAMA_LOG_WARN("%s: daily4b check_prequeue: %llu calls, queued %llu, not queued: cache window grows %llu, no free cell %llu, card side %llu\n",
                       __func__, g.n_call, g.n_queued, g.n_skip_nkv, g.n_skip_cell, g.n_fail);
        if (g.fn) {
            g.fn(g.be, 5, 0);
        }
    }
    return rc;
}

// daily4b check_prequeue tree mode (DAILY4B_PQ_TREE=1): the next check queued behind the card's tree of the helper's top guesses
#include "d4b-pq.h"
int32_t llama_sampler_d4b_peek_draws(const struct llama_sampler * smpl, float * out, int32_t n);
int32_t llama_check_prequeue_tree(llama_context * ctx, llama_context * ctx_dft, int32_t n_rows, int32_t n_depth, llama_token id_last,
                                  llama_pos pos0, int32_t beg) {
    auto & g = g_d4b_pq_l;
    if (!d4b_pq_llama_on()) {
        return 1;
    }
    g.n_call++;
    static std::vector<uint16_t> mask_row;
    const int32_t rc = [&]() -> int32_t {
        if (ctx == nullptr || ctx_dft == nullptr || g.fn == nullptr || g.ctx != ctx || n_rows < 2 || n_rows > GGML_D4B_PQT_MAX_ROWS ||
            n_depth < 1 || n_depth > GGML_D4B_PQT_MAX_DEPTH) {
            return -1;
        }
        auto * hyb = dynamic_cast<llama_memory_hybrid *>(ctx->memory.get());
        if (!hyb) {
            return -2;
        }
        auto * kv = hyb->get_mem_attn();
        const auto & cells = kv->get_cells(0);
        const uint32_t size = cells.size(), u = cells.used_max_p1(), nr = (uint32_t) n_rows;
        if (u + nr + 1 >= size) {
            g.n_skip_cell++;
            return -3;
        }
        // the cells the check's rows will get: the cache's own search on a stand-in batch of the same rows (state restored)
        const uint32_t n_pos = ctx->model.hparams.n_pos_per_embd();
        std::vector<llama_token> tk(nr, id_last);
        std::vector<llama_pos> ps((size_t) nr * n_pos, 0);
        for (uint32_t i = 0; i < nr; ++i) {
            for (uint32_t q = 0; q < n_pos; ++q) {
                ps[(size_t) q * nr + i] = (n_pos == 1 || q < 3) ? pos0 + (llama_pos) i : 0;
            }
        }
        std::vector<int32_t> nsid(nr, 1);
        llama_seq_id s0v = 0, unq = 0;
        std::vector<llama_seq_id *> sid(nr, &s0v);
        std::vector<int32_t> sidx(LLAMA_MAX_SEQ, -1);
        sidx[0] = 0;
        std::vector<int8_t> outv(nr, 1);
        llama_ubatch ub = {};
        ub.b_equal_seqs = 1; ub.n_tokens = nr; ub.n_seq_tokens = nr; ub.n_seqs = 1; ub.n_seqs_unq = 1; ub.n_pos = n_pos;
        ub.token = tk.data(); ub.embd = nullptr; ub.pos = ps.data(); ub.n_seq_id = nsid.data(); ub.seq_id = sid.data();
        ub.seq_id_unq = &unq; ub.seq_idx = sidx.data(); ub.output = outv.data();
        const auto sinfos = kv->prepare({ ub });
        if (sinfos.size() != 1 || sinfos[0].n_stream() != 1 || sinfos[0].size() != nr) {
            g.n_fail++;
            return -7;
        }
        // the check's cache window counts its own rows (llama computes it after placing them; prepare() restored the cells): the
        // larger of the current window and the one reaching the highest new cell (2026-10-19: missing this hung the card twice -
        // the queued check had the last check's narrower mask and the tree's mask entries landed past it)
        uint32_t cmax = 0;
        for (uint32_t i = 0; i < nr; ++i) {
            cmax = std::max(cmax, (uint32_t) sinfos[0].idxs[0][i]);
        }
        const uint32_t n_kv = std::max(kv->get_n_kv(sinfos[0]), d4b_pq_nkv(cmax + 1, size));
        if (n_kv != g.last_nkv || cmax >= n_kv) {   // another cache window: another graph
            g.n_skip_nkv++;
            return -4;
        }
        ggml_d4b_pq_tree p = {};
        p.n_rows = n_rows; p.n_depth = n_depth; p.id_last = id_last; p.pos0 = pos0;
        p.d_conv = (int32_t) ctx->model.hparams.ssm_d_conv; p.n_kv = (int32_t) n_kv;
        for (uint32_t i = 0; i < nr; ++i) {
            p.cells[i] = sinfos[0].idxs[0][i];
        }
        // every row sees the committed cells (its own cells: the tree)
        mask_row.resize(n_kv);
        for (uint32_t c = 0; c < n_kv; ++c) {
            mask_row[c] = (!cells.is_empty(c) && cells.seq_has(c, 0)) ? (uint16_t) 0x0000 : (uint16_t) 0xFC00;
        }
        p.mask_row = mask_row.data();
        auto it = ctx->sampling.samplers.find(0);
        p.n_uniforms = (it != ctx->sampling.samplers.end() && it->second) ? llama_sampler_d4b_peek_draws(it->second, p.uniforms, GGML_D4B_PQT_MAX_UNI) : 0;
        // the helper's top candidates per depth: output rows beg + 1 + d of its last decode (the guess block), card memory
        llm_graph_result * res = ctx_dft->last_res;
        if (res == nullptr) {
            return -8;
        }
        for (int32_t d = 0; d < n_depth; ++d) {
            int64_t row = -1;
            try {
                row = ctx_dft->output_resolve_row(beg + 1 + d);
            } catch (...) {
                return -8;
            }
            if (row < 0 || (size_t) row >= res->t_candidates.size() || (size_t) row >= res->t_sampled_logits.size()) {
                return -8;
            }
            ggml_tensor * tc = res->t_candidates[row];
            ggml_tensor * tl = res->t_sampled_logits[row];
            if (tc == nullptr || tl == nullptr || tc->type != GGML_TYPE_I32 || tl->type != GGML_TYPE_F32 || ggml_nelements(tc) != ggml_nelements(tl) ||
                ggml_nelements(tl) < 1 || ggml_nelements(tl) > 16 || tc->buffer == nullptr || tl->buffer == nullptr ||
                ggml_backend_buffer_is_host(tc->buffer) || ggml_backend_buffer_is_host(tl->buffer)) {
                return -8;
            }
            p.cand_ids[d] = (const int32_t *) tc->data;
            p.cand_logits[d] = (const float *) tl->data;
            p.cand_n[d] = (int32_t) ggml_nelements(tl);
        }
        if (!g.fn(g.be, 6, (int64_t) (intptr_t) &p)) {
            g.n_fail++;
            return -6;
        }
        g.n_queued++;
        {   // daily4b path_sel: the card's tree scored this block (when DAILY4B_PATH_SEL is on)
            auto & tg = d4b_sel_tag(); tg.ctx_dft = ctx_dft; tg.id_last = id_last; tg.beg = beg; tg.n_depth = n_depth; tg.valid = true;
        }
        return 0;
    }();
    if (g.n_call % 500 == 0) {
        LLAMA_LOG_WARN("%s: daily4b check_prequeue tree: %llu calls, queued %llu, not queued: cache window grows %llu, no free cell %llu, card side %llu\n",
                       __func__, g.n_call, g.n_queued, g.n_skip_nkv, g.n_skip_cell, g.n_fail);
        if (g.fn) {
            g.fn(g.be, 5, 0);
        }
    }
    return rc;
}

// daily4b path_sel (DAILY4B_PATH_SEL): the selector's scores for ctx_dft's last guess block, computed on the card (the same kernel and
// inputs as the card's tree in check_prequeue tree mode, so the processor's tree_draft builds the same tree)
int32_t llama_d4b_sel_inc(llama_context * ctx_dft, llama_token id_last, int32_t beg, int32_t n_depth, float * out) {
    typedef bool (*fn_t)(ggml_backend_t, int, int, const int32_t * const *, const float * const *, const int32_t *, float *);
    typedef bool (*fh_t)(int, float *);
    static ggml_backend_reg_t reg = [] { ggml_backend_reg_t r = ggml_backend_reg_by_name("ROCm"); return r ? r : ggml_backend_reg_by_name("CUDA"); }();
    static const fn_t fn = reg ? (fn_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_d4b_sel_run") : (fn_t) nullptr;
    static const fh_t fh = reg ? (fh_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_d4b_sel_host") : (fh_t) nullptr;
    if (fn == nullptr || fh == nullptr || ctx_dft == nullptr || out == nullptr || n_depth < 1 || n_depth > GGML_D4B_PQT_MAX_DEPTH) {
        return -1;
    }
    auto & tg = d4b_sel_tag();
    if (tg.valid && tg.ctx_dft == ctx_dft && tg.id_last == id_last && tg.beg == beg && tg.n_depth == n_depth) {   // the card's tree scored this block
        return fh(n_depth, out) ? 0 : -5;
    }
    llm_graph_result * res = ctx_dft->last_res;
    if (res == nullptr) {
        return -2;
    }
    const int32_t * ids[GGML_D4B_PQT_MAX_DEPTH]; const float * lg[GGML_D4B_PQT_MAX_DEPTH]; int32_t ns[GGML_D4B_PQT_MAX_DEPTH];
    for (int32_t d = 0; d < n_depth; ++d) {
        int64_t row = -1;
        try {
            row = ctx_dft->output_resolve_row(beg + 1 + d);
        } catch (...) {
            return -3;
        }
        if (row < 0 || (size_t) row >= res->t_candidates.size() || (size_t) row >= res->t_sampled_logits.size()) {
            return -3;
        }
        ggml_tensor * tc = res->t_candidates[row];
        ggml_tensor * tl = res->t_sampled_logits[row];
        if (tc == nullptr || tl == nullptr || tc->type != GGML_TYPE_I32 || tl->type != GGML_TYPE_F32 || ggml_nelements(tc) != ggml_nelements(tl) ||
            ggml_nelements(tl) < 1 || ggml_nelements(tl) > 16 || tc->buffer == nullptr || tl->buffer == nullptr ||
            ggml_backend_buffer_is_host(tc->buffer) || ggml_backend_buffer_is_host(tl->buffer)) {
            return -3;
        }
        ids[d] = (const int32_t *) tc->data; lg[d] = (const float *) tl->data; ns[d] = (int32_t) ggml_nelements(tl);
    }
    ggml_backend_t be = ggml_backend_sched_get_tensor_backend(ctx_dft->get_sched(), res->t_candidates[ctx_dft->output_resolve_row(beg + 1)]);
    return be != nullptr && fn(be, n_depth, id_last, ids, lg, ns, out) ? 0 : -4;
}

// daily4b check_prequeue: a queued check that will not come (released with harmless inputs)
void llama_check_prequeue_cancel(llama_context * ctx) {
    auto & g = g_d4b_pq_l;
    if (d4b_pq_llama_on() && ctx != nullptr && g.fn != nullptr && g.ctx == ctx) {
        g.fn(g.be, 4, 0);
    }
}
