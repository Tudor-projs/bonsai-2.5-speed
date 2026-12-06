// ffn-dump (2026-12-03, moe_bonsai measurement): run token sequences through the model and write every layer's
// FFN activation (the tensor named FFN_PREFIX-<il>, default ffn_swiglu = act(gate) * up, the input of ffn_down)
// for the rows [ans_start, n_tok) of each sequence, as fp16, to FFN_OUT\L<il>.f16 (appended, one row per token).
// env: FFN_IN (tokens.bin: int32 n_seq, then per seq int32 n_tok, int32 ans_start, int32 tokens[n_tok]),
//      FFN_OUT (dir), FFN_PREFIX, FFN_LIST=1 (only print the ffn* tensor names of the first sequence), FFN_NLAYER (default 64)
#include "arg.h"
#include "common.h"
#include "log.h"
#include "llama.h"
#include "ggml.h"
#include "ggml-backend.h"
#include <clocale>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <algorithm>

struct dump_state {
    std::string prefix = "ffn_swiglu";
    bool list = false;
    int n_layer = 64;
    int keep0 = 0, keep_n = 0;
    std::vector<FILE *> files;
    std::vector<float> buf;
    std::vector<ggml_fp16_t> hbuf;
    int listed = 0;
    long long rows0 = 0;
    int bad = 0;
};

static bool dump_cb(struct ggml_tensor * t, bool ask, void * ud) {
    auto * s = (dump_state *) ud;
    const char * name = t->name;
    const size_t np = s->prefix.size();
    if (ask) {
        if (s->list) return strstr(name, "ffn") != nullptr;
        return strncmp(name, s->prefix.c_str(), np) == 0 && name[np] == '-';
    }
    if (s->list) {
        if (s->listed < 600) {
            LOG_INF("TENSOR %s type %s ne %lld %lld %lld\n", name, ggml_type_name(t->type), (long long) t->ne[0], (long long) t->ne[1], (long long) t->ne[2]);
            s->listed++;
        }
        return true;
    }
    const int il = atoi(name + np + 1);
    if (il < 0 || il >= s->n_layer) return true;
    if (t->type != GGML_TYPE_F32 || !ggml_is_contiguous(t)) {
        if (s->bad++ < 5) LOG_ERR("skip %s: type %s contiguous %d\n", name, ggml_type_name(t->type), (int) ggml_is_contiguous(t));
        return true;
    }
    const int64_t nf = t->ne[0], nt = t->ne[1];
    s->buf.resize((size_t) (nf * nt));
    ggml_backend_tensor_get(t, s->buf.data(), 0, (size_t) (nf * nt) * sizeof(float));
    const int64_t r0 = s->keep0, r1 = std::min<int64_t>(nt, (int64_t) s->keep0 + s->keep_n);
    if (r1 <= r0) return true;
    s->hbuf.resize((size_t) ((r1 - r0) * nf));
    ggml_fp32_to_fp16_row(s->buf.data() + (size_t) (r0 * nf), s->hbuf.data(), (r1 - r0) * nf);
    fwrite(s->hbuf.data(), sizeof(ggml_fp16_t), s->hbuf.size(), s->files[il]);
    if (il == 0) s->rows0 += (r1 - r0);
    return true;
}

int main(int argc, char ** argv) {
    std::setlocale(LC_NUMERIC, "C");
    dump_state st;
    if (const char * v = getenv("FFN_PREFIX")) st.prefix = v;
    if (const char * v = getenv("FFN_LIST")) st.list = atoi(v) != 0;
    if (const char * v = getenv("FFN_NLAYER")) st.n_layer = atoi(v);
    const char * in_path = getenv("FFN_IN"); const char * out_dir = getenv("FFN_OUT");
    if (!in_path || (!out_dir && !st.list)) { fprintf(stderr, "set FFN_IN and FFN_OUT\n"); return 1; }

    common_params params;
    common_init();
    if (!common_params_parse(argc, argv, params, LLAMA_EXAMPLE_COMMON)) return 1;
    llama_backend_init();
    llama_numa_init(params.numa);
    params.cb_eval = dump_cb;
    params.cb_eval_user_data = &st;
    params.warmup = false;
    auto llama_init = common_init_from_params(params);
    auto * model = llama_init->model();
    auto * ctx   = llama_init->context();
    if (!model || !ctx) { LOG_ERR("failed to init\n"); return 1; }

    FILE * fin = fopen(in_path, "rb");
    if (!fin) { LOG_ERR("cannot open %s\n", in_path); return 1; }
    int32_t n_seq = 0; fread(&n_seq, 4, 1, fin);
    if (!st.list) {
        st.files.resize(st.n_layer);
        for (int il = 0; il < st.n_layer; il++) {
            char p[1024]; snprintf(p, sizeof(p), "%s\\L%02d.f16", out_dir, il);
            st.files[il] = fopen(p, "wb");
            if (!st.files[il]) { LOG_ERR("cannot create %s\n", p); return 1; }
        }
    }
    for (int s = 0; s < n_seq; s++) {
        int32_t n_tok = 0, ans = 0; fread(&n_tok, 4, 1, fin); fread(&ans, 4, 1, fin);
        std::vector<llama_token> toks(n_tok); fread(toks.data(), 4, n_tok, fin);
        llama_memory_clear(llama_get_memory(ctx), true);
        st.keep0 = ans; st.keep_n = n_tok - ans;
        common_batch b(ctx);
        for (int i = 0; i < n_tok; i++) b.add(toks[i], i, 0, true);   // every row is an output: the last layer then keeps all tokens
        const int rc = llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, b.get());
        fprintf(stderr, "FFN_DUMP seq %d/%d n_tok %d ans %d rc %d rows %lld\n", s + 1, n_seq, n_tok, ans, rc, st.rows0);
        if (rc != 0) { LOG_ERR("decode failed rc %d\n", rc); return 1; }
        if (st.list) break;
    }
    fclose(fin);
    for (auto * f : st.files) if (f) fclose(f);
    fprintf(stderr, "FFN_DUMP DONE rows %lld bad %d\n", st.rows0, st.bad);
    llama_backend_free();
    return 0;
}
