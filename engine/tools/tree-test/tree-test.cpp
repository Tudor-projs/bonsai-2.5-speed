// daily4b tree (2026-10-15): exactness of llama_set_tree / llama_tree_commit against normal decoding, on the real model.
//   A  a chain-shaped tree vs normal decode of the same tokens (bit-identical expected), then commit + next token (bit-identical)
//   B  a branching tree (main chain + one sibling per depth) vs every node's own path decoded normally (same top token)
//   C  commit a side branch, then the next token vs that path decoded normally (same top token)
//   D  control without any tree: 8 chain rows decoded in a 15-row batch vs an 8-row batch (the engine's own rounding)
//   E  a 15-node chain-shaped tree vs normal 15-row decode (bit-identical expected)
//   F  tree nodes vs their own paths decoded normally at the same batch size (15 rows); C2 the same for the side-branch commit
//   G  leak test: changing tokens off a node's path must leave that node's logits bit-identical
// usage: llama-tree-test <model.gguf> [n_rs_seq=7] [time [tree-only|chain-only]]   (time: speed of each kind of decode instead of the
//        checks; n_rs_seq >= 15; tree-only / chain-only for GGML_OP_PROFILE=1)
#include "llama.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

static llama_context * g_ctx; static const llama_vocab * g_vocab; static int g_nv;
static std::vector<llama_token> g_prompt;

static std::vector<std::vector<float>> decode(const std::vector<llama_token> & toks, const std::vector<llama_pos> & pos, bool all) {
    llama_batch b = llama_batch_init((int) toks.size(), 0, 1);
    for (size_t i = 0; i < toks.size(); ++i) {
        b.token[i] = toks[i]; b.pos[i] = pos[i]; b.n_seq_id[i] = 1; b.seq_id[i][0] = 0; b.logits[i] = all || i + 1 == toks.size();
    }
    b.n_tokens = (int) toks.size();
    if (llama_decode(g_ctx, b)) { fprintf(stderr, "decode failed\n"); exit(1); }
    std::vector<std::vector<float>> out;
    for (size_t i = 0; i < toks.size(); ++i) {
        if (!(all || i + 1 == toks.size())) { continue; }
        const float * l = llama_get_logits_ith(g_ctx, (int) i); out.emplace_back(l, l + g_nv);
    }
    llama_batch_free(b);
    return out;
}
static std::vector<llama_pos> seqpos(llama_pos p0, size_t n) { std::vector<llama_pos> p(n); for (size_t i = 0; i < n; ++i) { p[i] = p0 + (llama_pos) i; } return p; }
static std::vector<float> setup() {   // fresh memory + the prompt; returns its last logits
    llama_memory_clear(llama_get_memory(g_ctx), true);
    return decode(g_prompt, seqpos(0, g_prompt.size()), false)[0];
}
static int argmax(const std::vector<float> & l) { return (int) (std::max_element(l.begin(), l.end()) - l.begin()); }
static int second(const std::vector<float> & l) {
    const int a = argmax(l); int b = a == 0 ? 1 : 0;
    for (int i = 0; i < (int) l.size(); ++i) { if (i != a && l[i] > l[b]) { b = i; } }
    return b;
}
struct cmp_t { double maxd = 0; bool same = true; bool am = true; };
static cmp_t compare(const std::vector<float> & a, const std::vector<float> & b) {
    cmp_t c; c.same = memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0; c.am = argmax(a) == argmax(b);
    for (size_t i = 0; i < a.size(); ++i) { c.maxd = std::max(c.maxd, (double) std::fabs(a[i] - b[i])); }
    return c;
}

int main(int argc, char ** argv) {
    if (argc < 2) { fprintf(stderr, "usage: %s model.gguf [n_rs_seq]\n", argv[0]); return 2; }
    const int n_rs = argc > 2 ? atoi(argv[2]) : 7;
    llama_backend_init();
    auto mp = llama_model_default_params(); mp.n_gpu_layers = 99;
    llama_model * model = llama_model_load_from_file(argv[1], mp);
    if (!model) { return 1; }
    auto cp = llama_context_default_params();
    cp.n_ctx = 4096; cp.n_batch = 2048; cp.n_ubatch = 2048; cp.n_seq_max = 1; cp.n_rs_seq = n_rs;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED; cp.type_k = GGML_TYPE_Q8_0; cp.type_v = GGML_TYPE_Q8_0;
    g_ctx = llama_init_from_model(model, cp);
    if (!g_ctx) { return 1; }
    g_vocab = llama_model_get_vocab(model); g_nv = llama_vocab_n_tokens(g_vocab);
    const std::string text = "<|im_start|>user\nExplain in detail how a hash map works, including collisions and resizing.<|im_end|>\n"
                             "<|im_start|>assistant\n<think>\n\n</think>\n\n";
    g_prompt.resize(text.size() + 16);
    const int np = llama_tokenize(g_vocab, text.c_str(), (int) text.size(), g_prompt.data(), (int) g_prompt.size(), false, true);
    g_prompt.resize(np);
    const llama_pos P = np;
    printf("prompt %d tokens, n_rs_seq %d, vocab %d\n", np, n_rs, g_nv);
    // greedy chain c0..c15 (c0 = the first answer token)
    std::vector<llama_token> c;
    { auto l = setup(); c.push_back(argmax(l)); for (int d = 1; d <= 15; ++d) { auto r = decode({ c.back() }, { P + d - 1 }, false); c.push_back(argmax(r[0])); } }
    const int D = 8; std::vector<llama_token> chain(c.begin(), c.begin() + D);
    int fails = 0;

    if (argc > 3 && std::string(argv[3]) == "time") {   // ms per decode, the GPU synchronised, no logits copied out
        auto now = [] { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); };
        auto run = [&](const std::vector<llama_token> & toks, const std::vector<llama_pos> & pos) {
            llama_batch b = llama_batch_init((int) toks.size(), 0, 1);
            for (size_t i = 0; i < toks.size(); ++i) { b.token[i] = toks[i]; b.pos[i] = pos[i]; b.n_seq_id[i] = 1; b.seq_id[i][0] = 0; b.logits[i] = 1; }
            b.n_tokens = (int) toks.size();
            if (llama_decode(g_ctx, b)) { fprintf(stderr, "decode failed\n"); exit(1); }
            llama_synchronize(g_ctx); llama_batch_free(b);
        };
        const int R = 100, W = 5;
        auto t_chain = [&](int m) {
            setup(); std::vector<llama_token> ch(c.begin(), c.begin() + m); double tot = 0;
            for (int r = 0; r < R + W; ++r) {
                const double t0 = now(); run(ch, seqpos(P, m)); const double t1 = now();
                if (!llama_memory_seq_rm(llama_get_memory(g_ctx), 0, P, -1)) { printf("rollback refused (n_rs_seq too small)\n"); exit(1); }
                if (r >= W) { tot += t1 - t0; }
            }
            return tot / R;
        };
        // two 15-node trees of different shapes: main chain of 8 + one side node per depth 1..7 / main chain of 8 + 7 children of the root
        std::vector<int32_t> pa, pb; std::vector<llama_pos> qa, qb; std::vector<llama_token> ta, tb;
        pa.push_back(-1); qa.push_back(P); ta.push_back(c[0]); int last = 0;
        for (int d = 1; d < 8; ++d) { pa.push_back(last); qa.push_back(P + d); ta.push_back(c[d]); last = (int) pa.size() - 1;
                                      pa.push_back(pa[last]); qa.push_back(P + d); ta.push_back(c[d + 8]); }
        pb.push_back(-1); qb.push_back(P); tb.push_back(c[0]);
        for (int j = 0; j < 7; ++j) { pb.push_back(0); qb.push_back(P + 1); tb.push_back(c[j + 8]); }
        pb.push_back(0); qb.push_back(P + 1); tb.push_back(c[1]);
        for (int d = 2; d < 8; ++d) { pb.push_back((int) pb.size() - 1); qb.push_back(P + d); tb.push_back(c[d]); }
        auto t_tree = [&](bool alternate, double & t_commit) {
            setup(); double tot = 0, tc = 0;
            for (int r = 0; r < R + W; ++r) {
                const bool useb = alternate && (r & 1);
                const auto & par = useb ? pb : pa; const auto & qq = useb ? qb : qa; const auto & tk = useb ? tb : ta;
                const double t0 = now();
                if (llama_set_tree(g_ctx, par.data(), (int32_t) par.size())) { printf("set_tree failed\n"); exit(1); }
                run(tk, qq); const double t1 = now();
                std::vector<int32_t> keep = useb ? std::vector<int32_t>{ 0, 8, 9 } : std::vector<int32_t>{ 0, 1, 3 };   // root + two levels
                if (llama_tree_commit(g_ctx, 0, keep.data(), 3)) { printf("commit failed\n"); exit(1); }
                llama_synchronize(g_ctx); const double t2 = now();
                llama_memory_seq_rm(llama_get_memory(g_ctx), 0, P, -1);
                if (r >= W) { tot += t1 - t0; tc += t2 - t1; }
            }
            t_commit = tc / R; return tot / R;
        };
        double c1 = 0, c2 = 0;
        if (argc > 4 && std::string(argv[4]) == "tree-only")  { printf("TIME tree 15 only: %.2f ms\n", t_tree(false, c1)); printf("commit %.2f ms\n", c1); return 0; }   // for GGML_OP_PROFILE
        if (argc > 4 && std::string(argv[4]) == "chain-only") { printf("TIME chain 15 only: %.2f ms\n", t_chain(15)); return 0; }
        const double c8 = t_chain(8), c15 = t_chain(15), ts = t_tree(false, c1), ta2 = t_tree(true, c2);
        printf("TIME ms per decode (%d each): chain 8 rows %.2f | chain 15 rows %.2f | tree 15, same shape %.2f (+commit %.2f) | "
               "tree 15, shape alternating %.2f (+commit %.2f)\n", R, c8, c15, ts, c1, ta2, c2);
        llama_free(g_ctx); llama_model_free(model); llama_backend_free();
        return 0;
    }

    // A) chain-shaped tree
    setup(); auto Ln = decode(chain, seqpos(P, D), true);
    setup();
    { std::vector<int32_t> par(D); for (int i = 0; i < D; ++i) { par[i] = i - 1; } if (llama_set_tree(g_ctx, par.data(), D)) { printf("set_tree failed\n"); return 1; } }
    auto Lt = decode(chain, seqpos(P, D), true);
    { int same = 0; double md = 0; for (int i = 0; i < D; ++i) { auto r = compare(Ln[i], Lt[i]); same += r.same; md = std::max(md, r.maxd); }
      printf("A  chain-shaped tree vs normal decode: %d/%d rows bit-identical, max |diff| %.3g\n", same, D, md); if (same != D) { fails++; } }
    { std::vector<int32_t> path(D); for (int i = 0; i < D; ++i) { path[i] = i; }
      const int rc = llama_tree_commit(g_ctx, 0, path.data(), D); if (rc) { printf("commit rc %d\n", rc); return 1; } }
    auto An = decode({ c[D] }, { P + D }, false)[0];
    setup(); decode(chain, seqpos(P, D), false); auto Ar = decode({ c[D] }, { P + D }, false)[0];
    { auto r = compare(An, Ar); printf("A2 next token after commit: bit-identical %s, top token same %s, max |diff| %.3g\n",
                                       r.same ? "yes" : "NO", r.am ? "yes" : "NO", r.maxd); if (!r.same) { fails++; } }

    // D) control, no tree: the same 8 chain rows inside a normal 15-row decode (8 -> 15 rows switches kernels = the engine's own rounding)
    const int D15 = 15; std::vector<llama_token> chain15(c.begin(), c.begin() + D15);
    setup(); auto L15 = decode(chain15, seqpos(P, D15), true);
    { double md = 0; int amc = 0; for (int i = 0; i < D; ++i) { auto r = compare(L15[i], Ln[i]); md = std::max(md, r.maxd); amc += r.am; }
      printf("D  control (no tree): 8 chain rows in a normal 15-row decode vs an 8-row decode: top token same %d/%d, max |diff| %.3g\n", amc, D, md); }
    // E) a 15-node chain-shaped tree vs that normal 15-row decode (bit-identical expected)
    setup();
    { std::vector<int32_t> par(D15); for (int i = 0; i < D15; ++i) { par[i] = i - 1; } if (llama_set_tree(g_ctx, par.data(), D15)) { printf("set_tree E failed\n"); return 1; } }
    auto L15t = decode(chain15, seqpos(P, D15), true);
    { int same = 0; double md = 0; for (int i = 0; i < D15; ++i) { auto r = compare(L15[i], L15t[i]); same += r.same; md = std::max(md, r.maxd); }
      printf("E  15-node chain-shaped tree vs normal 15-row decode: %d/%d rows bit-identical, max |diff| %.3g\n", same, D15, md); if (same != D15) { fails++; } }
    { std::vector<int32_t> path(D15); for (int i = 0; i < D15; ++i) { path[i] = i; } llama_tree_commit(g_ctx, 0, path.data(), D15); }

    // B) branching tree, breadth-first: main chain + one sibling per depth (the second choice after the chain prefix)
    std::vector<llama_token> tt; std::vector<int32_t> par; std::vector<llama_pos> tp; std::vector<int> mi(D, -1), si(D, -1);
    tt.push_back(chain[0]); par.push_back(-1); tp.push_back(P); mi[0] = 0;
    for (int d = 1; d < D; ++d) {
        mi[d] = (int) tt.size(); tt.push_back(chain[d]);         par.push_back(mi[d - 1]); tp.push_back(P + d);
        si[d] = (int) tt.size(); tt.push_back(second(Ln[d - 1])); par.push_back(mi[d - 1]); tp.push_back(P + d);
    }
    const int N = (int) tt.size();
    setup(); if (llama_set_tree(g_ctx, par.data(), N)) { printf("set_tree B failed\n"); return 1; }
    auto Lb = decode(tt, tp, true);
    double mdm = 0; int am = 0;
    for (int d = 0; d < D; ++d) { auto r = compare(Lb[mi[d]], Ln[d]); mdm = std::max(mdm, r.maxd); am += r.am; }
    printf("B  %d-node tree, main-chain nodes vs normal chain: top token same %d/%d, max |diff| %.3g\n", N, am, D, mdm);
    // C) commit the side branch at depth 3, then the next token
    std::vector<int32_t> pc = { mi[0], mi[1], mi[2], si[3] };
    { const int rc = llama_tree_commit(g_ctx, 0, pc.data(), (int) pc.size()); if (rc) { printf("commit C rc %d\n", rc); return 1; } }
    const llama_token nt = argmax(Lb[si[3]]);
    auto Cn = decode({ nt }, { P + 4 }, false)[0];
    double mds = 0; int as = 0;
    for (int d = 1; d < D; ++d) {   // every sibling vs its own path decoded normally
        std::vector<llama_token> p(chain.begin(), chain.begin() + d); p.push_back(tt[si[d]]);
        setup(); auto r0 = decode(p, seqpos(P, p.size()), true);
        auto r = compare(Lb[si[d]], r0.back()); mds = std::max(mds, r.maxd); as += r.am;
        if (d == 3) {
            auto Cr = decode({ nt }, { P + 4 }, false)[0]; auto rc = compare(Cn, Cr);
            printf("C  commit of a side branch (depth 3), next token: bit-identical %s, top token same %s, max |diff| %.3g\n",
                   rc.same ? "yes" : "no", rc.am ? "yes" : "NO", rc.maxd);
            if (!rc.am) { fails++; }
        }
    }
    printf("B  siblings vs their own path decoded normally: top token same %d/%d, max |diff| %.3g\n", as, D - 1, mds);
    if (am != D || as != D - 1) { fails++; }
    // F) the same batch size as the tree (15 rows), no tree: does the tree add anything beyond the engine's batch-size rounding?
    {
        double md = 0; int same = 0, amf = 0;
        for (int d = 0; d < D; ++d) { auto r = compare(Lb[mi[d]], L15[d]); md = std::max(md, r.maxd); same += r.same; amf += r.am; }
        printf("F1 tree main-chain nodes vs the same rows of a normal 15-row decode: %d/%d bit-identical, top token same %d/%d, max |diff| %.3g\n",
               same, D, amf, D, md);
        md = 0; same = 0; amf = 0;
        for (int d = 1; d < D; ++d) {   // the side node's path, then filler tokens up to 15 rows (later rows cannot change earlier ones)
            std::vector<llama_token> p(chain.begin(), chain.begin() + d); p.push_back(tt[si[d]]);
            while ((int) p.size() < D15) { p.push_back(c[p.size()]); }
            setup(); auto r0 = decode(p, seqpos(P, p.size()), true);
            auto r = compare(Lb[si[d]], r0[d]); md = std::max(md, r.maxd); same += r.same; amf += r.am;
        }
        printf("F2 tree side nodes vs their own path in a normal 15-row decode: %d/%d bit-identical, top token same %d/%d, max |diff| %.3g\n",
               same, D - 1, amf, D - 1, md);
    }
    // C2) the side-branch commit vs the same path in a normal 15-row decode, rolled back to it (needs n_rs_seq >= 11)
    if (n_rs >= 11) {
        std::vector<llama_token> p = { chain[0], chain[1], chain[2], tt[si[3]] };
        while ((int) p.size() < D15) { p.push_back(c[p.size()]); }
        setup(); decode(p, seqpos(P, p.size()), false);
        if (!llama_memory_seq_rm(llama_get_memory(g_ctx), 0, P + 4, -1)) { printf("C2 rollback refused by the memory\n"); }
        else {
            auto Cr2 = decode({ nt }, { P + 4 }, false)[0]; auto r = compare(Cn, Cr2);
            printf("C2 side-branch commit vs the same path in a normal 15-row decode + rollback: bit-identical %s, top token same %s, max |diff| %.3g\n",
                   r.same ? "yes" : "no", r.am ? "yes" : "NO", r.maxd);
        }
    }
    // G) leak test: change only tokens that are NOT on a node's path -> that node's logits must not change at all (same batch, same layout)
    auto run_tree = [&](const std::vector<llama_token> & toks) {
        setup(); if (llama_set_tree(g_ctx, par.data(), N)) { printf("set_tree G failed\n"); exit(1); }
        auto L = decode(toks, tp, true);
        std::vector<int32_t> path0 = { 0 }; llama_tree_commit(g_ctx, 0, path0.data(), 1);   // ends tree mode
        return L;
    };
    auto G0 = run_tree(tt);
    { int same = 0; for (int i = 0; i < N; ++i) { same += compare(G0[i], Lb[i]).same; }
      printf("G0 the same tree twice: %d/%d rows bit-identical\n", same, N); if (same != N) { fails++; } }
    auto tt2 = tt; for (int d = 1; d < D; ++d) { tt2[si[d]] = (tt[si[d]] * 7 + 13) % g_nv; }
    auto G1 = run_tree(tt2);
    { int same = 0; double md = 0; for (int d = 0; d < D; ++d) { auto r = compare(G1[mi[d]], G0[mi[d]]); same += r.same; md = std::max(md, r.maxd); }
      printf("G1 every side token changed: main-chain nodes %d/%d bit-identical, max |diff| %.3g\n", same, D, md); if (same != D) { fails++; } }
    auto tt3 = tt; tt3[si[4]] = (tt[si[4]] * 7 + 13) % g_nv;
    auto G2 = run_tree(tt3);
    { int same = 0; double md = 0; for (int i = 0; i < N; ++i) { if (i == si[4]) { continue; } auto r = compare(G2[i], G0[i]); same += r.same; md = std::max(md, r.maxd); }
      printf("G2 one side token changed (depth 4): every other node %d/%d bit-identical, max |diff| %.3g\n", same, N - 1, md); if (same != N - 1) { fails++; } }
    printf("RESULT: %s\n", fails ? "FAIL" : "PASS");
    llama_free(g_ctx); llama_model_free(model); llama_backend_free();
    return fails ? 1 : 0;
}
