/* rad_block_glmloop_dsa.h -- GLM-5.4's attention: DeepSeek-V3.2-style lightning indexer + sparse
 * absorbed MLA, and the loop's second pass (two banks under one softmax).
 *
 * Derived from arch/ernie55/rad_block_ernie_dsa.h (same MLA dims: 64 heads, nope 192, rope 64,
 * v 256, kv_b row stride 448, theta 8e6, topk 2048), with ERNIE's sink, sigmoid gate_proj and
 * vha_postmix removed, hidden 6144 / q_lora 2048, a 32-head indexer with GPT-J (interleaved) rope,
 * a pure top-k first-pass selection (window 0), "shared" indexer layers that reuse the most recent
 * full layer's selection, and attention replicated on every rank (no head split).
 *
 * First pass of layer L (every layer):
 *   q_a IQ8R -> q_a_layernorm -> rotated int8 -> q_b IQ8R -> GPT-J rope on [192, 256) of each head
 *   kv_a split ([0,512) IQ8R latent, [512,576) bf16 rope) -> kv_a_layernorm, GPT-J rope -> kv_store
 *     into the first-pass latent group (block 1, [latent 512 | k_rope 64] a token)
 *   full layers: indexer wq_b IQ8R -> GPT-J rope [0,64) -> dsa_query; wk bf16 -> LayerNorm(bias) ->
 *     GPT-J rope [0,64) -> dsa_query -> dsa_index_store; weights_proj -> gemm_nt_f32 ->
 *     dsa_token_score (window 0) -> dsa_token_select (topk 2048, window 0) into `sel`
 *   shared layers: no indexer; `sel` is the most recent full layer's selection
 *   mla_project absorb -> mla_attn_sparse (no sink) -> mla_project expand -> rotated int8 -> o_proj
 * Second pass of a loop layer (llama.cpp PR 35707): the same weights and projections, its own
 * latent row stored into the loop2 group, no indexer; bank A = the first pass's latent cache of the
 * layer at the first pass's selection `sel`, bank B = the loop2 rows at [p-127, p] (dsa_token_select
 * topk 1 over a -inf score column + window 128 over loop2's block table); glm_loop_mla_attn2 runs
 * ONE softmax over both banks (a position in both counts twice).
 */
#ifndef RAD_BLOCK_GLMLOOP_DSA_H
#define RAD_BLOCK_GLMLOOP_DSA_H

#include <arch/rad_arch.h>
#include <arch/rad_linear.h>
#include "glmloop_kv_fmt.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace rad {
namespace arch {

struct GlmLoopDsa {
    static constexpr int64_t kEmbd = 6144;
    static constexpr int64_t kHeads = 64;
    static constexpr int64_t kQLora = 2048;
    static constexpr int64_t kLatent = 512;
    static constexpr int64_t kNope = 192;
    static constexpr int64_t kRope = 64;
    static constexpr int64_t kQHead = kNope + kRope;       /* 256 */
    static constexpr int64_t kVHead = 256;
    static constexpr int64_t kKvBStride = kNope + kVHead;  /* 448 */
    static constexpr int64_t kIdxHeads = 32;
    static constexpr int64_t kIdxDim = 128;
    static constexpr int64_t kTopk = 2048;
    static constexpr int64_t kWin = 0;                     /* first pass: pure top-k */
    static constexpr int64_t kMaxSel = kTopk + kWin;       /* 2048 */
    static constexpr int64_t kLoopWin = 128;               /* loop_swa_window */
    static constexpr int64_t kLoopSel = 1 + kLoopWin;      /* topk 1 (always empty) + window */
    static constexpr int64_t kKvBlock = 16;                /* index group page (dense-read) */
    static constexpr int64_t kLatentBlock = 1;             /* latent + loop2 groups: a token a page */
    static constexpr int64_t kIdxBytes = 132;              /* 128 E4M3 + f32 scale */
    static constexpr double  kTheta = 8000000.0;
    static constexpr double  kIdxNormEps = 1e-6;           /* indexer k_norm LayerNorm */

    /* Where a layer's selection lives: the shared default plane, or (loop layers) a persistent
     * plane per full loop layer the second pass reads back. */
    struct Sel {
        rad_buf slots = 0, length = 0;
    };

    struct Wire {
        ActQ    in{};
        rad_buf out = 0;           /* [T, 6144] the attention's delta */
        rad_buf q_a_raw = 0;
        ActQ    c_q{};
        rad_buf q_b = 0, q_abs = 0;
        rad_buf kv_lat_raw = 0, kv_mqa = 0;
        rad_buf idx_q_raw = 0, idx_qq = 0, idx_qs = 0;
        rad_buf idx_k_raw = 0, idx_k = 0, idx_kq = 0, idx_ks = 0;
        rad_buf idx_gate = 0, scores = 0;
        Sel     sel{};             /* the default selection (non-loop layers) */
        rad_buf cu_step = 0, cu_part = 0;
        rad_buf lat_out = 0;
        ActQ    attn{};            /* x: [T, 64*256] expanded values; codes for o_proj */
        /* the loop's second pass */
        rad_buf slots_b = 0, len_b = 0, ninf = 0;
    };

    struct Caches {
        rad_kvgroup latent = 0, index = 0, loop2 = 0;
    };

    Geom    g{};
    Wire    w{};
    Caches  caches{};
    Sel     sel{};
    int     layer = 0;
    int     kv_fmt = GLMLOOP_KV_BF16;
    bool    full = false;          /* runs the indexer */
    bool    loop = false;          /* has a second pass */
    int64_t score_cols = 0, score_rows = 0;

    LinearQ    q_a{}, q_b{}, kv_a_lat{}, kv_a_rope{}, idx_wq_b{}, idx_wk{}, o_proj{};
    QuantAct   attn_quant{};
    NormQuantPair qa_nq{};
    rad_weight w_qa_norm = 0, w_kva_norm = 0, w_kv_b = 0;
    rad_weight w_knorm_w = 0, w_knorm_b = 0, w_idx_gate = 0;

    rad_op op_q_rope = 0, op_kva_norm = 0, op_k_rope = 0, op_kv_store = 0;
    rad_op op_idx_q_rope = 0, op_idx_qq = 0, op_idx_knorm = 0, op_idx_k_rope = 0, op_idx_kq = 0,
           op_idx_store = 0, op_idx_gate = 0, op_score = 0, op_select = 0;
    rad_op op_cu_fill = 0, op_cu_add0 = 0, op_cu_add = 0;
    rad_op op_absorb = 0, op_attn = 0, op_expand = 0;
    /* second pass */
    rad_op op_kv_store2 = 0, op_ninf = 0, op_select2 = 0, op_attn2 = 0;

    static int64_t score_max_bytes() {
        static const int64_t val = []() -> int64_t {
            const char* s = std::getenv("RADIANCE_DSA_SCORE_MIB");
            if (!s || !*s) return 64LL << 20;
            const long long v = std::strtoll(s, nullptr, 10);
            return (v >= 16 && v <= 512) ? (v << 20) : (64LL << 20);
        }();
        return val;
    }
    static int64_t plane_rows(const Geom& g) {
        const int64_t c = ((g.max_ctx + kKvBlock - 1) / kKvBlock) * kKvBlock;
        return std::max<int64_t>(1, score_max_bytes() / std::max<int64_t>(1, c * (int64_t)sizeof(float)));
    }
    static void score_bounds(const Geom& g, int64_t* cols, int64_t* rows) {
        *cols = ((g.max_ctx + kKvBlock - 1) / kKvBlock) * kKvBlock;
        *rows = std::min<int64_t>(g.max_tok, plane_rows(g));
    }
    /* Keep the op sequence identical across sizing declares (smaller max_tok): always declare the
     * 3 tiny i32 chunk-offset ops whenever max_seqs > 1. */
    static bool multi_chunk(const Geom& g) { return g.max_seqs > 1; }

    static rad_op decl_plain_rope(RadBuilder* b, int64_t max_tok, int64_t head_dim, int64_t n_head,
                                  const char* mode, int64_t rotary_dim, int64_t rotary_offset) {
        const RadParam ps[] = {
            RAD_RANGE("M", 1, max_tok), RAD_INT("head_dim", head_dim),
            RAD_INT("n_head", n_head), RAD_INT("n_head_kv", 0),
            RAD_F64("theta", kTheta), RAD_F64("scale", 1.0),
            RAD_STR("mode", mode), RAD_INT("rotary_dim", rotary_dim),
            RAD_INT("rotary_offset", rotary_offset),
        };
        return rad_decl_op(b, "rope", ps, rotary_offset ? 9 : 8, RAD_NOWEIGHTS);
    }

    /* The block's shared activations, declared once for all 78 layers. */
    static int declare_wire(RadBuilder* b, Names& nm, const Geom& g, Wire* w, bool any_loop) {
        if (!b || !w || g.n_embd != kEmbd || g.max_tok < 1 || g.max_ctx < 1 || g.max_seqs < 1)
            return RAD_E_INVAL;
        if (!w->in.x || !w->out) return RAD_E_INVAL;
        const int64_t T = g.max_tok;
        int64_t sc_cols = 0, sc_rows = 0;
        score_bounds(g, &sc_cols, &sc_rows);
        w->q_a_raw = decl_b(b, nm.f("dsa.q_a_raw"), RAD_BF16, { T, kQLora });
        w->c_q.x = decl_b(b, nm.f("dsa.c_q"), RAD_BF16, { T, kQLora });
        if (!g.w_bf16) RAD_ARCH_TRY(w->c_q.declare_trunk(b, nm, g, "dsa.c_q", kQLora));
        w->q_b = decl_b(b, nm.f("dsa.q_b"), RAD_BF16, { T, kHeads, kQHead });
        w->q_abs = decl_b(b, nm.f("dsa.q_abs"), RAD_BF16, { T, kHeads * kLatent });
        w->kv_lat_raw = decl_b(b, nm.f("dsa.kv_lat_raw"), RAD_BF16, { T, kLatent });
        w->kv_mqa = decl_b(b, nm.f("dsa.kv_mqa"), RAD_BF16, { T, kLatent + kRope });
        w->idx_q_raw = decl_b(b, nm.f("dsa.idx_q_raw"), RAD_BF16, { T, kIdxHeads * kIdxDim });
        w->idx_qq = decl_b(b, nm.f("dsa.idx_qq"), RAD_F8E4M3, { T * kIdxHeads, kIdxDim });
        w->idx_qs = decl_b(b, nm.f("dsa.idx_qs"), RAD_F32, { T * kIdxHeads, 1 });
        w->idx_k_raw = decl_b(b, nm.f("dsa.idx_k_raw"), RAD_BF16, { T, kIdxDim });
        w->idx_k = decl_b(b, nm.f("dsa.idx_k"), RAD_BF16, { T, kIdxDim });
        w->idx_kq = decl_b(b, nm.f("dsa.idx_kq"), RAD_F8E4M3, { T, kIdxDim });
        w->idx_ks = decl_b(b, nm.f("dsa.idx_ks"), RAD_F32, { T, 1 });
        w->idx_gate = decl_b(b, nm.f("dsa.idx_gate"), RAD_F32, { T, kIdxHeads });
        w->scores = decl_b(b, nm.f("dsa.scores"), RAD_F32, { sc_rows, sc_cols });
        w->sel.slots = decl_b(b, nm.f("dsa.slots"), RAD_I32, { T, kMaxSel });
        w->sel.length = decl_b(b, nm.f("dsa.length"), RAD_I32, { T });
        if (multi_chunk(g)) {
            w->cu_step = decl_b(b, nm.f("dsa.cu_step"), RAD_I32, { 1 });
            w->cu_part = decl_b(b, nm.f("dsa.cu_part"), RAD_I32, { g.max_seqs + 1 });
        }
        w->lat_out = decl_b(b, nm.f("dsa.lat_out"), RAD_BF16, { T, kHeads * kLatent });
        w->attn.x = decl_b(b, nm.f("dsa.v_out"), RAD_BF16, { T, kHeads * kVHead });
        if (!g.w_bf16) RAD_ARCH_TRY(w->attn.declare_trunk(b, nm, g, "dsa.v_out", kHeads * kVHead));
        if (any_loop) {
            /* PERSIST: written and read only by the second pass's ops, which the step issues after
             * layers whose declarations come later; persistent buffers are never shared. */
            w->slots_b = decl_b(b, nm.f("loop.slots_b"), RAD_I32, { T, kLoopSel }, RAD_BUF_PERSIST);
            w->len_b = decl_b(b, nm.f("loop.len_b"), RAD_I32, { T }, RAD_BUF_PERSIST);
            w->ninf = decl_b(b, nm.f("loop.ninf"), RAD_F32, { T, 1 }, RAD_BUF_PERSIST);
        }
        if (!w->q_a_raw || !w->c_q.x || !w->q_b || !w->q_abs || !w->kv_lat_raw || !w->kv_mqa ||
            !w->idx_q_raw || !w->idx_qq || !w->idx_qs || !w->idx_k_raw || !w->idx_k ||
            !w->idx_kq || !w->idx_ks || !w->idx_gate || !w->scores || !w->sel.slots ||
            !w->sel.length || (multi_chunk(g) && (!w->cu_step || !w->cu_part)) || !w->lat_out ||
            !w->attn.x || (any_loop && (!w->slots_b || !w->len_b || !w->ninf)))
            return RAD_E_INVAL;
        return RAD_OK;
    }

    /* `selection`: the planes this layer's first pass writes (full) or reads (shared). `is_loop`:
     * the layer has a second pass (declares its loop2 binding and the second pass's ops). */
    int declare(RadBuilder* b, Names& nm, const Geom& geom, int l, const Wire& wire,
                const char* ckpt_attn, Caches* out_caches, bool is_full, bool is_loop,
                const Sel& selection) {
        g = geom;
        w = wire;
        layer = l;
        full = is_full;
        loop = is_loop;
        sel = selection;
        if (!b || !ckpt_attn || !out_caches || g.n_embd != kEmbd || g.max_tok < 1 ||
            g.max_ctx < 1 || g.max_seqs < 1 || !sel.slots || !sel.length)
            return RAD_E_INVAL;
        if (loop && (!w.slots_b || !w.len_b || !w.ninf)) return RAD_E_INVAL;
        score_bounds(g, &score_cols, &score_rows);
        const auto wg = grp_layer(l);
        const int64_t T = g.max_tok;
        kv_fmt = glmloop_kv_fmt_parse(g.kv_dtype ? g.kv_dtype : "bf16");
        if (kv_fmt < 0) return RAD_E_DTYPE;
        const char* kv_fmt_nm = glmloop_kv_fmt_name(kv_fmt);
        const bool bf16_kv = (kv_fmt == GLMLOOP_KV_BF16);
        const uint32_t kv_dt = glmloop_kv_group_dtype(kv_fmt);
        const int64_t kv_hd = glmloop_kv_group_head_dim(kv_fmt);
        const int64_t kv_sd0 = glmloop_kv_group_state_dim(kv_fmt);

        /* 1. Query: q_a -> q_a_layernorm -> quant -> q_b -> GPT-J rope on [192, 256). */
        RAD_ARCH_TRY(q_a.declare(b, nm, g, nm.f("blk.%d.attn_q_a", l), kQLora, kEmbd,
                                 RAD_SHARD_NONE, wg, { nm.ckpt("%s.q_a_proj.weight", ckpt_attn) },
                                 w.in, w.q_a_raw));
        const char* qa_nm = nm.f("blk.%d.attn_q_norm.weight", l);
        RAD_ARCH_TRY(map_copy(b, qa_nm, nm.ckpt("%s.q_a_layernorm.weight", ckpt_attn)));
        w_qa_norm = decl_w(b, qa_nm, RAD_F32, { kQLora }, RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, wg);
        if (!w_qa_norm) return RAD_E_INVAL;
        RAD_ARCH_TRY(qa_nq.declare(b, g, w_qa_norm, w.q_a_raw, w.c_q, kQLora));
        RAD_ARCH_TRY(q_b.declare(b, nm, g, nm.f("blk.%d.attn_q_b", l), kHeads * kQHead, kQLora,
                                 RAD_SHARD_NONE, wg, { nm.ckpt("%s.q_b_proj.weight", ckpt_attn) },
                                 w.c_q, w.q_b));
        op_q_rope = rw(b, decl_plain_rope(b, T, kQHead, kHeads, "gptj", kRope, kNope),
                       { w.q_b }, { w.q_b });
        if (!op_q_rope) return RAD_E_INVAL;

        /* 2. kv_a split: [0,512) IQ8R latent, [512,576) bf16 rope piece, straight into kv_mqa. */
        const char* kva_src = nm.ckpt("%s.kv_a_proj_with_mqa.weight", ckpt_attn);
        const char* kva_lat_wn = nm.f("blk.%d.attn_kv_a_lat.weight", l);
        const char* kva_rope_wn = nm.f("blk.%d.attn_kv_a_rope.weight", l);
        RAD_ARCH_TRY(map_rows(b, kva_lat_wn, { { kva_src, 0, kLatent } }));
        RAD_ARCH_TRY(map_rows(b, kva_rope_wn, { { kva_src, kLatent, kRope } }));
        kv_a_lat.mapped = true;
        RAD_ARCH_TRY(kv_a_lat.declare(b, nm, g, nm.f("blk.%d.attn_kv_a_lat", l), kLatent, kEmbd,
                                      RAD_SHARD_NONE, wg, { kva_src }, w.in, w.kv_lat_raw));
        Geom bg = g;
        bg.w_bf16 = true;
        kv_a_rope.mapped = true;
        RAD_ARCH_TRY(kv_a_rope.declare(b, nm, bg, nm.f("blk.%d.attn_kv_a_rope", l), kRope, kEmbd,
                                       RAD_SHARD_NONE, wg, { kva_src }, w.in, w.kv_mqa));
        const char* kva_norm_nm = nm.f("blk.%d.attn_kv_a_norm.weight", l);
        RAD_ARCH_TRY(map_copy(b, kva_norm_nm, nm.ckpt("%s.kv_a_layernorm.weight", ckpt_attn)));
        w_kva_norm = decl_w(b, kva_norm_nm, RAD_F32, { kLatent }, RAD_ACCESS_PER_TOKEN,
                            RAD_SHARD_NONE, wg);
        if (!w_kva_norm) return RAD_E_INVAL;
        op_kva_norm = rw(b,
                         RAD_OP(b, "rmsnorm",
                                RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n", kLatent),
                                           RAD_F64("eps", g.eps), RAD_STR("dtype", "bf16")),
                                RAD_WEIGHTS(w_kva_norm)),
                         { w.kv_lat_raw }, { w.kv_mqa });
        op_k_rope = rw(b, decl_plain_rope(b, T, kRope, 1, "gptj", kRope, 0), { w.kv_mqa },
                       { w.kv_mqa });
        if (!op_kva_norm || !op_k_rope) return RAD_E_INVAL;

        if (!out_caches->latent) {
            RadKVGroupDecl d{};
            d.kind = RAD_KV_FULL;
            d.dtype = kv_dt;
            d.n_head_kv = 1;
            d.head_dim = kv_hd;
            d.state_dim[0] = kv_sd0;
            out_caches->latent = rad_decl_kv_group(b, nm.f("kv_dsa_latent"), &d);
            if (!out_caches->latent) return RAD_E_INVAL;
            /* Every rank computes and stores the whole row (attention is replicated). */
            RAD_ARCH_TRY(rad_kv_group_replicated(b, out_caches->latent));
        }
        RAD_ARCH_TRY(rad_bind_layer_kv(b, l, out_caches->latent));
        if (bf16_kv) {
            op_kv_store = rw(b,
                             RAD_OP(b, "kv_store",
                                    RAD_PARAMS(RAD_RANGE("M", 1, T),
                                               RAD_INT("head_dim", (kLatent + kRope) / 2),
                                               RAD_INT("n_head_kv", 1),
                                               RAD_INT("block_size", kLatentBlock),
                                               RAD_STR("kv_dtype", "bf16")),
                                    RAD_NOWEIGHTS),
                             { w.kv_mqa }, {});
        } else {
            op_kv_store = rw(b,
                             RAD_OP(b, "glm_loop_kv_store",
                                    RAD_PARAMS(RAD_RANGE("M", 1, T),
                                               RAD_INT("latent_dim", kLatent),
                                               RAD_INT("rope_dim", kRope),
                                               RAD_INT("block_size", kLatentBlock),
                                               RAD_STR("kv_fmt", kv_fmt_nm)),
                                    RAD_NOWEIGHTS),
                             { w.kv_mqa }, {});
        }
        if (!op_kv_store || rad_kv_block_size(b, out_caches->latent) != kLatentBlock)
            return RAD_E_INVAL;
        if (loop) {
            if (!rad_op_declared(b, "glm_loop_mla_attn2")) {
                fprintf(stderr, "radiance: glmloop: no loaded kernel library declares "
                                "glm_loop_mla_attn2; install the glmloop kernel plugin "
                                "(kernels/glmloop.so) and, where server.kernels names the "
                                "libraries, add glmloop to it\n");
                return RAD_E_UNSUPPORTED;
            }
            if (!out_caches->loop2) {
                RadKVGroupDecl d{};
                d.kind = RAD_KV_FULL;
                d.dtype = kv_dt;
                d.n_head_kv = 1;
                d.head_dim = kv_hd;
                d.state_dim[0] = kv_sd0;
                out_caches->loop2 = rad_decl_kv_group(b, nm.f("kv_loop2_latent"), &d);
                if (!out_caches->loop2) return RAD_E_INVAL;
                RAD_ARCH_TRY(rad_kv_group_replicated(b, out_caches->loop2));
            }
            RAD_ARCH_TRY(rad_bind_layer_kv(b, l, out_caches->loop2));
            /* Declared right after the group: the group's block size is read off this op. */
            if (bf16_kv) {
                op_kv_store2 = rw(b,
                                  RAD_OP(b, "kv_store",
                                         RAD_PARAMS(RAD_RANGE("M", 1, T),
                                                    RAD_INT("head_dim", (kLatent + kRope) / 2),
                                                    RAD_INT("n_head_kv", 1),
                                                    RAD_INT("block_size", kLatentBlock),
                                                    RAD_STR("kv_dtype", "bf16")),
                                         RAD_NOWEIGHTS),
                                  { w.kv_mqa }, {});
            } else {
                op_kv_store2 = rw(b,
                                  RAD_OP(b, "glm_loop_kv_store",
                                         RAD_PARAMS(RAD_RANGE("M", 1, T),
                                                    RAD_INT("latent_dim", kLatent),
                                                    RAD_INT("rope_dim", kRope),
                                                    RAD_INT("block_size", kLatentBlock),
                                                    RAD_STR("kv_fmt", kv_fmt_nm)),
                                         RAD_NOWEIGHTS),
                                  { w.kv_mqa }, {});
            }
            if (!op_kv_store2 || rad_kv_block_size(b, out_caches->loop2) != kLatentBlock)
                return RAD_E_INVAL;
        }

        /* 3. The indexer, full layers only (shared layers store no indexer weights). */
        if (full) {
            RAD_ARCH_TRY(idx_wq_b.declare(
                b, nm, g, nm.f("blk.%d.attn_idx_wq_b", l), kIdxHeads * kIdxDim, kQLora,
                RAD_SHARD_NONE, wg, { nm.ckpt("%s.indexer.wq_b.weight", ckpt_attn) }, w.c_q,
                w.idx_q_raw));
            op_idx_q_rope = rw(b, decl_plain_rope(b, T, kIdxDim, kIdxHeads, "gptj", kRope, 0),
                               { w.idx_q_raw }, { w.idx_q_raw });
            op_idx_qq = rw(b,
                           RAD_OP(b, "dsa_query",
                                  RAD_PARAMS(RAD_RANGE("M", 1, T * kIdxHeads), RAD_INT("n", kIdxDim),
                                             RAD_STR("dtype", "bf16")),
                                  RAD_NOWEIGHTS),
                           { w.idx_q_raw }, { w.idx_qq, w.idx_qs });
            RAD_ARCH_TRY(idx_wk.declare(
                b, nm, bg, nm.f("blk.%d.attn_idx_wk", l), kIdxDim, kEmbd, RAD_SHARD_NONE, wg,
                { nm.ckpt("%s.indexer.wk.weight", ckpt_attn) }, w.in, w.idx_k_raw));
            const char* knw_nm = nm.f("blk.%d.attn_idx_knorm.weight", l);
            const char* knb_nm = nm.f("blk.%d.attn_idx_knorm.bias", l);
            RAD_ARCH_TRY(map_copy(b, knw_nm, nm.ckpt("%s.indexer.k_norm.weight", ckpt_attn)));
            RAD_ARCH_TRY(map_copy(b, knb_nm, nm.ckpt("%s.indexer.k_norm.bias", ckpt_attn)));
            w_knorm_w = decl_w(b, knw_nm, RAD_F32, { kIdxDim }, RAD_ACCESS_PER_TOKEN,
                               RAD_SHARD_NONE, wg);
            w_knorm_b = decl_w(b, knb_nm, RAD_F32, { kIdxDim }, RAD_ACCESS_PER_TOKEN,
                               RAD_SHARD_NONE, wg);
            if (!w_knorm_w || !w_knorm_b) return RAD_E_INVAL;
            op_idx_knorm = rw(b,
                              RAD_OP(b, "layernorm",
                                     RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n", kIdxDim),
                                                RAD_F64("eps", kIdxNormEps),
                                                RAD_STR("dtype", "bf16")),
                                     RAD_WEIGHTS(w_knorm_w, w_knorm_b)),
                              { w.idx_k_raw }, { w.idx_k });
            op_idx_k_rope = rw(b, decl_plain_rope(b, T, kIdxDim, 1, "gptj", kRope, 0),
                               { w.idx_k }, { w.idx_k });
            op_idx_kq = rw(b,
                           RAD_OP(b, "dsa_query",
                                  RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n", kIdxDim),
                                             RAD_STR("dtype", "bf16")),
                                  RAD_NOWEIGHTS),
                           { w.idx_k }, { w.idx_kq, w.idx_ks });
            if (!out_caches->index) {
                RadKVGroupDecl d{};
                d.kind = RAD_KV_FULL;
                d.dtype = RAD_U8;
                d.n_head_kv = 1;
                d.head_dim = kIdxBytes / 2;
                out_caches->index = rad_decl_kv_group(b, nm.f("kv_dsa_index"), &d);
                if (!out_caches->index) return RAD_E_INVAL;
                RAD_ARCH_TRY(rad_kv_group_dense_read(b, out_caches->index));
                RAD_ARCH_TRY(rad_kv_group_replicated(b, out_caches->index));
            }
            RAD_ARCH_TRY(rad_bind_layer_kv(b, l, out_caches->index));
            op_idx_store = rw(b,
                              RAD_OP(b, "dsa_index_store",
                                     RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n", kIdxDim),
                                                RAD_INT("block_size", kKvBlock)),
                                     RAD_NOWEIGHTS),
                              { w.idx_kq, w.idx_ks }, {});
            if (!op_idx_store || rad_kv_block_size(b, out_caches->index) != kKvBlock)
                return RAD_E_INVAL;
            const char* gate_nm = nm.f("blk.%d.attn_idx_weights.weight", l);
            RAD_ARCH_TRY(map_copy(b, gate_nm, nm.ckpt("%s.indexer.weights_proj.weight", ckpt_attn)));
            w_idx_gate = decl_w(b, gate_nm, RAD_BF16, { kIdxHeads, kEmbd }, RAD_ACCESS_PER_TOKEN,
                                RAD_SHARD_NONE, wg);
            if (!w_idx_gate) return RAD_E_INVAL;
            op_idx_gate = rw(b,
                             RAD_OP(b, "gemm_nt_f32",
                                    RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("N", kIdxHeads),
                                               RAD_INT("K", kEmbd), RAD_STR("dtype", "bf16"),
                                               RAD_STR("w_dtype", "bf16")),
                                    RAD_WEIGHTS(w_idx_gate)),
                             { w.in.x }, { w.idx_gate });
            if (multi_chunk(g)) {
                const int64_t p_rows = plane_rows(g);
                op_cu_fill = rw(b,
                                RAD_OP(b, "fill",
                                       RAD_PARAMS(RAD_RANGE("M", 1, 1), RAD_INT("n", 1),
                                                  RAD_STR("dtype", "i32"),
                                                  RAD_F64("value", -(double)p_rows)),
                                       RAD_NOWEIGHTS),
                                {}, { w.cu_step });
                op_cu_add0 = rw(b,
                                RAD_OP(b, "add",
                                       RAD_PARAMS(RAD_RANGE("M", 1, g.max_seqs + 1), RAD_INT("n", 1),
                                                  RAD_STR("dtype", "i32")),
                                       RAD_NOWEIGHTS),
                                { w.cu_step }, { w.cu_part });
                op_cu_add = rw(b,
                               RAD_OP(b, "add",
                                      RAD_PARAMS(RAD_RANGE("M", 1, g.max_seqs + 1), RAD_INT("n", 1),
                                                 RAD_STR("dtype", "i32")),
                                      RAD_NOWEIGHTS),
                               { w.cu_part, w.cu_step }, { w.cu_part });
                if (!op_cu_fill || !op_cu_add0 || !op_cu_add) return RAD_E_INVAL;
            }
            op_score = rw(b,
                          RAD_OP(b, "dsa_token_score",
                                 RAD_PARAMS(RAD_RANGE("M", 1, score_rows), RAD_INT("n", kIdxDim),
                                            RAD_INT("heads", kIdxHeads), RAD_INT("window", kWin),
                                            RAD_INT("block_size", kKvBlock),
                                            RAD_INT("seqs", g.max_seqs),
                                            RAD_STR("dtype", "fp8_e4m3")),
                                 RAD_NOWEIGHTS),
                          { w.idx_qq, w.idx_qs, w.idx_gate }, { w.scores });
            op_select = rw(b,
                           RAD_OP(b, "dsa_token_select",
                                  RAD_PARAMS(RAD_RANGE("M", 1, score_rows), RAD_INT("topk", kTopk),
                                             RAD_INT("window", kWin),
                                             RAD_INT("block_size", kLatentBlock),
                                             RAD_INT("seqs", g.max_seqs)),
                                  RAD_NOWEIGHTS),
                           { w.scores }, { sel.slots, sel.length });
            if (multi_chunk(g)) {
                if (op_score) RAD_ARCH_TRY(rad_op_reads(b, op_score, RAD_BUFS(w.cu_part)));
                if (op_select) RAD_ARCH_TRY(rad_op_reads(b, op_select, RAD_BUFS(w.cu_part)));
            }
            if (!op_idx_q_rope || !op_idx_qq || !op_idx_knorm || !op_idx_k_rope || !op_idx_kq ||
                !op_idx_gate || !op_score || !op_select)
                return RAD_E_INVAL;
        }

        /* 4. Absorbed MLA: absorb (d 192, stride 448, offset 0) -> sparse attention (no sink) ->
         * expand (d 256, offset 192) -> rotated int8 -> o_proj. */
        const char* kvb_nm = nm.f("blk.%d.attn_kv_b.weight", l);
        RAD_ARCH_TRY(map_copy(b, kvb_nm, nm.ckpt("%s.kv_b_proj.weight", ckpt_attn)));
        w_kv_b = decl_w(b, kvb_nm, RAD_BF16, { kHeads * kKvBStride, kLatent }, RAD_ACCESS_PER_TOKEN,
                        RAD_SHARD_NONE, wg);
        if (!w_kv_b) return RAD_E_INVAL;
        op_absorb = rw(b,
                       RAD_OP(b, "mla_project",
                              RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("heads", kHeads),
                                         RAD_INT("head_dim", kNope), RAD_INT("latent_dim", kLatent),
                                         RAD_STR("mode", "absorb"), RAD_STR("dtype", "bf16"),
                                         RAD_INT("w_stride", kKvBStride), RAD_INT("w_offset", 0)),
                              RAD_WEIGHTS(w_kv_b)),
                       { w.q_b }, { w.q_abs });
        if (op_absorb) {
            /* Keep the indexer's planes live across the chunked score/select loop. */
            RAD_ARCH_TRY(rad_op_reads(b, op_absorb, RAD_BUFS(w.idx_qq, w.idx_qs, w.idx_gate)));
            if (multi_chunk(g)) RAD_ARCH_TRY(rad_op_reads(b, op_absorb, RAD_BUFS(w.cu_step, w.cu_part)));
        }
        if (bf16_kv) {
            op_attn = rw(b,
                         RAD_OP(b, "mla_attn_sparse",
                                RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("heads", kHeads),
                                           RAD_INT("latent_dim", kLatent), RAD_INT("rope_dim", kRope),
                                           RAD_INT("block_size", kLatentBlock),
                                           RAD_F64("scale", 1.0 / 16.0), RAD_STR("dtype", "bf16"),
                                           RAD_STR("kv_dtype", "bf16")),
                                RAD_NOWEIGHTS),
                         { w.q_abs, w.q_b, sel.slots, sel.length }, { w.lat_out });
        } else {
            op_attn = rw(b,
                         RAD_OP(b, "glm_loop_mla_attn1",
                                RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("heads", kHeads),
                                           RAD_INT("latent_dim", kLatent), RAD_INT("rope_dim", kRope),
                                           RAD_INT("block_size", kLatentBlock),
                                           RAD_F64("scale", 1.0 / 16.0), RAD_STR("dtype", "bf16"),
                                           RAD_STR("kv_fmt", kv_fmt_nm)),
                                RAD_NOWEIGHTS),
                         { w.q_abs, w.q_b, sel.slots, sel.length }, { w.lat_out });
        }
        if (loop) {
            /* Second pass's window selection and two-bank attention, declared beside op_attn so
             * liveness matches both passes. */
            op_ninf = rw(b,
                         RAD_OP(b, "fill",
                                RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n", 1),
                                           RAD_STR("dtype", "f32"), RAD_F64("value", -INFINITY)),
                                RAD_NOWEIGHTS),
                         {}, { w.ninf });
            op_select2 = rw(b,
                            RAD_OP(b, "dsa_token_select",
                                   RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("topk", 1),
                                              RAD_INT("window", kLoopWin),
                                              RAD_INT("block_size", kLatentBlock),
                                              RAD_INT("seqs", g.max_seqs)),
                                   RAD_NOWEIGHTS),
                            { w.ninf }, { w.slots_b, w.len_b });
            op_attn2 = rw(b,
                          RAD_OP(b, "glm_loop_mla_attn2",
                                 RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("heads", kHeads),
                                            RAD_INT("latent_dim", kLatent),
                                            RAD_INT("rope_dim", kRope),
                                            RAD_INT("block_size", kLatentBlock),
                                            RAD_F64("scale", 1.0 / 16.0), RAD_STR("dtype", "bf16"),
                                            RAD_STR("kv_fmt", kv_fmt_nm),
                                            RAD_INT("block_size_b", kLatentBlock)),
                                 RAD_NOWEIGHTS),
                          { w.q_abs, w.q_b, sel.slots, sel.length, w.slots_b, w.len_b },
                          { w.lat_out });
            if (!op_ninf || !op_select2 || !op_attn2) return RAD_E_INVAL;
        }
        op_expand = rw(b,
                       RAD_OP(b, "mla_project",
                              RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("heads", kHeads),
                                         RAD_INT("head_dim", kVHead), RAD_INT("latent_dim", kLatent),
                                         RAD_STR("mode", "expand"), RAD_STR("dtype", "bf16"),
                                         RAD_INT("w_stride", kKvBStride),
                                         RAD_INT("w_offset", kNope)),
                              RAD_WEIGHTS(w_kv_b)),
                       { w.lat_out }, { w.attn.x });
        if (!op_absorb || !op_attn || !op_expand) return RAD_E_INVAL;
        RAD_ARCH_TRY(attn_quant.declare(b, g, w.attn, kHeads * kVHead));
        RAD_ARCH_TRY(o_proj.declare(b, nm, g, nm.f("blk.%d.attn_output", l), kEmbd, kHeads * kVHead,
                                    RAD_SHARD_NONE, wg, { nm.ckpt("%s.o_proj.weight", ckpt_attn) },
                                    w.attn, w.out));

        /* Keep the pre-attention planes apart from what the attention writes. */
        {
            const rad_buf pre_keep[] = { w.q_a_raw, w.kv_lat_raw, w.kv_mqa, w.idx_q_raw,
                                         w.idx_k_raw, w.idx_k, w.idx_kq, w.idx_ks };
            RAD_ARCH_TRY(rad_op_reads(b, op_absorb, pre_keep, 8));
        }
        if (o_proj.op) {
            rad_buf post_keep[6];
            int n_post = 0;
            if (w.c_q.x) post_keep[n_post++] = w.c_q.x;
            if (w.c_q.cq()) post_keep[n_post++] = w.c_q.cq();
            if (w.c_q.cs()) post_keep[n_post++] = w.c_q.cs();
            if (w.lat_out) post_keep[n_post++] = w.lat_out;
            if (n_post > 0) RAD_ARCH_TRY(rad_op_reads(b, o_proj.op, post_keep, n_post));
        }
        caches = *out_caches;
        return RAD_OK;
    }

    /* ------------------------------------------------------------------ step */
    bool kv_ok(RadCtx* ctx, const RadBatch* batch, const RadKVGroupBatch* lb,
               const RadKVGroupBatch* ib, bool need_idx) const {
        if (!lb || !lb->slot_mapping || !lb->block_table || lb->block_table_pitch < 1 ||
            !batch->positions || !batch->cu_seqlens ||
            (need_idx && (!ib || !ib->slot_mapping || !ib->block_table || ib->block_table_pitch < 1))) {
            rad_step_fail(ctx, "glmloop_dsa: missing latent/index KV batch or sequence bounds");
            return false;
        }
        if (lb->stream || (need_idx && ib && ib->stream)) {
            rad_step_fail(ctx, "glmloop_dsa: KV streaming (--kv-resident) is not implemented for "
                               "GLM-5.4; serve with the whole cache resident");
            return false;
        }
        return true;
    }

    /* Query and latent row: q_a .. rope into q_b, kv_a .. rope into kv_mqa. Shared by both passes. */
    void project(RadCtx* ctx, const RadBatch* batch, int64_t T) const {
        q_a.step(ctx, w.in, w.q_a_raw, T);
        qa_nq.step(ctx, T, w_qa_norm, w.q_a_raw, w.c_q);
        q_b.step(ctx, w.c_q, w.q_b, T);
        RAD_ISSUE_N(ctx, op_q_rope, T, brows(w.q_b, T), rope_pos1(batch, T));
        kv_a_lat.step(ctx, w.in, w.kv_lat_raw, T);
        RAD_ISSUE_N(ctx, kv_a_rope.op, T, brows(w.in.x, T), RAD_W(kv_a_rope.w),
                    bcol(w.kv_mqa, kLatent, kRope, T));
        RAD_ISSUE_N(ctx, op_kva_norm, T, brows(w.kv_lat_raw, T), RAD_W(w_kva_norm),
                    bcol(w.kv_mqa, 0, kLatent, T));
        RAD_ISSUE_N(ctx, op_k_rope, T, bcol(w.kv_mqa, kLatent, kRope, T), rope_pos1(batch, T));
    }

    void finish(RadCtx* ctx, int64_t T) const {
        RAD_ISSUE_N(ctx, op_expand, T, brows(w.lat_out, T), RAD_W(w_kv_b), brows(w.attn.x, T));
        attn_quant.step(ctx, T);
        o_proj.step(ctx, w.attn, w.out, T);
    }

    void indexer(RadCtx* ctx, const RadBatch* batch, const RadKVGroupBatch* lb,
                 const RadKVGroupBatch* ib, int64_t T, int64_t S) const {
        idx_wk.step(ctx, w.in, w.idx_k_raw, T);
        RAD_ISSUE_N(ctx, op_idx_knorm, T, brows(w.idx_k_raw, T), RAD_W(w_knorm_w), RAD_W(w_knorm_b),
                    brows(w.idx_k, T));
        RAD_ISSUE_N(ctx, op_idx_k_rope, T, brows(w.idx_k, T), rope_pos1(batch, T));
        RAD_ISSUE_N(ctx, op_idx_kq, T, brows(w.idx_k, T), brows(w.idx_kq, T), brows(w.idx_ks, T));
        RAD_ISSUE_N(ctx, op_idx_store, T, brows(w.idx_kq, T), brows(w.idx_ks, T),
                    praw(ib->slot_mapping, RAD_I32, T), kv_cache(caches.index, layer));

        const int64_t live_cols = std::min<int64_t>(score_cols, ib->block_table_pitch * kKvBlock);
        const bool takes_all = ((int64_t)batch->max_ctx_len + T) <= kMaxSel;
        auto chunks = [&](bool score) {
            if (S > 1) RAD_ISSUE_N(ctx, op_cu_fill, 1, brows(w.cu_step, 1));
            for (int64_t r0 = 0; r0 < T; r0 += score_rows) {
                const int64_t rn = std::min(score_rows, T - r0);
                if (S > 1 && r0 > 0) {
                    const bool first_shift = (r0 == score_rows);
                    const RadOperand cu_src = first_shift ? praw(batch->cu_seqlens, RAD_I32, S + 1)
                                                          : brows(w.cu_part, S + 1);
                    RAD_ISSUE_N(ctx, first_shift ? op_cu_add0 : op_cu_add, S + 1, cu_src,
                                brows(w.cu_step, 1), brows(w.cu_part, S + 1));
                }
                const RadOperand cu_opd = (S > 1 && r0 > 0) ? brows(w.cu_part, S + 1)
                                                            : praw(batch->cu_seqlens, RAD_I32, S + 1);
                if (score)
                    RAD_ISSUE_N(ctx, op_score, rn,
                                brow_slice(w.idx_qq, r0 * kIdxHeads, rn * kIdxHeads, kIdxDim),
                                brow_slice(w.idx_qs, r0 * kIdxHeads, rn * kIdxHeads, 1),
                                brow_slice(w.idx_gate, r0, rn, kIdxHeads),
                                kv_cache(caches.index, layer),
                                praw2(ib->block_table, RAD_I32, S, ib->block_table_pitch),
                                praw(batch->positions + r0, RAD_I32, rn), cu_opd,
                                bcol_at(w.scores, 0, score_cols, 0, live_cols, rn), RAD_NONE);
                RAD_ISSUE_N(ctx, op_select, rn,
                            score ? bcol_at(w.scores, 0, score_cols, 0, live_cols, rn) : RAD_NONE,
                            praw2(lb->block_table, RAD_I32, S, lb->block_table_pitch),
                            praw(batch->positions + r0, RAD_I32, rn), cu_opd,
                            brow_slice(sel.slots, r0, rn, kMaxSel),
                            brow_slice(sel.length, r0, rn, 1));
            }
        };
        if (takes_all) {
            /* Every row's history fits inside topk: the selection takes all of it and never reads
             * scores, so the query side, the gate and the scores are skipped. */
            if (T <= score_rows)
                RAD_ISSUE_N(ctx, op_select, T, RAD_NONE,
                            praw2(lb->block_table, RAD_I32, S, lb->block_table_pitch),
                            praw(batch->positions, RAD_I32, T),
                            praw(batch->cu_seqlens, RAD_I32, S + 1), brows(sel.slots, T),
                            brows(sel.length, T));
            else
                chunks(false);
            return;
        }
        idx_wq_b.step(ctx, w.c_q, w.idx_q_raw, T);
        RAD_ISSUE_N(ctx, op_idx_q_rope, T, brows(w.idx_q_raw, T), rope_pos1(batch, T));
        RAD_ISSUE_N(ctx, op_idx_qq, T * kIdxHeads, brows(w.idx_q_raw, T),
                    brows(w.idx_qq, T * kIdxHeads), brows(w.idx_qs, T * kIdxHeads));
        RAD_ISSUE_N(ctx, op_idx_gate, T, brows(w.in.x, T), RAD_W(w_idx_gate), brows(w.idx_gate, T));
        if (T <= score_rows) {
            RAD_ISSUE_N(ctx, op_score, T, brows(w.idx_qq, T * kIdxHeads),
                        brows(w.idx_qs, T * kIdxHeads), brows(w.idx_gate, T),
                        kv_cache(caches.index, layer),
                        praw2(ib->block_table, RAD_I32, S, ib->block_table_pitch),
                        praw(batch->positions, RAD_I32, T), praw(batch->cu_seqlens, RAD_I32, S + 1),
                        bcol_at(w.scores, 0, score_cols, 0, live_cols, T), RAD_NONE);
            RAD_ISSUE_N(ctx, op_select, T, bcol_at(w.scores, 0, score_cols, 0, live_cols, T),
                        praw2(lb->block_table, RAD_I32, S, lb->block_table_pitch),
                        praw(batch->positions, RAD_I32, T), praw(batch->cu_seqlens, RAD_I32, S + 1),
                        brows(sel.slots, T), brows(sel.length, T));
        } else {
            chunks(true);
        }
    }

    /* The first pass. */
    void step(RadCtx* ctx, const RadBatch* batch) const {
        if (!ctx || !batch || batch->n_tok < 1) return;
        const int64_t T = batch->n_tok, S = batch->n_seq;
        const auto* lb = kv_batch(batch, caches.latent);
        const auto* ib = full ? kv_batch(batch, caches.index) : nullptr;
        if (!kv_ok(ctx, batch, lb, ib, full)) return;
        if (full && T > score_rows && S > 1 &&
            (!op_cu_fill || !op_cu_add0 || !op_cu_add || S > g.max_seqs)) {
            rad_step_fail(ctx, "glmloop_dsa: multi-sequence chunking exceeds declared max_seqs");
            return;
        }
        project(ctx, batch, T);
        if (kv_fmt == GLMLOOP_KV_BF16) {
            RAD_ISSUE_N(ctx, op_kv_store, T, bcol(w.kv_mqa, 0, (kLatent + kRope) / 2, T),
                        bcol(w.kv_mqa, (kLatent + kRope) / 2, (kLatent + kRope) / 2, T),
                        praw(lb->slot_mapping, RAD_I32, T), kv_cache(caches.latent, layer));
        } else {
            RAD_ISSUE_N(ctx, op_kv_store, T, brows(w.kv_mqa, T),
                        praw(lb->slot_mapping, RAD_I32, T), kv_cache(caches.latent, layer));
        }
        if (full) indexer(ctx, batch, lb, ib, T, S);
        RAD_ISSUE_N(ctx, op_absorb, T, bcol(w.q_b, 0, kNope, T), RAD_W(w_kv_b), brows(w.q_abs, T));
        if (kv_fmt == GLMLOOP_KV_BF16) {
            RAD_ISSUE_N(ctx, op_attn, T, brows(w.q_abs, T), bcol(w.q_b, kNope, kRope, T),
                        kv_cache(caches.latent, layer), brows(sel.slots, T), brows(sel.length, T),
                        RAD_NONE, brows(w.lat_out, T));
        } else {
            RAD_ISSUE_N(ctx, op_attn, T, brows(w.q_abs, T), bcol(w.q_b, kNope, kRope, T),
                        kv_cache(caches.latent, layer), brows(sel.slots, T), brows(sel.length, T),
                        brows(w.lat_out, T));
        }
        finish(ctx, T);
    }

    /* The loop's second pass of this layer (same weights): store into loop2, select its window,
     * attend over both banks. */
    void step2(RadCtx* ctx, const RadBatch* batch) const {
        if (!ctx || !batch || batch->n_tok < 1) return;
        if (!loop) {
            rad_step_fail(ctx, "glmloop_dsa: second pass issued on a layer outside the loop");
            return;
        }
        const int64_t T = batch->n_tok, S = batch->n_seq;
        const auto* lb = kv_batch(batch, caches.latent);
        const auto* l2 = kv_batch(batch, caches.loop2);
        if (!kv_ok(ctx, batch, lb, nullptr, false)) return;
        if (!l2 || !l2->slot_mapping || !l2->block_table || l2->block_table_pitch < 1 || l2->stream) {
            rad_step_fail(ctx, "glmloop_dsa: missing (or streamed) loop2 KV batch");
            return;
        }
        project(ctx, batch, T);
        if (kv_fmt == GLMLOOP_KV_BF16) {
            RAD_ISSUE_N(ctx, op_kv_store2, T, bcol(w.kv_mqa, 0, (kLatent + kRope) / 2, T),
                        bcol(w.kv_mqa, (kLatent + kRope) / 2, (kLatent + kRope) / 2, T),
                        praw(l2->slot_mapping, RAD_I32, T), kv_cache(caches.loop2, layer));
        } else {
            RAD_ISSUE_N(ctx, op_kv_store2, T, brows(w.kv_mqa, T),
                        praw(l2->slot_mapping, RAD_I32, T), kv_cache(caches.loop2, layer));
        }
        RAD_ISSUE_N(ctx, op_ninf, T, brows(w.ninf, T));
        RAD_ISSUE_N(ctx, op_select2, T, brows(w.ninf, T),
                    praw2(l2->block_table, RAD_I32, S, l2->block_table_pitch),
                    praw(batch->positions, RAD_I32, T), praw(batch->cu_seqlens, RAD_I32, S + 1),
                    brows(w.slots_b, T), brows(w.len_b, T));
        RAD_ISSUE_N(ctx, op_absorb, T, bcol(w.q_b, 0, kNope, T), RAD_W(w_kv_b), brows(w.q_abs, T));
        RAD_ISSUE_N(ctx, op_attn2, T, brows(w.q_abs, T), bcol(w.q_b, kNope, kRope, T),
                    kv_cache(caches.latent, layer), brows(sel.slots, T), brows(sel.length, T),
                    kv_cache(caches.loop2, layer), brows(w.slots_b, T), brows(w.len_b, T),
                    brows(w.lat_out, T));
        finish(ctx, T);
    }
};

}  /* namespace arch */
}  /* namespace rad */

#endif /* RAD_BLOCK_GLMLOOP_DSA_H */
