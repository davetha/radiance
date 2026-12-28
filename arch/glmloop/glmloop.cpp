/* arch/glmloop/glmloop.cpp -- GLM-5.4 (model_type: glm_loop) text architecture plugin.
 * Supports full 78-layer / 106-visit IQ8R+IQR models and cut-down BF16 verification checkpoints. */
#include "rad_block_glmloop_dsa.h"
#include <arch/rad_block_mlp_q.h>
#include <arch/rad_block_moe_q.h>
#include <arch/rad_block_dflash2.h>
#include <rad_expert_split.h>

#include <cfloat>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

namespace glmloop {
using namespace rad::arch;

constexpr int64_t kEmbd = 6144, kVocab = 154880, kTopK = 8;
constexpr int64_t kExpertFF = 2048, kDenseFF = 12288;

inline bool default_is_full(int l) { return l < 3 || (l - 2) % 4 == 0; }

struct Layer {
    NormQuant  norm{};
    rad_weight gain = 0;
    GlmLoopDsa dsa{};
    rad_op     attn_add = 0;
    MlpQ       dense{};
    MoeQ       moe{};
};

struct Model {
    Names nm{};
    Geom  g{};
    int   kv_fmt = GLMLOOP_KV_BF16;
    /* Dynamic model schedule (defaults to GLM-5.4: 78 layers, 3 dense, 256 experts, loop 26..54) */
    int64_t n_layers = 78;
    int64_t n_dense = 3;
    int64_t n_experts = 256;
    int loop_start = 26;
    int loop_end = 54;
    int loop_width = 28;
    int n_visits = 106;
    int n_loop_full = 7;
    std::vector<uint8_t> full_idx;      /* [n_layers] 1 = full indexer, 0 = shared */
    std::vector<int>     loop_sel_map;  /* [loop_width] index into loop_sel */

    bool  whole_experts = false;
    int64_t ne_rank = 0, ne_base = 0;
    bool  trunk_rot = false, norm_fed = false;
    int64_t trunk_g8 = RAD_I8_GROUP_WIDE;
    std::vector<Layer> layers;
    std::vector<MoeQ::Src> moe_src;
    GlmLoopDsa::Caches caches{};
    GlmLoopDsa::Wire aw{};
    std::vector<GlmLoopDsa::Sel> loop_sel;
    MlpQ::Wire dw{};
    MoeQ::Wire mw{};
    ActQ act{};
    rad_buf x = 0, delta = 0, x_in = 0, beta = 0, final_hidden = 0, logit_input = 0, logits = 0;
    rad_weight token = 0, head = 0, final_gain = 0;
    rad_weight gate_w[2] = {}, gate_b[2] = {};
    rad_op embed = 0, embed_ar = 0, norm = 0, gather = 0, head_op = 0;
    rad_op op_copy[2] = {}, op_gate[2] = {}, op_blend[2] = {};
    /* DFlash2 */
    bool have_df = false;
    int  n_taps = 0;
    int  tap_visit[8] = {};
    rad_buf tap_src = 0;
    rad_op  op_tap = 0;
    rad_kvgroup kv_draft = 0;
    Dflash2 df{};
    Dflash2::Wire dfw{};

    int visit_layer(int v) const { return v < loop_end ? v : v - loop_width; }
    bool visit_second(int v) const { return v >= loop_end && v < loop_end + loop_width; }
};
static std::unique_ptr<Model> models[MAX_SLOTS];
static thread_local std::unique_ptr<Model> probe_model;

static int64_t cfg(const RadModelMeta* m, const char* key, int64_t fallback) {
    char nested[160];
    std::snprintf(nested, sizeof nested, "text_config.%s", key);
    return rad_meta_geti(m, nested, rad_meta_geti(m, key, fallback));
}
static double cfgf(const RadModelMeta* m, const char* key, double fallback) {
    char nested[160];
    std::snprintf(nested, sizeof nested, "text_config.%s", key);
    const char* s = rad_meta_gets(m, nested, nullptr);
    if (!s) s = rad_meta_gets(m, key, nullptr);
    return s ? std::strtod(s, nullptr) : fallback;
}

/* ------------------------------------------------------------------ metadata contract */
static int check_and_load_meta(const RadModelMeta* meta, Model& m) {
    const struct {
        const char* what;
        int64_t got, want;
    } shape[] = {
        { "hidden_size", meta->n_embd, kEmbd },
        { "vocab_size", meta->n_vocab, kVocab },
        { "num_experts_per_tok", cfg(meta, "num_experts_per_tok", 0), kTopK },
        { "n_shared_experts", cfg(meta, "n_shared_experts", 0), 1 },
        { "moe_intermediate_size", cfg(meta, "moe_intermediate_size", 0), kExpertFF },
        { "intermediate_size", cfg(meta, "intermediate_size", 0), kDenseFF },
        { "n_group", cfg(meta, "n_group", 1), 1 },
        { "topk_group", cfg(meta, "topk_group", 1), 1 },
        { "num_attention_heads", cfg(meta, "num_attention_heads", 0), 64 },
        { "q_lora_rank", cfg(meta, "q_lora_rank", 0), 2048 },
        { "kv_lora_rank", cfg(meta, "kv_lora_rank", 0), 512 },
        { "qk_nope_head_dim", cfg(meta, "qk_nope_head_dim", 0), 192 },
        { "qk_rope_head_dim", cfg(meta, "qk_rope_head_dim", 0), 64 },
        { "v_head_dim", cfg(meta, "v_head_dim", 0), 256 },
        { "index_topk", cfg(meta, "index_topk", 0), 2048 },
        { "index_n_heads", cfg(meta, "index_n_heads", 0), 32 },
        { "index_head_dim", cfg(meta, "index_head_dim", 0), 128 },
        { "loop_cycles", cfg(meta, "loop_cycles", 0), 2 },
        { "loop_swa_window", cfg(meta, "loop_swa_window", 0), GlmLoopDsa::kLoopWin },
    };
    for (const auto& s : shape)
        if (s.got != s.want) {
            fprintf(stderr, "radiance: glmloop: the checkpoint's %s is %lld; this plugin serves the "
                            "GLM-5.4 inner geometry, where it is %lld\n",
                    s.what, (long long)s.got, (long long)s.want);
            return RAD_E_UNSUPPORTED;
        }

    m.n_layers = meta->n_layers;
    m.n_dense = cfg(meta, "first_k_dense_replace", 3);
    m.n_experts = cfg(meta, "n_routed_experts", 256);
    const int64_t prelude = cfg(meta, "loop_prelude_layers", 26);
    const int64_t lwidth = cfg(meta, "loop_layers", 28);
    const int64_t coda = cfg(meta, "loop_coda_layers", m.n_layers - prelude - lwidth);
    if (m.n_layers < 3 || m.n_dense < 1 || m.n_dense >= m.n_layers ||
        m.n_experts < kTopK || m.n_experts > 512 ||
        prelude < 1 || lwidth < 1 || coda < 1 || prelude + lwidth + coda != m.n_layers) {
        fprintf(stderr, "radiance: glmloop: invalid layer/loop/expert counts (layers=%lld dense=%lld "
                        "experts=%lld prelude=%lld loop=%lld coda=%lld)\n",
                (long long)m.n_layers, (long long)m.n_dense, (long long)m.n_experts,
                (long long)prelude, (long long)lwidth, (long long)coda);
        return RAD_E_UNSUPPORTED;
    }
    m.loop_start = (int)prelude;
    m.loop_width = (int)lwidth;
    m.loop_end = m.loop_start + m.loop_width;
    m.n_visits = (int)m.n_layers + m.loop_width;

    const double rs = cfgf(meta, "routed_scaling_factor", 0.0);
    if (rs != 2.5) {
        fprintf(stderr, "radiance: glmloop: routed_scaling_factor %g; this plugin serves 2.5\n", rs);
        return RAD_E_UNSUPPORTED;
    }
    double theta = cfgf(meta, "rope_parameters.rope_theta", 0.0);
    if (theta == 0.0) theta = cfgf(meta, "rope_theta", 0.0);
    if (theta != 0.0 && theta != GlmLoopDsa::kTheta) {
        fprintf(stderr, "radiance: glmloop: rope_theta %g; this plugin serves %g\n", theta,
                GlmLoopDsa::kTheta);
        return RAD_E_UNSUPPORTED;
    }

    m.full_idx.assign((size_t)m.n_layers, 0);
    const char* it = rad_meta_gets(meta, "text_config.indexer_types", nullptr);
    if (!it) it = rad_meta_gets(meta, "indexer_types", nullptr);
    if (it) {
        int l = 0;
        for (const char* p = it; *p;) {
            const char* f = std::strstr(p, "full");
            const char* s = std::strstr(p, "shared");
            if (!f && !s) break;
            const bool is_f = f && (!s || f < s);
            if (l < (int)m.n_layers) m.full_idx[(size_t)l] = is_f ? 1 : 0;
            ++l;
            p = (is_f ? f + 4 : s + 6);
        }
        if (l != (int)m.n_layers) {
            fprintf(stderr, "radiance: glmloop: indexer_types has %d entries; expected %lld\n",
                    l, (long long)m.n_layers);
            return RAD_E_UNSUPPORTED;
        }
    } else if (m.n_layers == 78) {
        fprintf(stderr, "radiance: glmloop: warning: the metadata carries no indexer_types; "
                        "assuming the GLM-5.4 pattern\n");
        for (int l = 0; l < 78; ++l) m.full_idx[(size_t)l] = default_is_full(l) ? 1 : 0;
    } else {
        fprintf(stderr, "radiance: glmloop: missing indexer_types for non-78-layer checkpoint\n");
        return RAD_E_UNSUPPORTED;
    }
    if (!m.full_idx[0] || !m.full_idx[(size_t)m.loop_start]) {
        fprintf(stderr, "radiance: glmloop: layer 0 and loop_start (%d) must have full indexers\n",
                m.loop_start);
        return RAD_E_UNSUPPORTED;
    }
    /* Map each loop layer to its persistent selection slot (shared reuses previous full). */
    m.loop_sel_map.assign((size_t)m.loop_width, -1);
    m.n_loop_full = 0;
    for (int i = 0; i < m.loop_width; ++i) {
        if (m.full_idx[(size_t)(m.loop_start + i)]) {
            m.loop_sel_map[(size_t)i] = m.n_loop_full++;
        } else {
            m.loop_sel_map[(size_t)i] = m.n_loop_full - 1;
        }
    }

    const char* tie = rad_meta_gets(meta, "tie_word_embeddings", nullptr);
    if (tie && (!std::strcmp(tie, "true") || !std::strcmp(tie, "1"))) {
        fprintf(stderr, "radiance: glmloop: tie_word_embeddings is true; GLM-5.4's head is untied\n");
        return RAD_E_UNSUPPORTED;
    }
    return RAD_OK;
}

static int geometry(Geom& g, const Model& m, const RadModelMeta* meta, const RadBuildCtx* ctx,
                    int world) {
    g.n_layer = m.n_layers;
    g.n_embd = kEmbd;
    g.head_dim = 256;
    g.n_head_all = g.n_head = 64;
    g.n_head_kv_all = g.n_head_kv = 1;
    g.n_ff_all = kDenseFF;
    g.n_ff = kDenseFF / world;
    g.n_vocab_all = kVocab;
    g.n_vocab = shard_extent(kVocab, world, ctx->rank);
    g.vocab_off = shard_begin(kVocab, world, ctx->rank);
    g.rank = ctx->rank;
    g.world = world;
    g.attn_world = world;
    g.attn_rank = ctx->rank;
    g.max_tok = ctx->max_tok;
    g.max_ctx = ctx->max_ctx;
    g.max_seqs = ctx->max_seqs;
    g.max_spec = ctx->max_spec;
    g.kv_resident = ctx->kv_resident_blocks;
    g.kv_host_tokens = ctx->kv_host_tokens;
    g.kv_stream_layers = 0;
    g.max_logit_rows = std::min<int64_t>(g.max_tok, g.max_seqs * (g.max_spec + 1));
    if (ctx->max_out_rows > g.max_logit_rows) g.max_logit_rows = ctx->max_out_rows;
    g.eps = meta->rms_eps;
    g.kv_dtype = glmloop_kv_fmt_name(m.kv_fmt);
    g.wire_exact = !ctx->tp_wire_lossy;
    g.wire_min_bytes = ctx->tp_wire_min_bytes;
    g.i8_group = RAD_I8_GROUP_WIDE;
    return g.max_tok < 1 || g.max_ctx < 1 || g.max_seqs < 1 || g.eps <= 0 ? RAD_E_INVAL : RAD_OK;
}

static rad_op reduce(RadBuilder* b, const Geom& g, rad_buf x, bool exact) {
    if (g.world == 1) return 0;
    return rw(b,
              RAD_OP(b, "all_reduce",
                     RAD_PARAMS(RAD_INT("world_size", g.world),
                                RAD_RANGE("numel", kEmbd, g.max_tok * kEmbd),
                                RAD_STR("dtype", "bf16"), RAD_INT("exact", exact ? 1 : g.wire_exact),
                                RAD_INT("min_bytes", g.wire_min_bytes)),
                     RAD_NOWEIGHTS),
              { x }, { x });
}

/* A code pair for the IQ8R trunk: rotated int8 at `group`, written by its producer. */
static int quant_pair(RadBuilder* b, Model& m, ActQ& a, const char* name, int64_t n,
                      int64_t rows = 0, int64_t group = 0) {
    if (m.g.w_bf16) return RAD_OK;
    const int64_t g8 = group > 0 ? group : m.trunk_g8;
    if (n % g8) {
        fprintf(stderr, "radiance: glmloop: the IQ8R trunk keeps one scale a %lld of K, which does "
                        "not divide this rank's %lld-wide '%s'\n", (long long)g8, (long long)n, name);
        return RAD_E_UNSUPPORTED;
    }
    RAD_ARCH_TRY(a.declare_qs(b, m.nm, m.g, name, n, rows, true, false, g8));
    a.q8_fed = a.q8_rot = true;
    return RAD_OK;
}

/* ------------------------------------------------------------------ the routed layers' sources */
static MoeQ::Src moe_source(const Model& m, Names& nm, int l) {
    const auto& g = m.g;
    const char* pre = nm.ckpt("model.language_model.layers.%d", l);
    MoeQ::Src s;
    s.norm = nm.ckpt("%s.post_attention_layernorm.weight", pre);
    s.router = nm.ckpt("%s.mlp.gate.weight", pre);
    s.router_bias = nm.ckpt("%s.mlp.gate.e_score_correction_bias", pre);
    s.experts = nm.ckpt("%s.mlp.experts", pre);
    s.shared = nm.ckpt("%s.mlp.shared_experts", pre);
    s.cfg.n_expert_all = m.n_experts;
    s.cfg.top_k = kTopK;
    const int r = g.rank < g.world ? g.rank : 0;
    s.cfg.n_ff_shared = kExpertFF / g.world;
    if (g.world > 1) {
        s.cfg.shared_lo = r * (kExpertFF / g.world);
        s.cfg.shared_hi = (r + 1) * (kExpertFF / g.world);
    }
    if (m.whole_experts) {
        s.cfg.n_expert = m.ne_rank;
        s.cfg.expert_base = m.ne_base;
        s.cfg.probed_expert = s.cfg.expert_base;
        s.cfg.n_ff_exp = kExpertFF;
    } else {
        s.cfg.n_expert = m.n_experts;
        s.cfg.n_ff_exp = kExpertFF / g.world;
        for (int q = 0; q < 2; ++q) {
            s.cfg.ff_lo[q] = r * (kExpertFF / g.world);
            s.cfg.ff_hi[q] = (r + 1) * (kExpertFF / g.world);
        }
    }
    s.cfg.rows = std::min<int64_t>(g.max_tok, 1024);
    s.cfg.norm_topk = 1;
    s.cfg.sigmoid_router = 1;
    s.cfg.route_scale = 2.5;
    s.cfg.swiglu_limit = 0;
    s.cfg.shared_ungated = 1;
    s.cfg.router_fuse = 1;
    return s;
}

/* ------------------------------------------------------------------ buffers */
static int buffers(RadBuilder* b, Model& m) {
    auto& g = m.g;
    auto& nm = m.nm;
    const int64_t T = g.max_tok;
    m.x = decl_b(b, nm.f("hidden"), RAD_BF16, { T, kEmbd });
    m.delta = decl_b(b, nm.f("attn_delta"), RAD_BF16, { T, kEmbd });
    m.x_in = decl_b(b, nm.f("loop.x_in"), RAD_BF16, { T, kEmbd }, RAD_BUF_PERSIST);
    m.beta = decl_b(b, nm.f("loop.beta"), RAD_F32, { T, 1 }, RAD_BUF_PERSIST);
    m.act.x = decl_b(b, nm.f("normalized"), RAD_BF16, { T, kEmbd });
    if (!g.w_bf16) {
        RAD_ARCH_TRY(m.act.declare_qs(b, nm, g, "normalized", kEmbd, 0, true, !m.norm_fed,
                                      m.trunk_g8));
        m.act.q8_fed = m.act.q8_rot = m.norm_fed;
    }
    m.final_hidden = decl_b(b, nm.f("final_hidden"), RAD_BF16, { T, kEmbd }, RAD_BUF_PERSIST);
    m.logit_input = decl_b(b, nm.f("logit_input"), RAD_BF16, { g.max_logit_rows, kEmbd });
    m.logits = decl_b(b, nm.f("logits"), RAD_F32, { g.max_logit_rows, g.n_vocab });
    RAD_ARCH_TRY(rad_declare_logits(b, m.logits));
    if (!m.x || !m.delta || !m.x_in || !m.beta || !m.act.x || !m.final_hidden || !m.logit_input ||
        !m.logits)
        return RAD_E_INVAL;

    /* attention */
    m.aw.in = m.act;
    m.aw.out = m.delta;
    RAD_ARCH_TRY(GlmLoopDsa::declare_wire(b, nm, g, &m.aw, true));
    m.loop_sel.assign((size_t)m.n_loop_full, GlmLoopDsa::Sel{});
    for (int k = 0; k < m.n_loop_full; ++k) {
        m.loop_sel[(size_t)k].slots = decl_b(b, nm.f("loop.sel%d", k), RAD_I32,
                                             { T, GlmLoopDsa::kMaxSel }, RAD_BUF_PERSIST);
        m.loop_sel[(size_t)k].length = decl_b(b, nm.f("loop.len%d", k), RAD_I32, { T },
                                              RAD_BUF_PERSIST);
        if (!m.loop_sel[(size_t)k].slots || !m.loop_sel[(size_t)k].length) return RAD_E_INVAL;
    }

    /* the dense feed-forward */
    auto& dw = m.dw;
    dw.x = m.x;
    dw.h = m.act;
    dw.gate_up = decl_b(b, nm.f("dense_gate_up"), RAD_BF16, { T, 2 * g.n_ff });
    dw.ffn.x = decl_b(b, nm.f("dense_ff"), RAD_BF16, { T, g.n_ff });
    RAD_ARCH_TRY(quant_pair(b, m, dw.ffn, "dense_ff", g.n_ff));

    /* the MoE */
    const int64_t F = kExpertFF / g.world;
    const int64_t FE = m.whole_experts ? kExpertFF : F;
    const int64_t R = std::min<int64_t>(T, 1024);
    const int64_t NE = m.whole_experts ? m.ne_rank : m.n_experts;
    auto& mw = m.mw;
    mw.x = m.x;
    mw.h = m.act;
    mw.logits = decl_b(b, nm.f("router_logits"), RAD_F32, { T, m.n_experts });
    mw.ids = decl_b(b, nm.f("expert_ids"), RAD_I32, { T, kTopK });
    mw.ew = decl_b(b, nm.f("expert_weights"), RAD_F32, { T, kTopK });
    mw.eoff = decl_b(b, nm.f("expert_offsets"), RAD_I32, { NE + 1 });
    mw.ecnt = decl_b(b, nm.f("expert_counts"), RAD_I32, { NE }, RAD_BUF_PERSIST);
    mw.sorted = decl_b(b, nm.f("expert_sorted"), RAD_I32, { R * kTopK });
    mw.inv = decl_b(b, nm.f("expert_inverse"), RAD_I32, { R * kTopK });
    mw.egu = decl_b(b, nm.f("expert_gate_up"), RAD_BF16, { R * kTopK, 2 * FE });
    mw.eff.x = decl_b(b, nm.f("expert_ff"), RAD_BF16, { R * kTopK, FE });
    RAD_ARCH_TRY(quant_pair(b, m, mw.eff, "expert_ff", FE, R * kTopK, RAD_SCALE_GROUP));
    if (!g.w_bf16 && !m.norm_fed) {
        RAD_ARCH_TRY(mw.hr.declare_qs(b, nm, g, "normalized_rot", kEmbd, 0, true, false,
                                      RAD_SCALE_GROUP));
        mw.hr.q8_fed = mw.hr.q8_rot = true;
    }
    mw.edn = decl_b(b, nm.f("expert_down"), RAD_BF16, { R * kTopK, kEmbd });
    mw.sgu = decl_b(b, nm.f("shared_gate_up"), RAD_BF16, { T, 2 * F });
    mw.sff.x = decl_b(b, nm.f("shared_ff"), RAD_BF16, { T, F });
    RAD_ARCH_TRY(quant_pair(b, m, mw.sff, "shared_ff", F));
    mw.sout = decl_b(b, nm.f("shared_out"), RAD_BF16, { T, kEmbd });
    mw.sgate = decl_b(b, nm.f("shared_one"), RAD_BF16, { T, 1 });
    if (!dw.gate_up || !dw.ffn.x || !mw.logits || !mw.ids || !mw.ew || !mw.eoff || !mw.ecnt ||
        !mw.sorted || !mw.inv || !mw.egu || !mw.eff.x || !mw.edn || !mw.sgu || !mw.sff.x ||
        !mw.sout || !mw.sgate)
        return RAD_E_INVAL;
    return RAD_OK;
}

/* ------------------------------------------------------------------ one layer */
static int layer(RadBuilder* b, Model& m, int l) {
    auto& g = m.g;
    auto& nm = m.nm;
    Layer& lay = m.layers[(size_t)l];
    const char* pre = nm.ckpt("model.language_model.layers.%d", l);
    const char* ap = nm.ckpt("%s.self_attn", pre);
    const char* nn = nm.f("blk.%d.attn_norm.weight", l);
    RAD_ARCH_TRY(map_copy(b, nn, nm.ckpt("%s.input_layernorm.weight", pre)));
    lay.gain = decl_w(b, nn, RAD_F32, { kEmbd }, RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp_layer(l));
    if (!lay.gain) return RAD_E_INVAL;
    RAD_ARCH_TRY(lay.norm.declare(b, g, lay.gain, m.x, m.act, kEmbd));

    const bool loop = l >= m.loop_start && l < m.loop_end;
    const GlmLoopDsa::Sel sel = loop
        ? m.loop_sel[(size_t)m.loop_sel_map[(size_t)(l - m.loop_start)]]
        : m.aw.sel;
    RAD_ARCH_TRY(lay.dsa.declare(b, nm, g, l, m.aw, ap, &m.caches, m.full_idx[(size_t)l] != 0,
                                 loop, sel));
    lay.attn_add = rw(b,
                      RAD_OP(b, "add",
                             RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", kEmbd),
                                        RAD_STR("dtype", "bf16")),
                             RAD_NOWEIGHTS),
                      { m.x, m.delta }, { m.x });
    if (!lay.attn_add) return RAD_E_INVAL;

    if (l < m.n_dense) {
        MlpQ::Src s{ nm.ckpt("%s.post_attention_layernorm.weight", pre),
                     nm.ckpt("%s.mlp.gate_proj.weight", pre), nm.ckpt("%s.mlp.up_proj.weight", pre),
                     nm.ckpt("%s.mlp.down_proj.weight", pre) };
        if (g.w_bf16) lay.dense.bf16_pack = true;
        RAD_ARCH_TRY(lay.dense.declare(b, nm, g, l, m.dw, s, false, true, kArNone, false, 0));
    } else {
        MoeQ::Src s = m.moe_src[(size_t)l];
        Geom mg = g;
        mg.n_ff_all = kExpertFF;
        RAD_ARCH_TRY(lay.moe.declare(b, nm, mg, l, m.mw, s, false, true));
    }
    return RAD_OK;
}

/* The gate at the start of loop cycle `c` and its blend. */
static int loop_gate(RadBuilder* b, Model& m, int c) {
    auto& g = m.g;
    auto& nm = m.nm;
    const char* wn = nm.f("loop_region_gate_1_%d.weight", c);
    const char* bn = nm.f("loop_region_gate_1_%d.bias", c);
    RAD_ARCH_TRY(map_copy(b, wn, nm.ckpt("loop_region_gate_1_%d.weight", c)));
    RAD_ARCH_TRY(map_copy(b, bn, nm.ckpt("loop_region_gate_1_%d.bias", c)));
    m.gate_w[c] = decl_w(b, wn, RAD_BF16, { 1, kEmbd }, RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE,
                         grp_model());
    m.gate_b[c] = decl_w(b, bn, RAD_BF16, { 1 }, RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp_model());
    if (!m.gate_w[c] || !m.gate_b[c]) return RAD_E_INVAL;
    m.op_copy[c] = cast_op(b, g.max_tok, kEmbd, "bf16", "bf16", m.x, m.x_in);
    m.op_gate[c] = rw(b,
                      RAD_OP(b, "glm_loop_gate",
                             RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", kEmbd),
                                        RAD_F64("eps", (double)FLT_EPSILON),
                                        RAD_STR("dtype", "bf16")),
                             RAD_WEIGHTS(m.gate_w[c], m.gate_b[c])),
                      { m.x_in }, { m.beta });
    return m.op_copy[c] && m.op_gate[c] ? RAD_OK : RAD_E_INVAL;
}
static int loop_blend(RadBuilder* b, Model& m, int c) {
    m.op_blend[c] = rw(b,
                       RAD_OP(b, "glm_loop_blend",
                              RAD_PARAMS(RAD_RANGE("M", 1, m.g.max_tok), RAD_INT("n", kEmbd),
                                         RAD_STR("dtype", "bf16")),
                              RAD_NOWEIGHTS),
                       { m.x, m.x_in, m.beta }, { m.x });
    return m.op_blend[c] ? RAD_OK : RAD_E_INVAL;
}

/* ------------------------------------------------------------------ the DFlash2 drafter */
#include "glmloop_dflash2.inc.h"

/* ------------------------------------------------------------------ declare */
static int declare(RadBuilder* b, const RadModelMeta* meta, const RadBuildCtx* ctx) {
    if (!b || !meta || !ctx || ctx->is_draft || ctx->rank < 0 || ctx->rank >= MAX_RANKS ||
        rad_build_slot(ctx) >= MAX_SLOTS)
        return RAD_E_INVAL;
    const int world = ctx->world_size ? ctx->world_size : 1;
    if (world != 1 && world != 2) {
        fprintf(stderr, "radiance: glmloop: --tp %d; this plugin is built for 1 or 2 ranks\n", world);
        return RAD_E_UNSUPPORTED;
    }
    int kv_fmt = GLMLOOP_KV_BF16;
    const char* kv_env = std::getenv("GLMLOOP_KV_FMT");
    if (kv_env && *kv_env) {
        kv_fmt = glmloop_kv_fmt_parse(kv_env);
        if (kv_fmt < 0) {
            fprintf(stderr, "radiance: glmloop: unknown GLMLOOP_KV_FMT='%s'\n", kv_env);
            return RAD_E_UNSUPPORTED;
        }
    } else if (!ctx->kv_dtype || ctx->kv_dtype == RAD_BF16) {
        kv_fmt = GLMLOOP_KV_BF16;
    } else if (ctx->kv_dtype == RAD_I8) {
        kv_fmt = GLMLOOP_KV_I8_SPLIT;
    } else if (ctx->kv_dtype == RAD_F8E4M3) {
        kv_fmt = GLMLOOP_KV_FP8_S;
    } else if (ctx->kv_dtype == RAD_I6R) {
        kv_fmt = GLMLOOP_KV_I6R_R8;
    } else if (ctx->kv_dtype == RAD_I4R) {
        kv_fmt = GLMLOOP_KV_I4R_G64_R8;
    } else {
        fprintf(stderr, "radiance: glmloop: --kv-cache-dtype %s; this plugin serves its latent "
                        "caches in bf16, i8, fp8, i6r or i4r\n", rad_dtype_name(ctx->kv_dtype));
        return RAD_E_UNSUPPORTED;
    }
    for (const char* op : { "glm_loop_gate", "glm_loop_blend", "glm_loop_mla_attn2" })
        if (!rad_op_declared(b, op)) {
            fprintf(stderr, "radiance: glmloop: no loaded kernel library declares %s; install the "
                            "glmloop kernel plugin (kernels/glmloop.so) and, where server.kernels "
                            "names the libraries, add glmloop to it\n", op);
            return RAD_E_UNSUPPORTED;
        }
    if (kv_fmt != GLMLOOP_KV_BF16) {
        for (const char* op : { "glm_loop_kv_store", "glm_loop_mla_attn1" })
            if (!rad_op_declared(b, op)) {
                fprintf(stderr, "radiance: glmloop: kv_fmt '%s' requires kernel op %s; upgrade "
                                "kernels/glmloop.so to >= 0.2.0\n",
                        glmloop_kv_fmt_name(kv_fmt), op);
                return RAD_E_UNSUPPORTED;
            }
    }
    auto& slot = ctx->shape_probe ? probe_model : models[rad_build_slot(ctx)];
    slot = std::make_unique<Model>();
    auto& m = *slot;
    auto& g = m.g;
    m.kv_fmt = kv_fmt;
    m.nm = Names(ctx->scope);
    auto& nm = m.nm;
    RAD_ARCH_TRY(check_and_load_meta(meta, m));
    RAD_ARCH_TRY(geometry(g, m, meta, ctx, world));

    /* Probe trunk format first from layer 0 dense gate_up. */
    m.layers.resize((size_t)m.n_layers);
    {
        const char* pre = nm.ckpt("model.language_model.layers.%d", 0);
        RAD_ARCH_TRY(m.layers[0].dense.gate_up.probe(
            b, nm, g, nm.f("blk.0.ffn_gate_up"),
            { nm.ckpt("%s.mlp.gate_proj.weight", pre), nm.ckpt("%s.mlp.up_proj.weight", pre) }));
        RadEncoding enc{};
        const bool known = weight_enc(b, nm.f("blk.0.ffn_gate_up.weight"), &enc);
        m.trunk_rot = known && linear_is_w8h(enc) && !linear_is_wnh(enc);
        const bool trunk_bf16 = known && std::strcmp(enc.scheme, "plain") == 0 &&
                                enc.n_planes >= 1 && enc.plane[0].dtype == RAD_BF16;
        if (m.trunk_rot) {
            m.trunk_g8 = linear_w8h_group(enc);
            if (m.trunk_g8 != RAD_I8_GROUP_WIDE) {
                fprintf(stderr, "radiance: glmloop: the IQ8R trunk's scale group is %lld; the "
                                "attention block is written for 256\n", (long long)m.trunk_g8);
                return RAD_E_UNSUPPORTED;
            }
            g.w_bf16 = false;
            g.i8_group = m.trunk_g8;
        } else if (trunk_bf16) {
            m.trunk_g8 = 0;
            g.w_bf16 = true;
            g.i8_group = 0;
        } else {
            char en[256] = "unknown";
            if (known) rad_enc_format(&enc, en, sizeof en);
            fprintf(stderr, "radiance: glmloop: the trunk ('blk.0.ffn_gate_up.weight') is stored as "
                            "%s; this plugin serves IQ8R or plain BF16\n", en);
            return RAD_E_UNSUPPORTED;
        }
    }

    /* Routed experts: width-sharded at TP2 by default (IQR/int8); opt into whole-expert EP2 via
     * --weights-disk-tier, --expert-split, plain BF16, or RAD_GLMLOOP_EP2=1. */
    const bool has_split = ctx->expert_split && *ctx->expert_split;
    if (world != 2 && has_split) {
        fprintf(stderr, "radiance: glmloop: expert-split applies at TP2 only\n");
        return RAD_E_UNSUPPORTED;
    }
    const char* ep_env = std::getenv("RAD_GLMLOOP_EP2");
    const bool want_ep = (ep_env && std::strcmp(ep_env, "1") == 0);
    m.whole_experts = g.w_bf16 || (world == 2 && (ctx->expert_file_tier || has_split || want_ep));
    if (m.whole_experts && world == 2) {
        bool given = false;
        const int ep_rank = g.rank < g.world ? g.rank : 0;
        if (!rad_expert_split(m.n_experts, world, ep_rank, 2, ctx->expert_split, &m.ne_rank,
                              &m.ne_base, &given)) {
            fprintf(stderr, "radiance: glmloop: expert-split %s does not split %lld experts over "
                            "%d ranks\n", given ? ctx->expert_split : "(default)",
                    (long long)m.n_experts, world);
            return RAD_E_UNSUPPORTED;
        }
    } else if (m.whole_experts) {
        m.ne_rank = m.n_experts;
        m.ne_base = 0;
    }

    /* Probe each routed layer's expert format before sizing buffers. */
    m.moe_src.assign((size_t)m.n_layers, MoeQ::Src{});
    for (int l = (int)m.n_dense; l < (int)m.n_layers; ++l) {
        m.moe_src[(size_t)l] = moe_source(m, nm, l);
        RAD_ARCH_TRY(MoeQ::probe(b, nm, l, m.moe_src[(size_t)l], &m.moe_src[(size_t)l].cfg));
        RadEncoding e{};
        if (!weight_enc(b, nm.f("blk.%d.ffn_gate_up_exps.%lld.weight", l,
                                (long long)m.moe_src[(size_t)l].cfg.probed_expert), &e))
            m.moe_src[(size_t)l].cfg.probed_layer = -1;
    }
    int ref = -1;
    for (int l = (int)m.n_dense; l < (int)m.n_layers && ref < 0; ++l)
        if (m.moe_src[(size_t)l].cfg.probed_layer >= 0) ref = l;
    if (ref < 0) {
        fprintf(stderr, "radiance: glmloop: no routed layer's experts could be read\n");
        return RAD_E_FORMAT;
    }
    for (int l = (int)m.n_dense; l < (int)m.n_layers; ++l) {
        MoeQ::Config& c = m.moe_src[(size_t)l].cfg;
        if (c.probed_layer >= 0) continue;
        const MoeQ::Config keep = c;
        c = m.moe_src[(size_t)ref].cfg;
        c.probed_layer = -1;
        c.probed_expert = keep.probed_expert;
        c.probed_count = keep.probed_count;
    }
    for (int l = (int)m.n_dense; l < (int)m.n_layers; ++l) {
        const MoeQ::Config& c = m.moe_src[(size_t)l].cfg;
        if (g.w_bf16) {
            if (!c.expert_bf16) {
                fprintf(stderr, "radiance: glmloop: plain BF16 trunk requires BF16 routed experts "
                                "(layer %d is not BF16)\n", l);
                return RAD_E_UNSUPPORTED;
            }
        } else {
            if (c.expert_bf16 || !(c.expert_iqr || c.expert_i8)) {
                fprintf(stderr, "radiance: glmloop: layer %d's routed experts are %s; the IQ8R "
                                "trunk's experts read its rotated int8 codes, so they are IQR or "
                                "rotated int8\n",
                        l, c.expert_bf16 ? "plain bf16" : "in another format");
                return RAD_E_UNSUPPORTED;
            }
        }
    }
    if (!g.w_bf16) {
        if (!rad_op_declared(b, "had_quant_act_i8g")) {
            fprintf(stderr, "radiance: glmloop: the IQ8R trunk needs had_quant_act_i8g, and no "
                            "loaded library declares it\n");
            return RAD_E_UNSUPPORTED;
        }
        m.norm_fed = rad_op_declared(b, "rmsnorm_had_quant_i8g") != 0;
    } else {
        m.norm_fed = false;
    }

    RAD_ARCH_TRY(buffers(b, m));
    RAD_ARCH_TRY(df_buffers(b, m, meta, ctx));

    RAD_ARCH_TRY(map_copy(b, nm.f("token_embd.weight"),
                          nm.ckpt("model.language_model.embed_tokens.weight")));
    RAD_ARCH_TRY(map_copy(b, nm.f("output.weight"), nm.ckpt("lm_head.weight")));
    RAD_ARCH_TRY(map_copy(b, nm.f("output_norm.weight"), nm.ckpt("model.language_model.norm.weight")));
    m.token = decl_w(b, nm.f("token_embd.weight"), RAD_BF16, { g.n_vocab, kEmbd }, RAD_ACCESS_VOCAB,
                     RAD_SHARD_ROW, grp_model());
    m.head = decl_w(b, nm.f("output.weight"), RAD_BF16, { g.n_vocab, kEmbd }, RAD_ACCESS_VOCAB,
                    RAD_SHARD_ROW, grp_model());
    m.final_gain = decl_w(b, nm.f("output_norm.weight"), RAD_F32, { kEmbd }, RAD_ACCESS_PER_TOKEN,
                          RAD_SHARD_NONE, grp_model());
    if (!m.token || !m.head || !m.final_gain) return RAD_E_INVAL;
    m.embed = rw(b,
                 RAD_OP(b, "embed_lookup",
                        RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n_embd", kEmbd),
                                   RAD_INT("n_vocab", g.n_vocab), RAD_STR("dtype", "bf16"),
                                   RAD_INT("vocab_offset", g.vocab_off)),
                        RAD_WEIGHTS(m.token)),
                 {}, { m.x });
    if (!m.embed) return RAD_E_INVAL;
    m.embed_ar = reduce(b, g, m.x, true);

    /* Declaration order follows the visit order (liveness). */
    for (int l = 0; l < m.loop_start; ++l) RAD_ARCH_TRY(layer(b, m, l));
    RAD_ARCH_TRY(loop_gate(b, m, 0));
    for (int l = m.loop_start; l < m.loop_end; ++l) RAD_ARCH_TRY(layer(b, m, l));
    RAD_ARCH_TRY(loop_blend(b, m, 0));
    RAD_ARCH_TRY(loop_gate(b, m, 1));
    RAD_ARCH_TRY(loop_blend(b, m, 1));
    for (int l = m.loop_end; l < (int)m.n_layers; ++l) RAD_ARCH_TRY(layer(b, m, l));

    m.norm = rw(b,
                RAD_OP(b, "rmsnorm",
                       RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", kEmbd),
                                  RAD_F64("eps", g.eps), RAD_STR("dtype", "bf16")),
                       RAD_WEIGHTS(m.final_gain)),
                { m.x }, { m.final_hidden });
    m.gather = rw(b,
                  RAD_OP(b, "gather_rows",
                         RAD_PARAMS(RAD_RANGE("M", 1, g.max_logit_rows), RAD_INT("n", kEmbd),
                                    RAD_STR("dtype", "bf16")),
                         RAD_NOWEIGHTS),
                  { m.final_hidden }, { m.logit_input });
    m.head_op = rw(b,
                   RAD_OP(b, "logits_gemm",
                          RAD_PARAMS(RAD_RANGE("M", 1, g.max_logit_rows),
                                     RAD_INT("n_vocab", g.n_vocab), RAD_INT("n_embd", kEmbd),
                                     RAD_STR("dtype", "bf16")),
                          RAD_WEIGHTS(m.head)),
                   { m.logit_input }, { m.logits });
    if (!m.norm || !m.gather || !m.head_op) return RAD_E_INVAL;
    RAD_ARCH_TRY(df_declare(b, m, meta, ctx));
    rad_note(b,
             "GLM-5.4: TP%d, %lld layers / %d visits (loop %d..%d x2), %s trunk, %s routed experts "
             "(%lld a rank, %s), %s (%d B/tok/L) latent caches, attention replicated%s",
             world, (long long)m.n_layers, m.n_visits, m.loop_start, m.loop_end - 1,
             g.w_bf16 ? "BF16" : "IQ8R",
             g.w_bf16 ? "BF16" : (m.moe_src[(size_t)m.n_dense].cfg.expert_iqr ? "IQR" : "int8"),
             (long long)(m.whole_experts ? m.ne_rank : m.n_experts),
             m.whole_experts ? "whole/EP" : "width-sharded",
             glmloop_kv_fmt_name(m.kv_fmt), glmloop_kv_row_bytes(m.kv_fmt),
             m.have_df ? ", DFlash2 drafter" : "");
    return RAD_OK;
}

/* ------------------------------------------------------------------ step */
static void step(RadCtx* c, const RadBatch* batch) {
    auto& m = *models[rad_slot(c)];
    const int64_t T = batch->n_tok;
    if (batch->enc) {
        rad_step_fail(c, "glmloop: GLM-5.4's vision tower is not served by this plugin");
        return;
    }
    if (batch->draft_pass) {
        df_step(c, m, batch);
        return;
    }
    RAD_ISSUE_N(c, m.embed, T, praw(batch->token_ids, RAD_I32, T), RAD_W(m.token), brows(m.x, T));
    if (m.embed_ar) RAD_ISSUE_N(c, m.embed_ar, T * kEmbd, brows(m.x, T), RAD_NONE);
    for (int v = 0; v < m.n_visits; ++v) {
        const int l = m.visit_layer(v);
        const bool second = m.visit_second(v);
        const Layer& lay = m.layers[(size_t)l];
        if (v == m.loop_start || v == m.loop_end) {
            const int cyc = v == m.loop_start ? 0 : 1;
            RAD_ISSUE_N(c, m.op_copy[cyc], T, brows(m.x, T), brows(m.x_in, T));
            RAD_ISSUE_N(c, m.op_gate[cyc], T, brows(m.x_in, T), RAD_W(m.gate_w[cyc]),
                        RAD_W(m.gate_b[cyc]), brows(m.beta, T));
        }
        lay.norm.step(c, T);
        if (second) lay.dsa.step2(c, batch);
        else        lay.dsa.step(c, batch);
        RAD_ISSUE_N(c, lay.attn_add, T, brows(m.x, T), brows(m.delta, T), brows(m.x, T));
        if (l < m.n_dense) lay.dense.step(c, batch);
        else               lay.moe.step(c, batch);
        if (v + 1 == m.loop_end || v + 1 == m.loop_end + m.loop_width) {
            const int cyc = v + 1 == m.loop_end ? 0 : 1;
            RAD_ISSUE_N(c, m.op_blend[cyc], T, brows(m.x, T), brows(m.x_in, T), brows(m.beta, T));
        }
        df_tap(c, m, v + 1, T);   /* hidden state after visit v (aux id v + 1) */
    }
    RAD_ISSUE_N(c, m.norm, T, brows(m.x, T), RAD_W(m.final_gain), brows(m.final_hidden, T));
    if (batch->n_out > 0) {
        RAD_ISSUE_N(c, m.gather, batch->n_out, brows(m.final_hidden, T),
                    praw(batch->out_ids, RAD_I32, batch->n_out), brows(m.logit_input, batch->n_out));
        RAD_ISSUE_N(c, m.head_op, batch->n_out, brows(m.logit_input, batch->n_out), RAD_W(m.head),
                    brows(m.logits, batch->n_out));
    }
}

static int probe(const RadModelMeta* meta, RadArchProbe* out) {
    if (!meta || !out) return RAD_E_INVAL;
    out->shape_probe_ok = 1;
    out->chain_pays = RAD_CHAIN_ALWAYS;
    df_probe(meta, out);
    return RAD_OK;
}

}  // namespace glmloop

namespace glmloop_arch = glmloop;
#ifndef RAD_ARCH_NO_EXPORTS
RAD_ARCH_PROBE(glmloop_arch)
RAD_ARCH_MULTI_INSTANCE()
RAD_ARCH_PLUGIN(glmloop_arch, "glmloop", "", "0.2.0",
                "GLM-5.4 (GlmLoop): DSA/MLA MoE with a 2x looped middle, "
                "split/rotated low-bit latent KV, IQ8R+IQR or BF16, TP1/TP2")
#endif
