/* tests/glmloop_test.cpp -- static declare/step/schema tests for GLM-5.4 (arch/glmloop) and
 * host-side schema/machine-check tests for plugin/glmloop. */
#define RAD_ARCH_NO_EXPORTS 1

#include "arch_fakes.h"
#include "plugin_loader.h"

#include "../arch/glmloop/glmloop.cpp"

#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace {

MetaKV glmloop_meta(int64_t n_layers = 78, int64_t n_dense = 3, int64_t n_experts = 256,
                    int64_t prelude = 26, int64_t loop_w = 28, const char* idx_types = nullptr) {
    RadModelMeta m{};
    m.n_embd = 6144;
    m.n_layers = n_layers;
    m.n_vocab = 154880;
    m.rms_eps = 1e-5f;
    MetaKV kv(m);
    kv.set("first_k_dense_replace", std::to_string(n_dense).c_str());
    kv.set("n_routed_experts", std::to_string(n_experts).c_str());
    kv.set("num_experts_per_tok", "8");
    kv.set("n_shared_experts", "1");
    kv.set("moe_intermediate_size", "2048");
    kv.set("intermediate_size", "12288");
    kv.set("n_group", "1");
    kv.set("topk_group", "1");
    kv.set("num_attention_heads", "64");
    kv.set("q_lora_rank", "2048");
    kv.set("kv_lora_rank", "512");
    kv.set("qk_nope_head_dim", "192");
    kv.set("qk_rope_head_dim", "64");
    kv.set("v_head_dim", "256");
    kv.set("index_topk", "2048");
    kv.set("index_n_heads", "32");
    kv.set("index_head_dim", "128");
    kv.set("loop_cycles", "2");
    kv.set("loop_prelude_layers", std::to_string(prelude).c_str());
    kv.set("loop_layers", std::to_string(loop_w).c_str());
    kv.set("loop_coda_layers", std::to_string(n_layers - prelude - loop_w).c_str());
    kv.set("loop_swa_window", "128");
    kv.set("routed_scaling_factor", "2.5");
    kv.set("rope_theta", "8000000");
    if (idx_types) {
        kv.set("indexer_types", idx_types);
    } else {
        std::string s = "[";
        for (int64_t l = 0; l < n_layers; ++l) {
            if (l) s += ",";
            s += (l < 3 || (l - 2) % 4 == 0) ? "\"full\"" : "\"shared\"";
        }
        s += "]";
        kv.set("indexer_types", s.c_str());
    }
    return kv;
}

RadBuildCtx glmloop_ctx(int rank = 0, int world = 1, uint32_t kv_dt = RAD_BF16,
                        int64_t max_tok = 256, int64_t max_ctx = 4096) {
    RadBuildCtx c{};
    c.rank = rank;
    c.world_size = world;
    c.max_tok = max_tok;
    c.max_seqs = 2;
    c.max_ctx = max_ctx;
    c.kv_dtype = kv_dt;
    return c;
}

RadEncoding glmloop_iqr() {
    RadEncoding e{};
    rad_enc_clear(&e);
    rad_enc_copy_str(e.scheme, "trellis");
    rad_enc_add_plane(&e, "codes", RAD_U3, 1, 1);
    rad_enc_add_plane(&e, "scale", RAD_F32, 1, 0);
    const int t = rad_enc_add_table(&e, "trellis", RAD_I8, 1 << 16, 1);
    e.plane[t].block[0] = 128;
    rad_enc_add_table(&e, "trellis.mad", RAD_U32, 2, 1);
    rad_enc_add_plane(&e, "scale.col", RAD_F32, 0, 128);
    rad_enc_copy_str(e.transform, "fwht128");
    return e;
}

void set_glmloop_encs(RadBuilder& b, bool bf16 = false) {
    const auto bf = rad_enc_plain(RAD_BF16);
    if (bf16) {
        b.encs = {
            { "ffn_", bf },
            { "attn_", bf },
        };
        return;
    }
    const auto trunk = rad_enc_iq8r();
    const auto exps = glmloop_iqr();
    b.encs = {
        { "ffn_gate_up_exps", exps },
        { "ffn_down_exps", exps },
        { "attn_kv_a_rope", bf },
        { "attn_kv_b", bf },
        { "attn_idx_wk", bf },
        { "attn_idx_weights", bf },
        { "ffn_", trunk },
        { "attn_q_a", trunk },
        { "attn_q_b", trunk },
        { "attn_kv_a_lat", trunk },
        { "attn_idx_wq_b", trunk },
        { "attn_output", trunk },
    };
}

}  /* namespace */

TEST(glmloop_declares_78_layers_106_visits_loop_kv_groups_and_tp1_tp2) {
    MetaKV mk = glmloop_meta();
    RadArchProbe pr{};
    REQUIRE_EQ(glmloop::probe(mk.meta(), &pr), RAD_OK);
    CHECK_EQ(pr.shape_probe_ok, 1);
    CHECK_EQ(pr.chain_pays, RAD_CHAIN_ALWAYS);
    (void)&glmloop::step;
    for (int world : { 1, 2 }) {
        RadBuilder b;
        set_glmloop_encs(b, false);
        RadBuildCtx ctx = glmloop_ctx(world > 1 ? 1 : 0, world, RAD_BF16);
        REQUIRE_EQ(glmloop::declare(&b, mk.meta(), &ctx), RAD_OK);

        CHECK_EQ(count_op(b, "glm_loop_gate"), 2);
        CHECK_EQ(count_op(b, "glm_loop_blend"), 2);
        CHECK_EQ(count_op(b, "glm_loop_mla_attn2"), 28);
        CHECK_EQ(count_op(b, "mla_attn_sparse"), 78);
        CHECK_EQ(count_op(b, "dsa_token_score"), 21);
        CHECK_EQ(count_op(b, "dsa_index_store"), 21);
        CHECK_EQ(count_op(b, "kv_store"), 78 + 28);
        CHECK_EQ(count_op(b, "all_reduce"), world == 2 ? 79 : 0);

        /* Three replicated KV groups: kv_dsa_latent (78), kv_loop2_latent (28), kv_dsa_index (21). */
        REQUIRE_EQ(b.kv_groups.size(), (size_t)3);
        for (const auto& g : b.kv_groups) CHECK(g.replicated);
    }
}

TEST(glmloop_kv_formats_declare_honest_head_dim_and_exact_row_bytes) {
    MetaKV mk = glmloop_meta(7, 1, 16, 2, 3,
                             "[\"full\",\"shared\",\"full\",\"shared\",\"full\",\"full\",\"shared\"]");
    struct Case { uint32_t dt; int64_t row_elems; const char* fmt; };
    const Case cases[] = {
        { RAD_BF16,   576, "bf16" },
        { RAD_I8,     580, "i8_split" },
        { RAD_F8E4M3, 580, "fp8_s" },
        { RAD_I6R,    452, "i6r_r8" },
        { RAD_I4R,    340, "i4r_g64_r8" },
    };
    for (const Case& tc : cases) {
        RadBuilder b;
        set_glmloop_encs(b, true);
        RadBuildCtx ctx = glmloop_ctx(0, 1, tc.dt);
        REQUIRE_EQ(glmloop::declare(&b, mk.meta(), &ctx), RAD_OK);

        const bool is_bf16 = (tc.dt == RAD_BF16);
        CHECK_EQ(count_op(b, "glm_loop_kv_store"), is_bf16 ? 0 : 7 + 3);
        CHECK_EQ(count_op(b, "glm_loop_mla_attn1"), is_bf16 ? 0 : 7);
        CHECK_EQ(count_op(b, "mla_attn_sparse"), is_bf16 ? 7 : 0);
        CHECK_EQ(count_op(b, "glm_loop_mla_attn2"), 3);

        int latent_groups = 0;
        for (const auto& g : b.kv_groups) {
            if (g.name == "kv_dsa_latent" || g.name == "kv_loop2_latent") {
                ++latent_groups;
                CHECK_EQ(g.d.head_dim, (int64_t)288);
                CHECK_EQ(rad_kv_group_row_elems(&g.d), tc.row_elems);
            }
        }
        CHECK_EQ(latent_groups, 2);
    }
}

TEST(glmloop_rejects_bad_geometry_tp_and_missing_ops) {
    MetaKV mk = glmloop_meta();
    {
        RadBuilder b;
        set_glmloop_encs(b, false);
        RadBuildCtx ctx = glmloop_ctx(0, 4, RAD_I6R);
        CHECK_EQ(glmloop::declare(&b, mk.meta(), &ctx), RAD_E_UNSUPPORTED);
    }
    {
        MetaKV bad = glmloop_meta();
        bad.set("tie_word_embeddings", "true");
        RadBuilder b;
        set_glmloop_encs(b, false);
        RadBuildCtx ctx = glmloop_ctx(0, 1, RAD_I6R);
        CHECK_EQ(glmloop::declare(&b, bad.meta(), &ctx), RAD_E_UNSUPPORTED);
    }
    {
        RadBuilder b;
        set_glmloop_encs(b, false);
        b.undeclared.insert("glm_loop_kv_store");
        RadBuildCtx ctx = glmloop_ctx(0, 1, RAD_I6R);
        CHECK_EQ(glmloop::declare(&b, mk.meta(), &ctx), RAD_E_UNSUPPORTED);
    }
}

TEST(glmloop_kernel_plugin_schemas_and_machine_check) {
    const std::string home =
#ifdef RAD_TEST_HOME
        RAD_TEST_HOME;
#else
        std::getenv("RADIANCE_HOME") ? std::getenv("RADIANCE_HOME") : "";
#endif
    if (home.empty()) SKIP("no RAD_TEST_HOME / RADIANCE_HOME");
    const std::string path = home + "/kernels/glmloop.so";
    void* h = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
    REQUIRE(h != nullptr);

    auto abi = (uint32_t (*)(void))dlsym(h, "rad_plugin_abi_version");
    auto sc_n = (int (*)(void))dlsym(h, "rad_kernel_schema_count");
    auto sc_at = (const RadOpSchema* (*)(int))dlsym(h, "rad_kernel_schema_at");
    auto mchk = (int (*)(const char*))dlsym(h, "glmloop_machine_check");
    REQUIRE(abi && sc_n && sc_at && mchk);
    CHECK_EQ(abi(), (uint32_t)RAD_ABI_VERSION);
    CHECK_EQ(sc_n(), 5);

    std::set<std::string> ops;
    for (int i = 0; i < sc_n(); ++i) ops.insert(sc_at(i)->op);
    for (const char* want : { "glm_loop_mla_attn2", "glm_loop_mla_attn1", "glm_loop_kv_store",
                              "glm_loop_gate", "glm_loop_blend" })
        CHECK(ops.count(want) == 1);

    /* Machine check declines non-gfx12 topology and accepts gfx1201 or absent KFD. */
    namespace fs = std::filesystem;
    const fs::path tmp = fs::temp_directory_path() / "rad_glmloop_mchk";
    fs::remove_all(tmp);
    fs::create_directories(tmp / "0");
    { std::ofstream f(tmp / "0" / "properties"); f << "gfx_target_version 110000\n"; }
    CHECK_EQ(mchk(tmp.c_str()), RAD_E_UNSUPPORTED);
    fs::create_directories(tmp / "1");
    { std::ofstream f(tmp / "1" / "properties"); f << "gfx_target_version 120001\n"; }
    CHECK_EQ(mchk(tmp.c_str()), RAD_OK);
    fs::remove_all(tmp);
    CHECK_EQ(mchk(tmp.c_str()), RAD_OK);
    dlclose(h);
}

RAD_TEST_MAIN()
