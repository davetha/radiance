/* tests/glmloop_device_test.cpp -- plugin/glmloop device rows against host references on a card.
 *
 * Covers all 14 GlmLoopKvFmt formats (kv_store bit-exact, attn1, attn2), BF16 WMMA prefill,
 * split-K decode, empty banks, skipped slots, glm_loop_gate, glm_loop_blend, and DFlash2
 * attn_paged (head_dim=64, gqa=8, bf16 & i8). Skips without a gfx12 card. */
#include "rad_test.h"

#include "rad_abi.h"
#include "rad_device.h"
#include "rad_plugin.h"
#include "glmloop_kv_fmt.h"

#include "plugin_loader.h"
#include "rad_dev_buf.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <string>
#include <vector>

namespace {

#ifndef RAD_GLMLOOP_LIB
#define RAD_GLMLOOP_LIB ""
#endif

const char* glmloop_lib_path() {
    const char* o = std::getenv("RAD_GLMLOOP_LIB_OVERRIDE");
    return (o && *o) ? o : RAD_GLMLOOP_LIB;
}

uint64_t g_seed = 0x9E3779B97F4A7C15ull;
uint32_t rnd() {
    g_seed ^= g_seed << 13;
    g_seed ^= g_seed >> 7;
    g_seed ^= g_seed << 17;
    return (uint32_t)(g_seed >> 16);
}
float urand() { return (rnd() & 0xffffffu) / 16777216.0f; }
float nrand() {
    const float u1 = urand() + 1e-7f, u2 = urand();
    return std::sqrt(-2.0f * std::log(u1)) * std::cos(6.2831853f * u2);
}

const RadKernelInfo* find_row(void* so, const char* name) {
    auto n = (int (*)(void))dlsym(so, "rad_kernel_count");
    auto at = (const RadKernelInfo* (*)(int))dlsym(so, "rad_kernel_at");
    if (!n || !at) return nullptr;
    for (int i = 0, c = n(); i < c; ++i)
        if (!std::strcmp(at(i)->name, name)) return at(i);
    return nullptr;
}

RadArgs make_args(const std::vector<RadTensor>& t, const std::vector<RadParam>& p,
                  void* scratch = nullptr, int64_t sb = 0) {
    RadArgs a{};
    a.t = t.data();
    a.n_t = (int)t.size();
    a.p = p.data();
    a.n_p = (int)p.size();
    a.scratch = scratch;
    a.scratch_bytes = sb;
    a.world_size = 1;
    a.kv_used_max_h = -1;
    return a;
}

struct DevMem {
    void* p = nullptr;
    int64_t bytes = 0;
    DevMem(const void* src, int64_t n, RadStream s) : bytes(n) {
        p = rad_dev_alloc(n > 0 ? n : 16, RAD_MEM_DEVICE);
        REQUIRE(p != nullptr);
        if (src && n > 0) REQUIRE_EQ(rad_memcpy_async(p, src, n, s), RAD_OK);
    }
    ~DevMem() { if (p) rad_dev_free(p, RAD_MEM_DEVICE); }
    DevMem(const DevMem&) = delete;
};

bool have_card() { return rad_use_card_for(glmloop_lib_path()) >= 0; }

long long check_bf16(const std::vector<uint16_t>& got, const std::vector<uint16_t>& ref,
                     double rel_tol = 1.2e-2, double abs_frac = 4e-3) {
    double mr = 0.0;
    for (uint16_t v : ref) mr = std::max(mr, (double)std::fabs(rad_bf16_to_f32(v)));
    long long bad = 0;
    for (size_t i = 0; i < got.size(); ++i) {
        const float g = rad_bf16_to_f32(got[i]), r = rad_bf16_to_f32(ref[i]);
        const double e = std::fabs((double)g - r);
        if (!std::isfinite(e)) { ++bad; continue; }
        if (r == 0.0f && ref[i] == 0 && got[i] != 0 && got[i] != 0x8000) ++bad;
        if (e > abs_frac * mr + rel_tol * std::fabs(r)) ++bad;
    }
    return bad;
}

}  /* namespace */

TEST(glmloop_all_14_kv_formats_store_attn1_and_attn2_match_reference) {
    if (!have_card()) SKIP("no gfx12 card");
    void* so = dlopen(glmloop_lib_path(), RTLD_NOW | RTLD_LOCAL);
    REQUIRE(so != nullptr);
    const RadKernelInfo* kvd = find_row(so, "glmloop_kv_store");
    const RadKernelInfo* kvr = find_row(so, "ref_glmloop_kv_store");
    const RadKernelInfo* a1d = find_row(so, "glmloop_mla_attn1");
    const RadKernelInfo* a1r = find_row(so, "ref_glmloop_mla_attn1");
    const RadKernelInfo* a2d = find_row(so, "glmloop_mla_attn2");
    const RadKernelInfo* a2r = find_row(so, "ref_glmloop_mla_attn2");
    REQUIRE(kvd && kvr && a1d && a1r && a2d && a2r);

    RadStreamGuard sg;
    RadStream st = sg.stream;

    const int nA = 512, nB = 128, M = 8, H = 64;
    const int64_t kv_ld = 576 + 8;
    std::vector<uint16_t> rawA((size_t)nA * kv_ld, 0), rawB((size_t)nB * kv_ld, 0);
    /* Mix GLM-5.4 L02 regime (latent ~ 0.0025 vs rope ~ 2.5) with O(1) rows and an all-zero row. */
    for (int r = 1; r < nA; ++r) {
        const float ls = (r % 2 == 0) ? 0.0025f : 0.6f;
        const float rs = (r % 2 == 0) ? 2.5f : 1.0f;
        for (int j = 0; j < 512; ++j) rawA[(size_t)r * kv_ld + j] = rad_f32_to_bf16(nrand() * ls);
        for (int j = 0; j < 64; ++j) rawA[(size_t)r * kv_ld + 512 + j] = rad_f32_to_bf16(nrand() * rs);
    }
    for (int r = 0; r < nB; ++r) {
        const float ls = (r % 2 == 0) ? 0.0025f : 0.6f;
        const float rs = (r % 2 == 0) ? 2.5f : 1.0f;
        for (int j = 0; j < 512; ++j) rawB[(size_t)r * kv_ld + j] = rad_f32_to_bf16(nrand() * ls);
        for (int j = 0; j < 64; ++j) rawB[(size_t)r * kv_ld + 512 + j] = rad_f32_to_bf16(nrand() * rs);
    }
    std::vector<int32_t> smA(nA), smB(nB);
    for (int r = 0; r < nA; ++r) smA[r] = (r * 37 + 13) % nA;
    for (int r = 0; r < nB; ++r) smB[r] = (r * 19 + 5) % nB;

    std::vector<uint16_t> q((size_t)M * H * 512), qb((size_t)M * H * 256);
    for (auto& v : q) v = rad_f32_to_bf16(nrand() * 2.0f);
    for (auto& v : qb) v = rad_f32_to_bf16(nrand() * 0.5f);
    std::vector<int32_t> sla((size_t)M * nA), slb((size_t)M * 129), lna(M), lnb(M);
    for (int r = 0; r < M; ++r) {
        for (int k = 0; k < nA; ++k) sla[(size_t)r * nA + k] = smA[(k + r * 7) % nA];
        for (int k = 0; k < 129; ++k) slb[(size_t)r * 129 + k] = k < nB ? smB[k] : -1;
        lna[r] = (r == 0) ? nA : (r == 7 ? 0 : (nA / (r + 1)));
        lnb[r] = (r == 0) ? nB : (r == 7 ? 0 : (nB / (r + 1)));
    }

    DevMem d_rawA(rawA.data(), (int64_t)rawA.size() * 2, st);
    DevMem d_rawB(rawB.data(), (int64_t)rawB.size() * 2, st);
    DevMem d_smA(smA.data(), (int64_t)smA.size() * 4, st);
    DevMem d_smB(smB.data(), (int64_t)smB.size() * 4, st);
    DevMem d_q(q.data(), (int64_t)q.size() * 2, st);
    DevMem d_qb(qb.data(), (int64_t)qb.size() * 2, st);
    DevMem d_sla(sla.data(), (int64_t)sla.size() * 4, st);
    DevMem d_slb(slb.data(), (int64_t)slb.size() * 4, st);
    DevMem d_lna(lna.data(), (int64_t)lna.size() * 4, st);
    DevMem d_lnb(lnb.data(), (int64_t)lnb.size() * 4, st);

    for (int fmt = 0; fmt < GLMLOOP_KV_COUNT; ++fmt) {
        const char* fnm = glmloop_kv_fmt_name(fmt);
        const int row_bytes = glmloop_kv_row_bytes(fmt);
        const int64_t row_elems = glmloop_kv_tensor_row_elems(fmt);
        const uint32_t kdt = glmloop_kv_group_dtype(fmt);
        const int64_t cA_bytes = (int64_t)nA * row_bytes;
        const int64_t cB_bytes = (int64_t)nB * row_bytes;

        std::vector<uint8_t> h_cA((size_t)cA_bytes, 0x5a), h_cB((size_t)cB_bytes, 0x5a);
        std::vector<uint8_t> g_cA((size_t)cA_bytes, 0x5a), g_cB((size_t)cB_bytes, 0x5a);
        DevMem d_cA(g_cA.data(), cA_bytes, st), d_cB(g_cB.data(), cB_bytes, st);

        auto run_store = [&](const RadKernelInfo* k, void* kvp, void* smp, void* cap, int N, bool dev) {
            std::vector<RadParam> P = {
                RAD_INT("M", N), RAD_INT("latent_dim", 512), RAD_INT("rope_dim", 64),
                RAD_INT("block_size", 1), RAD_STR("kv_fmt", fnm),
            };
            std::vector<RadTensor> T = {
                rad_tensor(kvp, RAD_BF16, { N, 576 }, { kv_ld, 1 }),
                rad_tensor(smp, RAD_I32, { N }, { 1 }),
                rad_tensor(cap, kdt, { N, 1, 1, row_elems }, { row_elems, row_elems, row_elems, 1 }),
            };
            auto A = make_args(T, P);
            return k->launch(&A, dev ? st : nullptr);
        };
        REQUIRE_EQ(run_store(kvr, rawA.data(), smA.data(), h_cA.data(), nA, false), RAD_OK);
        REQUIRE_EQ(run_store(kvd, d_rawA.p, d_smA.p, d_cA.p, nA, true), RAD_OK);
        REQUIRE_EQ(run_store(kvr, rawB.data(), smB.data(), h_cB.data(), nB, false), RAD_OK);
        REQUIRE_EQ(run_store(kvd, d_rawB.p, d_smB.p, d_cB.p, nB, true), RAD_OK);
        REQUIRE_EQ(rad_memcpy_async(g_cA.data(), d_cA.p, cA_bytes, st), RAD_OK);
        REQUIRE_EQ(rad_memcpy_async(g_cB.data(), d_cB.p, cB_bytes, st), RAD_OK);
        REQUIRE_EQ(rad_stream_sync(st), RAD_OK);

        long long st_diff = 0;
        for (size_t i = 0; i < (size_t)cA_bytes; ++i) st_diff += (h_cA[i] != g_cA[i]);
        for (size_t i = 0; i < (size_t)cB_bytes; ++i) st_diff += (h_cB[i] != g_cB[i]);
        CHECK_EQ(st_diff, 0ll);

        /* attn1 */
        std::vector<uint16_t> h_o1((size_t)M * H * 512, 0xffff), g_o1((size_t)M * H * 512, 0xffff);
        DevMem d_o1(g_o1.data(), (int64_t)g_o1.size() * 2, st);
        std::vector<RadParam> P1 = {
            RAD_INT("M", M), RAD_INT("heads", H), RAD_INT("latent_dim", 512),
            RAD_INT("rope_dim", 64), RAD_INT("block_size", 1), RAD_F64("scale", 0.0625),
            RAD_STR("dtype", "bf16"), RAD_STR("kv_fmt", fnm),
        };
        auto mkT1 = [&](void* qp, void* qbp, void* kvap, void* slap, void* lnap, void* op) {
            return std::vector<RadTensor>{
                rad_tensor(qp, RAD_BF16, { M, H, 512 }, { (int64_t)H * 512, 512, 1 }),
                rad_tensor((uint16_t*)qbp + 192, RAD_BF16, { M, H, 64 }, { (int64_t)H * 256, 256, 1 }),
                rad_tensor(kvap, kdt, { nA, 1, 1, row_elems }, { row_elems, row_elems, row_elems, 1 }),
                rad_tensor(slap, RAD_I32, { M, nA }, { nA, 1 }),
                rad_tensor(lnap, RAD_I32, { M }, { 1 }),
                rad_tensor(op, RAD_BF16, { M, H, 512 }, { (int64_t)H * 512, 512, 1 }),
            };
        };
        auto T1h = mkT1(q.data(), qb.data(), h_cA.data(), sla.data(), lna.data(), h_o1.data());
        auto A1h = make_args(T1h, P1);
        REQUIRE_EQ(a1r->launch(&A1h, nullptr), RAD_OK);
        auto T1d = mkT1(d_q.p, d_qb.p, d_cA.p, d_sla.p, d_lna.p, d_o1.p);
        auto A1d0 = make_args(T1d, P1);
        const int64_t sb1 = a1d->scratch ? a1d->scratch(&A1d0) : 0;
        DevMem scr1(nullptr, sb1, st);
        auto A1d = make_args(T1d, P1, sb1 ? scr1.p : nullptr, sb1);
        REQUIRE_EQ(a1d->launch(&A1d, st), RAD_OK);
        REQUIRE_EQ(rad_memcpy_async(g_o1.data(), d_o1.p, (int64_t)g_o1.size() * 2, st), RAD_OK);
        REQUIRE_EQ(rad_stream_sync(st), RAD_OK);
        CHECK_EQ(check_bf16(g_o1, h_o1), 0ll);

        /* attn2 */
        std::vector<uint16_t> h_o2((size_t)M * H * 512, 0xffff), g_o2((size_t)M * H * 512, 0xffff);
        DevMem d_o2(g_o2.data(), (int64_t)g_o2.size() * 2, st);
        std::vector<RadParam> P2 = {
            RAD_INT("M", M), RAD_INT("heads", H), RAD_INT("latent_dim", 512),
            RAD_INT("rope_dim", 64), RAD_INT("block_size", 1), RAD_F64("scale", 0.0625),
            RAD_STR("dtype", "bf16"), RAD_STR("kv_fmt", fnm), RAD_INT("block_size_b", 1),
        };
        auto mkT2 = [&](void* qp, void* qbp, void* kvap, void* slap, void* lnap,
                        void* kvbp, void* slbp, void* lnbp, void* op) {
            return std::vector<RadTensor>{
                rad_tensor(qp, RAD_BF16, { M, H, 512 }, { (int64_t)H * 512, 512, 1 }),
                rad_tensor((uint16_t*)qbp + 192, RAD_BF16, { M, H, 64 }, { (int64_t)H * 256, 256, 1 }),
                rad_tensor(kvap, kdt, { nA, 1, 1, row_elems }, { row_elems, row_elems, row_elems, 1 }),
                rad_tensor(slap, RAD_I32, { M, nA }, { nA, 1 }),
                rad_tensor(lnap, RAD_I32, { M }, { 1 }),
                rad_tensor(kvbp, kdt, { nB, 1, 1, row_elems }, { row_elems, row_elems, row_elems, 1 }),
                rad_tensor(slbp, RAD_I32, { M, 129 }, { 129, 1 }),
                rad_tensor(lnbp, RAD_I32, { M }, { 1 }),
                rad_tensor(op, RAD_BF16, { M, H, 512 }, { (int64_t)H * 512, 512, 1 }),
            };
        };
        auto T2h = mkT2(q.data(), qb.data(), h_cA.data(), sla.data(), lna.data(),
                        h_cB.data(), slb.data(), lnb.data(), h_o2.data());
        auto A2h = make_args(T2h, P2);
        REQUIRE_EQ(a2r->launch(&A2h, nullptr), RAD_OK);
        auto T2d = mkT2(d_q.p, d_qb.p, d_cA.p, d_sla.p, d_lna.p, d_cB.p, d_slb.p, d_lnb.p, d_o2.p);
        auto A2d0 = make_args(T2d, P2);
        const int64_t sb2 = a2d->scratch ? a2d->scratch(&A2d0) : 0;
        DevMem scr2(nullptr, sb2, st);
        auto A2d = make_args(T2d, P2, sb2 ? scr2.p : nullptr, sb2);
        REQUIRE_EQ(a2d->launch(&A2d, st), RAD_OK);
        REQUIRE_EQ(rad_memcpy_async(g_o2.data(), d_o2.p, (int64_t)g_o2.size() * 2, st), RAD_OK);
        REQUIRE_EQ(rad_stream_sync(st), RAD_OK);
        CHECK_EQ(check_bf16(g_o2, h_o2), 0ll);
    }
    dlclose(so);
}

TEST(glmloop_attn2_wmma_prefill_and_empty_banks_match_reference) {
    if (!have_card()) SKIP("no gfx12 card");
    void* so = dlopen(glmloop_lib_path(), RTLD_NOW | RTLD_LOCAL);
    REQUIRE(so != nullptr);
    const RadKernelInfo* a2d = find_row(so, "glmloop_mla_attn2");
    const RadKernelInfo* a2r = find_row(so, "ref_glmloop_mla_attn2");
    REQUIRE(a2d && a2r);

    RadStreamGuard sg;
    RadStream st = sg.stream;

    const int M = 64, H = 64, KA = 256, KB = 129;
    std::vector<uint16_t> q((size_t)M * H * 512), qb((size_t)M * H * 256);
    std::vector<uint16_t> kva((size_t)KA * 576), kvb((size_t)128 * 576);
    for (auto& v : q) v = rad_f32_to_bf16(nrand());
    for (auto& v : qb) v = rad_f32_to_bf16(nrand());
    for (auto& v : kva) v = rad_f32_to_bf16(nrand());
    for (auto& v : kvb) v = rad_f32_to_bf16(nrand());

    std::vector<int32_t> sla((size_t)M * KA), slb((size_t)M * KB), lna(M), lnb(M);
    for (int r = 0; r < M; ++r) {
        for (int k = 0; k < KA; ++k) sla[(size_t)r * KA + k] = (k == 5) ? -1 : k;
        for (int k = 0; k < KB; ++k) slb[(size_t)r * KB + k] = (k < 128) ? k : 9999;
        lna[r] = (r % 5 == 0) ? 0 : (r % 4 == 0 ? 17 : KA);
        lnb[r] = (r % 5 == 0 || r % 7 == 0) ? 0 : 128;
    }

    std::vector<uint16_t> h_o((size_t)M * H * 512, 0xffff), g_o((size_t)M * H * 512, 0xffff);
    std::vector<RadParam> P = {
        RAD_INT("M", M), RAD_INT("heads", H), RAD_INT("latent_dim", 512),
        RAD_INT("rope_dim", 64), RAD_INT("block_size", 1), RAD_F64("scale", 0.0625),
        RAD_STR("dtype", "bf16"), RAD_STR("kv_dtype", "bf16"), RAD_INT("block_size_b", 1),
    };
    auto mk = [&](void* qp, void* qbp, void* ap, void* sap, void* lap,
                  void* bp, void* sbp, void* lbp, void* op) {
        return std::vector<RadTensor>{
            rad_tensor(qp, RAD_BF16, { M, H, 512 }, { (int64_t)H * 512, 512, 1 }),
            rad_tensor((uint16_t*)qbp + 192, RAD_BF16, { M, H, 64 }, { (int64_t)H * 256, 256, 1 }),
            rad_tensor(ap, RAD_BF16, { KA, 1, 1, 576 }, { 576, 576, 576, 1 }),
            rad_tensor(sap, RAD_I32, { M, KA }, { KA, 1 }),
            rad_tensor(lap, RAD_I32, { M }, { 1 }),
            rad_tensor(bp, RAD_BF16, { 128, 1, 1, 576 }, { 576, 576, 576, 1 }),
            rad_tensor(sbp, RAD_I32, { M, KB }, { KB, 1 }),
            rad_tensor(lbp, RAD_I32, { M }, { 1 }),
            rad_tensor(op, RAD_BF16, { M, H, 512 }, { (int64_t)H * 512, 512, 1 }),
        };
    };
    auto Th = mk(q.data(), qb.data(), kva.data(), sla.data(), lna.data(),
                 kvb.data(), slb.data(), lnb.data(), h_o.data());
    auto Ah = make_args(Th, P);
    REQUIRE_EQ(a2r->launch(&Ah, nullptr), RAD_OK);

    DevMem dq(q.data(), (int64_t)q.size() * 2, st), dqb(qb.data(), (int64_t)qb.size() * 2, st),
           da(kva.data(), (int64_t)kva.size() * 2, st), db(kvb.data(), (int64_t)kvb.size() * 2, st),
           dsa(sla.data(), (int64_t)sla.size() * 4, st), dsb(slb.data(), (int64_t)slb.size() * 4, st),
           dla(lna.data(), (int64_t)lna.size() * 4, st), dlb(lnb.data(), (int64_t)lnb.size() * 4, st),
           dout(g_o.data(), (int64_t)g_o.size() * 2, st);
    auto Td = mk(dq.p, dqb.p, da.p, dsa.p, dla.p, db.p, dsb.p, dlb.p, dout.p);
    auto Ad = make_args(Td, P);
    REQUIRE_EQ(a2d->launch(&Ad, st), RAD_OK);
    REQUIRE_EQ(rad_memcpy_async(g_o.data(), dout.p, (int64_t)g_o.size() * 2, st), RAD_OK);
    REQUIRE_EQ(rad_stream_sync(st), RAD_OK);
    CHECK_EQ(check_bf16(g_o, h_o, 1.5e-2, 6e-3), 0ll);
    dlclose(so);
}

TEST(glmloop_gate_blend_and_dflash2_attn_h64_match_reference) {
    if (!have_card()) SKIP("no gfx12 card");
    void* so = dlopen(glmloop_lib_path(), RTLD_NOW | RTLD_LOCAL);
    REQUIRE(so != nullptr);
    const RadKernelInfo* gd = find_row(so, "glmloop_gate");
    const RadKernelInfo* gr = find_row(so, "ref_glmloop_gate");
    const RadKernelInfo* bd = find_row(so, "glmloop_blend");
    const RadKernelInfo* br = find_row(so, "ref_glmloop_blend");
    const RadKernelInfo* h64_bf16 = find_row(so, "glmloop_attn_paged_h64_gqa8_bf16");
    const RadKernelInfo* h64_i8 = find_row(so, "glmloop_attn_paged_h64_gqa8_i8");
    auto h64_ref = (RadLaunchFn)dlsym(so, "glmloop_ref_attn_h64");
    REQUIRE(gd && gr && bd && br && h64_bf16 && h64_i8 && h64_ref);

    RadStreamGuard sg;
    RadStream st = sg.stream;

    /* Gate */
    {
        const int M = 7, n = 6144;
        std::vector<uint16_t> x((size_t)M * n), w(n);
        for (auto& v : x) v = rad_f32_to_bf16(nrand());
        for (auto& v : w) v = rad_f32_to_bf16(nrand() / std::sqrt((float)n));
        uint16_t b = rad_f32_to_bf16(0.25f);
        std::vector<float> ref_be(M, -1.0f), dev_be(M, -1.0f);
        std::vector<RadParam> P = { RAD_INT("M", M), RAD_INT("n", n),
                                    RAD_F64("eps", 1.1920929e-7), RAD_STR("dtype", "bf16") };
        auto mk = [&](void* xp, void* wp, void* bp, void* bep) {
            return std::vector<RadTensor>{
                rad_tensor(xp, RAD_BF16, { M, n }, { n, 1 }),
                rad_tensor(wp, RAD_BF16, { 1, n }, { n, 1 }),
                rad_tensor(bp, RAD_BF16, { 1 }, { 1 }),
                rad_tensor(bep, RAD_F32, { M }, { 1 }),
            };
        };
        auto Th = mk(x.data(), w.data(), &b, ref_be.data());
        auto Ah = make_args(Th, P);
        REQUIRE_EQ(gr->launch(&Ah, nullptr), RAD_OK);
        DevMem dx(x.data(), (int64_t)x.size() * 2, st), dw(w.data(), (int64_t)w.size() * 2, st),
               db(&b, 2, st), dbe(nullptr, (int64_t)dev_be.size() * 4, st);
        auto Td = mk(dx.p, dw.p, db.p, dbe.p);
        auto Ad = make_args(Td, P);
        REQUIRE_EQ(gd->launch(&Ad, st), RAD_OK);
        REQUIRE_EQ(rad_memcpy_async(dev_be.data(), dbe.p, (int64_t)dev_be.size() * 4, st), RAD_OK);
        REQUIRE_EQ(rad_stream_sync(st), RAD_OK);
        for (int r = 0; r < M; ++r) CHECK(std::fabs(dev_be[r] - ref_be[r]) <= 1e-5f);
    }

    /* Blend (byte-exact) */
    {
        const int M = 5, n = 6144;
        std::vector<uint16_t> h((size_t)M * n), x((size_t)M * n);
        std::vector<float> beta = { 0.0f, 1.0f, 0.25f, 0.5f, 0.875f };
        for (auto& v : h) v = rad_f32_to_bf16(nrand() * 3.0f);
        for (auto& v : x) v = rad_f32_to_bf16(nrand() * 3.0f);
        std::vector<uint16_t> hr = h, hd(h.size(), 0);
        std::vector<RadParam> P = { RAD_INT("M", M), RAD_INT("n", n), RAD_STR("dtype", "bf16") };
        auto mk = [&](void* hp, void* xp, void* bp) {
            return std::vector<RadTensor>{
                rad_tensor(hp, RAD_BF16, { M, n }, { n, 1 }),
                rad_tensor(xp, RAD_BF16, { M, n }, { n, 1 }),
                rad_tensor(bp, RAD_F32, { M }, { 1 }),
            };
        };
        auto Th = mk(hr.data(), x.data(), beta.data());
        auto Ah = make_args(Th, P);
        REQUIRE_EQ(br->launch(&Ah, nullptr), RAD_OK);
        DevMem dh(h.data(), (int64_t)h.size() * 2, st), dx(x.data(), (int64_t)x.size() * 2, st),
               dbe(beta.data(), (int64_t)beta.size() * 4, st);
        auto Td = mk(dh.p, dx.p, dbe.p);
        auto Ad = make_args(Td, P);
        REQUIRE_EQ(bd->launch(&Ad, st), RAD_OK);
        REQUIRE_EQ(rad_memcpy_async(hd.data(), dh.p, (int64_t)hd.size() * 2, st), RAD_OK);
        REQUIRE_EQ(rad_stream_sync(st), RAD_OK);
        CHECK(hd == hr);
    }

    /* DFlash2 attn_paged head_dim=64 gqa=8 (bf16 and i8) */
    for (bool i8 : { false, true }) {
        const int rows = 8, kv_heads = 6, q_heads = 48, ctx_len = 256, n_blocks = 20;
        const int slot_e = i8 ? 132 : 128;
        std::vector<uint16_t> q((size_t)rows * q_heads * 64);
        for (auto& v : q) v = rad_f32_to_bf16(nrand() * 0.8f);
        std::vector<uint8_t> kv((size_t)n_blocks * kv_heads * 16 * slot_e * (i8 ? 1 : 2));
        if (i8) {
            for (int b = 0; b < n_blocks; ++b)
                for (int kh = 0; kh < kv_heads; ++kh)
                    for (int t = 0; t < 16; ++t) {
                        int8_t* rp = (int8_t*)kv.data() + (((size_t)b * kv_heads + kh) * 16 + t) * 132;
                        for (int d = 0; d < 128; ++d) rp[d] = (int8_t)(int)(nrand() * 40.0f);
                        const uint16_t ks = rad_f32_to_f16(0.02f), vs = rad_f32_to_f16(0.02f);
                        std::memcpy(rp + 128, &ks, 2);
                        std::memcpy(rp + 130, &vs, 2);
                    }
        } else {
            uint16_t* kp = (uint16_t*)kv.data();
            for (size_t i = 0; i < kv.size() / 2; ++i) kp[i] = rad_f32_to_bf16(nrand() * 0.8f);
        }
        std::vector<int32_t> bt(16), su = { ctx_len };
        for (int i = 0; i < 16; ++i) bt[i] = (i * 5 + 1) % n_blocks;
        std::vector<uint16_t> orf((size_t)rows * q_heads * 64, 0), odv(orf.size(), 0);
        std::vector<RadParam> P = {
            RAD_INT("head_dim", 64), RAD_INT("gqa", 8), RAD_INT("block_size", 16),
            RAD_INT("causal", 0), RAD_INT("window", 2048),
            RAD_STR("q_dtype", "bf16"), RAD_STR("kv_dtype", i8 ? "i8" : "bf16"),
        };
        auto mk = [&](void* qp, void* kvp, void* btp, void* sup, void* op) {
            RadTensor none{};
            return std::vector<RadTensor>{
                rad_tensor(qp, RAD_BF16, { rows, q_heads, 64 }, { q_heads * 64, 64, 1 }),
                rad_tensor(kvp, i8 ? RAD_I8 : RAD_BF16, { n_blocks, kv_heads, 16, slot_e },
                           { kv_heads * 16 * slot_e, 16 * slot_e, slot_e, 1 }),
                rad_tensor(btp, RAD_I32, { 1, 16 }, { 16, 1 }),
                rad_tensor(sup, RAD_I32, { 1 }, { 1 }),
                none, none, none,
                rad_tensor(op, RAD_BF16, { rows, q_heads, 64 }, { q_heads * 64, 64, 1 }),
            };
        };
        auto Th = mk(q.data(), kv.data(), bt.data(), su.data(), orf.data());
        auto Ah = make_args(Th, P);
        REQUIRE_EQ(h64_ref(&Ah, nullptr), RAD_OK);
        DevMem dq(q.data(), (int64_t)q.size() * 2, st), dkv(kv.data(), (int64_t)kv.size(), st),
               dbt(bt.data(), (int64_t)bt.size() * 4, st), dsu(su.data(), 4, st),
               dout(nullptr, (int64_t)odv.size() * 2, st);
        auto Td = mk(dq.p, dkv.p, dbt.p, dsu.p, dout.p);
        auto Ad = make_args(Td, P);
        REQUIRE_EQ((i8 ? h64_i8 : h64_bf16)->launch(&Ad, st), RAD_OK);
        REQUIRE_EQ(rad_memcpy_async(odv.data(), dout.p, (int64_t)odv.size() * 2, st), RAD_OK);
        REQUIRE_EQ(rad_stream_sync(st), RAD_OK);
        CHECK_EQ(check_bf16(odv, orf, 1.6e-2, 1.6e-2), 0ll);
    }
    dlclose(so);
}

RAD_TEST_MAIN()
