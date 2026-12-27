/* glmloop.h -- GLM-5.4 loop kernels, a kernel plugin beside libr4d.
 *
 * Five custom ops, each with a gfx12 device row and a host reference row:
 *   glm_loop_kv_store   stores [latent 512 | k_rope 64] bf16 into paged cache with separate
 *                       latent|rope scales (i8_split, i8_g64, fp8_*, i6r_*, i4r_*, mxfp4_r8).
 *   glm_loop_mla_attn1  single-bank sparse absorbed MLA over any GlmLoopKvFmt cache (Pass 1).
 *   glm_loop_mla_attn2  two-bank absorbed MLA under ONE softmax over any GlmLoopKvFmt (Pass 2).
 *   glm_loop_gate       beta = sigmoid(w . rmsnorm(x, eps) + b), one f32 per row.
 *   glm_loop_blend      h = x_in + beta * (h - x_in) in place, f32 math, one bf16 rounding.
 * Plus two standard attn_paged rows (head_dim=64, gqa=8, block_size=16, bf16/i8) for DFlash2.
 */
#ifndef GLMLOOP_H
#define GLMLOOP_H

#include <rad_abi.h>
#include <rad_plugin.h>
#include <rad_types.h>
#include "glmloop_kv_fmt.h"

#include <stdint.h>

enum {
    GLMLOOP_OP_ATTN2    = 0,
    GLMLOOP_OP_GATE     = 1,
    GLMLOOP_OP_BLEND    = 2,
    GLMLOOP_OP_KV_STORE = 3,
    GLMLOOP_OP_ATTN1    = 4,
    GLMLOOP_N_OPS       = 5,
};

struct GlmLoopBank {
    const void*    kv;
    const int32_t* slots;
    const int32_t* len;
    int64_t pages, bs, max_sel;
    int64_t kv_p, kv_t;       /* element strides (bf16 elems for BF16, bytes for quantized) */
    int64_t sl_r, sl_c, ln_s;
};

struct GlmLoopKvStoreCall {
    const uint16_t* kv;       /* [M, 576] bf16: [latent 512 | k_rope 64] */
    const int32_t*  sm;       /* [M] i32 slot_mapping */
    void*           cache;    /* [pages, 1, bs, row_elems] */
    int64_t M, L, R, pages, bs;
    int64_t kv_r, sm_s, c_p, c_t;
    int     kv_fmt;
};

struct GlmLoopAttn2Call {
    const uint16_t* q;
    const uint16_t* q_rope;
    uint16_t*       out;
    int64_t M, heads, L, R;
    int64_t q_r, q_h, qr_r, qr_h, o_r, o_h;
    float   scale;
    int     kv_fmt;
    bool    two_bank;
    GlmLoopBank a, b;
};

struct GlmLoopGateCall {
    const uint16_t* x;
    const void*     w;
    const void*     b;
    float*          beta;
    int64_t M, n, x_ld, beta_s;
    bool    w_f32, b_f32;
    float   eps;
};

struct GlmLoopBlendCall {
    uint16_t*       h;
    const uint16_t* x;
    const float*    beta;
    int64_t M, n, h_ld, x_ld, beta_s;
};

struct GlmLoopAttnH64Call {
    const uint16_t* q;
    const void*     kv;
    const int32_t*  bt;
    const int32_t*  seqused;
    const float*    kdes;
    const float*    vdes;
    const int32_t*  cu;
    uint16_t*       out;
    int64_t rows, n_seq, kv_heads, q_heads, n_blocks, max_blocks;
    int64_t q_rs, q_hs, o_rs, o_hs;
    int64_t kv_sb, kv_sh, kv_st;
    int64_t bt_rs, bt_cs, su_s, cu_s;
    int64_t window;
    int     causal;
    float   scale;
    bool    i8;
};

/* glmloop.cpp */
int                  glmloop_schema_count(void);
const RadOpSchema*   glmloop_schema_at(int i);
RadKernelInfo        glmloop_row(int op, RadLaunchFn launch, RadScratchFn scratch);
RadKernelInfo        glmloop_attn_h64_row(bool i8, RadLaunchFn launch);
int                  glmloop_kv_store_args(const RadArgs* a, GlmLoopKvStoreCall* out);
int                  glmloop_attn1_args(const RadArgs* a, GlmLoopAttn2Call* out);
int                  glmloop_attn2_args(const RadArgs* a, GlmLoopAttn2Call* out);
int                  glmloop_gate_args(const RadArgs* a, GlmLoopGateCall* out);
int                  glmloop_blend_args(const RadArgs* a, GlmLoopBlendCall* out);
int                  glmloop_attn_h64_args(const RadArgs* a, bool i8, GlmLoopAttnH64Call* out);

/* ref_glmloop.cpp */
int glmloop_ref_kv_store(const RadArgs* a, RadStream s);
int glmloop_ref_attn1(const RadArgs* a, RadStream s);
int glmloop_ref_attn2(const RadArgs* a, RadStream s);
int glmloop_ref_gate(const RadArgs* a, RadStream s);
int glmloop_ref_blend(const RadArgs* a, RadStream s);
extern "C" int glmloop_ref_attn_h64(const RadArgs* a, RadStream s);

/* glmloop.hip */
extern "C" {
int     glmloop_kv_store_launch(const RadArgs* a, RadStream s);
int64_t glmloop_attn1_scratch(const RadArgs* a);
int     glmloop_attn1_launch(const RadArgs* a, RadStream s);
int64_t glmloop_attn2_scratch(const RadArgs* a);
int     glmloop_attn2_launch(const RadArgs* a, RadStream s);
int     glmloop_gate_launch(const RadArgs* a, RadStream s);
int     glmloop_blend_launch(const RadArgs* a, RadStream s);
int     glmloop_attn_h64_bf16_launch(const RadArgs* a, RadStream s);
int     glmloop_attn_h64_i8_launch(const RadArgs* a, RadStream s);
}

#endif /* GLMLOOP_H */
