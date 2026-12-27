/* glmloop.cpp -- schemas, rows and argument readers of the glmloop plugin. Pure host code. */
#include "glmloop.h"

#include <cmath>
#include <cstring>

namespace {

#define PI(k)  { (k), RAD_P_INT, RAD_REQUIRED, 0 }
#define PF(k)  { (k), RAD_P_F64, RAD_REQUIRED, 0 }
#define PS(k)  { (k), RAD_P_STR, RAD_REQUIRED, 0 }
#define PIO(k) { (k), RAD_P_INT, RAD_OPTIONAL, 0 }
#define PSO(k) { (k), RAD_P_STR, RAD_OPTIONAL, 0 }
const RadParamSpec kAttn2Params[] = {
    PI("M"), PI("heads"), PI("latent_dim"), PI("rope_dim"), PI("block_size"), PF("scale"),
    PS("dtype"), PSO("kv_dtype"), PIO("block_size_b"), PSO("kv_fmt"),
};
const RadParamSpec kAttn1Params[] = {
    PI("M"), PI("heads"), PI("latent_dim"), PI("rope_dim"), PI("block_size"), PF("scale"),
    PS("dtype"), PSO("kv_dtype"), PSO("kv_fmt"),
};
const RadParamSpec kKvStoreParams[] = {
    PI("M"), PI("latent_dim"), PI("rope_dim"), PI("block_size"), PS("kv_fmt"),
};
const RadParamSpec kGateParams[]  = { PI("M"), PI("n"), PF("eps"), PS("dtype") };
const RadParamSpec kBlendParams[] = { PI("M"), PI("n"), PS("dtype") };
#undef PIO
#undef PSO
#undef PI
#undef PF
#undef PS

const RadOperandSpec kAttn2Operands[] = {
    { "q",       RAD_OPD_IN,  0 },
    { "q_rope",  RAD_OPD_IN,  0 },
    { "kv_a",    RAD_OPD_IN,  0 },
    { "slots_a", RAD_OPD_IN,  0 },
    { "len_a",   RAD_OPD_IN,  0 },
    { "kv_b",    RAD_OPD_IN,  0 },
    { "slots_b", RAD_OPD_IN,  0 },
    { "len_b",   RAD_OPD_IN,  0 },
    { "out",     RAD_OPD_OUT, 0 },
};
const RadOperandSpec kAttn1Operands[] = {
    { "q",       RAD_OPD_IN,  0 },
    { "q_rope",  RAD_OPD_IN,  0 },
    { "kv_a",    RAD_OPD_IN,  0 },
    { "slots_a", RAD_OPD_IN,  0 },
    { "len_a",   RAD_OPD_IN,  0 },
    { "out",     RAD_OPD_OUT, 0 },
};
const RadOperandSpec kKvStoreOperands[] = {
    { "kv",           RAD_OPD_IN,    0 },
    { "slot_mapping", RAD_OPD_IN,    0 },
    { "cache",        RAD_OPD_INOUT, 0 },
};
const RadOperandSpec kGateOperands[] = {
    { "x",    RAD_OPD_IN,     0 },
    { "w",    RAD_OPD_WEIGHT, 0 },
    { "b",    RAD_OPD_WEIGHT, 0 },
    { "beta", RAD_OPD_OUT,    0 },
};
const RadOperandSpec kBlendOperands[] = {
    { "h",    RAD_OPD_INOUT, 0 },
    { "x_in", RAD_OPD_IN,    0 },
    { "beta", RAD_OPD_IN,    0 },
};

const RadOpSchema kSchemas[GLMLOOP_N_OPS] = {
    { "glm_loop_mla_attn2", kAttn2Params, 10, kAttn2Operands, 9,
      "GLM-5.4 loop second pass: absorbed MLA MQA over two KV banks under one f32 softmax. "
      "Supports bf16 and split latent|rope quantized formats (i8_split, i8_g64, fp8_*, i6r_*, "
      "i4r_*, mxfp4_r8) via kv_fmt (or kv_dtype)." },
    { "glm_loop_gate", kGateParams, 4, kGateOperands, 4,
      "GLM-5.4 loop gate: beta [M] f32 = sigmoid(dot(w, x / sqrt(mean(x^2) + eps)) + b) over x "
      "[M, n] bf16, w n elements and b one (bf16 or f32 weights); f32 math." },
    { "glm_loop_blend", kBlendParams, 3, kBlendOperands, 3,
      "GLM-5.4 loop blend: h = x_in + beta * (h - x_in) in place, h and x_in [M, n] bf16, beta "
      "[M] f32; f32 math, one bf16 rounding, no FMA." },
    { "glm_loop_kv_store", kKvStoreParams, 5, kKvStoreOperands, 3,
      "GLM-5.4 MLA KV store: quantizes [latent 512 | k_rope 64] bf16 with separate latent and "
      "rope scales (plus optional 512/64-pt signed Hadamard rotation and group scales) and "
      "scatters into paged cache at slot_mapping[m]." },
    { "glm_loop_mla_attn1", kAttn1Params, 9, kAttn1Operands, 6,
      "GLM-5.4 first pass: single-bank sparse absorbed MLA MQA over any GlmLoopKvFmt cache "
      "(bf16, i8_split, i8_g64, fp8_*, i6r_*, i4r_*, mxfp4_r8), f32 online softmax." },
};

const RadConstraint kAttnC[] = {
    RAD_CGE("M", 1),           RAD_CLE("M", 65535),         RAD_CEQ("latent_dim", 512),
    RAD_CEQ("rope_dim", 64),   RAD_CGE("heads", 1),         RAD_CLE("heads", 64),
    RAD_CGE("block_size", 1),  RAD_CLE("block_size", 256),  RAD_CIN("dtype", "bf16"),
};
const RadConstraint kKvStoreC[] = {
    RAD_CGE("M", 1),           RAD_CLE("M", 65535),         RAD_CEQ("latent_dim", 512),
    RAD_CEQ("rope_dim", 64),   RAD_CGE("block_size", 1),    RAD_CLE("block_size", 256),
};
const RadConstraint kGateC[] = {
    RAD_CGE("M", 1), RAD_CLE("M", 65535), RAD_CGE("n", 1), RAD_CIN("dtype", "bf16"),
};
const RadConstraint kBlendC[] = {
    RAD_CGE("M", 1), RAD_CLE("M", 65535), RAD_CGE("n", 1), RAD_CIN("dtype", "bf16"),
};
const RadConstraint kAttnH64Bf16C[] = {
    RAD_CEQ("head_dim", 64), RAD_CEQ("gqa", 8), RAD_CEQ("block_size", 16),
    RAD_CGE("window", 0), RAD_CGE("causal", 0),
    RAD_CIN("q_dtype", "bf16"), RAD_CIN("kv_dtype", "bf16"),
};
const RadConstraint kAttnH64I8C[] = {
    RAD_CEQ("head_dim", 64), RAD_CEQ("gqa", 8), RAD_CEQ("block_size", 16),
    RAD_CGE("window", 0), RAD_CGE("causal", 0),
    RAD_CIN("q_dtype", "bf16"), RAD_CIN("kv_dtype", "i8"),
};

bool head_mat(const RadTensor* t, int64_t M, int64_t heads, int64_t dim, int64_t* rs, int64_t* hs) {
    if (!t || t->dtype != RAD_BF16 || t->shape[0] < M) return false;
    if (t->rank == 3) {
        if (t->shape[1] != heads || t->shape[2] != dim || t->stride[2] != 1 ||
            t->stride[1] < dim || t->stride[0] < heads * t->stride[1])
            return false;
        *rs = t->stride[0];
        *hs = t->stride[1];
        return true;
    }
    if (t->rank == 2) {
        if (t->shape[1] != heads * dim || t->stride[1] != 1 || t->stride[0] < heads * dim) return false;
        *rs = t->stride[0];
        *hs = dim;
        return true;
    }
    return false;
}

bool cache_dtype_ok(uint32_t dt, int fmt) {
    if (fmt == GLMLOOP_KV_BF16) return dt == RAD_BF16;
    if (dt == RAD_U8) return true;
    return dt == glmloop_kv_group_dtype(fmt);
}

int parse_attn_fmt(const RadArgs* a) {
    const char* f = rad_args_gets_or(a, "kv_fmt", nullptr);
    if (f && *f) return glmloop_kv_fmt_parse(f);
    const char* kvd = rad_args_gets_or(a, "kv_dtype", "bf16");
    return glmloop_kv_fmt_parse(kvd);
}

int bank(const RadTensor* kv, const RadTensor* sl, const RadTensor* ln, int64_t M, int64_t bs,
         int fmt, GlmLoopBank* b) {
    if (!cache_dtype_ok(kv->dtype, fmt)) return RAD_E_DTYPE;
    if (sl->dtype != RAD_I32 || ln->dtype != RAD_I32) return RAD_E_DTYPE;
    const int64_t row_elems = glmloop_kv_tensor_row_elems(fmt);
    if (kv->rank != 4 || kv->shape[0] < 1 || kv->shape[1] != 1 || kv->shape[2] != bs ||
        kv->shape[3] < row_elems || kv->stride[3] != 1 || kv->stride[2] < row_elems ||
        kv->stride[0] < bs * kv->stride[2])
        return RAD_E_SHAPE;
    if (sl->rank != 2 || sl->shape[0] < M || sl->shape[1] < 1 || sl->stride[1] < 1 ||
        sl->stride[0] < sl->shape[1] * sl->stride[1])
        return RAD_E_SHAPE;
    if (ln->rank != 1 || ln->shape[0] < M || ln->stride[0] < 1) return RAD_E_SHAPE;
    b->kv = kv->data;
    b->slots = (const int32_t*)sl->data;
    b->len = (const int32_t*)ln->data;
    b->bs = bs;
    b->pages = kv->shape[0];
    b->max_sel = sl->shape[1];
    b->kv_p = kv->stride[0];
    b->kv_t = kv->stride[2];
    b->sl_r = sl->stride[0];
    b->sl_c = sl->stride[1];
    b->ln_s = ln->stride[0];
    return RAD_OK;
}

bool rows_bf16(const RadTensor* t, int64_t M, int64_t n) {
    return t && t->dtype == RAD_BF16 && t->rank == 2 && t->shape[0] >= M && t->shape[1] == n &&
           t->stride[1] == 1 && t->stride[0] >= n;
}

int64_t vec_f32(const RadTensor* t, int64_t M) {
    if (!t || t->dtype != RAD_F32 || t->shape[0] < M) return 0;
    if (t->rank == 1) return t->stride[0] >= 1 ? t->stride[0] : 0;
    if (t->rank == 2 && t->shape[1] == 1) return t->stride[0] >= 1 ? t->stride[0] : 0;
    return 0;
}

}  /* namespace */

int glmloop_schema_count() { return GLMLOOP_N_OPS; }
const RadOpSchema* glmloop_schema_at(int i) {
    return i >= 0 && i < GLMLOOP_N_OPS ? &kSchemas[i] : nullptr;
}

RadKernelInfo glmloop_row(int op, RadLaunchFn launch, RadScratchFn scratch) {
    RadKernelInfo r{};
    r.domain = RAD_DOMAIN_DEVICE;
    r.priority = 100;
    r.launch = launch;
    r.scratch = scratch;
    switch (op) {
    case GLMLOOP_OP_ATTN2:
        r.name = "glmloop_mla_attn2";
        r.op = "glm_loop_mla_attn2";
        r.family = "attn";
        r.computes = "two-bank absorbed MLA MQA, one softmax, over bf16 or split/rotated low-bit caches";
        r.shape = "latent_dim=512, rope_dim=64, heads<=64, block sizes 1..256";
        r.dtypes = "bf16 q/out, bf16|i8_split|i8_g64|fp8_*|i6r_*|i4r_*|mxfp4_r8 caches, f32 softmax";
        r.constraints = kAttnC;
        r.n_constraints = (int)(sizeof kAttnC / sizeof kAttnC[0]);
        break;
    case GLMLOOP_OP_ATTN1:
        r.name = "glmloop_mla_attn1";
        r.op = "glm_loop_mla_attn1";
        r.family = "attn";
        r.computes = "single-bank sparse absorbed MLA MQA over bf16 or split/rotated low-bit caches";
        r.shape = "latent_dim=512, rope_dim=64, heads<=64, block sizes 1..256";
        r.dtypes = "bf16 q/out, bf16|i8_split|i8_g64|fp8_*|i6r_*|i4r_*|mxfp4_r8 caches, f32 softmax";
        r.constraints = kAttnC;
        r.n_constraints = (int)(sizeof kAttnC / sizeof kAttnC[0]);
        break;
    case GLMLOOP_OP_KV_STORE:
        r.name = "glmloop_kv_store";
        r.op = "glm_loop_kv_store";
        r.family = "kv";
        r.computes = "quantize [latent 512 | rope 64] bf16 with separate latent|rope scales and scatter to paged cache";
        r.shape = "latent_dim=512, rope_dim=64, block sizes 1..256";
        r.dtypes = "bf16 in, i32 slots, i8_split|i8_g64|fp8_*|i6r_*|i4r_*|mxfp4_r8 paged cache";
        r.constraints = kKvStoreC;
        r.n_constraints = (int)(sizeof kKvStoreC / sizeof kKvStoreC[0]);
        break;
    case GLMLOOP_OP_GATE:
        r.name = "glmloop_gate";
        r.op = "glm_loop_gate";
        r.family = "norm";
        r.computes = "sum of squares and w . x in one pass, a workgroup a row; sigmoid of the "
                     "normed dot plus bias";
        r.shape = "any n";
        r.dtypes = "bf16 x, bf16/f32 w and b, f32 beta";
        r.constraints = kGateC;
        r.n_constraints = (int)(sizeof kGateC / sizeof kGateC[0]);
        break;
    case GLMLOOP_OP_BLEND:
        r.name = "glmloop_blend";
        r.op = "glm_loop_blend";
        r.family = "elementwise";
        r.computes = "h = x_in + beta (h - x_in), a thread an element";
        r.shape = "any n";
        r.dtypes = "bf16 h/x_in, f32 beta, f32 math";
        r.constraints = kBlendC;
        r.n_constraints = (int)(sizeof kBlendC / sizeof kBlendC[0]);
        break;
    default:
        return RadKernelInfo{};
    }
    return r;
}

RadKernelInfo glmloop_attn_h64_row(bool i8, RadLaunchFn launch) {
    RadKernelInfo r{};
    r.domain = RAD_DOMAIN_DEVICE;
    r.priority = 100;
    r.launch = launch;
    r.scratch = nullptr;
    r.name = i8 ? "glmloop_attn_paged_h64_gqa8_i8" : "glmloop_attn_paged_h64_gqa8_bf16";
    r.op = "attn_paged";
    r.family = "attn";
    r.computes = "paged attention for GLM-5.4-DFlash2: head_dim=64, gqa=8, block_size=16, "
                 "causal or non-causal, any sliding window; 8 waves/workgroup (1 wave/head) "
                 "sharing 16-token KV pages in LDS, exact f32 online softmax";
    r.shape = "head_dim=64, gqa=8, block_size=16, window>=0, causal 0|1";
    r.dtypes = i8 ? "bf16 q/out, i8 KV cache (+f16 K/V scales), f32 softmax"
                  : "bf16 q/out, bf16 KV cache, f32 softmax";
    r.constraints = i8 ? kAttnH64I8C : kAttnH64Bf16C;
    r.n_constraints = (int)(sizeof kAttnH64Bf16C / sizeof kAttnH64Bf16C[0]);
    return r;
}

int glmloop_kv_store_args(const RadArgs* a, GlmLoopKvStoreCall* out) {
    if (!a || !out || a->n_t < 3) return RAD_E_INVAL;
    const RadTensor* kv = rad_arg_in(a, 0);
    const RadTensor* sm = rad_arg_in(a, 1);
    const RadTensor* ca = rad_arg_in(a, 2);
    if (!kv || !sm || !ca) return RAD_E_INVAL;
    const int fmt = glmloop_kv_fmt_parse(rad_args_gets_or(a, "kv_fmt", ""));
    if (fmt < 0) return RAD_E_DTYPE;
    const int64_t M_t = kv->rank == 2 ? kv->shape[0] : 0;
    const int64_t M_p = rad_args_geti_or(a, "M", M_t);
    const int64_t M = M_t < M_p ? M_t : M_p;
    const int64_t L = rad_args_geti_or(a, "latent_dim", 512);
    const int64_t R = rad_args_geti_or(a, "rope_dim", 64);
    const int64_t bs = rad_args_geti_or(a, "block_size", 1);
    if (L != 512 || R != 64 || M < 1 || bs < 1) return RAD_E_SHAPE;
    if (!rows_bf16(kv, M, L + R)) return RAD_E_SHAPE;
    if (sm->dtype != RAD_I32 || sm->rank != 1 || sm->shape[0] < M || sm->stride[0] < 1)
        return RAD_E_SHAPE;
    if (!cache_dtype_ok(ca->dtype, fmt)) return RAD_E_DTYPE;
    const int64_t row_elems = glmloop_kv_tensor_row_elems(fmt);
    if (ca->rank != 4 || ca->shape[0] < 1 || ca->shape[1] != 1 || ca->shape[2] != bs ||
        ca->shape[3] < row_elems || ca->stride[3] != 1 || ca->stride[2] < row_elems ||
        ca->stride[0] < bs * ca->stride[2])
        return RAD_E_SHAPE;
    GlmLoopKvStoreCall c{};
    c.kv = (const uint16_t*)kv->data;
    c.sm = (const int32_t*)sm->data;
    c.cache = ca->data;
    c.M = M;
    c.L = L;
    c.R = R;
    c.pages = ca->shape[0];
    c.bs = bs;
    c.kv_r = kv->stride[0];
    c.sm_s = sm->stride[0];
    c.c_p = ca->stride[0];
    c.c_t = ca->stride[2];
    c.kv_fmt = fmt;
    *out = c;
    return RAD_OK;
}

int glmloop_attn1_args(const RadArgs* a, GlmLoopAttn2Call* out) {
    if (!a || !out || a->n_t < 6) return RAD_E_INVAL;
    const RadTensor* q   = rad_arg_in(a, 0);
    const RadTensor* qr  = rad_arg_in(a, 1);
    const RadTensor* kva = rad_arg_in(a, 2);
    const RadTensor* sla = rad_arg_in(a, 3);
    const RadTensor* lna = rad_arg_in(a, 4);
    const RadTensor* o   = rad_arg_in(a, 5);
    if (!q || !qr || !kva || !sla || !lna || !o) return RAD_E_INVAL;
    const int fmt = parse_attn_fmt(a);
    if (fmt < 0) return RAD_E_DTYPE;
    const int64_t M_t = q->rank >= 2 ? q->shape[0] : 0;
    const int64_t M_p = rad_args_geti_or(a, "M", M_t);
    const int64_t M = M_t < M_p ? M_t : M_p;
    const int64_t heads = rad_args_geti_or(a, "heads", 0);
    const int64_t L = rad_args_geti_or(a, "latent_dim", 0), R = rad_args_geti_or(a, "rope_dim", 0);
    const int64_t bsa = rad_args_geti_or(a, "block_size", 0);
    const double scale = rad_args_getf_or(a, "scale", 0.0);
    if (q->dtype != RAD_BF16 || qr->dtype != RAD_BF16 || o->dtype != RAD_BF16) return RAD_E_DTYPE;
    if (M < 1 || heads < 1 || L != 512 || R != 64 || bsa < 1) return RAD_E_SHAPE;
    if (!std::isfinite(scale) || scale <= 0.0) return RAD_E_INVAL;
    GlmLoopAttn2Call c{};
    if (!head_mat(q, M, heads, L, &c.q_r, &c.q_h)) return RAD_E_SHAPE;
    if (!head_mat(qr, M, heads, R, &c.qr_r, &c.qr_h)) return RAD_E_SHAPE;
    if (!head_mat(o, M, heads, L, &c.o_r, &c.o_h)) return RAD_E_SHAPE;
    const int rc = bank(kva, sla, lna, M, bsa, fmt, &c.a);
    if (rc != RAD_OK) return rc;
    c.q = (const uint16_t*)q->data;
    c.q_rope = (const uint16_t*)qr->data;
    c.out = (uint16_t*)o->data;
    c.M = M;
    c.heads = heads;
    c.L = L;
    c.R = R;
    c.scale = (float)scale;
    c.kv_fmt = fmt;
    c.two_bank = false;
    *out = c;
    return RAD_OK;
}

int glmloop_attn2_args(const RadArgs* a, GlmLoopAttn2Call* out) {
    if (!a || !out || a->n_t < 9) return RAD_E_INVAL;
    const RadTensor* q = rad_arg_in(a, 0);
    const RadTensor* qr = rad_arg_in(a, 1);
    const RadTensor* o = rad_arg_in(a, 8);
    const RadTensor *kva = rad_arg_in(a, 2), *sla = rad_arg_in(a, 3), *lna = rad_arg_in(a, 4);
    const RadTensor *kvb = rad_arg_in(a, 5), *slb = rad_arg_in(a, 6), *lnb = rad_arg_in(a, 7);
    if (!q || !qr || !o || !kva || !sla || !lna || !kvb || !slb || !lnb) return RAD_E_INVAL;
    const int fmt = parse_attn_fmt(a);
    if (fmt < 0) return RAD_E_DTYPE;
    const int64_t M_t = q->rank >= 2 ? q->shape[0] : 0;
    const int64_t M_p = rad_args_geti_or(a, "M", M_t);
    const int64_t M = M_t < M_p ? M_t : M_p;
    const int64_t heads = rad_args_geti_or(a, "heads", 0);
    const int64_t L = rad_args_geti_or(a, "latent_dim", 0), R = rad_args_geti_or(a, "rope_dim", 0);
    const int64_t bsa = rad_args_geti_or(a, "block_size", 0);
    const int64_t bsb = rad_args_geti_or(a, "block_size_b", bsa);
    const double scale = rad_args_getf_or(a, "scale", 0.0);
    if (q->dtype != RAD_BF16 || qr->dtype != RAD_BF16 || o->dtype != RAD_BF16) return RAD_E_DTYPE;
    if (M < 1 || heads < 1 || L != 512 || R != 64 || bsa < 1 || bsb < 1) return RAD_E_SHAPE;
    if (!std::isfinite(scale) || scale <= 0.0) return RAD_E_INVAL;
    GlmLoopAttn2Call c{};
    if (!head_mat(q, M, heads, L, &c.q_r, &c.q_h)) return RAD_E_SHAPE;
    if (!head_mat(qr, M, heads, R, &c.qr_r, &c.qr_h)) return RAD_E_SHAPE;
    if (!head_mat(o, M, heads, L, &c.o_r, &c.o_h)) return RAD_E_SHAPE;
    int rc = bank(kva, sla, lna, M, bsa, fmt, &c.a);
    if (rc != RAD_OK) return rc;
    rc = bank(kvb, slb, lnb, M, bsb, fmt, &c.b);
    if (rc != RAD_OK) return rc;
    c.q = (const uint16_t*)q->data;
    c.q_rope = (const uint16_t*)qr->data;
    c.out = (uint16_t*)o->data;
    c.M = M;
    c.heads = heads;
    c.L = L;
    c.R = R;
    c.scale = (float)scale;
    c.kv_fmt = fmt;
    c.two_bank = true;
    *out = c;
    return RAD_OK;
}

int glmloop_gate_args(const RadArgs* a, GlmLoopGateCall* out) {
    if (!a || !out || a->n_t < 4) return RAD_E_INVAL;
    const RadTensor *x = rad_arg_in(a, 0), *w = rad_arg_in(a, 1), *b = rad_arg_in(a, 2),
                    *be = rad_arg_in(a, 3);
    if (!x || !w || !b || !be) return RAD_E_INVAL;
    const int64_t M_t = x->rank == 2 ? x->shape[0] : 0;
    const int64_t M_p = rad_args_geti_or(a, "M", M_t);
    const int64_t M = M_t < M_p ? M_t : M_p;
    const int64_t n = rad_args_geti_or(a, "n", x->rank == 2 ? x->shape[1] : 0);
    const double eps = rad_args_getf_or(a, "eps", 0.0);
    if (x->dtype != RAD_BF16 || be->dtype != RAD_F32) return RAD_E_DTYPE;
    if ((w->dtype != RAD_BF16 && w->dtype != RAD_F32) || (b->dtype != RAD_BF16 && b->dtype != RAD_F32))
        return RAD_E_DTYPE;
    if (M < 1 || n < 1 || !std::isfinite(eps) || eps < 0.0) return RAD_E_SHAPE;
    if (!rows_bf16(x, M, n) || rad_tensor_numel(w) != n || !rad_tensor_is_contiguous(w) ||
        rad_tensor_numel(b) != 1)
        return RAD_E_SHAPE;
    const int64_t bs = vec_f32(be, M);
    if (!bs) return RAD_E_SHAPE;
    GlmLoopGateCall c{};
    c.x = (const uint16_t*)x->data;
    c.w = w->data;
    c.b = b->data;
    c.beta = (float*)be->data;
    c.M = M;
    c.n = n;
    c.x_ld = x->stride[0];
    c.beta_s = bs;
    c.w_f32 = w->dtype == RAD_F32;
    c.b_f32 = b->dtype == RAD_F32;
    c.eps = (float)eps;
    *out = c;
    return RAD_OK;
}

int glmloop_blend_args(const RadArgs* a, GlmLoopBlendCall* out) {
    if (!a || !out || a->n_t < 3) return RAD_E_INVAL;
    const RadTensor *h = rad_arg_in(a, 0), *x = rad_arg_in(a, 1), *be = rad_arg_in(a, 2);
    if (!h || !x || !be) return RAD_E_INVAL;
    const int64_t M_t = h->rank == 2 ? h->shape[0] : 0;
    const int64_t M_p = rad_args_geti_or(a, "M", M_t);
    const int64_t M = M_t < M_p ? M_t : M_p;
    const int64_t n = rad_args_geti_or(a, "n", h->rank == 2 ? h->shape[1] : 0);
    if (h->dtype != RAD_BF16 || x->dtype != RAD_BF16 || be->dtype != RAD_F32) return RAD_E_DTYPE;
    if (M < 1 || n < 1 || !rows_bf16(h, M, n) || !rows_bf16(x, M, n)) return RAD_E_SHAPE;
    const int64_t bs = vec_f32(be, M);
    if (!bs) return RAD_E_SHAPE;
    GlmLoopBlendCall c{};
    c.h = (uint16_t*)h->data;
    c.x = (const uint16_t*)x->data;
    c.beta = (const float*)be->data;
    c.M = M;
    c.n = n;
    c.h_ld = h->stride[0];
    c.x_ld = x->stride[0];
    c.beta_s = bs;
    *out = c;
    return RAD_OK;
}

int glmloop_attn_h64_args(const RadArgs* a, bool i8, GlmLoopAttnH64Call* out) {
    if (!a || !out || a->n_t < 8) return RAD_E_INVAL;
    const RadTensor* q  = rad_arg_in(a, 0);
    const RadTensor* kv = rad_arg_in(a, 1);
    const RadTensor* bt = rad_arg_in(a, 2);
    const RadTensor* su = rad_arg_in(a, 3);
    const RadTensor* kd = rad_arg_in(a, 4);
    const RadTensor* vd = rad_arg_in(a, 5);
    const RadTensor* cu = rad_arg_in(a, 6);
    const RadTensor* o  = rad_arg_in(a, 7);
    if (!q || !kv || !bt || !su || !o) return RAD_E_INVAL;

    if (rad_args_geti_or(a, "head_dim", 64) != 64 || rad_args_geti_or(a, "gqa", 8) != 8 ||
        rad_args_geti_or(a, "block_size", 16) != 16)
        return RAD_E_SHAPE;
    const int64_t causal = rad_args_geti_or(a, "causal", 1);
    const int64_t window = rad_args_geti_or(a, "window", 0);
    if ((causal != 0 && causal != 1) || window < 0) return RAD_E_SHAPE;

    if (q->dtype != RAD_BF16 || o->dtype != RAD_BF16) return RAD_E_DTYPE;
    if (kv->dtype != (i8 ? (uint32_t)RAD_I8 : (uint32_t)RAD_BF16)) return RAD_E_DTYPE;
    if (bt->dtype != RAD_I32 || su->dtype != RAD_I32 || (cu && cu->dtype != RAD_I32))
        return RAD_E_DTYPE;
    if ((kd && kd->dtype != RAD_F32) || (vd && vd->dtype != RAD_F32)) return RAD_E_DTYPE;

    const int64_t slot_e = i8 ? 132 : 128;
    if (kv->rank != 4 || kv->shape[0] < 1 || kv->shape[1] < 1 || kv->shape[2] != 16 ||
        kv->shape[3] < slot_e || (i8 && kv->shape[3] != slot_e) ||
        kv->stride[3] != 1 || kv->stride[2] < slot_e)
        return RAD_E_SHAPE;

    const int64_t kv_heads = kv->shape[1];
    const int64_t q_heads  = kv_heads * 8;
    const int64_t rows     = q->rank >= 2 ? q->shape[0] : 0;
    const int64_t n_seq    = rad_tensor_numel(su);
    if (n_seq < 1 || rows < 0) return RAD_E_SHAPE;

    GlmLoopAttnH64Call c{};
    c.rows     = rows;
    c.n_seq    = n_seq;
    c.kv_heads = kv_heads;
    c.q_heads  = q_heads;
    c.n_blocks = kv->shape[0];
    if (rows > 0) {
        if (!head_mat(q, rows, q_heads, 64, &c.q_rs, &c.q_hs)) return RAD_E_SHAPE;
        if (!head_mat(o, rows, q_heads, 64, &c.o_rs, &c.o_hs)) return RAD_E_SHAPE;
    }
    if (!cu && rows > 0 && (rows % n_seq) != 0) return RAD_E_SHAPE;
    if (cu && rad_tensor_numel(cu) != n_seq + 1) return RAD_E_SHAPE;

    if (bt->rank >= 2) {
        c.max_blocks = bt->shape[bt->rank - 1];
        c.bt_rs = bt->stride[bt->rank - 2];
        c.bt_cs = bt->stride[bt->rank - 1];
        if (c.max_blocks < 1 || c.bt_cs < 1 || bt->shape[bt->rank - 2] < n_seq) return RAD_E_SHAPE;
    } else {
        c.max_blocks = rad_tensor_numel(bt) / n_seq;
        c.bt_rs = c.max_blocks;
        c.bt_cs = 1;
        if (c.max_blocks < 1) return RAD_E_SHAPE;
    }
    if ((kd && rad_tensor_numel(kd) < n_seq * kv_heads) ||
        (vd && rad_tensor_numel(vd) < n_seq * kv_heads))
        return RAD_E_SHAPE;

    const double scale = rad_args_getf_or(a, "scale", 0.125);
    if (!std::isfinite(scale) || scale <= 0.0) return RAD_E_INVAL;

    c.q       = (const uint16_t*)q->data;
    c.kv      = kv->data;
    c.bt      = (const int32_t*)bt->data;
    c.seqused = (const int32_t*)su->data;
    c.kdes    = kd ? (const float*)kd->data : nullptr;
    c.vdes    = vd ? (const float*)vd->data : nullptr;
    c.cu      = cu ? (const int32_t*)cu->data : nullptr;
    c.out     = (uint16_t*)o->data;
    c.kv_sb   = kv->stride[0];
    c.kv_sh   = kv->stride[1];
    c.kv_st   = kv->stride[2];
    c.su_s    = su->rank >= 1 ? su->stride[0] : 1;
    c.cu_s    = cu && cu->rank >= 1 ? cu->stride[0] : 1;
    c.window  = window;
    c.causal  = (int)causal;
    c.scale   = (float)scale;
    c.i8      = i8;
    *out = c;
    return RAD_OK;
}
