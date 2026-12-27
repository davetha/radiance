/* ref_glmloop.cpp -- host reference oracles of the glmloop ops.
 * f32 accumulation in a fixed order, round-to-nearest-even at bf16 store, -ffp-contract=off.
 * Exact bit-for-bit match with glmloop.hip for all 14 GlmLoopKvFmt formats (store + attn1 + attn2). */
#include "glmloop.h"

#include <cmath>
#include <cstring>
#include <vector>

namespace {

/* Signed-Hadamard forward R = H D / sqrt(N) and inverse R^T = D H / sqrt(N) on host. */
void fwht_inplace(float* v, int N) {
    for (int s = 1; s < N; s <<= 1) {
        for (int i = 0; i < N; i += 2 * s) {
            for (int j = 0; j < s; ++j) {
                const float a = v[i + j], b = v[i + j + s];
                v[i + j] = a + b;
                v[i + j + s] = a - b;
            }
        }
    }
}

void rot_fwd(float* v, int N) {
    for (int i = 0; i < N; ++i)
        if ((kGlmKvSigns[i >> 5] >> (i & 31)) & 1u) v[i] = -v[i];
    fwht_inplace(v, N);
    const float nrm = 1.0f / std::sqrt((float)N);
    for (int i = 0; i < N; ++i) v[i] *= nrm;
}

void rot_inv(float* v, int N) {
    fwht_inplace(v, N);
    const float nrm = 1.0f / std::sqrt((float)N);
    for (int i = 0; i < N; ++i) {
        float x = v[i] * nrm;
        if ((kGlmKvSigns[i >> 5] >> (i & 31)) & 1u) x = -x;
        v[i] = x;
    }
}

/* 16-candidate MSE-optimal midrise quantizer over `n` floats (matches glmloop.hip exact order). */
uint16_t midrise_quant_slice(const float* v, int n, int bits, int* codes_u) {
    float am = 0.0f;
    for (int i = 0; i < n; ++i) {
        const float a = std::fabs(v[i]);
        if (a > am) am = a;
    }
    const int half = bits == 6 ? 32 : 8;
    if (!(am > 0.0f)) {
        for (int i = 0; i < n; ++i) codes_u[i] = half;
        return 0u;
    }
    const float smax = gl_midrise_smax(bits);
    uint16_t best_h = 0u;
    float best_s = 0.0f, best_err = INFINITY;
    for (int j = 0; j < 16; ++j) {
        float cand = am * gl_midrise_cand(bits, j);
        if (cand > smax) cand = smax;
        const uint16_t sh = gl_f32_to_f16(cand);
        const float s = gl_f16_to_f32(sh);
        if (!(s > 0.0f)) continue;
        const float inv = 1.0f / s;
        float err = 0.0f;
        for (int i = 0; i < n; ++i) {
            const int c = gl_midrise_code(v[i], inv, bits);
            const float diff = ((float)c + 0.5f) * s - v[i];
            err += diff * diff;
        }
        if (err < best_err) {
            best_err = err;
            best_h = sh;
            best_s = s;
        }
    }
    if (!(best_s > 0.0f)) {
        for (int i = 0; i < n; ++i) codes_u[i] = half;
        return 0u;
    }
    const float inv = 1.0f / best_s;
    for (int i = 0; i < n; ++i) codes_u[i] = gl_midrise_code(v[i], inv, bits) + half;
    return best_h;
}

void store_i8_slice(const float* v, int n, int8_t* dst, uint16_t* out_s) {
    float am = 0.0f;
    for (int i = 0; i < n; ++i) am = std::fmax(am, std::fabs(v[i]));
    const uint16_t sh = am > 0.0f ? gl_f32_to_f16(am * (1.0f / 127.0f)) : 0u;
    const float s = gl_f16_to_f32(sh);
    const float inv = s > 0.0f ? 1.0f / s : 0.0f;
    for (int i = 0; i < n; ++i) dst[i] = gl_q_i8(v[i], inv);
    *out_s = sh;
}

void pack_4bit_512(const int* u, uint8_t* dst) {
    for (int k = 0; k < 256; ++k)
        dst[k] = (uint8_t)((u[2 * k] & 0xf) | ((u[2 * k + 1] & 0xf) << 4));
}

void pack_6bit_512(const int* u, uint8_t* dst_lo, uint8_t* dst_hi) {
    pack_4bit_512(u, dst_lo);
    /* Lane l owns elements 16*l .. 16*l+15; pack its 16 high 2-bit pairs into uint32 at 4*l. */
    for (int l = 0; l < 32; ++l) {
        uint32_t w = 0u;
        for (int j = 0; j < 16; ++j)
            w |= (uint32_t)((u[l * 16 + j] >> 4) & 3) << (2 * j);
        std::memcpy(dst_hi + l * 4, &w, 4);
    }
}

void pack_6bit_64(const int* u, uint8_t* dst_lo, uint8_t* dst_hi) {
    for (int k = 0; k < 32; ++k)
        dst_lo[k] = (uint8_t)((u[2 * k] & 0xf) | ((u[2 * k + 1] & 0xf) << 4));
    for (int k = 0; k < 16; ++k) {
        uint8_t b = 0u;
        for (int j = 0; j < 4; ++j)
            b |= (uint8_t)(((u[4 * k + j] >> 4) & 3) << (2 * j));
        dst_hi[k] = b;
    }
}

/* Encode one token [lat 512 | rope 64] into `dst` bytes according to `fmt`. */
void encode_row(const float* lat_in, const float* rope_in, int fmt, void* dst_void) {
    uint8_t* dst = (uint8_t*)dst_void;
    float lat[512], rope[64];
    std::memcpy(lat, lat_in, sizeof lat);
    std::memcpy(rope, rope_in, sizeof rope);

    if (fmt == GLMLOOP_KV_BF16) {
        uint16_t* h = (uint16_t*)dst_void;
        for (int i = 0; i < 512; ++i) h[i] = gl_f32_to_bf16(lat[i]);
        for (int i = 0; i < 64; ++i)  h[512 + i] = gl_f32_to_bf16(rope[i]);
        return;
    }
    if (fmt == GLMLOOP_KV_I8_SPLIT) {
        uint16_t sl = 0, sr = 0;
        store_i8_slice(lat, 512, (int8_t*)dst, &sl);
        store_i8_slice(rope, 64, (int8_t*)(dst + 512), &sr);
        gl_st_u16(dst + 576, sl);
        gl_st_u16(dst + 578, sr);
        return;
    }
    if (fmt == GLMLOOP_KV_I8_G64) {
        for (int g = 0; g < 8; ++g) {
            uint16_t sg = 0;
            store_i8_slice(lat + g * 64, 64, (int8_t*)(dst + g * 64), &sg);
            gl_st_u16(dst + 576 + g * 2, sg);
        }
        uint16_t sr = 0;
        store_i8_slice(rope, 64, (int8_t*)(dst + 512), &sr);
        gl_st_u16(dst + 592, sr);
        gl_st_u16(dst + 594, 0u);
        return;
    }
    if (fmt == GLMLOOP_KV_FP8_UNSCALED) {
        for (int i = 0; i < 512; ++i) dst[i] = gl_f32_to_e4m3(lat[i]);
        for (int i = 0; i < 64; ++i)  dst[512 + i] = gl_f32_to_e4m3(rope[i]);
        return;
    }
    if (fmt == GLMLOOP_KV_FP8_S) {
        float al = 0.0f, ar = 0.0f;
        for (int i = 0; i < 512; ++i) al = std::fmax(al, std::fabs(lat[i]));
        for (int i = 0; i < 64; ++i)  ar = std::fmax(ar, std::fabs(rope[i]));
        const uint16_t sl = al > 0.0f ? gl_f32_to_f16(al * (1.0f / 448.0f)) : 0u;
        const uint16_t sr = ar > 0.0f ? gl_f32_to_f16(ar * (1.0f / 448.0f)) : 0u;
        const float il = gl_f16_to_f32(sl) > 0.0f ? 1.0f / gl_f16_to_f32(sl) : 0.0f;
        const float ir = gl_f16_to_f32(sr) > 0.0f ? 1.0f / gl_f16_to_f32(sr) : 0.0f;
        for (int i = 0; i < 512; ++i) dst[i] = gl_f32_to_e4m3(lat[i] * il);
        for (int i = 0; i < 64; ++i)  dst[512 + i] = gl_f32_to_e4m3(rope[i] * ir);
        gl_st_u16(dst + 576, sl);
        gl_st_u16(dst + 578, sr);
        return;
    }
    if (fmt == GLMLOOP_KV_FP8_BF16R) {
        float al = 0.0f;
        for (int i = 0; i < 512; ++i) al = std::fmax(al, std::fabs(lat[i]));
        const uint16_t sl = al > 0.0f ? gl_f32_to_f16(al * (1.0f / 448.0f)) : 0u;
        const float il = gl_f16_to_f32(sl) > 0.0f ? 1.0f / gl_f16_to_f32(sl) : 0.0f;
        for (int i = 0; i < 512; ++i) dst[i] = gl_f32_to_e4m3(lat[i] * il);
        for (int i = 0; i < 64; ++i)  gl_st_u16(dst + 512 + i * 2, gl_f32_to_bf16(rope[i]));
        gl_st_u16(dst + 640, sl);
        gl_st_u16(dst + 642, 0u);
        return;
    }
    if (glmloop_kv_rotates_latent(fmt)) rot_fwd(lat, 512);
    if (glmloop_kv_rotates_rope(fmt))   rot_fwd(rope, 64);

    if (fmt == GLMLOOP_KV_I6R_SPLIT) {
        int ul[512], ur[64];
        const uint16_t sl = midrise_quant_slice(lat, 512, 6, ul);
        const uint16_t sr = midrise_quant_slice(rope, 64, 6, ur);
        pack_6bit_512(ul, dst, dst + 256);
        pack_6bit_64(ur, dst + 384, dst + 416);
        gl_st_u16(dst + 432, sl);
        gl_st_u16(dst + 434, sr);
        return;
    }
    if (fmt == GLMLOOP_KV_I6R_R8) {
        int ul[512];
        const uint16_t sl = midrise_quant_slice(lat, 512, 6, ul);
        pack_6bit_512(ul, dst, dst + 256);
        uint16_t sr = 0;
        store_i8_slice(rope, 64, (int8_t*)(dst + 384), &sr);
        gl_st_u16(dst + 448, sl);
        gl_st_u16(dst + 450, sr);
        return;
    }
    if (fmt == GLMLOOP_KV_I4R_SPLIT) {
        int ul[512], ur[64];
        const uint16_t sl = midrise_quant_slice(lat, 512, 4, ul);
        const uint16_t sr = midrise_quant_slice(rope, 64, 4, ur);
        pack_4bit_512(ul, dst);
        for (int k = 0; k < 32; ++k)
            dst[256 + k] = (uint8_t)((ur[2 * k] & 0xf) | ((ur[2 * k + 1] & 0xf) << 4));
        gl_st_u16(dst + 288, sl);
        gl_st_u16(dst + 290, sr);
        return;
    }
    if (fmt == GLMLOOP_KV_I4R_R8 || fmt == GLMLOOP_KV_I4_NOROT_R8) {
        int ul[512];
        const uint16_t sl = midrise_quant_slice(lat, 512, 4, ul);
        pack_4bit_512(ul, dst);
        uint16_t sr = 0;
        store_i8_slice(rope, 64, (int8_t*)(dst + 256), &sr);
        gl_st_u16(dst + 320, sl);
        gl_st_u16(dst + 322, sr);
        return;
    }
    if (fmt == GLMLOOP_KV_I4R_G64_R8) {
        int ul[512];
        for (int g = 0; g < 8; ++g) {
            const uint16_t sg = midrise_quant_slice(lat + g * 64, 64, 4, ul + g * 64);
            gl_st_u16(dst + 320 + g * 2, sg);
        }
        pack_4bit_512(ul, dst);
        uint16_t sr = 0;
        store_i8_slice(rope, 64, (int8_t*)(dst + 256), &sr);
        gl_st_u16(dst + 336, sr);
        gl_st_u16(dst + 338, 0u);
        return;
    }
    if (fmt == GLMLOOP_KV_I4R_G64_R16) {
        int ul[512];
        for (int g = 0; g < 8; ++g) {
            const uint16_t sg = midrise_quant_slice(lat + g * 64, 64, 4, ul + g * 64);
            gl_st_u16(dst + 384 + g * 2, sg);
        }
        pack_4bit_512(ul, dst);
        for (int i = 0; i < 64; ++i) gl_st_u16(dst + 256 + i * 2, gl_f32_to_bf16(rope[i]));
        return;
    }
    if (fmt == GLMLOOP_KV_MXFP4_R8) {
        int ul[512];
        for (int g = 0; g < 16; ++g) {
            float am = 0.0f;
            for (int j = 0; j < 32; ++j) am = std::fmax(am, std::fabs(lat[g * 32 + j]));
            const uint8_t e = gl_mxfp4_e8m0(am);
            const float s = gl_e8m0_to_f32(e);
            const float inv = s > 0.0f ? 1.0f / s : 0.0f;
            dst[320 + g] = e;
            for (int j = 0; j < 32; ++j) ul[g * 32 + j] = (int)gl_f32_to_fp4(lat[g * 32 + j] * inv);
        }
        pack_4bit_512(ul, dst);
        uint16_t sr = 0;
        store_i8_slice(rope, 64, (int8_t*)(dst + 256), &sr);
        gl_st_u16(dst + 336, sr);
        gl_st_u16(dst + 338, 0u);
        return;
    }
}

/* Decode row directly into the model basis (un-rotating if format is rotated). */
void decode_row_model_basis(const void* src_void, int fmt, float* out) {
    const uint8_t* p = (const uint8_t*)src_void;
    float* lat = out;
    float* rope = out + 512;

    if (fmt == GLMLOOP_KV_BF16) {
        const uint16_t* h = (const uint16_t*)src_void;
        for (int i = 0; i < 576; ++i) out[i] = gl_bf16_to_f32(h[i]);
        return;
    }
    if (fmt == GLMLOOP_KV_I8_SPLIT) {
        const int8_t* c = (const int8_t*)p;
        const float sl = gl_f16_to_f32(gl_ld_u16(p + 576));
        const float sr = gl_f16_to_f32(gl_ld_u16(p + 578));
        for (int i = 0; i < 512; ++i) lat[i] = (float)c[i] * sl;
        for (int i = 0; i < 64; ++i)  rope[i] = (float)c[512 + i] * sr;
        return;
    }
    if (fmt == GLMLOOP_KV_I8_G64) {
        const int8_t* c = (const int8_t*)p;
        for (int g = 0; g < 8; ++g) {
            const float sg = gl_f16_to_f32(gl_ld_u16(p + 576 + g * 2));
            for (int j = 0; j < 64; ++j) lat[g * 64 + j] = (float)c[g * 64 + j] * sg;
        }
        const float sr = gl_f16_to_f32(gl_ld_u16(p + 592));
        for (int i = 0; i < 64; ++i) rope[i] = (float)c[512 + i] * sr;
        return;
    }
    if (fmt == GLMLOOP_KV_FP8_UNSCALED) {
        for (int i = 0; i < 512; ++i) lat[i] = gl_e4m3_to_f32(p[i]);
        for (int i = 0; i < 64; ++i)  rope[i] = gl_e4m3_to_f32(p[512 + i]);
        return;
    }
    if (fmt == GLMLOOP_KV_FP8_S) {
        const float sl = gl_f16_to_f32(gl_ld_u16(p + 576));
        const float sr = gl_f16_to_f32(gl_ld_u16(p + 578));
        for (int i = 0; i < 512; ++i) lat[i] = gl_e4m3_to_f32(p[i]) * sl;
        for (int i = 0; i < 64; ++i)  rope[i] = gl_e4m3_to_f32(p[512 + i]) * sr;
        return;
    }
    if (fmt == GLMLOOP_KV_FP8_BF16R) {
        const float sl = gl_f16_to_f32(gl_ld_u16(p + 640));
        for (int i = 0; i < 512; ++i) lat[i] = gl_e4m3_to_f32(p[i]) * sl;
        for (int i = 0; i < 64; ++i)  rope[i] = gl_bf16_to_f32(gl_ld_u16(p + 512 + i * 2));
        return;
    }
    if (fmt == GLMLOOP_KV_I6R_SPLIT || fmt == GLMLOOP_KV_I6R_R8) {
        const float sl = gl_f16_to_f32(gl_ld_u16(p + (fmt == GLMLOOP_KV_I6R_SPLIT ? 432 : 448)));
        for (int l = 0; l < 32; ++l) {
            uint32_t hiw = 0u;
            std::memcpy(&hiw, p + 256 + l * 4, 4);
            for (int j = 0; j < 16; ++j) {
                const int idx = l * 16 + j;
                const uint8_t b = p[idx >> 1];
                const int lo4 = (idx & 1) ? ((b >> 4) & 0xf) : (b & 0xf);
                const int hi2 = (int)((hiw >> (2 * j)) & 3u);
                const int u = lo4 | (hi2 << 4);
                lat[idx] = ((float)u - 31.5f) * sl;
            }
        }
        if (fmt == GLMLOOP_KV_I6R_SPLIT) {
            const float sr = gl_f16_to_f32(gl_ld_u16(p + 434));
            for (int i = 0; i < 64; ++i) {
                const uint8_t b = p[384 + (i >> 1)];
                const int lo4 = (i & 1) ? ((b >> 4) & 0xf) : (b & 0xf);
                const int hi2 = (p[416 + (i >> 2)] >> (2 * (i & 3))) & 3;
                rope[i] = ((float)(lo4 | (hi2 << 4)) - 31.5f) * sr;
            }
        } else {
            const float sr = gl_f16_to_f32(gl_ld_u16(p + 450));
            const int8_t* rc = (const int8_t*)(p + 384);
            for (int i = 0; i < 64; ++i) rope[i] = (float)rc[i] * sr;
        }
    } else if (fmt == GLMLOOP_KV_I4R_SPLIT || fmt == GLMLOOP_KV_I4R_R8 || fmt == GLMLOOP_KV_I4_NOROT_R8) {
        const float sl = gl_f16_to_f32(gl_ld_u16(p + (fmt == GLMLOOP_KV_I4R_SPLIT ? 288 : 320)));
        for (int i = 0; i < 512; ++i) {
            const uint8_t b = p[i >> 1];
            const int u = (i & 1) ? ((b >> 4) & 0xf) : (b & 0xf);
            lat[i] = ((float)u - 7.5f) * sl;
        }
        if (fmt == GLMLOOP_KV_I4R_SPLIT) {
            const float sr = gl_f16_to_f32(gl_ld_u16(p + 290));
            for (int i = 0; i < 64; ++i) {
                const uint8_t b = p[256 + (i >> 1)];
                const int u = (i & 1) ? ((b >> 4) & 0xf) : (b & 0xf);
                rope[i] = ((float)u - 7.5f) * sr;
            }
        } else {
            const float sr = gl_f16_to_f32(gl_ld_u16(p + 322));
            const int8_t* rc = (const int8_t*)(p + 256);
            for (int i = 0; i < 64; ++i) rope[i] = (float)rc[i] * sr;
        }
    } else if (fmt == GLMLOOP_KV_I4R_G64_R8 || fmt == GLMLOOP_KV_I4R_G64_R16) {
        const int s_off = (fmt == GLMLOOP_KV_I4R_G64_R8) ? 320 : 384;
        for (int g = 0; g < 8; ++g) {
            const float sg = gl_f16_to_f32(gl_ld_u16(p + s_off + g * 2));
            for (int j = 0; j < 64; ++j) {
                const int i = g * 64 + j;
                const uint8_t b = p[i >> 1];
                const int u = (i & 1) ? ((b >> 4) & 0xf) : (b & 0xf);
                lat[i] = ((float)u - 7.5f) * sg;
            }
        }
        if (fmt == GLMLOOP_KV_I4R_G64_R8) {
            const float sr = gl_f16_to_f32(gl_ld_u16(p + 336));
            const int8_t* rc = (const int8_t*)(p + 256);
            for (int i = 0; i < 64; ++i) rope[i] = (float)rc[i] * sr;
        } else {
            for (int i = 0; i < 64; ++i) rope[i] = gl_bf16_to_f32(gl_ld_u16(p + 256 + i * 2));
        }
    } else if (fmt == GLMLOOP_KV_MXFP4_R8) {
        for (int g = 0; g < 16; ++g) {
            const float sg = gl_e8m0_to_f32(p[320 + g]);
            for (int j = 0; j < 32; ++j) {
                const int i = g * 32 + j;
                const uint8_t b = p[i >> 1];
                const int u = (i & 1) ? ((b >> 4) & 0xf) : (b & 0xf);
                lat[i] = kGlmFp4Lut[u] * sg;
            }
        }
        const float sr = gl_f16_to_f32(gl_ld_u16(p + 336));
        const int8_t* rc = (const int8_t*)(p + 256);
        for (int i = 0; i < 64; ++i) rope[i] = (float)rc[i] * sr;
    }

    if (glmloop_kv_rotates_latent(fmt)) rot_inv(lat, 512);
    if (glmloop_kv_rotates_rope(fmt))   rot_inv(rope, 64);
}

struct KeyReader {
    const GlmLoopBank& b;
    int fmt;
    const void* row(int64_t sl) const {
        if (sl < 0 || sl >= b.pages * b.bs) return nullptr;
        const int64_t off = (sl / b.bs) * b.kv_p + (sl % b.bs) * b.kv_t;
        return fmt == GLMLOOP_KV_BF16 ? (const void*)((const uint16_t*)b.kv + off)
                                      : (const void*)((const uint8_t*)b.kv + off);
    }
    void decode(const void* p, float* v) const { decode_row_model_basis(p, fmt, v); }
};

int run_ref_attn(const GlmLoopAttn2Call& c) {
    const int64_t L = c.L, R = c.R, D = L + R;
    const KeyReader ka{ c.a, c.kv_fmt };
    const KeyReader kb{ c.b, c.kv_fmt };
    std::vector<float> keys, scores, q((size_t)D), acc((size_t)L);
    for (int64_t r = 0; r < c.M; ++r) {
        keys.clear();
        auto gather = [&](const KeyReader& kr, const GlmLoopBank& b) {
            int64_t live = b.len[r * b.ln_s];
            live = live < 0 ? 0 : live > b.max_sel ? b.max_sel : live;
            for (int64_t k = 0; k < live; ++k) {
                const void* p = kr.row(b.slots[r * b.sl_r + k * b.sl_c]);
                if (!p) continue;
                const size_t at = keys.size();
                keys.resize(at + (size_t)D);
                kr.decode(p, keys.data() + at);
            }
        };
        gather(ka, c.a);
        if (c.two_bank) gather(kb, c.b);
        const int64_t nk = (int64_t)(keys.size() / (size_t)D);
        for (int64_t h = 0; h < c.heads; ++h) {
            uint16_t* o = c.out + r * c.o_r + h * c.o_h;
            if (nk == 0) {
                for (int64_t j = 0; j < L; ++j) o[j] = 0;
                continue;
            }
            const uint16_t* qp = c.q + r * c.q_r + h * c.q_h;
            const uint16_t* qrp = c.q_rope + r * c.qr_r + h * c.qr_h;
            for (int64_t j = 0; j < L; ++j) q[(size_t)j] = gl_bf16_to_f32(qp[j]);
            for (int64_t j = 0; j < R; ++j) q[(size_t)(L + j)] = gl_bf16_to_f32(qrp[j]);
            scores.resize((size_t)nk);
            float mx = -INFINITY;
            for (int64_t k = 0; k < nk; ++k) {
                const float* kv = keys.data() + (size_t)(k * D);
                float dot = 0.0f;
                for (int64_t j = 0; j < D; ++j) dot += q[(size_t)j] * kv[j];
                const float s = dot * c.scale;
                scores[(size_t)k] = s;
                if (s > mx) mx = s;
            }
            float den = 0.0f;
            for (int64_t j = 0; j < L; ++j) acc[(size_t)j] = 0.0f;
            for (int64_t k = 0; k < nk; ++k) {
                const float w = std::exp(scores[(size_t)k] - mx);
                den += w;
                const float* kv = keys.data() + (size_t)(k * D);
                for (int64_t j = 0; j < L; ++j) acc[(size_t)j] += w * kv[j];
            }
            const float inv = 1.0f / den;
            for (int64_t j = 0; j < L; ++j) o[j] = gl_f32_to_bf16(acc[(size_t)j] * inv);
        }
    }
    return RAD_OK;
}

}  /* namespace */

int glmloop_ref_kv_store(const RadArgs* a, RadStream) {
    GlmLoopKvStoreCall c{};
    const int rc = glmloop_kv_store_args(a, &c);
    if (rc != RAD_OK) return rc;
    float lat[512], rope[64];
    for (int64_t m = 0; m < c.M; ++m) {
        const int64_t sl = c.sm[m * c.sm_s];
        if (sl < 0 || sl >= c.pages * c.bs) continue;
        const uint16_t* src = c.kv + m * c.kv_r;
        for (int i = 0; i < 512; ++i) lat[i] = gl_bf16_to_f32(src[i]);
        for (int i = 0; i < 64; ++i)  rope[i] = gl_bf16_to_f32(src[512 + i]);
        const int64_t off = (sl / c.bs) * c.c_p + (sl % c.bs) * c.c_t;
        void* dst = c.kv_fmt == GLMLOOP_KV_BF16 ? (void*)((uint16_t*)c.cache + off)
                                                : (void*)((uint8_t*)c.cache + off);
        encode_row(lat, rope, c.kv_fmt, dst);
    }
    return RAD_OK;
}

int glmloop_ref_attn1(const RadArgs* a, RadStream) {
    GlmLoopAttn2Call c{};
    const int rc = glmloop_attn1_args(a, &c);
    return rc == RAD_OK ? run_ref_attn(c) : rc;
}

int glmloop_ref_attn2(const RadArgs* a, RadStream) {
    GlmLoopAttn2Call c{};
    const int rc = glmloop_attn2_args(a, &c);
    return rc == RAD_OK ? run_ref_attn(c) : rc;
}

int glmloop_ref_gate(const RadArgs* a, RadStream) {
    GlmLoopGateCall c{};
    const int rc = glmloop_gate_args(a, &c);
    if (rc != RAD_OK) return rc;
    const float b = c.b_f32 ? *(const float*)c.b : gl_bf16_to_f32(*(const uint16_t*)c.b);
    for (int64_t r = 0; r < c.M; ++r) {
        const uint16_t* x = c.x + r * c.x_ld;
        float ss = 0.0f, d = 0.0f;
        for (int64_t j = 0; j < c.n; ++j) {
            const float v = gl_bf16_to_f32(x[j]);
            const float w = c.w_f32 ? ((const float*)c.w)[j] : gl_bf16_to_f32(((const uint16_t*)c.w)[j]);
            ss += v * v;
            d += w * v;
        }
        const float inv = 1.0f / std::sqrt(ss / (float)c.n + c.eps);
        c.beta[r * c.beta_s] = 1.0f / (1.0f + std::exp(-(d * inv + b)));
    }
    return RAD_OK;
}

int glmloop_ref_blend(const RadArgs* a, RadStream) {
    GlmLoopBlendCall c{};
    const int rc = glmloop_blend_args(a, &c);
    if (rc != RAD_OK) return rc;
    for (int64_t r = 0; r < c.M; ++r) {
        uint16_t* h = c.h + r * c.h_ld;
        const uint16_t* x = c.x + r * c.x_ld;
        const float be = c.beta[r * c.beta_s];
        for (int64_t j = 0; j < c.n; ++j) {
            const float xi = gl_bf16_to_f32(x[j]);
            const float hi = gl_bf16_to_f32(h[j]);
            h[j] = gl_f32_to_bf16(xi + be * (hi - xi));
        }
    }
    return RAD_OK;
}

extern "C" __attribute__((visibility("default"))) int glmloop_ref_attn_h64(const RadArgs* a, RadStream) {
    if (!a || a->n_t < 8) return RAD_E_INVAL;
    const RadTensor* kv = rad_arg_in(a, 1);
    if (!kv) return RAD_E_INVAL;
    const bool i8 = kv->dtype == RAD_I8;
    GlmLoopAttnH64Call c{};
    const int rc = glmloop_attn_h64_args(a, i8, &c);
    if (rc != RAD_OK) return rc;
    if (c.rows == 0) return RAD_OK;

    const int64_t jcap = c.max_blocks * 16;
    std::vector<float> scores;
    std::vector<int64_t> jidx;
    for (int64_t tok = 0; tok < c.rows; ++tok) {
        int64_t seq = -1, qlen = 0, qi = 0;
        if (!c.cu) {
            qlen = c.rows / c.n_seq;
            seq  = tok / qlen;
            qi   = tok % qlen;
        } else {
            for (int64_t s = 0; s < c.n_seq; ++s) {
                const int64_t lo = c.cu[s * c.cu_s], hi = c.cu[(s + 1) * c.cu_s];
                if (tok >= lo && tok < hi) { seq = s; qlen = hi - lo; qi = tok - lo; break; }
            }
        }
        if (seq < 0 || qlen <= 0) continue;
        const int64_t ctx  = c.seqused[seq * c.su_s];
        const int64_t pos  = ctx - qlen + qi;
        const int64_t jend = ctx < jcap ? ctx : jcap;
        const int64_t j_lo = c.window > 0 ? std::max<int64_t>(0, pos - c.window + 1) : 0;
        const int64_t j_hi = c.causal ? std::min<int64_t>(jend, pos + 1)
                                      : (c.window > 0 ? std::min<int64_t>(jend, pos + c.window) : jend);

        for (int64_t h = 0; h < c.q_heads; ++h) {
            const int64_t kh = h / 8;
            const uint16_t* qp = c.q + tok * c.q_rs + h * c.q_hs;
            uint16_t* op       = c.out + tok * c.o_rs + h * c.o_hs;
            float qf[64];
            for (int d = 0; d < 64; ++d) qf[d] = gl_bf16_to_f32(qp[d]);
            const float kds = (!i8 && c.kdes) ? c.kdes[seq * c.kv_heads + kh] : 1.0f;
            const float vds = (!i8 && c.vdes) ? c.vdes[seq * c.kv_heads + kh] : 1.0f;

            scores.clear();
            jidx.clear();
            float mx = -INFINITY;
            for (int64_t j = j_lo; j < j_hi; ++j) {
                const int64_t pb = c.bt[seq * c.bt_rs + (j / 16) * c.bt_cs];
                if (pb < 0 || pb >= c.n_blocks) continue;
                const int64_t off = pb * c.kv_sb + kh * c.kv_sh + (j % 16) * c.kv_st;
                float dot = 0.0f;
                if (i8) {
                    const int8_t* rp = (const int8_t*)c.kv + off;
                    const float ks = gl_f16_to_f32(gl_ld_u16((const uint8_t*)(rp + 128)));
                    for (int d = 0; d < 64; ++d) dot += qf[d] * ((float)rp[d] * ks);
                } else {
                    const uint16_t* rp = (const uint16_t*)c.kv + off;
                    for (int d = 0; d < 64; ++d) dot += qf[d] * (gl_bf16_to_f32(rp[d]) * kds);
                }
                const float sc = dot * c.scale;
                scores.push_back(sc);
                jidx.push_back(off);
                if (sc > mx) mx = sc;
            }
            if (scores.empty()) {
                for (int d = 0; d < 64; ++d) op[d] = 0;
                continue;
            }
            float acc[64] = {};
            float den = 0.0f;
            for (size_t k = 0; k < scores.size(); ++k) {
                const float w = std::exp(scores[k] - mx);
                den += w;
                const int64_t off = jidx[k];
                if (i8) {
                    const int8_t* rp = (const int8_t*)c.kv + off;
                    const float vs = gl_f16_to_f32(gl_ld_u16((const uint8_t*)(rp + 130)));
                    for (int d = 0; d < 64; ++d) acc[d] += w * ((float)rp[64 + d] * vs);
                } else {
                    const uint16_t* rp = (const uint16_t*)c.kv + off;
                    for (int d = 0; d < 64; ++d) acc[d] += w * (gl_bf16_to_f32(rp[64 + d]) * vds);
                }
            }
            const float inv = 1.0f / den;
            for (int d = 0; d < 64; ++d) op[d] = gl_f32_to_bf16(acc[d] * inv);
        }
    }
    return RAD_OK;
}
