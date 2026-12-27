/* glmloop.hip -- gfx1201 device kernels for GLM-5.4:
 *   - glm_loop_kv_store: 1 wave/token, zero LDS, all 14 GlmLoopKvFmt formats
 *     (separate latent|rope scales, optional 512/64-pt signed FWHT, 16-cand midrise MSE opt, MXFP4).
 *   - glm_loop_mla_attn1 & glm_loop_mla_attn2: unified single/two-bank absorbed MLA MQA under one
 *     f32 online softmax over all 14 GlmLoopKvFmt formats (rotated queries/outputs in registers,
 *     zero per-key inverse transform; WMMA prefill fast path preserved for BF16).
 *   - glm_loop_gate, glm_loop_blend, attn_paged h64 gqa8 (DFlash2).
 */
#include "glmloop.h"

#include "../../libr4d/r4d_common.h"
#include "../../libr4d/r4d_emit.h"
#include "../../libr4d/r4d_latent_mqa_wmma.h"

#include <algorithm>
#include <climits>
#include <cmath>
#include <type_traits>

namespace {

constexpr int kD = 512, kRD = 64, kPart = kD + 2, kSplitMaxRows = 32, kStep = 4;
constexpr float kInvSqrt512 = 0.04419417382415922f; /* 1 / sqrt(512) */
constexpr float kInvSqrt64  = 0.125f;               /* 1 / 8 exact */

inline int attn_splits(long long rows, long long heads, long long max_keys) {
    if (rows > kSplitMaxRows) return 1;
    long long s = 1024 / std::max(1LL, rows * heads);
    s = std::min(s, (max_keys + 63) / 64);
    return (int)std::max(1LL, std::min(16LL, s));
}

/* ================================================================== wave & subgroup helpers */

__device__ __forceinline__ float wave_max(float x) {
    x = fmaxf(x, __shfl_xor(x, 1, 32));
    x = fmaxf(x, __shfl_xor(x, 2, 32));
    x = fmaxf(x, __shfl_xor(x, 4, 32));
    x = fmaxf(x, __shfl_xor(x, 8, 32));
    x = fmaxf(x, __shfl_xor(x, 16, 32));
    return x;
}

__device__ __forceinline__ float wave_sum_asc(float x) {
    x += __shfl_xor(x, 1, 32);
    x += __shfl_xor(x, 2, 32);
    x += __shfl_xor(x, 4, 32);
    x += __shfl_xor(x, 8, 32);
    x += __shfl_xor(x, 16, 32);
    return x;
}

__device__ __forceinline__ float sub4_max(float x) {
    x = fmaxf(x, __shfl_xor(x, 1, 32));
    x = fmaxf(x, __shfl_xor(x, 2, 32));
    return x;
}

__device__ __forceinline__ float sub4_sum(float x) {
    x += __shfl_xor(x, 1, 32);
    x += __shfl_xor(x, 2, 32);
    return x;
}

__device__ __forceinline__ float sub2_max(float x) {
    return fmaxf(x, __shfl_xor(x, 1, 32));
}

/* 512-point WHT across 32 lanes x 16 contiguous elements/lane, ascending strides 1..256. */
__device__ __forceinline__ void fwht512_wave(float (&v)[16], int lane) {
    /* Local 16-pt WHT (strides 1, 2, 4, 8) */
#pragma unroll
    for (int s = 1; s < 16; s <<= 1) {
#pragma unroll
        for (int i = 0; i < 16; i += 2 * s) {
#pragma unroll
            for (int j = 0; j < s; ++j) {
                const float a = v[i + j], b = v[i + j + s];
                v[i + j]     = a + b;
                v[i + j + s] = a - b;
            }
        }
    }
    /* Across-lane 32-pt WHT (strides 16, 32, 64, 128, 256) */
#pragma unroll
    for (int mask = 1; mask < 32; mask <<= 1) {
        const bool hi = (lane & mask) != 0;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const float p = __shfl_xor(v[j], mask, 32);
            v[j] = hi ? (p - v[j]) : (v[j] + p);
        }
    }
}

__device__ __forceinline__ void rot512_fwd(float (&v)[16], int lane) {
    const uint32_t sw = kGlmKvSigns[lane >> 1];
    const int base = (lane & 1) << 4;
#pragma unroll
    for (int j = 0; j < 16; ++j)
        if ((sw >> (base + j)) & 1u) v[j] = -v[j];
    fwht512_wave(v, lane);
#pragma unroll
    for (int j = 0; j < 16; ++j) v[j] *= kInvSqrt512;
}

__device__ __forceinline__ void rot512_inv(float (&v)[16], int lane) {
    fwht512_wave(v, lane);
    const uint32_t sw = kGlmKvSigns[lane >> 1];
    const int base = (lane & 1) << 4;
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        float x = v[j] * kInvSqrt512;
        if ((sw >> (base + j)) & 1u) x = -x;
        v[j] = x;
    }
}

/* 64-point signed FWHT across 32 lanes x 2 contiguous elements/lane. */
__device__ __forceinline__ void rot64_fwd(float& r0, float& r1, int lane) {
    const uint32_t sw = kGlmKvSigns[lane >> 4];
    const int b0 = (lane & 15) * 2;
    if ((sw >> b0) & 1u)       r0 = -r0;
    if ((sw >> (b0 + 1)) & 1u) r1 = -r1;
    const float a = r0 + r1, b = r0 - r1;
    r0 = a; r1 = b;
#pragma unroll
    for (int mask = 1; mask < 32; mask <<= 1) {
        const bool hi = (lane & mask) != 0;
        const float p0 = __shfl_xor(r0, mask, 32);
        const float p1 = __shfl_xor(r1, mask, 32);
        r0 = hi ? (p0 - r0) : (r0 + p0);
        r1 = hi ? (p1 - r1) : (r1 + p1);
    }
    r0 *= kInvSqrt64;
    r1 *= kInvSqrt64;
}

/* 16-candidate MSE-optimal midrise quantizer over 512 dims (FULL=true) or 8x64 groups (FULL=false). */
template <int BITS, bool FULL>
__device__ __forceinline__ uint16_t midrise_quant_512(const float (&v)[16], int lane, int (&u)[16]) {
    constexpr int kHalf = BITS == 6 ? 32 : 8;
    float am = 0.0f;
#pragma unroll
    for (int j = 0; j < 16; ++j) am = fmaxf(am, fabsf(v[j]));
    am = FULL ? wave_max(am) : sub4_max(am);
    if (!(am > 0.0f)) {
#pragma unroll
        for (int j = 0; j < 16; ++j) u[j] = kHalf;
        return 0u;
    }
    const float smax = gl_midrise_smax(BITS);
    uint16_t best_h = 0u;
    float best_s = 0.0f, best_err = INFINITY;
    for (int c_idx = 0; c_idx < 16; ++c_idx) {
        float cand = am * gl_midrise_cand(BITS, c_idx);
        if (cand > smax) cand = smax;
        const uint16_t sh = gl_f32_to_f16(cand);
        const float s = gl_f16_to_f32(sh);
        if (!(s > 0.0f)) continue;
        const float inv = 1.0f / s;
        float err = 0.0f;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const int c = gl_midrise_code(v[j], inv, BITS);
            const float diff = ((float)c + 0.5f) * s - v[j];
            err += diff * diff;
        }
        err = FULL ? wave_sum_asc(err) : sub4_sum(err);
        if (err < best_err) {
            best_err = err;
            best_h = sh;
            best_s = s;
        }
    }
    if (!(best_s > 0.0f)) {
#pragma unroll
        for (int j = 0; j < 16; ++j) u[j] = kHalf;
        return 0u;
    }
    const float inv = 1.0f / best_s;
#pragma unroll
    for (int j = 0; j < 16; ++j) u[j] = gl_midrise_code(v[j], inv, BITS) + kHalf;
    return best_h;
}

template <int BITS>
__device__ __forceinline__ uint16_t midrise_quant_64(float r0, float r1, int& u0, int& u1) {
    constexpr int kHalf = BITS == 6 ? 32 : 8;
    const float am = wave_max(fmaxf(fabsf(r0), fabsf(r1)));
    if (!(am > 0.0f)) { u0 = u1 = kHalf; return 0u; }
    const float smax = gl_midrise_smax(BITS);
    uint16_t best_h = 0u;
    float best_s = 0.0f, best_err = INFINITY;
    for (int c_idx = 0; c_idx < 16; ++c_idx) {
        float cand = am * gl_midrise_cand(BITS, c_idx);
        if (cand > smax) cand = smax;
        const uint16_t sh = gl_f32_to_f16(cand);
        const float s = gl_f16_to_f32(sh);
        if (!(s > 0.0f)) continue;
        const float inv = 1.0f / s;
        const int c0 = gl_midrise_code(r0, inv, BITS);
        const int c1 = gl_midrise_code(r1, inv, BITS);
        const float d0 = ((float)c0 + 0.5f) * s - r0;
        const float d1 = ((float)c1 + 0.5f) * s - r1;
        const float err = wave_sum_asc(d0 * d0 + d1 * d1);
        if (err < best_err) {
            best_err = err;
            best_h = sh;
            best_s = s;
        }
    }
    if (!(best_s > 0.0f)) { u0 = u1 = kHalf; return 0u; }
    const float inv = 1.0f / best_s;
    u0 = gl_midrise_code(r0, inv, BITS) + kHalf;
    u1 = gl_midrise_code(r1, inv, BITS) + kHalf;
    return best_h;
}

__device__ __forceinline__ void load16_bf16(const uint16_t* p, float out[16]) {
    if (((uintptr_t)p & 15u) == 0u) {
        const uint4* v = (const uint4*)p;
        const uint4 v0 = v[0], v1 = v[1];
        const uint32_t w[8] = { v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w };
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            out[2 * j]     = bf16_to_f32((uint16_t)(w[j] & 0xffffu));
            out[2 * j + 1] = bf16_to_f32((uint16_t)(w[j] >> 16));
        }
    } else {
#pragma unroll
        for (int j = 0; j < 16; ++j) out[j] = bf16_to_f32(p[j]);
    }
}

__device__ __forceinline__ void load16_i8(const int8_t* p, float scale, float out[16]) {
    if (((uintptr_t)p & 3u) == 0u) {
        const uint32_t* w = (const uint32_t*)p;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint32_t x = w[k];
#pragma unroll
            for (int b = 0; b < 4; ++b) out[4 * k + b] = (float)(int8_t)(x >> (8 * b)) * scale;
        }
    } else {
#pragma unroll
        for (int j = 0; j < 16; ++j) out[j] = (float)p[j] * scale;
    }
}

__device__ __forceinline__ void store16_nibbles(uint8_t* dst, const int (&u)[16]) {
    uint32_t w0 = 0u, w1 = 0u;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        w0 |= (uint32_t)(u[j] & 0xf) << (4 * j);
        w1 |= (uint32_t)(u[8 + j] & 0xf) << (4 * j);
    }
    if (((uintptr_t)dst & 3u) == 0u) {
        ((uint32_t*)dst)[0] = w0;
        ((uint32_t*)dst)[1] = w1;
    } else {
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            dst[k]     = (uint8_t)(w0 >> (8 * k));
            dst[4 + k] = (uint8_t)(w1 >> (8 * k));
        }
    }
}

__device__ __forceinline__ void load16_nibbles(const uint8_t* src, uint32_t& w0, uint32_t& w1) {
    if (((uintptr_t)src & 3u) == 0u) {
        w0 = ((const uint32_t*)src)[0];
        w1 = ((const uint32_t*)src)[1];
    } else {
        w0 = (uint32_t)src[0] | ((uint32_t)src[1] << 8) | ((uint32_t)src[2] << 16) | ((uint32_t)src[3] << 24);
        w1 = (uint32_t)src[4] | ((uint32_t)src[5] << 8) | ((uint32_t)src[6] << 16) | ((uint32_t)src[7] << 24);
    }
}

__device__ __forceinline__ uint16_t store_rope_i8(float r0, float r1, int lane, int8_t* dst) {
    const float ar = wave_max(fmaxf(fabsf(r0), fabsf(r1)));
    const uint16_t sr = ar > 0.0f ? gl_f32_to_f16(ar * (1.0f / 127.0f)) : 0u;
    const float s = gl_f16_to_f32(sr);
    const float inv = s > 0.0f ? 1.0f / s : 0.0f;
    dst[lane * 2]     = gl_q_i8(r0, inv);
    dst[lane * 2 + 1] = gl_q_i8(r1, inv);
    return sr;
}

/* ================================================================== glm_loop_kv_store */

struct KvStoreMeta {
    const uint16_t* kv;
    const int32_t*  sm;
    void*           cache;
    long long kv_r, sm_s, c_p, c_t, maxslot;
    int M, bs;
};

template <int FMT>
__global__ __launch_bounds__(128) void kv_store_kernel(KvStoreMeta m) {
    const int tid = (int)threadIdx.x, wid = tid >> 5, lane = tid & 31;
    const int row_idx = (int)blockIdx.x * 4 + wid;
    if (row_idx >= m.M) return;

    const int sl = m.sm[(long long)row_idx * m.sm_s];
    if (sl < 0 || (long long)sl >= m.maxslot) return;

    const uint16_t* src = m.kv + (long long)row_idx * m.kv_r;
    float v[16];
    load16_bf16(src + lane * 16, v);
    float r0 = bf16_to_f32(src[kD + lane * 2]);
    float r1 = bf16_to_f32(src[kD + lane * 2 + 1]);

    const long long off = (long long)(sl / m.bs) * m.c_p + (long long)(sl % m.bs) * m.c_t;
    if constexpr (FMT == GLMLOOP_KV_BF16) {
        uint16_t* dst = (uint16_t*)m.cache + off;
#pragma unroll
        for (int j = 0; j < 16; ++j) dst[lane * 16 + j] = src[lane * 16 + j];
        dst[kD + lane * 2]     = src[kD + lane * 2];
        dst[kD + lane * 2 + 1] = src[kD + lane * 2 + 1];
        return;
    }

    uint8_t* dst = (uint8_t*)m.cache + off;

    if constexpr (FMT == GLMLOOP_KV_I8_SPLIT) {
        float al = 0.0f;
#pragma unroll
        for (int j = 0; j < 16; ++j) al = fmaxf(al, fabsf(v[j]));
        al = wave_max(al);
        const uint16_t slh = al > 0.0f ? gl_f32_to_f16(al * (1.0f / 127.0f)) : 0u;
        const float slf = gl_f16_to_f32(slh);
        const float il = slf > 0.0f ? 1.0f / slf : 0.0f;
        int8_t* dp = (int8_t*)dst + lane * 16;
#pragma unroll
        for (int j = 0; j < 16; ++j) dp[j] = gl_q_i8(v[j], il);
        const uint16_t srh = store_rope_i8(r0, r1, lane, (int8_t*)(dst + 512));
        if (lane == 0) { gl_st_u16(dst + 576, slh); gl_st_u16(dst + 578, srh); }
    } else if constexpr (FMT == GLMLOOP_KV_I8_G64) {
        float al = 0.0f;
#pragma unroll
        for (int j = 0; j < 16; ++j) al = fmaxf(al, fabsf(v[j]));
        al = sub4_max(al);
        const uint16_t sgh = al > 0.0f ? gl_f32_to_f16(al * (1.0f / 127.0f)) : 0u;
        const float sgf = gl_f16_to_f32(sgh);
        const float ig = sgf > 0.0f ? 1.0f / sgf : 0.0f;
        int8_t* dp = (int8_t*)dst + lane * 16;
#pragma unroll
        for (int j = 0; j < 16; ++j) dp[j] = gl_q_i8(v[j], ig);
        if ((lane & 3) == 0) gl_st_u16(dst + 576 + (lane >> 2) * 2, sgh);
        const uint16_t srh = store_rope_i8(r0, r1, lane, (int8_t*)(dst + 512));
        if (lane == 0) { gl_st_u16(dst + 592, srh); gl_st_u16(dst + 594, 0u); }
    } else if constexpr (FMT == GLMLOOP_KV_FP8_UNSCALED) {
#pragma unroll
        for (int j = 0; j < 16; ++j) dst[lane * 16 + j] = gl_f32_to_e4m3(v[j]);
        dst[512 + lane * 2]     = gl_f32_to_e4m3(r0);
        dst[512 + lane * 2 + 1] = gl_f32_to_e4m3(r1);
    } else if constexpr (FMT == GLMLOOP_KV_FP8_S) {
        float al = 0.0f;
#pragma unroll
        for (int j = 0; j < 16; ++j) al = fmaxf(al, fabsf(v[j]));
        al = wave_max(al);
        const float ar = wave_max(fmaxf(fabsf(r0), fabsf(r1)));
        const uint16_t slh = al > 0.0f ? gl_f32_to_f16(al * (1.0f / 448.0f)) : 0u;
        const uint16_t srh = ar > 0.0f ? gl_f32_to_f16(ar * (1.0f / 448.0f)) : 0u;
        const float il = gl_f16_to_f32(slh) > 0.0f ? 1.0f / gl_f16_to_f32(slh) : 0.0f;
        const float ir = gl_f16_to_f32(srh) > 0.0f ? 1.0f / gl_f16_to_f32(srh) : 0.0f;
#pragma unroll
        for (int j = 0; j < 16; ++j) dst[lane * 16 + j] = gl_f32_to_e4m3(v[j] * il);
        dst[512 + lane * 2]     = gl_f32_to_e4m3(r0 * ir);
        dst[512 + lane * 2 + 1] = gl_f32_to_e4m3(r1 * ir);
        if (lane == 0) { gl_st_u16(dst + 576, slh); gl_st_u16(dst + 578, srh); }
    } else if constexpr (FMT == GLMLOOP_KV_FP8_BF16R) {
        float al = 0.0f;
#pragma unroll
        for (int j = 0; j < 16; ++j) al = fmaxf(al, fabsf(v[j]));
        al = wave_max(al);
        const uint16_t slh = al > 0.0f ? gl_f32_to_f16(al * (1.0f / 448.0f)) : 0u;
        const float il = gl_f16_to_f32(slh) > 0.0f ? 1.0f / gl_f16_to_f32(slh) : 0.0f;
#pragma unroll
        for (int j = 0; j < 16; ++j) dst[lane * 16 + j] = gl_f32_to_e4m3(v[j] * il);
        gl_st_u16(dst + 512 + (lane * 2) * 2,     src[kD + lane * 2]);
        gl_st_u16(dst + 512 + (lane * 2 + 1) * 2, src[kD + lane * 2 + 1]);
        if (lane == 0) { gl_st_u16(dst + 640, slh); gl_st_u16(dst + 642, 0u); }
    } else {
        /* Rotated / 6-bit / 4-bit / MXFP4 formats */
        if constexpr (FMT == GLMLOOP_KV_I6R_SPLIT || FMT == GLMLOOP_KV_I6R_R8 ||
                      FMT == GLMLOOP_KV_I4R_SPLIT || FMT == GLMLOOP_KV_I4R_R8 ||
                      FMT == GLMLOOP_KV_I4R_G64_R8 || FMT == GLMLOOP_KV_I4R_G64_R16 ||
                      FMT == GLMLOOP_KV_MXFP4_R8) {
            rot512_fwd(v, lane);
        }
        if constexpr (FMT == GLMLOOP_KV_I6R_SPLIT || FMT == GLMLOOP_KV_I4R_SPLIT) {
            rot64_fwd(r0, r1, lane);
        }

        if constexpr (FMT == GLMLOOP_KV_I6R_SPLIT || FMT == GLMLOOP_KV_I6R_R8) {
            int ul[16];
            const uint16_t slh = midrise_quant_512<6, true>(v, lane, ul);
            store16_nibbles(dst + lane * 8, ul);
            uint32_t hiw = 0u;
#pragma unroll
            for (int j = 0; j < 16; ++j) hiw |= (uint32_t)((ul[j] >> 4) & 3) << (2 * j);
            if (((uintptr_t)(dst + 256 + lane * 4) & 3u) == 0u) {
                *(uint32_t*)(dst + 256 + lane * 4) = hiw;
            } else {
                dst[256 + lane * 4 + 0] = (uint8_t)(hiw);
                dst[256 + lane * 4 + 1] = (uint8_t)(hiw >> 8);
                dst[256 + lane * 4 + 2] = (uint8_t)(hiw >> 16);
                dst[256 + lane * 4 + 3] = (uint8_t)(hiw >> 24);
            }
            if constexpr (FMT == GLMLOOP_KV_I6R_SPLIT) {
                int ur0 = 0, ur1 = 0;
                const uint16_t srh = midrise_quant_64<6>(r0, r1, ur0, ur1);
                dst[384 + lane] = (uint8_t)((ur0 & 0xf) | ((ur1 & 0xf) << 4));
                const uint32_t my4 = (uint32_t)(((ur0 >> 4) & 3) | (((ur1 >> 4) & 3) << 2));
                const uint32_t peer4 = __shfl_xor(my4, 1, 32);
                if ((lane & 1) == 0) dst[416 + (lane >> 1)] = (uint8_t)(my4 | (peer4 << 4));
                if (lane == 0) { gl_st_u16(dst + 432, slh); gl_st_u16(dst + 434, srh); }
            } else {
                const uint16_t srh = store_rope_i8(r0, r1, lane, (int8_t*)(dst + 384));
                if (lane == 0) { gl_st_u16(dst + 448, slh); gl_st_u16(dst + 450, srh); }
            }
        } else if constexpr (FMT == GLMLOOP_KV_I4R_SPLIT || FMT == GLMLOOP_KV_I4R_R8 ||
                             FMT == GLMLOOP_KV_I4_NOROT_R8) {
            int ul[16];
            const uint16_t slh = midrise_quant_512<4, true>(v, lane, ul);
            store16_nibbles(dst + lane * 8, ul);
            if constexpr (FMT == GLMLOOP_KV_I4R_SPLIT) {
                int ur0 = 0, ur1 = 0;
                const uint16_t srh = midrise_quant_64<4>(r0, r1, ur0, ur1);
                dst[256 + lane] = (uint8_t)((ur0 & 0xf) | ((ur1 & 0xf) << 4));
                if (lane == 0) { gl_st_u16(dst + 288, slh); gl_st_u16(dst + 290, srh); }
            } else {
                const uint16_t srh = store_rope_i8(r0, r1, lane, (int8_t*)(dst + 256));
                if (lane == 0) { gl_st_u16(dst + 320, slh); gl_st_u16(dst + 322, srh); }
            }
        } else if constexpr (FMT == GLMLOOP_KV_I4R_G64_R8 || FMT == GLMLOOP_KV_I4R_G64_R16) {
            int ul[16];
            const uint16_t sgh = midrise_quant_512<4, false>(v, lane, ul);
            store16_nibbles(dst + lane * 8, ul);
            constexpr int s_off = (FMT == GLMLOOP_KV_I4R_G64_R8) ? 320 : 384;
            if ((lane & 3) == 0) gl_st_u16(dst + s_off + (lane >> 2) * 2, sgh);
            if constexpr (FMT == GLMLOOP_KV_I4R_G64_R8) {
                const uint16_t srh = store_rope_i8(r0, r1, lane, (int8_t*)(dst + 256));
                if (lane == 0) { gl_st_u16(dst + 336, srh); gl_st_u16(dst + 338, 0u); }
            } else {
                gl_st_u16(dst + 256 + (lane * 2) * 2,     src[kD + lane * 2]);
                gl_st_u16(dst + 256 + (lane * 2 + 1) * 2, src[kD + lane * 2 + 1]);
            }
        } else if constexpr (FMT == GLMLOOP_KV_MXFP4_R8) {
            float am = 0.0f;
#pragma unroll
            for (int j = 0; j < 16; ++j) am = fmaxf(am, fabsf(v[j]));
            am = sub2_max(am);
            const uint8_t e = gl_mxfp4_e8m0(am);
            const float s = gl_e8m0_to_f32(e);
            const float inv = s > 0.0f ? 1.0f / s : 0.0f;
            int ul[16];
#pragma unroll
            for (int j = 0; j < 16; ++j) ul[j] = (int)gl_f32_to_fp4(v[j] * inv);
            store16_nibbles(dst + lane * 8, ul);
            if ((lane & 1) == 0) dst[320 + (lane >> 1)] = e;
            const uint16_t srh = store_rope_i8(r0, r1, lane, (int8_t*)(dst + 256));
            if (lane == 0) { gl_st_u16(dst + 336, srh); gl_st_u16(dst + 338, 0u); }
        }
    }
}

/* ================================================================== glm_loop_mla_attn1 & attn2 */

struct AttnMeta {
    const uint16_t* q;
    const uint16_t* qr;
    uint16_t*       out;
    const void*     kva;
    const void*     kvb;
    const int32_t*  sla;
    const int32_t*  slb;
    const int32_t*  lna;
    const int32_t*  lnb;
    float*          scratch;
    long long q_r, q_h, qr_r, qr_h, o_r, o_h;
    long long kva_p, kva_t, kvb_p, kvb_t, sla_r, sla_c, slb_r, slb_c, lna_s, lnb_s;
    long long maxslot_a, maxslot_b;
    int rows, heads, bsa, bsb, maxa, maxb, splits;
    float scale;
};

template <bool TWO_BANK, int FMT>
__device__ __forceinline__ const void* attn_row_ptr(const AttnMeta& m, int r, int k, int la) {
    constexpr int kElemBytes = (FMT == GLMLOOP_KV_BF16) ? 2 : 1;
    if (!TWO_BANK || k < la) {
        const long long sl = m.sla[(long long)r * m.sla_r + (long long)k * m.sla_c];
        if (sl < 0 || sl >= m.maxslot_a) return nullptr;
        const long long off = (sl / m.bsa) * m.kva_p + (sl % m.bsa) * m.kva_t;
        return (const uint8_t*)m.kva + off * kElemBytes;
    }
    k -= la;
    const long long sl = m.slb[(long long)r * m.slb_r + (long long)k * m.slb_c];
    if (sl < 0 || sl >= m.maxslot_b) return nullptr;
    const long long off = (sl / m.bsb) * m.kvb_p + (sl % m.bsb) * m.kvb_t;
    return (const uint8_t*)m.kvb + off * kElemBytes;
}

/* Decode one key row directly in the format's native (possibly rotated) basis. */
template <int FMT>
__device__ __forceinline__ void decode_key_lane(const void* row_v, int lane, float kv[16],
                                                float& kr0, float& kr1) {
    if constexpr (FMT == GLMLOOP_KV_BF16) {
        const uint16_t* row = (const uint16_t*)row_v;
        load16_bf16(row + lane * 16, kv);
        kr0 = bf16_to_f32(row[kD + lane * 2]);
        kr1 = bf16_to_f32(row[kD + lane * 2 + 1]);
        return;
    }
    const uint8_t* p = (const uint8_t*)row_v;

    if constexpr (FMT == GLMLOOP_KV_I8_SPLIT) {
        const float sl = gl_f16_to_f32(gl_ld_u16(p + 576));
        const float sr = gl_f16_to_f32(gl_ld_u16(p + 578));
        load16_i8((const int8_t*)p + lane * 16, sl, kv);
        const int8_t* rp = (const int8_t*)(p + 512);
        kr0 = (float)rp[lane * 2] * sr;
        kr1 = (float)rp[lane * 2 + 1] * sr;
    } else if constexpr (FMT == GLMLOOP_KV_I8_G64) {
        const float sg = gl_f16_to_f32(gl_ld_u16(p + 576 + (lane >> 2) * 2));
        const float sr = gl_f16_to_f32(gl_ld_u16(p + 592));
        load16_i8((const int8_t*)p + lane * 16, sg, kv);
        const int8_t* rp = (const int8_t*)(p + 512);
        kr0 = (float)rp[lane * 2] * sr;
        kr1 = (float)rp[lane * 2 + 1] * sr;
    } else if constexpr (FMT == GLMLOOP_KV_FP8_UNSCALED) {
        const uint8_t* lp = p + lane * 16;
#pragma unroll
        for (int j = 0; j < 16; ++j) kv[j] = gl_e4m3_to_f32(lp[j]);
        kr0 = gl_e4m3_to_f32(p[512 + lane * 2]);
        kr1 = gl_e4m3_to_f32(p[512 + lane * 2 + 1]);
    } else if constexpr (FMT == GLMLOOP_KV_FP8_S) {
        const float sl = gl_f16_to_f32(gl_ld_u16(p + 576));
        const float sr = gl_f16_to_f32(gl_ld_u16(p + 578));
        const uint8_t* lp = p + lane * 16;
#pragma unroll
        for (int j = 0; j < 16; ++j) kv[j] = gl_e4m3_to_f32(lp[j]) * sl;
        kr0 = gl_e4m3_to_f32(p[512 + lane * 2]) * sr;
        kr1 = gl_e4m3_to_f32(p[512 + lane * 2 + 1]) * sr;
    } else if constexpr (FMT == GLMLOOP_KV_FP8_BF16R) {
        const float sl = gl_f16_to_f32(gl_ld_u16(p + 640));
        const uint8_t* lp = p + lane * 16;
#pragma unroll
        for (int j = 0; j < 16; ++j) kv[j] = gl_e4m3_to_f32(lp[j]) * sl;
        kr0 = bf16_to_f32(gl_ld_u16(p + 512 + (lane * 2) * 2));
        kr1 = bf16_to_f32(gl_ld_u16(p + 512 + (lane * 2 + 1) * 2));
    } else if constexpr (FMT == GLMLOOP_KV_I6R_SPLIT || FMT == GLMLOOP_KV_I6R_R8) {
        const float sl = gl_f16_to_f32(gl_ld_u16(p + (FMT == GLMLOOP_KV_I6R_SPLIT ? 432 : 448)));
        uint32_t w0, w1;
        load16_nibbles(p + lane * 8, w0, w1);
        const uint8_t* hp = p + 256 + lane * 4;
        const uint32_t hiw = (((uintptr_t)hp & 3u) == 0u)
            ? *(const uint32_t*)hp
            : ((uint32_t)hp[0] | ((uint32_t)hp[1] << 8) | ((uint32_t)hp[2] << 16) | ((uint32_t)hp[3] << 24));
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int u0 = (int)((w0 >> (4 * j)) & 0xfu) | (int)(((hiw >> (2 * j)) & 3u) << 4);
            const int u1 = (int)((w1 >> (4 * j)) & 0xfu) | (int)(((hiw >> (2 * (8 + j))) & 3u) << 4);
            kv[j]     = ((float)u0 - 31.5f) * sl;
            kv[8 + j] = ((float)u1 - 31.5f) * sl;
        }
        if constexpr (FMT == GLMLOOP_KV_I6R_SPLIT) {
            const float sr = gl_f16_to_f32(gl_ld_u16(p + 434));
            const uint8_t lb = p[384 + lane];
            const uint8_t hb = p[416 + (lane >> 1)];
            const int hsh = (lane & 1) * 4;
            const int u0 = (int)(lb & 0xfu) | (int)(((hb >> hsh) & 3u) << 4);
            const int u1 = (int)(lb >> 4)   | (int)(((hb >> (hsh + 2)) & 3u) << 4);
            kr0 = ((float)u0 - 31.5f) * sr;
            kr1 = ((float)u1 - 31.5f) * sr;
        } else {
            const float sr = gl_f16_to_f32(gl_ld_u16(p + 450));
            const int8_t* rp = (const int8_t*)(p + 384);
            kr0 = (float)rp[lane * 2] * sr;
            kr1 = (float)rp[lane * 2 + 1] * sr;
        }
    } else if constexpr (FMT == GLMLOOP_KV_I4R_SPLIT || FMT == GLMLOOP_KV_I4R_R8 ||
                         FMT == GLMLOOP_KV_I4_NOROT_R8 || FMT == GLMLOOP_KV_I4R_G64_R8 ||
                         FMT == GLMLOOP_KV_I4R_G64_R16) {
        float sl;
        if constexpr (FMT == GLMLOOP_KV_I4R_SPLIT)
            sl = gl_f16_to_f32(gl_ld_u16(p + 288));
        else if constexpr (FMT == GLMLOOP_KV_I4R_R8 || FMT == GLMLOOP_KV_I4_NOROT_R8)
            sl = gl_f16_to_f32(gl_ld_u16(p + 320));
        else if constexpr (FMT == GLMLOOP_KV_I4R_G64_R8)
            sl = gl_f16_to_f32(gl_ld_u16(p + 320 + (lane >> 2) * 2));
        else
            sl = gl_f16_to_f32(gl_ld_u16(p + 384 + (lane >> 2) * 2));
        uint32_t w0, w1;
        load16_nibbles(p + lane * 8, w0, w1);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            kv[j]     = ((float)((w0 >> (4 * j)) & 0xfu) - 7.5f) * sl;
            kv[8 + j] = ((float)((w1 >> (4 * j)) & 0xfu) - 7.5f) * sl;
        }
        if constexpr (FMT == GLMLOOP_KV_I4R_SPLIT) {
            const float sr = gl_f16_to_f32(gl_ld_u16(p + 290));
            const uint8_t lb = p[256 + lane];
            kr0 = ((float)(lb & 0xfu) - 7.5f) * sr;
            kr1 = ((float)(lb >> 4)   - 7.5f) * sr;
        } else if constexpr (FMT == GLMLOOP_KV_I4R_G64_R16) {
            kr0 = bf16_to_f32(gl_ld_u16(p + 256 + (lane * 2) * 2));
            kr1 = bf16_to_f32(gl_ld_u16(p + 256 + (lane * 2 + 1) * 2));
        } else {
            const int roff = (FMT == GLMLOOP_KV_I4R_G64_R8) ? 336 : 322;
            const float sr = gl_f16_to_f32(gl_ld_u16(p + roff));
            const int8_t* rp = (const int8_t*)(p + 256);
            kr0 = (float)rp[lane * 2] * sr;
            kr1 = (float)rp[lane * 2 + 1] * sr;
        }
    } else if constexpr (FMT == GLMLOOP_KV_MXFP4_R8) {
        const float sg = gl_e8m0_to_f32(p[320 + (lane >> 1)]);
        uint32_t w0, w1;
        load16_nibbles(p + lane * 8, w0, w1);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            kv[j]     = kGlmFp4Lut[(w0 >> (4 * j)) & 0xfu] * sg;
            kv[8 + j] = kGlmFp4Lut[(w1 >> (4 * j)) & 0xfu] * sg;
        }
        const float sr = gl_f16_to_f32(gl_ld_u16(p + 336));
        const int8_t* rp = (const int8_t*)(p + 256);
        kr0 = (float)rp[lane * 2] * sr;
        kr1 = (float)rp[lane * 2 + 1] * sr;
    }
}

template <bool TWO_BANK, int FMT>
__global__ __launch_bounds__(128) void attn_scalar(AttnMeta m) {
    const int tid = (int)threadIdx.x, wid = tid >> 5, lane = tid & 31;
    const int r = (int)blockIdx.x;
    const int h = (int)blockIdx.y * 4 + wid;
    const int split = (int)blockIdx.z;
    if (r >= m.rows || h >= m.heads) return;

    const int la = min(max(m.lna[(long long)r * m.lna_s], 0), m.maxa);
    const int lb = TWO_BANK ? min(max(m.lnb[(long long)r * m.lnb_s], 0), m.maxb) : 0;
    const int total = la + lb;
    const int begin = (int)((long long)total * split / m.splits);
    const int end   = (int)((long long)total * (split + 1) / m.splits);

    const uint16_t* qp  = m.q  + (long long)r * m.q_r  + (long long)h * m.q_h;
    const uint16_t* qrp = m.qr + (long long)r * m.qr_r + (long long)h * m.qr_h;
    float qv[16];
    load16_bf16(qp + lane * 16, qv);
    float rq0 = bf16_to_f32(qrp[lane * 2]);
    float rq1 = bf16_to_f32(qrp[lane * 2 + 1]);

    /* Rotate query ONCE per (row, head) into the cache's basis (zero per-key overhead!). */
    if constexpr (FMT == GLMLOOP_KV_I6R_SPLIT || FMT == GLMLOOP_KV_I6R_R8 ||
                  FMT == GLMLOOP_KV_I4R_SPLIT || FMT == GLMLOOP_KV_I4R_R8 ||
                  FMT == GLMLOOP_KV_I4R_G64_R8 || FMT == GLMLOOP_KV_I4R_G64_R16 ||
                  FMT == GLMLOOP_KV_MXFP4_R8) {
        rot512_fwd(qv, lane);
    }
    if constexpr (FMT == GLMLOOP_KV_I6R_SPLIT || FMT == GLMLOOP_KV_I4R_SPLIT) {
        rot64_fwd(rq0, rq1, lane);
    }

    float mx = -INFINITY, den = 0.0f, val[16];
#pragma unroll
    for (int j = 0; j < 16; ++j) val[j] = 0.0f;

    for (int k0 = begin; k0 < end; k0 += kStep) {
        const void* p[kStep];
#pragma unroll
        for (int u = 0; u < kStep; ++u)
            p[u] = k0 + u < end ? attn_row_ptr<TWO_BANK, FMT>(m, r, k0 + u, la) : nullptr;
        float kv[kStep][16], sc[kStep];
#pragma unroll
        for (int u = 0; u < kStep; ++u) {
            float dot = 0.0f;
            if (p[u]) {
                float kr0 = 0.0f, kr1 = 0.0f;
                decode_key_lane<FMT>(p[u], lane, kv[u], kr0, kr1);
                dot = rq0 * kr0 + rq1 * kr1;
#pragma unroll
                for (int j = 0; j < 16; ++j) dot += qv[j] * kv[u][j];
            } else {
#pragma unroll
                for (int j = 0; j < 16; ++j) kv[u][j] = 0.0f;
            }
            sc[u] = dot;
        }
#pragma unroll
        for (int u = 0; u < kStep; ++u) sc[u] = p[u] ? r4d_wave_sum(sc[u]) * m.scale : -INFINITY;
        float cm = sc[0];
#pragma unroll
        for (int u = 1; u < kStep; ++u) cm = fmaxf(cm, sc[u]);
        if (cm == -INFINITY) continue;
        const float nm = fmaxf(mx, cm);
        const float alpha = expf(mx - nm);
        den *= alpha;
#pragma unroll
        for (int j = 0; j < 16; ++j) val[j] *= alpha;
#pragma unroll
        for (int u = 0; u < kStep; ++u) {
            const float w = sc[u] == -INFINITY ? 0.0f : expf(sc[u] - nm);
            den += w;
#pragma unroll
            for (int j = 0; j < 16; ++j) val[j] += w * kv[u][j];
        }
        mx = nm;
    }

    if (m.splits == 1) {
        uint16_t* op = m.out + (long long)r * m.o_r + (long long)h * m.o_h + lane * 16;
        if (den > 0.0f) {
            const float inv = 1.0f / den;
#pragma unroll
            for (int j = 0; j < 16; ++j) val[j] *= inv;
            if constexpr (FMT == GLMLOOP_KV_I6R_SPLIT || FMT == GLMLOOP_KV_I6R_R8 ||
                          FMT == GLMLOOP_KV_I4R_SPLIT || FMT == GLMLOOP_KV_I4R_R8 ||
                          FMT == GLMLOOP_KV_I4R_G64_R8 || FMT == GLMLOOP_KV_I4R_G64_R16 ||
                          FMT == GLMLOOP_KV_MXFP4_R8) {
                rot512_inv(val, lane);
            }
#pragma unroll
            for (int j = 0; j < 16; ++j) op[j] = f32_to_bf16(val[j]);
        } else {
#pragma unroll
            for (int j = 0; j < 16; ++j) op[j] = 0;
        }
        return;
    }
    float* sp = m.scratch + ((long long)(r * m.heads + h) * m.splits + split) * kPart;
#pragma unroll
    for (int j = 0; j < 16; ++j) sp[lane * 16 + j] = val[j];
    if (lane == 0) {
        sp[kD] = mx;
        sp[kD + 1] = den;
    }
}

template <bool ROT_LAT>
__global__ __launch_bounds__(128) void attn_merge(AttnMeta m) {
    const int tid = (int)threadIdx.x, wid = tid >> 5, lane = tid & 31;
    const int r = (int)blockIdx.x;
    const int h = (int)blockIdx.y * 4 + wid;
    if (r >= m.rows || h >= m.heads) return;
    const float* base = m.scratch + (long long)(r * m.heads + h) * m.splits * kPart;
    float mx = -INFINITY;
    for (int s = 0; s < m.splits; ++s)
        if (base[(long long)s * kPart + kD + 1] > 0.0f) mx = fmaxf(mx, base[(long long)s * kPart + kD]);
    uint16_t* op = m.out + (long long)r * m.o_r + (long long)h * m.o_h + lane * 16;
    if (mx == -INFINITY) {
#pragma unroll
        for (int j = 0; j < 16; ++j) op[j] = 0;
        return;
    }
    float den = 0.0f, acc[16] = {};
    for (int s = 0; s < m.splits; ++s) {
        const float* sp = base + (long long)s * kPart;
        const float pd = sp[kD + 1];
        if (pd > 0.0f) {
            const float w = expf(sp[kD] - mx);
            den += pd * w;
#pragma unroll
            for (int j = 0; j < 16; ++j) acc[j] += sp[lane * 16 + j] * w;
        }
    }
    const float inv = 1.0f / den;
#pragma unroll
    for (int j = 0; j < 16; ++j) acc[j] *= inv;
    if constexpr (ROT_LAT) rot512_inv(acc, lane);
#pragma unroll
    for (int j = 0; j < 16; ++j) op[j] = f32_to_bf16(acc[j]);
}

/* BF16 WMMA prefill fast path (preserved from original glmloop.hip). */
template <bool TWO_BANK>
struct Bf16BankSrc {
    struct Meta {
        r4d_lmqa::Common c;
        const uint16_t* kva;
        const uint16_t* kvb;
        const int32_t* sla;
        const int32_t* slb;
        const int32_t* lna;
        const int32_t* lnb;
        long long kva_p, kva_t, kvb_p, kvb_t, sla_r, sla_c, slb_r, slb_c, lna_s, lnb_s;
        int bsa, bsb, maxa, maxb, maxslot_a, maxslot_b;
    };
    const int32_t* ra = nullptr;
    const int32_t* rb = nullptr;
    int la = 0;
    __device__ int init(const Meta& M, int r) {
        ra = M.sla + (long long)r * M.sla_r;
        la = min(max(M.lna[(long long)r * M.lna_s], 0), M.maxa);
        if constexpr (TWO_BANK) {
            rb = M.slb + (long long)r * M.slb_r;
            const int lb = min(max(M.lnb[(long long)r * M.lnb_s], 0), M.maxb);
            return la + lb;
        } else {
            return la;
        }
    }
    __device__ const void* key(const Meta& M, int k) const {
        if (!TWO_BANK || k < la) {
            const int sl = ra[(long long)k * M.sla_c];
            if (sl < 0 || sl >= M.maxslot_a) return nullptr;
            return M.kva + (long long)(sl / M.bsa) * M.kva_p + (long long)(sl % M.bsa) * M.kva_t;
        }
        const int sl = rb[(long long)(k - la) * M.slb_c];
        if (sl < 0 || sl >= M.maxslot_b) return nullptr;
        return M.kvb + (long long)(sl / M.bsb) * M.kvb_p + (long long)(sl % M.bsb) * M.kvb_t;
    }
};

template <bool TWO_BANK, int FMT>
int launch_attn_fmt(const GlmLoopAttn2Call& c, const AttnMeta& m, unsigned hg, RadStream stream) {
    const int rc = R4D_EMIT(stream, (attn_scalar<TWO_BANK, FMT>),
                            dim3((unsigned)c.M, hg, (unsigned)m.splits), dim3(128), 0, m);
    if (rc != RAD_OK || m.splits <= 1) return rc;
    constexpr bool kRot = (FMT == GLMLOOP_KV_I6R_SPLIT || FMT == GLMLOOP_KV_I6R_R8 ||
                           FMT == GLMLOOP_KV_I4R_SPLIT || FMT == GLMLOOP_KV_I4R_R8 ||
                           FMT == GLMLOOP_KV_I4R_G64_R8 || FMT == GLMLOOP_KV_I4R_G64_R16 ||
                           FMT == GLMLOOP_KV_MXFP4_R8);
    return R4D_EMIT(stream, (attn_merge<kRot>), dim3((unsigned)c.M, hg), dim3(128), 0, m);
}

template <bool TWO_BANK>
int launch_attn_common(const RadArgs* a, const GlmLoopAttn2Call& c, RadStream stream) {
    if (c.L != kD || c.R != kRD || c.heads > 64 || c.M > 65535 || c.a.bs > 256 ||
        (TWO_BANK && c.b.bs > 256))
        return RAD_E_SHAPE;
    if (c.a.pages * c.a.bs > INT_MAX || c.a.max_sel > INT_MAX / 2 ||
        (TWO_BANK && (c.b.pages * c.b.bs > INT_MAX || c.b.max_sel > INT_MAX / 2)))
        return RAD_E_SHAPE;

    /* BF16 WMMA prefill fast path */
    if (c.kv_fmt == GLMLOOP_KV_BF16) {
        const bool kv_ok = r4d_lmqa::aligned16(c.a.kv, c.a.kv_p, c.a.kv_t) &&
                           (!TWO_BANK || r4d_lmqa::aligned16(c.b.kv, c.b.kv_p, c.b.kv_t));
        if (c.M >= r4d_lmqa::kMinRows && r4d_lmqa::heads_ok(c.heads) && kv_ok &&
            r4d_lmqa::aligned16(c.q, c.q_r, c.q_h) && r4d_lmqa::aligned16(c.q_rope, c.qr_r, c.qr_h) &&
            r4d_lmqa::aligned16(c.out, c.o_r, c.o_h)) {
            typename Bf16BankSrc<TWO_BANK>::Meta w{};
            w.c.q = c.q; w.c.q_rope = c.q_rope; w.c.out = c.out; w.c.sinks = nullptr;
            w.c.q_r = c.q_r; w.c.q_h = c.q_h; w.c.qr_r = c.qr_r; w.c.qr_h = c.qr_h;
            w.c.o_r = c.o_r; w.c.o_h = c.o_h; w.c.sk_s = 0; w.c.scale = c.scale;
            w.kva = (const uint16_t*)c.a.kv; w.sla = c.a.slots; w.lna = c.a.len;
            w.kva_p = c.a.kv_p; w.kva_t = c.a.kv_t; w.sla_r = c.a.sl_r; w.sla_c = c.a.sl_c; w.lna_s = c.a.ln_s;
            w.bsa = (int)c.a.bs; w.maxa = (int)c.a.max_sel; w.maxslot_a = (int)(c.a.pages * c.a.bs);
            if constexpr (TWO_BANK) {
                w.kvb = (const uint16_t*)c.b.kv; w.slb = c.b.slots; w.lnb = c.b.len;
                w.kvb_p = c.b.kv_p; w.kvb_t = c.b.kv_t; w.slb_r = c.b.sl_r; w.slb_c = c.b.sl_c; w.lnb_s = c.b.ln_s;
                w.bsb = (int)c.b.bs; w.maxb = (int)c.b.max_sel; w.maxslot_b = (int)(c.b.pages * c.b.bs);
            }
            auto wl = [&](auto hh) -> int {
                constexpr int HH = decltype(hh)::value;
                return R4D_EMIT(stream, (r4d_lmqa::latent_mqa_wmma<Bf16BankSrc<TWO_BANK>, HH, kRD, 0, false>),
                                dim3((unsigned)c.M), dim3(r4d_lmqa::wmma_threads(HH)), 0, w);
            };
            if (c.heads == 16) return wl(std::integral_constant<int, 16>{});
            if (c.heads == 32) return wl(std::integral_constant<int, 32>{});
            if (c.heads == 48) return wl(std::integral_constant<int, 48>{});
            return wl(std::integral_constant<int, 64>{});
        }
    }

    AttnMeta m{};
    m.q = c.q; m.qr = c.q_rope; m.out = c.out;
    m.kva = c.a.kv; m.sla = c.a.slots; m.lna = c.a.len;
    m.q_r = c.q_r; m.q_h = c.q_h; m.qr_r = c.qr_r; m.qr_h = c.qr_h; m.o_r = c.o_r; m.o_h = c.o_h;
    m.kva_p = c.a.kv_p; m.kva_t = c.a.kv_t; m.sla_r = c.a.sl_r; m.sla_c = c.a.sl_c; m.lna_s = c.a.ln_s;
    m.maxslot_a = c.a.pages * c.a.bs;
    m.rows = (int)c.M; m.heads = (int)c.heads; m.bsa = (int)c.a.bs; m.maxa = (int)c.a.max_sel;
    if constexpr (TWO_BANK) {
        m.kvb = c.b.kv; m.slb = c.b.slots; m.lnb = c.b.len;
        m.kvb_p = c.b.kv_p; m.kvb_t = c.b.kv_t; m.slb_r = c.b.sl_r; m.slb_c = c.b.sl_c; m.lnb_s = c.b.ln_s;
        m.maxslot_b = c.b.pages * c.b.bs; m.bsb = (int)c.b.bs; m.maxb = (int)c.b.max_sel;
    }
    m.scale = c.scale;

    const long long max_k = c.a.max_sel + (TWO_BANK ? c.b.max_sel : 0);
    int splits = attn_splits(c.M, c.heads, max_k);
    const long long sc_slots = a->scratch ? (long long)(a->scratch_bytes / (kPart * 4)) : 0;
    if (splits > 1 && c.M * c.heads * splits > sc_slots)
        splits = (int)std::max(1LL, sc_slots / (c.M * c.heads));
    m.splits = splits;
    m.scratch = splits > 1 ? (float*)a->scratch : nullptr;
    const unsigned hg = (unsigned)((c.heads + 3) / 4);

    switch (c.kv_fmt) {
        case GLMLOOP_KV_BF16:         return launch_attn_fmt<TWO_BANK, GLMLOOP_KV_BF16>(c, m, hg, stream);
        case GLMLOOP_KV_I8_SPLIT:     return launch_attn_fmt<TWO_BANK, GLMLOOP_KV_I8_SPLIT>(c, m, hg, stream);
        case GLMLOOP_KV_I8_G64:       return launch_attn_fmt<TWO_BANK, GLMLOOP_KV_I8_G64>(c, m, hg, stream);
        case GLMLOOP_KV_FP8_UNSCALED: return launch_attn_fmt<TWO_BANK, GLMLOOP_KV_FP8_UNSCALED>(c, m, hg, stream);
        case GLMLOOP_KV_FP8_S:        return launch_attn_fmt<TWO_BANK, GLMLOOP_KV_FP8_S>(c, m, hg, stream);
        case GLMLOOP_KV_FP8_BF16R:    return launch_attn_fmt<TWO_BANK, GLMLOOP_KV_FP8_BF16R>(c, m, hg, stream);
        case GLMLOOP_KV_I6R_SPLIT:    return launch_attn_fmt<TWO_BANK, GLMLOOP_KV_I6R_SPLIT>(c, m, hg, stream);
        case GLMLOOP_KV_I6R_R8:       return launch_attn_fmt<TWO_BANK, GLMLOOP_KV_I6R_R8>(c, m, hg, stream);
        case GLMLOOP_KV_I4R_SPLIT:    return launch_attn_fmt<TWO_BANK, GLMLOOP_KV_I4R_SPLIT>(c, m, hg, stream);
        case GLMLOOP_KV_I4R_R8:       return launch_attn_fmt<TWO_BANK, GLMLOOP_KV_I4R_R8>(c, m, hg, stream);
        case GLMLOOP_KV_I4_NOROT_R8:  return launch_attn_fmt<TWO_BANK, GLMLOOP_KV_I4_NOROT_R8>(c, m, hg, stream);
        case GLMLOOP_KV_I4R_G64_R8:   return launch_attn_fmt<TWO_BANK, GLMLOOP_KV_I4R_G64_R8>(c, m, hg, stream);
        case GLMLOOP_KV_I4R_G64_R16:  return launch_attn_fmt<TWO_BANK, GLMLOOP_KV_I4R_G64_R16>(c, m, hg, stream);
        case GLMLOOP_KV_MXFP4_R8:     return launch_attn_fmt<TWO_BANK, GLMLOOP_KV_MXFP4_R8>(c, m, hg, stream);
        default:                      return RAD_E_DTYPE;
    }
}

/* ------------------------------------------------------------------ gate and blend */

template <bool WF32, bool BF32>
__global__ __launch_bounds__(256) void gate_kernel(const uint16_t* __restrict__ x, long long x_ld,
                                                   const void* __restrict__ wv, const void* __restrict__ bv,
                                                   float* __restrict__ beta, long long beta_s, int n,
                                                   float eps) {
    __shared__ float s_ss[8], s_d[8];
    const int r = (int)blockIdx.x, tid = (int)threadIdx.x, lane = tid & 31, wave = tid >> 5;
    const uint16_t* xr = x + (long long)r * x_ld;
    float ss = 0.0f, d = 0.0f;
    for (int j = tid; j < n; j += 256) {
        const float v = bf16_to_f32(xr[j]);
        const float w = WF32 ? ((const float*)wv)[j] : bf16_to_f32(((const uint16_t*)wv)[j]);
        ss += v * v;
        d += w * v;
    }
    ss = r4d_wave_sum(ss);
    d = r4d_wave_sum(d);
    if (lane == 0) {
        s_ss[wave] = ss;
        s_d[wave] = d;
    }
    __syncthreads();
    if (tid == 0) {
        float a = 0.0f, b = 0.0f;
        for (int w = 0; w < 8; ++w) {
            a += s_ss[w];
            b += s_d[w];
        }
        const float bias = BF32 ? *(const float*)bv : bf16_to_f32(*(const uint16_t*)bv);
        const float inv = 1.0f / sqrtf(a / (float)n + eps);
        const float z = b * inv + bias;
        beta[(long long)r * beta_s] = 1.0f / (1.0f + expf(-z));
    }
}

__global__ __launch_bounds__(256) void blend_kernel(uint16_t* __restrict__ h, long long h_ld,
                                                    const uint16_t* __restrict__ x, long long x_ld,
                                                    const float* __restrict__ beta, long long beta_s,
                                                    int n) {
    const int r = (int)blockIdx.y;
    const int j = (int)(blockIdx.x * 256 + threadIdx.x);
    if (j >= n) return;
    const float be = beta[(long long)r * beta_s];
    uint16_t* hp = h + (long long)r * h_ld + j;
    const float xv = bf16_to_f32(x[(long long)r * x_ld + j]);
    const float d = bf16_to_f32(*hp) - xv;
    const float p = be * d;
    *hp = f32_to_bf16(xv + p);
}

int64_t attn_scratch_common(const RadArgs* a) {
    const long long heads = (long long)rad_args_geti_or(a, "heads", 0);
    long long rows = (long long)rad_args_geti_or(a, "M", 0);
    const RadTensor* q = rad_arg_in(a, 0);
    if (rows <= 0 && q) rows = (long long)q->shape[0];
    if (heads < 1 || heads > 64 || rows < 1) return 0;
    long long worst = 0;
    for (long long m = 1; m <= std::min(rows, (long long)kSplitMaxRows); ++m) {
        const int s = attn_splits(m, heads, 1LL << 30);
        if (s > 1) worst = std::max(worst, m * heads * s);
    }
    return (int64_t)worst * kPart * 4;
}

}  /* namespace */

extern "C" int glmloop_kv_store_launch(const RadArgs* a, RadStream stream) {
    GlmLoopKvStoreCall c{};
    const int rc = glmloop_kv_store_args(a, &c);
    if (rc != RAD_OK) return rc;
    if (c.M > 65535 || c.bs > 256 || c.pages * c.bs > INT_MAX) return RAD_E_SHAPE;
    KvStoreMeta m{};
    m.kv = c.kv; m.sm = c.sm; m.cache = c.cache;
    m.kv_r = c.kv_r; m.sm_s = c.sm_s; m.c_p = c.c_p; m.c_t = c.c_t;
    m.maxslot = c.pages * c.bs;
    m.M = (int)c.M; m.bs = (int)c.bs;
    const dim3 grid((unsigned)((c.M + 3) / 4)), block(128);
    switch (c.kv_fmt) {
        case GLMLOOP_KV_BF16:         return R4D_EMIT(stream, kv_store_kernel<GLMLOOP_KV_BF16>, grid, block, 0, m);
        case GLMLOOP_KV_I8_SPLIT:     return R4D_EMIT(stream, kv_store_kernel<GLMLOOP_KV_I8_SPLIT>, grid, block, 0, m);
        case GLMLOOP_KV_I8_G64:       return R4D_EMIT(stream, kv_store_kernel<GLMLOOP_KV_I8_G64>, grid, block, 0, m);
        case GLMLOOP_KV_FP8_UNSCALED: return R4D_EMIT(stream, kv_store_kernel<GLMLOOP_KV_FP8_UNSCALED>, grid, block, 0, m);
        case GLMLOOP_KV_FP8_S:        return R4D_EMIT(stream, kv_store_kernel<GLMLOOP_KV_FP8_S>, grid, block, 0, m);
        case GLMLOOP_KV_FP8_BF16R:    return R4D_EMIT(stream, kv_store_kernel<GLMLOOP_KV_FP8_BF16R>, grid, block, 0, m);
        case GLMLOOP_KV_I6R_SPLIT:    return R4D_EMIT(stream, kv_store_kernel<GLMLOOP_KV_I6R_SPLIT>, grid, block, 0, m);
        case GLMLOOP_KV_I6R_R8:       return R4D_EMIT(stream, kv_store_kernel<GLMLOOP_KV_I6R_R8>, grid, block, 0, m);
        case GLMLOOP_KV_I4R_SPLIT:    return R4D_EMIT(stream, kv_store_kernel<GLMLOOP_KV_I4R_SPLIT>, grid, block, 0, m);
        case GLMLOOP_KV_I4R_R8:       return R4D_EMIT(stream, kv_store_kernel<GLMLOOP_KV_I4R_R8>, grid, block, 0, m);
        case GLMLOOP_KV_I4_NOROT_R8:  return R4D_EMIT(stream, kv_store_kernel<GLMLOOP_KV_I4_NOROT_R8>, grid, block, 0, m);
        case GLMLOOP_KV_I4R_G64_R8:   return R4D_EMIT(stream, kv_store_kernel<GLMLOOP_KV_I4R_G64_R8>, grid, block, 0, m);
        case GLMLOOP_KV_I4R_G64_R16:  return R4D_EMIT(stream, kv_store_kernel<GLMLOOP_KV_I4R_G64_R16>, grid, block, 0, m);
        case GLMLOOP_KV_MXFP4_R8:     return R4D_EMIT(stream, kv_store_kernel<GLMLOOP_KV_MXFP4_R8>, grid, block, 0, m);
        default:                      return RAD_E_DTYPE;
    }
}

extern "C" int64_t glmloop_attn1_scratch(const RadArgs* a) { return attn_scratch_common(a); }
extern "C" int64_t glmloop_attn2_scratch(const RadArgs* a) { return attn_scratch_common(a); }

extern "C" int glmloop_attn1_launch(const RadArgs* a, RadStream stream) {
    GlmLoopAttn2Call c{};
    const int rc = glmloop_attn1_args(a, &c);
    return rc == RAD_OK ? launch_attn_common<false>(a, c, stream) : rc;
}

extern "C" int glmloop_attn2_launch(const RadArgs* a, RadStream stream) {
    GlmLoopAttn2Call c{};
    const int rc = glmloop_attn2_args(a, &c);
    return rc == RAD_OK ? launch_attn_common<true>(a, c, stream) : rc;
}

extern "C" int glmloop_gate_launch(const RadArgs* a, RadStream stream) {
    GlmLoopGateCall c{};
    const int rc = glmloop_gate_args(a, &c);
    if (rc != RAD_OK) return rc;
    if (c.M > 65535 || c.n > INT_MAX) return RAD_E_SHAPE;
    const dim3 grid((unsigned)c.M), block(256);
    if (c.w_f32)
        return c.b_f32 ? R4D_EMIT(stream, (gate_kernel<true, true>), grid, block, 0, c.x, (long long)c.x_ld, c.w, c.b, c.beta, (long long)c.beta_s, (int)c.n, c.eps)
                       : R4D_EMIT(stream, (gate_kernel<true, false>), grid, block, 0, c.x, (long long)c.x_ld, c.w, c.b, c.beta, (long long)c.beta_s, (int)c.n, c.eps);
    return c.b_f32 ? R4D_EMIT(stream, (gate_kernel<false, true>), grid, block, 0, c.x, (long long)c.x_ld, c.w, c.b, c.beta, (long long)c.beta_s, (int)c.n, c.eps)
                   : R4D_EMIT(stream, (gate_kernel<false, false>), grid, block, 0, c.x, (long long)c.x_ld, c.w, c.b, c.beta, (long long)c.beta_s, (int)c.n, c.eps);
}

extern "C" int glmloop_blend_launch(const RadArgs* a, RadStream stream) {
    GlmLoopBlendCall c{};
    const int rc = glmloop_blend_args(a, &c);
    if (rc != RAD_OK) return rc;
    if (c.M > 65535 || c.n > INT_MAX - 256) return RAD_E_SHAPE;
    return R4D_EMIT(stream, blend_kernel, dim3((unsigned)((c.n + 255) / 256), (unsigned)c.M), dim3(256), 0,
                    c.h, (long long)c.h_ld, c.x, (long long)c.x_ld, c.beta, (long long)c.beta_s, (int)c.n);
}

/* ================================================================ attn_paged head_dim=64 gqa=8 */
namespace {

struct AttnH64Args {
    const uint16_t* q;
    const void*     kv;
    const int32_t*  bt;
    const int32_t*  seqused;
    const float*    kdes;
    const float*    vdes;
    const int32_t*  cu;
    uint16_t*       out;
    long long q_rs, q_hs, o_rs, o_hs;
    long long kv_sb, kv_sh, kv_st;
    long long bt_rs, bt_cs, su_s, cu_s;
    int rows, n_seq, kv_heads, n_blocks, max_blocks, window, causal;
    float scale;
};

template <bool I8>
__global__ __launch_bounds__(256) void attn_h64_gqa8_kernel(AttnH64Args a) {
    __shared__ float sh_k[16][64];
    __shared__ float sh_v[16][64];

    const int tid  = (int)threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int tok  = (int)blockIdx.x;
    const int kh   = (int)blockIdx.y;
    if (tok >= a.rows || kh >= a.kv_heads) return;

    int seq = -1, qlen = 0, qi = 0;
    if (!a.cu) {
        qlen = a.rows / a.n_seq;
        seq  = tok / qlen;
        qi   = tok % qlen;
    } else {
        for (int s = 0; s < a.n_seq; ++s) {
            const int lo = a.cu[(long long)s * a.cu_s];
            const int hi = a.cu[(long long)(s + 1) * a.cu_s];
            if (tok >= lo && tok < hi) { seq = s; qlen = hi - lo; qi = tok - lo; break; }
        }
    }
    if (seq < 0 || qlen <= 0) return;

    const int qh = kh * 8 + wave;
    const float kds = (!I8 && a.kdes) ? a.kdes[(long long)seq * a.kv_heads + kh] : 1.0f;
    const float vds = (!I8 && a.vdes) ? a.vdes[(long long)seq * a.kv_heads + kh] : 1.0f;
    const float qscale = a.scale * kds;

    const uint16_t* qp = a.q + (long long)tok * a.q_rs + (long long)qh * a.q_hs;
    const float q0 = bf16_to_f32(qp[lane]) * qscale;
    const float q1 = bf16_to_f32(qp[lane + 32]) * qscale;

    const int ctx  = a.seqused[(long long)seq * a.su_s];
    const int pos  = ctx - qlen + qi;
    const int jcap = a.max_blocks * 16;
    const int jend = ctx < jcap ? ctx : jcap;
    const int j_lo = a.window > 0 ? max(0, pos - a.window + 1) : 0;
    const int j_hi = a.causal ? min(jend, pos + 1)
                              : (a.window > 0 ? min(jend, pos + a.window) : jend);

    float mx = -INFINITY, den = 0.0f, acc0 = 0.0f, acc1 = 0.0f;

    if (j_lo < j_hi) {
        const int b_lo = j_lo >> 4;
        const int b_hi = (j_hi - 1) >> 4;
        const int lt   = tid >> 4;
        const int ld0  = (tid & 15) * 4;

        for (int bi = b_lo; bi <= b_hi; ++bi) {
            const int pb = a.bt[(long long)seq * a.bt_rs + (long long)bi * a.bt_cs];
            if (pb < 0 || pb >= a.n_blocks) continue;
            const long long off = (long long)pb * a.kv_sb + (long long)kh * a.kv_sh +
                                  (long long)lt * a.kv_st;
            if constexpr (I8) {
                const int8_t* rp = (const int8_t*)a.kv + off;
                const uint8_t* sp = (const uint8_t*)(rp + 128);
                const float ks = gl_f16_to_f32(gl_ld_u16(sp));
                const float vs = gl_f16_to_f32(gl_ld_u16(sp + 2));
#pragma unroll
                for (int u = 0; u < 4; ++u) {
                    sh_k[lt][ld0 + u] = (float)rp[ld0 + u] * ks;
                    sh_v[lt][ld0 + u] = (float)rp[64 + ld0 + u] * vs;
                }
            } else {
                const uint16_t* rp = (const uint16_t*)a.kv + off;
#pragma unroll
                for (int u = 0; u < 4; ++u) {
                    sh_k[lt][ld0 + u] = bf16_to_f32(rp[ld0 + u]);
                    sh_v[lt][ld0 + u] = bf16_to_f32(rp[64 + ld0 + u]);
                }
            }
            __syncthreads();

            const int jbase = bi << 4;
            const int t0 = jbase < j_lo ? (j_lo - jbase) : 0;
            const int t1 = (jbase + 16) > j_hi ? (j_hi - jbase) : 16;
            for (int t = t0; t < t1; ++t) {
                const float dot = r4d_wave_sum(q0 * sh_k[t][lane] + q1 * sh_k[t][lane + 32]);
                const float m_new = fmaxf(mx, dot);
                const float alpha = (mx == -INFINITY) ? 0.0f : expf(mx - m_new);
                const float p     = expf(dot - m_new);
                acc0 = acc0 * alpha + p * sh_v[t][lane];
                acc1 = acc1 * alpha + p * sh_v[t][lane + 32];
                den  = den * alpha + p;
                mx   = m_new;
            }
            __syncthreads();
        }
    }

    uint16_t* op = a.out + (long long)tok * a.o_rs + (long long)qh * a.o_hs;
    if (den > 0.0f) {
        const float inv = vds / den;
        op[lane]      = f32_to_bf16(acc0 * inv);
        op[lane + 32] = f32_to_bf16(acc1 * inv);
    } else {
        op[lane]      = 0;
        op[lane + 32] = 0;
    }
}

template <bool I8>
int launch_attn_h64(const RadArgs* a, RadStream stream) {
    GlmLoopAttnH64Call c{};
    const int rc = glmloop_attn_h64_args(a, I8, &c);
    if (rc != RAD_OK) return rc;
    if (c.rows == 0) return RAD_OK;
    if (c.rows > 65535 || c.kv_heads > 65535 || c.n_seq > INT_MAX || c.max_blocks > (INT_MAX / 16))
        return RAD_E_SHAPE;
    AttnH64Args ka{};
    ka.q = c.q; ka.kv = c.kv; ka.bt = c.bt; ka.seqused = c.seqused;
    ka.kdes = c.kdes; ka.vdes = c.vdes; ka.cu = c.cu; ka.out = c.out;
    ka.q_rs = c.q_rs; ka.q_hs = c.q_hs; ka.o_rs = c.o_rs; ka.o_hs = c.o_hs;
    ka.kv_sb = c.kv_sb; ka.kv_sh = c.kv_sh; ka.kv_st = c.kv_st;
    ka.bt_rs = c.bt_rs; ka.bt_cs = c.bt_cs; ka.su_s = c.su_s; ka.cu_s = c.cu_s;
    ka.rows = (int)c.rows; ka.n_seq = (int)c.n_seq; ka.kv_heads = (int)c.kv_heads;
    ka.n_blocks = (int)c.n_blocks; ka.max_blocks = (int)c.max_blocks;
    ka.window = (int)c.window; ka.causal = c.causal; ka.scale = c.scale;
    return R4D_EMIT(stream, attn_h64_gqa8_kernel<I8>,
                    dim3((unsigned)c.rows, (unsigned)c.kv_heads), dim3(256), 0, ka);
}

}  /* namespace */

extern "C" int glmloop_attn_h64_bf16_launch(const RadArgs* a, RadStream stream) {
    return launch_attn_h64<false>(a, stream);
}
extern "C" int glmloop_attn_h64_i8_launch(const RadArgs* a, RadStream stream) {
    return launch_attn_h64<true>(a, stream);
}
