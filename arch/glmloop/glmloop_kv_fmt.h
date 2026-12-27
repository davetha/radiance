/* glmloop_kv_fmt.h -- GLM-5.4 MLA latent+rope KV cache formats.
 *
 * Single source of truth shared by glmloop.hip (device), ref_glmloop.cpp (host reference),
 * glmloop.cpp (arg validation), and glmloop_arch.so (KV group sizing).
 *
 * Every format stores one token's [latent 512 | k_rope 64] (576 elements) in an aligned
 * `row_bytes` record with SEPARATE scale(s) for latent and k_rope, fixing the 179-404x
 * dynamic-range mismatch on GLM-5.4 layers L00..L07 where stock kv_store(head_dim=288)
 * shared one f16 scale across latent[288..511] and k_rope[0..63].
 *
 * Pure C++ / HIP header, no external dependencies beyond stdint/cmath/cstring.
 */
#ifndef GLMLOOP_KV_FMT_H
#define GLMLOOP_KV_FMT_H

#include <rad_types.h>
#include <cmath>
#include <cstdint>
#include <cstring>

#ifdef __HIPCC__
#define GL_HD __host__ __device__
#else
#define GL_HD
#endif

enum GlmLoopKvFmt {
    GLMLOOP_KV_BF16         = 0,  /* 1152 B: 512 bf16 lat + 64 bf16 rope */
    GLMLOOP_KV_I8_SPLIT     = 1,  /*  580 B: 512 i8 lat + 64 i8 rope + 2 f16 scales */
    GLMLOOP_KV_I8_G64       = 2,  /*  596 B: 512 i8 lat + 64 i8 rope + 8 f16 lat scales + 1 f16 rope + 2B pad */
    GLMLOOP_KV_FP8_UNSCALED = 3,  /*  576 B: 512 e4m3 lat + 64 e4m3 rope (scale=1; ablation) */
    GLMLOOP_KV_FP8_S        = 4,  /*  580 B: 512 e4m3 lat + 64 e4m3 rope + 2 f16 scales */
    GLMLOOP_KV_FP8_BF16R    = 5,  /*  644 B: 512 e4m3 lat + 64 bf16 rope + 1 f16 lat scale + 2B pad */
    GLMLOOP_KV_I6R_SPLIT    = 6,  /*  436 B: R512 6b midrise lat (256+128) + R64 6b rope (32+16) + 2 f16 scales */
    GLMLOOP_KV_I6R_R8       = 7,  /*  452 B: R512 6b midrise lat (256+128) + 64 i8 rope + 2 f16 scales */
    GLMLOOP_KV_I4R_SPLIT    = 8,  /*  292 B: R512 4b midrise lat (256) + R64 4b rope (32) + 2 f16 scales */
    GLMLOOP_KV_I4R_R8       = 9,  /*  324 B: R512 4b midrise lat (256) + 64 i8 rope + 2 f16 scales */
    GLMLOOP_KV_I4_NOROT_R8  = 10, /*  324 B: unrotated 4b midrise lat (256) + 64 i8 rope + 2 f16 scales */
    GLMLOOP_KV_I4R_G64_R8   = 11, /*  340 B: R512 4b midrise lat (256) + 64 i8 rope + 8 f16 lat + 1 f16 rope + 2B pad */
    GLMLOOP_KV_I4R_G64_R16  = 12, /*  400 B: R512 4b midrise lat (256) + 64 bf16 rope (128) + 8 f16 lat scales */
    GLMLOOP_KV_MXFP4_R8     = 13, /*  340 B: R512 OCP FP4 E2M1 (256) + 64 i8 rope + 16 E8M0 lat + 1 f16 rope + 2B pad */
    GLMLOOP_KV_COUNT        = 14
};

/* 512-bit fixed pseudorandom sign table for R_512 = H_512 D_512 / sqrt(512).
 * First 8 words match Radiance's RAD_KV_I4R_SIGNS; words 8..15 are SplitMix64 extensions.
 * Words 0..1 are also used for R_64 = H_64 D_64 / 8 on k_rope. */
static constexpr uint32_t kGlmKvSigns[16] = {
    0xa80e5d37u, 0xa09eeca0u, 0x74da0220u, 0x1e739660u,
    0x63a4ec35u, 0x42061f18u, 0x392919a2u, 0xb850ed2eu,
    0xd1b54a32u, 0x94d049bbu, 0xbf58476du, 0x3c79ac49u,
    0x2c6fe96eu, 0x85ebca6bu, 0xc2b2ae35u, 0x27d4eb2fu,
};

/* OCP FP4 E2M1 unsigned 4-bit code -> f32 value (bit 3 = sign, bits 0..2 = magnitude). */
static constexpr float kGlmFp4Lut[16] = {
     0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
};

static inline GL_HD int glmloop_kv_row_bytes(int fmt) {
    switch (fmt) {
        case GLMLOOP_KV_BF16:         return 1152;
        case GLMLOOP_KV_I8_SPLIT:     return 580;
        case GLMLOOP_KV_I8_G64:       return 596;
        case GLMLOOP_KV_FP8_UNSCALED: return 576;
        case GLMLOOP_KV_FP8_S:        return 580;
        case GLMLOOP_KV_FP8_BF16R:    return 644;
        case GLMLOOP_KV_I6R_SPLIT:    return 436;
        case GLMLOOP_KV_I6R_R8:       return 452;
        case GLMLOOP_KV_I4R_SPLIT:    return 292;
        case GLMLOOP_KV_I4R_R8:       return 324;
        case GLMLOOP_KV_I4_NOROT_R8:  return 324;
        case GLMLOOP_KV_I4R_G64_R8:   return 340;
        case GLMLOOP_KV_I4R_G64_R16:  return 400;
        case GLMLOOP_KV_MXFP4_R8:     return 340;
        default:                      return 0;
    }
}

static inline GL_HD bool glmloop_kv_rotates_latent(int fmt) {
    return fmt == GLMLOOP_KV_I6R_SPLIT || fmt == GLMLOOP_KV_I6R_R8 ||
           fmt == GLMLOOP_KV_I4R_SPLIT || fmt == GLMLOOP_KV_I4R_R8 ||
           fmt == GLMLOOP_KV_I4R_G64_R8 || fmt == GLMLOOP_KV_I4R_G64_R16 ||
           fmt == GLMLOOP_KV_MXFP4_R8;
}

static inline GL_HD bool glmloop_kv_rotates_rope(int fmt) {
    return fmt == GLMLOOP_KV_I6R_SPLIT || fmt == GLMLOOP_KV_I4R_SPLIT;
}

static inline const char* glmloop_kv_fmt_name(int fmt) {
    switch (fmt) {
        case GLMLOOP_KV_BF16:         return "bf16";
        case GLMLOOP_KV_I8_SPLIT:     return "i8_split";
        case GLMLOOP_KV_I8_G64:       return "i8_g64";
        case GLMLOOP_KV_FP8_UNSCALED: return "fp8_unscaled";
        case GLMLOOP_KV_FP8_S:        return "fp8_s";
        case GLMLOOP_KV_FP8_BF16R:    return "fp8_bf16r";
        case GLMLOOP_KV_I6R_SPLIT:    return "i6r_split";
        case GLMLOOP_KV_I6R_R8:       return "i6r_r8";
        case GLMLOOP_KV_I4R_SPLIT:    return "i4r_split";
        case GLMLOOP_KV_I4R_R8:       return "i4r_r8";
        case GLMLOOP_KV_I4_NOROT_R8:  return "i4_norot_r8";
        case GLMLOOP_KV_I4R_G64_R8:   return "i4r_g64_r8";
        case GLMLOOP_KV_I4R_G64_R16:  return "i4r_g64_r16";
        case GLMLOOP_KV_MXFP4_R8:     return "mxfp4_r8";
        default:                      return nullptr;
    }
}

static inline int glmloop_kv_fmt_parse(const char* s) {
    if (!s || !*s) return -1;
    if (!std::strcmp(s, "bf16"))         return GLMLOOP_KV_BF16;
    if (!std::strcmp(s, "i8") || !std::strcmp(s, "i8_split")) return GLMLOOP_KV_I8_SPLIT;
    if (!std::strcmp(s, "i8_g64"))       return GLMLOOP_KV_I8_G64;
    if (!std::strcmp(s, "fp8_unscaled")) return GLMLOOP_KV_FP8_UNSCALED;
    if (!std::strcmp(s, "fp8") || !std::strcmp(s, "fp8_s"))   return GLMLOOP_KV_FP8_S;
    if (!std::strcmp(s, "fp8_bf16r"))    return GLMLOOP_KV_FP8_BF16R;
    if (!std::strcmp(s, "i6r_split"))    return GLMLOOP_KV_I6R_SPLIT;
    if (!std::strcmp(s, "i6r") || !std::strcmp(s, "i6r_r8"))  return GLMLOOP_KV_I6R_R8;
    if (!std::strcmp(s, "i4r_split"))    return GLMLOOP_KV_I4R_SPLIT;
    if (!std::strcmp(s, "i4r_r8"))       return GLMLOOP_KV_I4R_R8;
    if (!std::strcmp(s, "i4_norot_r8"))  return GLMLOOP_KV_I4_NOROT_R8;
    if (!std::strcmp(s, "i4r") || !std::strcmp(s, "i4r_g64_r8")) return GLMLOOP_KV_I4R_G64_R8;
    if (!std::strcmp(s, "i4r_g64_r16"))  return GLMLOOP_KV_I4R_G64_R16;
    if (!std::strcmp(s, "mxfp4_r8"))     return GLMLOOP_KV_MXFP4_R8;
    return -1;
}

/* Radiance KV group (dtype, head_dim=288, state_dim[0]) that allocates exact `row_bytes` per token
 * (block_size=1) via Radiance 2.13's `rad_kv_group_row_elems()` (`state_dim[0]`, same mechanism as
 * arch/hyv4flash). */
static inline uint32_t glmloop_kv_group_dtype(int fmt) {
    switch (fmt) {
        case GLMLOOP_KV_BF16:         return RAD_BF16;
        case GLMLOOP_KV_I8_SPLIT:
        case GLMLOOP_KV_I8_G64:       return RAD_I8;
        case GLMLOOP_KV_FP8_UNSCALED:
        case GLMLOOP_KV_FP8_S:
        case GLMLOOP_KV_FP8_BF16R:    return RAD_U8;
        case GLMLOOP_KV_I6R_SPLIT:
        case GLMLOOP_KV_I6R_R8:       return RAD_I6R;
        case GLMLOOP_KV_I4R_SPLIT:
        case GLMLOOP_KV_I4R_R8:
        case GLMLOOP_KV_I4_NOROT_R8:
        case GLMLOOP_KV_I4R_G64_R8:
        case GLMLOOP_KV_I4R_G64_R16:
        case GLMLOOP_KV_MXFP4_R8:     return RAD_I4R;
        default:                      return RAD_U8;
    }
}
static inline int64_t glmloop_kv_group_head_dim(int fmt) {
    (void)fmt;
    return 288; /* honest (512 + 64) / 2 */
}
static inline int64_t glmloop_kv_group_state_dim(int fmt) {
    return fmt == GLMLOOP_KV_BF16 ? 0 : glmloop_kv_row_bytes(fmt);
}
static inline int64_t glmloop_kv_tensor_row_elems(int fmt) {
    return fmt == GLMLOOP_KV_BF16 ? 576 : glmloop_kv_row_bytes(fmt);
}

/* ================================================================== exact bit-identical codecs */

static inline GL_HD uint32_t gl_f2u(float f) {
    return __builtin_bit_cast(uint32_t, f);
}
static inline GL_HD float gl_u2f(uint32_t u) {
    return __builtin_bit_cast(float, u);
}

static inline GL_HD float gl_bf16_to_f32(uint16_t h) {
    return gl_u2f((uint32_t)h << 16);
}
static inline GL_HD uint16_t gl_f32_to_bf16(float f) {
    uint32_t u = gl_f2u(f);
    if ((u & 0x7fffffffu) > 0x7f800000u) return (uint16_t)((u >> 16) | 0x0040u);
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7fffu + lsb;
    return (uint16_t)(u >> 16);
}

/* IEEE 754 binary16 <-> binary32 with FULL subnormal preservation (no FTZ!), identical on host & GPU. */
static inline GL_HD float gl_f16_to_f32(uint16_t h) {
    const uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    const uint32_t exp  = (h >> 10) & 0x1fu;
    const uint32_t mant = h & 0x03ffu;
    if (exp == 0u) {
        if (mant == 0u) return gl_u2f(sign);
        float f = (float)mant * (1.0f / 16777216.0f); /* mant * 2^-24 */
        return sign ? -f : f;
    }
    if (exp == 31u) return gl_u2f(sign | 0x7f800000u | (mant << 13));
    return gl_u2f(sign | ((exp + 112u) << 23) | (mant << 13));
}

static inline GL_HD uint16_t gl_f32_to_f16(float f) {
    const uint32_t u = gl_f2u(f);
    const uint16_t sign = (uint16_t)((u >> 16) & 0x8000u);
    const uint32_t exp  = (u >> 23) & 0xffu;
    const uint32_t mant = u & 0x007fffffu;
    if (exp == 255u) {
        if (mant != 0u) return (uint16_t)(sign | 0x7e00u);
        return (uint16_t)(sign | 0x7c00u);
    }
    const int e = (int)exp - 127 + 15;
    if (e >= 31) return (uint16_t)(sign | 0x7bffu); /* saturate to max finite 65504 */
    if (e <= 0) {
        if (e < -10) return sign;
        const uint32_t m = mant | 0x00800000u;
        const int shift = 14 - e; /* 14..24 */
        const uint32_t half_bit = 1u << (shift - 1);
        const uint32_t rem = m & ((1u << shift) - 1u);
        uint32_t q = m >> shift;
        if (rem > half_bit || (rem == half_bit && (q & 1u))) ++q;
        return (uint16_t)(sign | q);
    }
    uint32_t m = mant + 0x00000fffu + ((mant >> 13) & 1u);
    if (m & 0x00800000u) {
        m = 0u;
        if (e + 1 >= 31) return (uint16_t)(sign | 0x7bffu);
        return (uint16_t)(sign | ((uint16_t)(e + 1) << 10));
    }
    return (uint16_t)(sign | ((uint16_t)e << 10) | (uint16_t)(m >> 13));
}

/* OCP FP8 E4M3FN (bias 7, max +-448, no Inf, 0x7f/0xff = NaN), round-to-nearest-even, saturating. */
static inline GL_HD float gl_e4m3_to_f32(uint8_t b) {
    const uint32_t s = (uint32_t)(b & 0x80u) << 24;
    const uint32_t e = (b >> 3) & 0xfu;
    const uint32_t m = b & 0x7u;
    if (e == 0u) {
        if (m == 0u) return gl_u2f(s);
        float f = (float)m * (1.0f / 512.0f); /* m * 2^-9 */
        return s ? -f : f;
    }
    if (e == 15u && m == 7u) return gl_u2f(s | 0x7fc00000u);
    return gl_u2f(s | ((e + 120u) << 23) | (m << 20));
}

static inline GL_HD uint8_t gl_f32_to_e4m3(float f) {
    const uint32_t u = gl_f2u(f);
    const uint8_t s = (uint8_t)((u >> 24) & 0x80u);
    const uint32_t a = u & 0x7fffffffu;
    if (a > 0x7f800000u) return (uint8_t)(s | 0x7fu);
    if (a >= 0x43e00000u) return (uint8_t)(s | 0x7eu); /* >= 448 -> saturate 448 */
    if (a < 0x3b000000u) return s;                    /* < 2^-10 -> 0 */
    const int exp = (int)(a >> 23) - 127;
    const uint32_t mant = a & 0x007fffffu;
    if (exp < -6) {
        /* subnormal: value = m * 2^-9, shift = 23 + (-6 - exp) - 3 = 14 - exp? Wait:
         * mant_full = (1<<23)|mant represents val * 2^(23 - exp). We want val * 2^9 = mant_full >> (14 - exp). */
        const uint32_t mf = mant | 0x00800000u;
        const int shift = 14 - exp; /* exp=-7 -> 21, exp=-9 -> 23, exp=-10 -> 24 */
        const uint32_t hb = 1u << (shift - 1);
        const uint32_t rem = mf & ((1u << shift) - 1u);
        uint32_t q = mf >> shift;
        if (rem > hb || (rem == hb && (q & 1u))) ++q;
        if (q >= 8u) return (uint8_t)(s | 0x08u); /* rounded up to min normal 2^-6 */
        return (uint8_t)(s | q);
    }
    int e4 = exp + 7; /* 1..15 */
    uint32_t m = mant + 0x0007ffffu + ((mant >> 20) & 1u);
    uint32_t q = m >> 20;
    if (q >= 8u) {
        q = 0u;
        ++e4;
    }
    if (e4 > 15 || (e4 == 15 && q == 7u)) return (uint8_t)(s | 0x7eu);
    return (uint8_t)(s | ((uint8_t)e4 << 3) | (uint8_t)q);
}

/* OCP FP4 E2M1 quantizer: maps scaled float `x` to 4-bit code [0..15], nearest-even. */
static inline GL_HD uint8_t gl_f32_to_fp4(float x) {
    const uint8_t sign = (gl_f2u(x) >> 28) & 8u;
    const float ax = fabsf(x);
    uint8_t mag;
    if      (ax <= 0.25f) mag = 0u;           /* tie 0.25 -> even 0 */
    else if (ax <  0.75f) mag = 1u;           /* tie 0.75 -> even 2 */
    else if (ax <= 1.25f) mag = 2u;           /* tie 1.25 -> even 2 */
    else if (ax <  1.75f) mag = 3u;           /* tie 1.75 -> even 4 */
    else if (ax <= 2.50f) mag = 4u;           /* tie 2.50 -> even 4 */
    else if (ax <  3.50f) mag = 5u;           /* tie 3.50 -> even 6 */
    else if (ax <= 5.00f) mag = 6u;           /* tie 5.00 -> even 6 */
    else                  mag = 7u;
    return (uint8_t)(sign | mag);
}

/* E8M0 scale byte for MXFP4 block-32: smallest power of 2 >= amax / 6.0f (zero clipping). */
static inline GL_HD uint8_t gl_mxfp4_e8m0(float amax) {
    if (!(amax > 0.0f)) return 0u;
    const float need = amax * (1.0f / 6.0f);
    const uint32_t u = gl_f2u(need);
    int exp = (int)((u >> 23) & 0xffu);
    if ((u & 0x007fffffu) != 0u) ++exp; /* ceil to next power of 2 */
    if (exp < 1) exp = 1;
    if (exp > 254) exp = 254;
    return (uint8_t)exp;
}

static inline GL_HD float gl_e8m0_to_f32(uint8_t e) {
    return e == 0u ? 0.0f : gl_u2f((uint32_t)e << 23);
}

/* Radiance rad_kv_i4r.h 16-candidate MSE scale multiplier & ceiling. */
static inline GL_HD float gl_midrise_cand(int bits, int j) {
    return bits == 6 ? (float)(128 - j) / 4032.0f : (float)(32 - j) / 240.0f;
}
static inline GL_HD float gl_midrise_smax(int bits) {
    return bits == 6 ? 2048.0f : 8192.0f;
}

/* Midrise quantizer: floor(y * inv_s) clamped to [-half, half-1], stored unsigned u = c + half. */
static inline GL_HD int gl_midrise_code(float y, float inv_s, int bits) {
    const int half = bits == 6 ? 32 : 8;
    int c = (int)floorf(y * inv_s);
    if (c < -half) c = -half;
    if (c > half - 1) c = half - 1;
    return c;
}

/* Little-endian f16 load/store helpers safe on unaligned byte pointers. */
static inline GL_HD uint16_t gl_ld_u16(const uint8_t* p) {
    return (uint16_t)p[0] | ((uint16_t)p[1] << 8);
}
static inline GL_HD void gl_st_u16(uint8_t* p, uint16_t v) {
    p[0] = (uint8_t)(v & 0xffu);
    p[1] = (uint8_t)(v >> 8);
}

/* Round-to-nearest-even symmetric int8 [-127, 127]. */
static inline GL_HD int8_t gl_q_i8(float v, float inv_s) {
    float q = rintf(v * inv_s);
    if (q < -127.0f) q = -127.0f;
    if (q >  127.0f) q =  127.0f;
    return (int8_t)(int)q;
}

#endif /* GLMLOOP_KV_FMT_H */
