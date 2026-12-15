// Fast-path integer decode per GGML type (rules K1, K11): one sub-block's integer codes and FP32 scale products, host and device.
#pragma once
#include <cstdint>

#define Q4AMD_WITH_IQ3_TABLES  // iq3_presigned; an includer that includes arith_host.hpp first defines it too
#include "amd/arith_host.hpp"
#include "model_format_iq.hpp"

#if defined(__clang__)
#define FP_UNROLL _Pragma("unroll")
#else
#define FP_UNROLL
#endif
#if defined(__HIPCC__)
#define FP_INL __attribute__((always_inline))  // FpSub stays in registers only when its writer is inlined
#else
#define FP_INL
#endif

namespace q4amd::fp {

// Weight i is q[i] * dw - mw (mw is GGML's dmin * m, kept positive: the chain subtracts it); q[n..31] are 0; mw is +0 unless Q4_K or Q5_K.
struct FpSub { int8_t q[32]; float dw, mw; uint8_t n, q_unsigned; };

constexpr int8_t FP_IQ4NL_K[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};

Q4AMD_FN bool fp_type_float(uint32_t t) { return t == q4iq::GGML_TYPE_F32 || t == q4iq::GGML_TYPE_BF16; }

// Weights per fp_dec_sub call; 0 for a type it does not decode (float or unknown).
Q4AMD_FN int fp_sub_len(uint32_t t) {
    switch (t) {
        case q4iq::GGML_TYPE_Q8_0: case q4iq::GGML_TYPE_Q4_0: case q4iq::GGML_TYPE_IQ4_NL: case q4iq::GGML_TYPE_IQ4_XS:
        case q4iq::GGML_TYPE_Q4_K: case q4iq::GGML_TYPE_Q5_K: case q4iq::GGML_TYPE_IQ3_XXS: return 32;
        case q4iq::GGML_TYPE_Q6_K: return 16;
        default: return 0;
    }
}

Q4AMD_FN bool fp_type_known(uint32_t t) { return fp_sub_len(t) > 0 || fp_type_float(t); }

// Bytes of one GGML block, and sub-blocks per block; 0 for a type fp_dec_blk does not decode.
Q4AMD_FN int fp_blk_bytes(uint32_t t) {
    switch (t) {
        case q4iq::GGML_TYPE_Q8_0: return 34;
        case q4iq::GGML_TYPE_Q4_0: case q4iq::GGML_TYPE_IQ4_NL: return 18;
        case q4iq::GGML_TYPE_IQ4_XS: return 136;
        case q4iq::GGML_TYPE_Q4_K: return 144;
        case q4iq::GGML_TYPE_Q5_K: return 176;
        case q4iq::GGML_TYPE_Q6_K: return 210;
        case q4iq::GGML_TYPE_IQ3_XXS: return 98;
        default: return 0;
    }
}
Q4AMD_FN int fp_blk_subs(uint32_t t) {
    const int n = fp_sub_len(t);
    return n == 0 ? 0 : (t == q4iq::GGML_TYPE_Q8_0 || t == q4iq::GGML_TYPE_Q4_0 || t == q4iq::GGML_TYPE_IQ4_NL ? 32 : 256) / n;
}

Q4AMD_FN float fp_f16_(const uint8_t* p) { return f16_to_f32((uint16_t)(p[0] | (p[1] << 8))); }

// 32 codes from 16 bytes: low nibbles, then high nibbles, through a 16-entry table (nullptr: nibble - 8).
Q4AMD_FN FP_INL void fp_nib32_(const uint8_t* qs, const int8_t* tab, int8_t* q) {
    FP_UNROLL
    for (int i = 0; i < 32; ++i) {
        const int v = (qs[i & 15] >> (4 * (i >> 4))) & 15;
        q[i] = (int8_t)(tab ? tab[v] : v - 8);
    }
}

// Sub-block j of one raw GGML block at b, wherever the block sits; 0, or -1 with out untouched.
Q4AMD_FN FP_INL int fp_dec_blk(uint32_t type, const uint8_t* b, int j, FpSub* out) {
    if (fp_sub_len(type) == 0) return -1;
    out->mw = 0.0f;
    out->q_unsigned = 0;
    out->n = 32;
    switch (type) {
        case q4iq::GGML_TYPE_Q8_0:
            out->dw = fp_f16_(b);
            FP_UNROLL
            for (int i = 0; i < 32; ++i) out->q[i] = (int8_t)b[2 + i];
            return 0;
        case q4iq::GGML_TYPE_Q4_0:
            out->dw = fp_f16_(b);
            fp_nib32_(b + 2, nullptr, out->q);
            return 0;
        case q4iq::GGML_TYPE_IQ4_NL:
            out->dw = fp_f16_(b);
            fp_nib32_(b + 2, FP_IQ4NL_K, out->q);
            return 0;
        case q4iq::GGML_TYPE_IQ4_XS: {
            const int ls = ((b[4 + (j >> 1)] >> (4 * (j & 1))) & 15) | (((b[2 + (j >> 2)] >> (2 * (j & 3))) & 3) << 4);
            out->dw = fp_f16_(b) * (float)(ls - 32);
            fp_nib32_(b + 8 + 16 * j, FP_IQ4NL_K, out->q);
            return 0;
        }
        case q4iq::GGML_TYPE_Q4_K:
        case q4iq::GGML_TYPE_Q5_K: {
            const bool q5 = type == q4iq::GGML_TYPE_Q5_K;
            const uint8_t* sc = b + 4;
            const int s = j < 4 ? sc[j] & 63 : (sc[j + 4] & 15) | ((sc[j - 4] >> 6) << 4);  // GGML's get_scale_min_k4
            const int m = j < 4 ? sc[j + 4] & 63 : (sc[j + 4] >> 4) | ((sc[j] >> 6) << 4);
            out->dw = fp_f16_(b) * (float)s;
            out->mw = fp_f16_(b + 2) * (float)m;
            out->q_unsigned = 1;
            const uint8_t* qs = b + (q5 ? 48 : 16) + 32 * (j >> 1);
            FP_UNROLL
            for (int i = 0; i < 32; ++i) out->q[i] = (int8_t)(((qs[i] >> (4 * (j & 1))) & 15) | (q5 ? ((b[16 + i] >> j) & 1) << 4 : 0));
            return 0;
        }
        case q4iq::GGML_TYPE_Q6_K: {
            const int g = (j >> 1) & 3, h = 16 * (j & 1), ip = j >> 3;  // j: scale index; g: quarter of its 128-weight half ip
            out->dw = fp_f16_(b + 208) * (float)(int8_t)b[192 + j];
            out->n = 16;
            const uint8_t* ql = b + 64 * ip + 32 * (g & 1) + h;
            const uint8_t* qh = b + 128 + 32 * ip + h;
            FP_UNROLL
            for (int i = 0; i < 16; ++i) out->q[i] = (int8_t)((((ql[i] >> (4 * (g >> 1))) & 15) | (((qh[i] >> (2 * g)) & 3) << 4)) - 32);
            FP_UNROLL
            for (int i = 16; i < 32; ++i) out->q[i] = 0;
            return 0;
        }
        case q4iq::GGML_TYPE_IQ3_XXS: {
            const uint8_t* a = b + 66 + 4 * j;
            const uint32_t aux = (uint32_t)a[0] | ((uint32_t)a[1] << 8) | ((uint32_t)a[2] << 16) | ((uint32_t)a[3] << 24);
            out->dw = fp_f16_(b) * (0.5f + (float)(aux >> 28)) * 0.5f;
            FP_UNROLL
            for (int l = 0; l < 4; ++l) {
                const uint8_t sg = q4iq::h_ksigns_iq2xs[(aux >> (7 * l)) & 127u];
                iq3_presigned(b[2 + 8 * j + 2 * l], (uint8_t)(sg & 15), out->q + 8 * l);
                iq3_presigned(b[3 + 8 * j + 2 * l], (uint8_t)(sg >> 4), out->q + 8 * l + 4);
            }
            return 0;
        }
        default: return -1;
    }
}

// Sub-block sub of a raw GGML row (sub-blocks of fp_sub_len(type) weights, in file order); 0, or -1 with out untouched.
Q4AMD_FN FP_INL int fp_dec_sub(uint32_t type, const uint8_t* row, int sub, FpSub* out) {
    const int per = fp_blk_subs(type);
    if (per == 0) return -1;
    return fp_dec_blk(type, row + fp_blk_bytes(type) * (sub / per), sub % per, out);
}

}  // namespace q4amd::fp
