// Fast-path integer decode per GGML type (rules K1, K11) and the tile-major weight layout (decision 9), host and device.
#pragma once
#include <cstddef>
#include <cstdint>
#include <cstring>

#define Q4AMD_WITH_IQ3_TABLES  // the q4iq host tables; a TU that included arith_host.hpp first has them already (engine_iq.cu)
#include "amd/arith_host.hpp"
#include "amd/fast/fp_types.hpp"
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
        case q4iq::GGML_TYPE_Q4_K: case q4iq::GGML_TYPE_Q5_K: case q4iq::GGML_TYPE_IQ3_XXS: case q4iq::GGML_TYPE_IQ3_S: return 32;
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
        case q4iq::GGML_TYPE_IQ3_S: return 110;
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

// 4 codes from one grid entry: byte i, negated where bit i of sign4 is set.
Q4AMD_FN FP_INL void fp_grid4_(uint32_t e, int sign4, int8_t* q) {
    FP_UNROLL
    for (int i = 0; i < 4; ++i) {
        const int v = (int)((e >> (8 * i)) & 0xFFu);
        q[i] = (int8_t)((sign4 >> i) & 1 ? -v : v);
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
                const int sg = q4iq::h_ksigns_iq2xs[(aux >> (7 * l)) & 127u];
                fp_grid4_(q4iq::h_iq3xxs_grid[b[2 + 8 * j + 2 * l]], sg, out->q + 8 * l);
                fp_grid4_(q4iq::h_iq3xxs_grid[b[3 + 8 * j + 2 * l]], sg >> 4, out->q + 8 * l + 4);
            }
            return 0;
        }
        case q4iq::GGML_TYPE_IQ3_S: {  // d, qs[64], qh[8], signs[32], scales[4]
            out->dw = fp_f16_(b) * (float)(1 + 2 * ((b[106 + (j >> 1)] >> (4 * (j & 1))) & 15));
            const int qh = b[66 + j];
            FP_UNROLL
            for (int g = 0; g < 8; ++g)  // grid entry g: its 9th index bit is bit g of qh, its signs a nibble of signs
                fp_grid4_(q4iq::h_iq3s_grid[b[2 + 8 * j + g] | (((qh >> g) & 1) << 8)], b[74 + 4 * j + (g >> 1)] >> (4 * (g & 1)), out->q + 4 * g);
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

// Bytes of an n-by-k tensor in the fast layout, the raw size; 0 for a type not loaded or k not a whole number of blocks.
Q4AMD_FN size_t fp_w_bytes(uint32_t type, uint32_t n, uint32_t k) {
    if (fp_type_float(type)) return (size_t)n * k * (type == q4iq::GGML_TYPE_F32 ? 4 : 2);
    const uint32_t blk = (uint32_t)(fp_blk_subs(type) * fp_sub_len(type));
    return blk == 0 || k % blk ? 0 : (size_t)n * (k / blk) * (size_t)fp_blk_bytes(type);
}

// Block column b of a row: tiles of 16 rows, each block column holds its tile's rows in order; a last short tile is just shorter.
Q4AMD_FN const uint8_t* fp_blk_at(const FpW& w, uint32_t row, uint32_t b) {
    const uint32_t r0 = row & ~15u, rt = w.n - r0 < 16u ? w.n - r0 : 16u;
    return w.p + (size_t)r0 * w.row_bytes + ((size_t)b * rt + (row & 15u)) * (size_t)fp_blk_bytes(w.type);
}

// Host: raw GGML rows in file order to the fast layout, fp_w_bytes bytes at dst; F32 and BF16 stay row-major.
inline void fp_repack(uint32_t type, uint32_t n, uint32_t k, const uint8_t* src_rows, uint8_t* dst) {
    const size_t bytes = fp_w_bytes(type, n, k);
    if (bytes == 0) return;
    if (fp_type_float(type)) { std::memcpy(dst, src_rows, bytes); return; }
    const size_t rb = bytes / n, bb = (size_t)fp_blk_bytes(type);
    const FpW w{dst, type, n, k, (uint32_t)rb};
    for (uint32_t r = 0; r < n; ++r)
        for (uint32_t b = 0; b < rb / bb; ++b) std::memcpy(dst + (fp_blk_at(w, r, b) - dst), src_rows + r * rb + b * bb, bb);
}

}  // namespace q4amd::fp
