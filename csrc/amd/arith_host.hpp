// Host-compilable reference arithmetic: BF16/F16 conversions, mma tile emulation, indexer score, exact top-512.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

#include "amd/compat_int.hpp"

namespace q4amd {

#if Q4AMD_DEV  // std::memcpy may name only the host memcpy in device code
Q4AMD_FN uint32_t f32_bits_(float f) { return __builtin_bit_cast(uint32_t, f); }
Q4AMD_FN float bits_f32_(uint32_t u) { return __builtin_bit_cast(float, u); }
#else
Q4AMD_FN uint32_t f32_bits_(float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; }
Q4AMD_FN float bits_f32_(uint32_t u) { float f; std::memcpy(&f, &u, 4); return f; }
#endif

Q4AMD_FN float bf16_to_f32(uint16_t h) { return bits_f32_((uint32_t)h << 16); }

// Round to nearest even; NaN keeps sign and top payload with the quiet bit set (gguf_trunk rule).
Q4AMD_FN uint16_t f32_to_bf16_rn(float f) {
    const uint32_t u = f32_bits_(f);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return (uint16_t)((u >> 16) | 0x0040u);
    return (uint16_t)((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}

Q4AMD_FN float f16_to_f32(uint16_t h) {
    const uint32_t s = (uint32_t)(h & 0x8000u) << 16, e = (h >> 10) & 0x1Fu, m = h & 0x3FFu;
    if (e == 31u) return bits_f32_(s | 0x7F800000u | (m << 13));
    if (e) return bits_f32_(s | ((e + 112u) << 23) | (m << 13));
    const float v = (float)m * 5.9604644775390625e-8f;  // subnormal m * 2^-24, exact
    return s ? -v : v;
}

// Round to nearest even, overflow to inf; NaN keeps sign and top payload with the quiet bit set.
Q4AMD_FN uint16_t f32_to_f16_rn(float f) {
    const uint32_t u = f32_bits_(f), a = u & 0x7FFFFFFFu;
    const uint32_t s = (u >> 16) & 0x8000u;
    if (a > 0x7F800000u) return (uint16_t)(s | 0x7E00u | ((a >> 13) & 0x3FFu));
    if (a >= 0x477FF000u) return (uint16_t)(s | 0x7C00u);  // >= 65520
    if (a >= 0x38800000u) {  // >= 2^-14: rebias exponent by 112, round off 13 bits
        const uint32_t r = a - 0x38000000u;
        return (uint16_t)(s | ((r + 0xFFFu + ((r >> 13) & 1u)) >> 13));
    }
    const uint32_t e = a >> 23;
    if (e < 102u) return (uint16_t)s;  // below 2^-25
    const uint32_t m = (a & 0x7FFFFFu) | 0x800000u, sh = 126u - e;
    const uint32_t q = m >> sh, rem = m & ((1u << sh) - 1u), half = 1u << (sh - 1u);
    return (uint16_t)(s | (q + ((rem > half || (rem == half && (q & 1u))) ? 1u : 0u)));
}

// Lane fragment registers of mma_m16n8k32_s8, mma_m16n8k16_s8, mma_m16n8k16_f16, mma_m16n8k16_bf16.
struct MmaK32Lane { uint32_t a[4]; uint32_t b[2]; int d[4]; };
struct MmaK16Lane { uint32_t a[2]; uint32_t b[1]; int d[4]; };
struct MmaK16F16Lane { uint32_t a[4]; uint32_t b[2]; float d[4]; };
struct MmaK16Bf16Lane { uint32_t a[4]; uint32_t b[2]; float d[4]; };

// PTX layout: D(r,c) is lane 4*(r&7)+c/2 reg 2*(r>>3)+(c&1); A word (r,w) lane 4*(r&7)+(w&3) reg (r>>3)+2*(w>>2); B word (w,c) lane 4*c+(w&3) reg w>>2.
template <int KW, class L>
Q4AMD_FN void mma_s8_emul_(L* lanes) {
    for (int l = 0; l < 32; ++l)
        for (int i = 0; i < 4; ++i) {
            const int r = (l >> 2) + 8 * (i >> 1), c = 2 * (l & 3) + (i & 1);
            int acc = lanes[l].d[i];
            for (int w = 0; w < KW; ++w)
                acc = dp4a_ss((int)lanes[4 * (r & 7) + (w & 3)].a[(r >> 3) + 2 * (w >> 2)], (int)lanes[4 * c + (w & 3)].b[w >> 2], acc);
            lanes[l].d[i] = acc;
        }
}

Q4AMD_FN void mma_m16n8k32_s8_emul(MmaK32Lane lanes[32]) { mma_s8_emul_<8>(lanes); }
Q4AMD_FN void mma_m16n8k16_s8_emul(MmaK16Lane lanes[32]) { mma_s8_emul_<4>(lanes); }

// One rounded multiply, then one rounded add; the volatile product (host) or empty asm (device) stops FMA contraction.
Q4AMD_FN float mul_then_add_(float acc, float a, float b) {
#if Q4AMD_DEV
    float p = a * b;
    __asm__("" : "+v"(p));
#else
    volatile float p = a * b;
#endif
    return acc + p;
}

// Same D map; A half (r,k) lane 4*(r&7)+((k>>1)&3) reg (r>>3)+2*(k>>3), B half (k,c) lane 4*c+((k>>1)&3) reg k>>3, odd k high.
template <bool BF, class L>
Q4AMD_FN void mma_k16_f32_emul_(L* lanes) {
    for (int l = 0; l < 32; ++l)
        for (int i = 0; i < 4; ++i) {
            const int r = (l >> 2) + 8 * (i >> 1), c = 2 * (l & 3) + (i & 1);
            float acc = lanes[l].d[i];
            for (int k = 0; k < 16; ++k) {
                const int sh = 16 * (k & 1);
                const uint16_t ha = (uint16_t)(lanes[4 * (r & 7) + ((k >> 1) & 3)].a[(r >> 3) + 2 * (k >> 3)] >> sh);
                const uint16_t hb = (uint16_t)(lanes[4 * c + ((k >> 1) & 3)].b[k >> 3] >> sh);
                acc = mul_then_add_(acc, BF ? bf16_to_f32(ha) : f16_to_f32(ha), BF ? bf16_to_f32(hb) : f16_to_f32(hb));
            }
            lanes[l].d[i] = acc;
        }
}

Q4AMD_FN void mma_m16n8k16_f16_emul(MmaK16F16Lane lanes[32]) { mma_k16_f32_emul_<false>(lanes); }
Q4AMD_FN void mma_m16n8k16_bf16_emul(MmaK16Bf16Lane lanes[32]) { mma_k16_f32_emul_<true>(lanes); }

// One k-word of the tile: s8 is one dp4a; f16/bf16 is the low half (even k), then the high half.
template <bool BF> Q4AMD_FN int mma_step_(int acc, uint32_t a, uint32_t b) { return dp4a_ss((int)a, (int)b, acc); }
template <bool BF> Q4AMD_FN float mma_step_(float acc, uint32_t a, uint32_t b) {
    for (int sh = 0; sh < 32; sh += 16) {
        const uint16_t ha = (uint16_t)(a >> sh), hb = (uint16_t)(b >> sh);
        acc = mul_then_add_(acc, BF ? bf16_to_f32(ha) : f16_to_f32(ha), BF ? bf16_to_f32(hb) : f16_to_f32(hb));
    }
    return acc;
}

// Lane l of the emul above (device mma); fa(reg, lane), fb(reg, lane) read another lane's fragment register (a shuffle on device).
template <int KW, bool BF, class T, class FA, class FB>
Q4AMD_FN void mma_lane_(int l, T* d, FA fa, FB fb) {
    for (int w = 0; w < KW; ++w) {
        const int la = (l & ~3) | (w & 3), lb = 8 * (l & 3) + (w & 3);  // rows l/4 and l/4+8; columns 2*(l&3) and +1
        const uint32_t a[2] = {fa(2 * (w >> 2), la), fa(1 + 2 * (w >> 2), la)}, b[2] = {fb(w >> 2, lb), fb(w >> 2, lb + 4)};
        for (int i = 0; i < 4; ++i) d[i] = mma_step_<BF>(d[i], a[i >> 1], b[i & 1]);
    }
}

Q4AMD_FN uint32_t ld_s8x4_(const int8_t* p) {
    return (uint32_t)(uint8_t)p[0] | ((uint32_t)(uint8_t)p[1] << 8) | ((uint32_t)(uint8_t)p[2] << 16) | ((uint32_t)(uint8_t)p[3] << 24);
}

Q4AMD_FN int idx_dot(const int8_t* key128, const int8_t* q128) {
    int acc = 0;
    for (int i = 0; i < 128; i += 4) acc = dp4a_ss((int)ld_s8x4_(key128 + i), (int)ld_s8x4_(q128 + i), acc);
    return acc;
}

// Engine rule for one group and IDX_Q_HEADS = 4 query heads: ReLU per head, then (h0 + h1) + (h2 + h3).
Q4AMD_FN float idx_score(const int8_t* key128, float key_scale, const int8_t* q4x128, const float* q_scale4) {
    float h[4];
    for (int j = 0; j < 4; ++j) h[j] = std::fmax(0.0f, (float)idx_dot(key128, q4x128 + 128 * j) * q_scale4[j] * key_scale);
    return (h[0] + h[1]) + (h[2] + h[3]);
}

// Sum of (q[i] - 8) * x[i]; one Q4_0 nibble (0 to 15) per byte of q.
Q4AMD_FN int q4_dot_ref(const uint8_t* q, const int8_t* x, int k) {
    int acc = 0;
    for (int i = 0; i < k; ++i) acc += ((int)q[i] - 8) * (int)x[i];
    return acc;
}

// q4_dot_nib's correction: plane dots qh and ql, row sum sq of q, activation sum su = 16 * suh + sul.
Q4AMD_FN int q4_nib_combine(int qh, int ql, int sq, int su, int k) { return 16 * qh + ql - 8 * su - 128 * sq + 1024 * k; }

// Same value from unsigned planes: u = x + 128, uh = u >> 4, ul = u & 15; both planes stay unsigned for one WMMA operand type.
Q4AMD_FN int q4_dot_nib(const uint8_t* q, const int8_t* x, int k) {
    int qh = 0, ql = 0, sq = 0, suh = 0, sul = 0;
    for (int i = 0; i < k; ++i) {
        const int u = (int)x[i] + 128, uh = u >> 4, ul = u & 15, qi = (int)q[i];
        qh += qi * uh; ql += qi * ul; sq += qi; suh += uh; sul += ul;
    }
    return q4_nib_combine(qh, ql, sq, 16 * suh + sul, k);
}

// Exact top 512 by score (NaN last, ties to the lower index), ascending by index; tail 0xFFFFFFFF when n < 512.
inline void topk512_exact(const float* scores, uint32_t n_groups, uint32_t* out512) {
    std::vector<uint32_t> idx(n_groups);
    for (uint32_t i = 0; i < n_groups; ++i) idx[i] = i;
    const uint32_t k = std::min<uint32_t>(n_groups, 512u);
    std::nth_element(idx.begin(), idx.begin() + k, idx.end(), [scores](uint32_t x, uint32_t y) {
        const float a = scores[x], b = scores[y];
        if (std::isnan(a) || std::isnan(b)) return std::isnan(a) == std::isnan(b) ? x < y : std::isnan(b);
        return a == b ? x < y : a > b;
    });
    std::sort(idx.begin(), idx.begin() + k);
    for (uint32_t i = 0; i < 512u; ++i) out512[i] = i < k ? idx[i] : 0xFFFFFFFFu;
}

// Groups with score >= t0 are selected first; fewer than 512 of them (or NaN t0) falls back to the full pass. Returns the 512th best score, -inf when n < 512.
inline float topk512_carry(const float* scores, uint32_t n_groups, float t0, uint32_t* out512, bool* second_pass) {
    std::vector<uint32_t> kept;
    std::vector<float> ks;
    for (uint32_t i = 0; i < n_groups; ++i)
        if (scores[i] >= t0) { kept.push_back(i); ks.push_back(scores[i]); }
    *second_pass = kept.size() < 512u;
    if (*second_pass) topk512_exact(scores, n_groups, out512);
    else {
        topk512_exact(ks.data(), (uint32_t)ks.size(), out512);
        for (uint32_t i = 0; i < 512u; ++i) out512[i] = kept[out512[i]];
    }
    if (n_groups < 512u) return -std::numeric_limits<float>::infinity();
    float r = scores[out512[0]];
    for (uint32_t i = 1; i < 512u; ++i) {
        const float v = scores[out512[i]];
        if (std::isnan(v) || (!std::isnan(r) && v < r)) r = v;
    }
    return r;
}

}  // namespace q4amd
