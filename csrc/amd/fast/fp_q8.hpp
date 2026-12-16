// Fast-path fixed reductions (decision 4) and the Q8 activation blocks (decision 2), host and device.
#pragma once
#include <cstdint>

#include "amd/fast/fp_dec.hpp"  // FpQ8, FP_UNROLL
#include "amd/fast/fp_math.hpp"

namespace q4amd::fp {

// Pairwise levels (adjacent pairs, left + right) over L leaves, L a power of two up to 4,096: a binary counter whose carries are selects, so every index is a constant.
template <class Leaf> Q4AMD_FN float fp_pairwise_(int L, Leaf leaf) {
    float st[12] = {}, s = 0.0f;  // st[l]: a finished left subtree of 2^l leaves
    for (int i = 0; i < L; ++i) {
        s = leaf(i);
        bool carry = true;
        FP_UNROLL
        for (int l = 0; l < 12; ++l) {
            const bool one = ((i >> l) & 1) != 0;
            const float up = st[l] + s;
            st[l] = carry && !one ? s : st[l];
            s = carry && one ? up : s;
            carry = carry && one;
        }
    }
    return s;
}

// One tree of n <= 2,048 values: lanes of 8 consecutive values summed in order (n padded with +0.0f to 8 times a power of two), then pairwise levels.
Q4AMD_FN float fp_tree_part_(const float* v, int n) {
    int L = 1;
    while (8 * L < n) L *= 2;
    return fp_pairwise_(L, [&](int i) {
        float s = 8 * i < n ? v[8 * i] : 0.0f;
        for (int j = 8 * i + 1; j < 8 * i + 8; ++j) s += j < n ? v[j] : 0.0f;
        return s;
    });
}

// Decision 4's sum: the tree per 2,048 values, the parts added in ascending order; 0 for n <= 0.
Q4AMD_FN float fp_tree_sum(const float* v, int n) {
    float acc = 0.0f;
    for (int p = 0; p < n; p += 2048) {
        const float s = fp_tree_part_(v + p, n - p < 2048 ? n - p : 2048);
        acc = p == 0 ? s : acc + s;
    }
    return acc;
}

// The levels above n per-tile partials (pairwise, padded with +0.0f to a power of two): equals fp_tree_sum of the whole when each partial is a full, aligned subtree of a whole of at most 2,048.
Q4AMD_FN float fp_tree_finish(const float* partials, int n_partials) {
    int L = 1;
    while (L < n_partials) L *= 2;
    return fp_pairwise_(L, [&](int i) { return i < n_partials ? partials[i] : 0.0f; });
}

// k_hc_mix_finalize_q8's rule: amax of |x| (NaN ignored), codes rint(x * 127 / amax) clamped to +-127 (NaN gives 0); d is amax / 127 rounded to FP16, as block_q8_1's ds.x.
Q4AMD_FN void fp_q8_quant(const float* x32, FpQ8* out) {
    float amax = 0.0f;
    for (int i = 0; i < 32; ++i) {
        const float a = bits_f32_(f32_bits_(x32[i]) & 0x7FFFFFFFu);
        amax = a > amax ? a : amax;
    }
    const float inv_d = amax > 0.0f ? 127.0f / amax : 0.0f;
    int sum = 0;
    for (int i = 0; i < 32; ++i) {
        const float v = x32[i] * inv_d;
        const int q = v != v ? 0 : (int)fp_rint(v < -127.0f ? -127.0f : v > 127.0f ? 127.0f : v);
        out->q[i] = (int8_t)q;
        sum += q;
    }
    out->d = f16_round(amax * (1.0f / 127.0f));
    out->sum = sum;
}

}  // namespace q4amd::fp
