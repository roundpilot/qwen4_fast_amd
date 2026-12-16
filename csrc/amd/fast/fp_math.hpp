// Fast-path bit-exact maths (decision 2): plain FP32 and FP64 operations, so host and device give the same bits.
#pragma once
#include <cmath>
#include <cstdint>

#include "amd/arith_host.hpp"  // the BF16 and FP16 conversions as bit operations: bf16_to_f32, f32_to_bf16_rn, f16_to_f32, f32_to_f16_rn

namespace q4amd::fp {

// exp(-x): the engine's exp_neg_bitexact_f32 (kernels_iq_sm86.cuh) copied; a NaN comes back as it went in.
Q4AMD_FN float fp_exp_neg(float x) {
    if (x != x) return x;  // the copy would convert NaN to int, which C++ leaves undefined
    const float t = -x;
    if (t < -87.33654475f) return 0.0f;
    if (t > 88.72283935f) return 3.40282347e38f;
    const float INV_LN2 = 1.44269504088896341f, LN2_HI = 0.693145751953125f, LN2_LO = 1.428606765330187045e-6f;
    const float kf = floorf(fmaf(t, INV_LN2, 0.5f));
    const int k = (int)kf;
    const float r = fmaf(-kf, LN2_LO, fmaf(-kf, LN2_HI, t));
    float p = 0.0013888889f;
    p = fmaf(p, r, 0.0083333338f);
    p = fmaf(p, r, 0.0416666679f);
    p = fmaf(p, r, 0.1666666716f);
    p = fmaf(p, r, 0.5000000000f);
    p = fmaf(p, r, 1.0000000000f);
    p = fmaf(p, r, 1.0000000000f);
    const int k1 = k >= -126 ? k : -126;
    float res = p * bits_f32_((uint32_t)(k1 + 127) << 23);
    if (k < -126) res *= bits_f32_((uint32_t)((k + 126) + 127) << 23);
    return res;
}

Q4AMD_FN float fp_sigmoid(float x) { return 1.0f / (1.0f + fp_exp_neg(x)); }
Q4AMD_FN float fp_silu(float x) { return x / (1.0f + fp_exp_neg(x)); }  // silu_bitexact_f32

// 1 / sqrt(x), each correctly rounded (device: -fhip-fp32-correctly-rounded-divide-sqrt).
Q4AMD_FN float fp_inv_sqrt(float x) { return 1.0f / sqrtf(x); }

// Nearest integer, ties to even, by the 2^23 trick; |x| >= 2^23, infinities and NaN come back as they are.
Q4AMD_FN float fp_rint(float x) {
    const uint32_t u = f32_bits_(x);
    const float a = bits_f32_(u & 0x7FFFFFFFu);
    if (!(a < 8388608.0f)) return x;
    const float r = (a + 8388608.0f) - 8388608.0f;
    return bits_f32_(f32_bits_(r) | (u & 0x80000000u));
}

// rope_sincos_f64's FP64 turn reduction, then the nearest quarter turn: returns the remainder in radians (|a| <= pi/4 + 1 ulp), q the quarter mod 4.
Q4AMD_FN double fp_quarter(double ang, int* q) {
    const double turns = ang * 0.159154943091895335768883763372514;
    const double x = (turns - floor(turns)) * 4.0;  // quarter turns in [0, 4), exact
    const double k = floor(x + 0.5);
    *q = (int)k & 3;
    return (x - k) * 1.5707963267948966192313216916398;
}

// sin and cos of ang: fp_quarter, then fixed FP64 Taylor polynomials to a^11 and a^12 in fma Horner form, rotated, rounded once to FP32.
Q4AMD_FN void fp_sincos(double ang, float* sn, float* cs) {
    int q = 0;
    const double a = fp_quarter(ang, &q), a2 = a * a;
    double p = -1.0 / 39916800.0;
    p = fma(p, a2, 1.0 / 362880.0);
    p = fma(p, a2, -1.0 / 5040.0);
    p = fma(p, a2, 1.0 / 120.0);
    p = fma(p, a2, -1.0 / 6.0);
    const double s = fma(a * a2, p, a);
    double c = 1.0 / 479001600.0;
    c = fma(c, a2, -1.0 / 3628800.0);
    c = fma(c, a2, 1.0 / 40320.0);
    c = fma(c, a2, -1.0 / 720.0);
    c = fma(c, a2, 1.0 / 24.0);
    c = fma(c, a2, -1.0 / 2.0);
    c = fma(c, a2, 1.0);
    *sn = (float)(q == 0 ? s : q == 1 ? c : q == 2 ? -s : -c);
    *cs = (float)(q == 0 ? c : q == 1 ? -s : q == 2 ? -c : s);
}

}  // namespace q4amd::fp
