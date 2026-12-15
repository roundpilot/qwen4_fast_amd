// Check dot2 (Task 36): few-column IQ3_XXS kernels (sudot4, pre-signed LDS table, fdot2, IU8 WMMA) held to iq3_row_int8.
#pragma once
#define Q4AMD_WITH_IQ3_TABLES  // selftest_amd.cpp defines it too, since it includes arith_host.hpp first
#include "amd/arith_host.hpp"

#include <type_traits>

typedef _Float16 h2v __attribute__((ext_vector_type(2)));
constexpr int FC_K = 2048, FC_ROW = 784, FC_ROWS = (int)(SLAB / FC_ROW);  // depth; 8 blocks of 98 B per row; rows in one slab
constexpr int FC_VR = 2048;                                                // rows held to the host

// The 32 bits starting s bits into lo, continuing into hi (s is 0 or 16).
__device__ inline uint32_t fc_shr(uint32_t hi, uint32_t lo, int s) { return (uint32_t)((((uint64_t)hi << 32) | lo) >> s); }

// Block k's FP16 scale: row bytes 98k and 98k + 1, in the high half of their word when k is odd.
__device__ inline float fc_scale(const uint32_t* rp, int k) { return q4amd::f16_to_f32((uint16_t)(rp[(98 * k) >> 2] >> 16 * (k & 1))); }

// Grid word g with byte l negated where bit l of s4 is set; grid bytes are 4..62, so no carry crosses a byte.
__device__ inline uint32_t fc_sign(uint32_t g, uint32_t s4) {
    const uint32_t m = ((s4 * 0x00204081u) & 0x01010101u) * 0xFFu;
    return (g ^ m) + (m & 0x01010101u);
}

// Sub-block j of block k of the row at rp as 8 words of four signed int8 weights, read with 5 word loads; returns dw as iq3_row_int8.
template <bool LUT>
__device__ inline float fc_decode(const uint32_t* rp, int k, int j, float d, const uint32_t* tab, uint32_t* w) {
    const int o = 98 * k + 2 + 8 * j, s = 8 * (o & 3), i = o >> 2, ia = (o + 64 - 4 * j) >> 2, e = s != 0;  // indices at o, aux at o + 64 - 4j
    const uint32_t lo = fc_shr(rp[i + 1], rp[i], s), hi = fc_shr(rp[i + 1 + e], rp[i + 1], s), aux = fc_shr(rp[ia + e], rp[ia], s);
#pragma unroll
    for (int l = 0; l < 4; ++l) {
        const uint32_t s7 = (aux >> 7 * l) & 127u, s8 = s7 | ((uint32_t)__builtin_popcount(s7) & 1u) << 7;  // ksigns_iq2xs[s7]
        const uint32_t iw = l < 2 ? lo : hi, g0 = (iw >> 16 * (l & 1)) & 0xFFu, g1 = (iw >> (16 * (l & 1) + 8)) & 0xFFu;
        if constexpr (LUT) {
            w[2 * l] = tab[g0 * 16 + (s8 & 15u)];
            w[2 * l + 1] = tab[g1 * 16 + (s8 >> 4)];
        } else {
            w[2 * l] = fc_sign(tab[g0], s8 & 15u);
            w[2 * l + 1] = fc_sign(tab[g1], s8 >> 4);
        }
    }
    return d * (0.5f + (float)(aux >> 28)) * 0.5f;
}

// The two int8 bytes sel picks as exact halves: high byte 0x64 makes 1024 + (v + 128), less 1152.
__device__ inline h2v fc_h2(uint32_t w, uint32_t sel) {
    const _Float16 b = (_Float16)1152.0f;
    const h2v bias = {b, b};
    return __builtin_bit_cast(h2v, __builtin_amdgcn_perm(0x64646464u, w ^ 0x80808080u, sel)) - bias;
}

// a.x * b.x + a.y * b.y + c with the hardware's rounding; only k_amd_fc_dot2's builtin branch reaches it.
__device__ inline float fc_fdot2(h2v a, h2v b, float c) {
#if defined(__HIP_DEVICE_COMPILE__) && __has_builtin(__builtin_amdgcn_fdot2)
    return __builtin_amdgcn_fdot2(a, b, c, false);
#else
    (void)a;
    (void)b;
    return c;
#endif
}

// Sub-block g (8 * block + j) for C columns: integer sums, then acc = fmaf(sumi, dw * xs, acc). KIND: 0 sudot4, 1 lut, 2 fdot2.
template <int C, int KIND>
__device__ inline void fc_cols(const uint32_t* w, const i4v* xl, const float* sl, int g, float dw, float* acc) {
    if constexpr (KIND == 2) {
        h2v wh[16];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            wh[2 * i] = fc_h2(w[i], 0x04010400u);
            wh[2 * i + 1] = fc_h2(w[i], 0x04030402u);
        }
        float s[C];
#pragma unroll
        for (int c = 0; c < C; ++c) s[c] = 0.0f;
        // 16 steps; the columns' chains sit side by side in each step with no dependence between them
#pragma unroll
        for (int v = 0; v < 4; ++v)
#pragma unroll
            for (int e = 0; e < 4; ++e)
#pragma unroll
                for (int c = 0; c < C; ++c) s[c] = fc_fdot2(wh[4 * v + e], __builtin_bit_cast(h2v, xl[c * 256 + 4 * g + v][e]), s[c]);
#pragma unroll
        for (int c = 0; c < C; ++c) acc[c] = fmaf(s[c], dw * sl[c * 64 + g], acc[c]);
    } else {
#pragma unroll
        for (int c = 0; c < C; ++c) {
            const i4v x0 = xl[c * 128 + 2 * g], x1 = xl[c * 128 + 2 * g + 1];
            int s = 0;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                s = __builtin_amdgcn_sudot4(true, (int)w[i], true, x0[i], s, false);
                s = __builtin_amdgcn_sudot4(true, (int)w[i + 4], true, x1[i], s, false);
            }
            acc[c] = fmaf((float)s, dw * sl[c * 64 + g], acc[c]);
        }
    }
}

// Workgroup start: C activation columns (XV vectors each) and their scales, then the 1 KiB grid or the 16 KiB pre-signed table.
template <int C, int XV, bool LUT>
__device__ inline void fc_stage(const i4v* x, const float* xs, i4v* xl, float* sl, uint32_t* tab) {
    for (int i = threadIdx.x; i < C * XV; i += 256) xl[i] = x[i];
    for (int i = threadIdx.x; i < C * 64; i += 256) sl[i] = xs[i];
    for (int i = threadIdx.x; i < (LUT ? 4096 : 256); i += 256) {
        if constexpr (LUT) {
            int8_t o[4];
            q4amd::iq3_presigned((uint8_t)(i >> 4), (uint8_t)(i & 15), o);
            tab[i] = (uint32_t)(uint8_t)o[0] | (uint32_t)(uint8_t)o[1] << 8 | (uint32_t)(uint8_t)o[2] << 16 | (uint32_t)(uint8_t)o[3] << 24;
        } else {
            tab[i] = q4iq::h_iq3xxs_grid[i];
        }
    }
    __syncthreads();
}

// Thread t of workgroup w takes rows w * 256 + t, then every gridDim.x * 256-th row; y is [rows][C].
template <int C, int KIND>
__device__ inline void fc_rows(const uint8_t* slab, int rows, const i4v* xl, const float* sl, const uint32_t* tab, float* y) {
    for (int r = blockIdx.x * 256 + threadIdx.x; r < rows; r += gridDim.x * 256) {
        const uint32_t* rp = reinterpret_cast<const uint32_t*>(slab + (size_t)r * FC_ROW);
        float acc[C];
#pragma unroll
        for (int c = 0; c < C; ++c) acc[c] = 0.0f;
        // one sub-block per loop trip, nothing unrolled across them, so no lane holds more than one sub-block's state
#pragma unroll 1
        for (int k = 0; k < 8; ++k) {
            const float d = fc_scale(rp, k);
#pragma unroll 1
            for (int j = 0; j < 8; ++j) {
                uint32_t w[8];
                const float dw = fc_decode<KIND == 1>(rp, k, j, d, tab, w);
                fc_cols<C, KIND>(w, xl, sl, 8 * k + j, dw, acc);
            }
        }
#pragma unroll
        for (int c = 0; c < C; ++c) y[(size_t)r * C + c] = acc[c];
    }
}

// x is [8][2048] int8 and xs [8][64]; the kernel reads the first C columns.
template <int C>
__global__ __launch_bounds__(256) void k_amd_fc_sudot4(const uint8_t* slab, int rows, const i4v* x, const float* xs, float* y) {
    __shared__ i4v xl[C * 128];
    __shared__ float sl[C * 64];
    __shared__ uint32_t tab[256];
    fc_stage<C, 128, false>(x, xs, xl, sl, tab);
    fc_rows<C, 0>(slab, rows, xl, sl, tab, y);
}

// Carbon #4: each word of four signed weights is one LDS read indexed by (grid byte, 4 sign bits).
template <int C>
__global__ __launch_bounds__(256) void k_amd_fc_lut(const uint8_t* slab, int rows, const i4v* x, const float* xs, float* y) {
    __shared__ i4v xl[C * 128];
    __shared__ float sl[C * 64];
    __shared__ uint32_t tab[4096];
    fc_stage<C, 128, true>(x, xs, xl, sl, tab);
    fc_rows<C, 1>(slab, rows, xl, sl, tab, y);
}

// x is [8][2048] FP16; has gets 1 when the fdot2 builtin exists, else 0 and y gets zeros.
template <int C>
__global__ __launch_bounds__(256) void k_amd_fc_dot2(const uint8_t* slab, int rows, const i4v* x, const float* xs, float* y, unsigned* has) {
#if defined(__HIP_DEVICE_COMPILE__) && __has_builtin(__builtin_amdgcn_fdot2)
    __shared__ i4v xl[C * 256];
    __shared__ float sl[C * 64];
    __shared__ uint32_t tab[256];
    fc_stage<C, 256, false>(x, xs, xl, sl, tab);
    fc_rows<C, 2>(slab, rows, xl, sl, tab, y);
    if (blockIdx.x == 0 && threadIdx.x == 0) *has = 1;
#else
    (void)slab;
    (void)x;
    (void)xs;
    for (int r = blockIdx.x * 256 + threadIdx.x; r < rows; r += gridDim.x * 256)
        for (int c = 0; c < C; ++c) y[(size_t)r * C + c] = 0.0f;
    if (blockIdx.x == 0 && threadIdx.x == 0) *has = 0;
#endif
}

// One wave per 16-row tile: the activations are WMMA's A (column 2i + lane / 16 lands in D element i), lane % 16's decoded row is B.
template <int C>
__global__ __launch_bounds__(256) void k_amd_fc_iu8(const uint8_t* slab, int rows, const i4v* x, const float* xs, float* y) {
    __shared__ i4v xl[C * 128];
    __shared__ float sl[C * 64];
    __shared__ uint32_t tab[256];
    fc_stage<C, 128, false>(x, xs, xl, sl, tab);
    const int lane = threadIdx.x & 31, l = lane & 15, h = lane >> 4, xc = l < C ? l : 0;
    const i4v z = {};
    for (int t = blockIdx.x * 8 + (threadIdx.x >> 5); t < (rows + 15) / 16; t += gridDim.x * 8) {
        const int r = t * 16 + l;
        const uint32_t* rp = reinterpret_cast<const uint32_t*>(slab + (size_t)(r < rows ? r : rows - 1) * FC_ROW);  // short last tile
        float acc[C / 2];
#pragma unroll
        for (int i = 0; i < C / 2; ++i) acc[i] = 0.0f;
#pragma unroll 1
        for (int k = 0; k < 8; ++k) {
            const float dk = fc_scale(rp, k);
#pragma unroll 1
            for (int j = 0; j < 8; ++j) {
                const int g = 8 * k + j;
                uint32_t w[8];
                const float dw = fc_decode<false>(rp, k, j, dk, tab, w);
                const i4v a0 = l < C ? xl[xc * 128 + 2 * g] : z, a1 = l < C ? xl[xc * 128 + 2 * g + 1] : z;
                const i4v b0 = {(int)w[0], (int)w[1], (int)w[2], (int)w[3]}, b1 = {(int)w[4], (int)w[5], (int)w[6], (int)w[7]};
                i8v d = {};
                d = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a0, true, b0, d, false);
                d = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a1, true, b1, d, false);
#pragma unroll
                for (int i = 0; i < C / 2; ++i) acc[i] = fmaf((float)d[i], dw * sl[(2 * i + h) * 64 + g], acc[i]);
            }
        }
        if (r < rows) {
#pragma unroll
            for (int i = 0; i < C / 2; ++i) y[(size_t)r * C + 2 * i + h] = acc[i];
        }
    }
}

// k_amd_fc_dot2<1>'s row on FP16 values xf, with fdot2 taken as one rounding (single) or as (acc + a0*b0) + a1*b1 (split).
static float fc_dot2_host(const uint8_t* row, const float* xf, const float* xs, bool single) {
    float acc = 0.0f;
    for (int k = 0; k < 8; ++k) {
        int8_t m[256];
        uint8_t s2p1[8];
        uint16_t db;
        q4amd::iq3_unpack(row + 98 * k, m, s2p1, &db);
        const float d = q4amd::f16_to_f32(db);
        for (int j = 0; j < 8; ++j) {
            float s = 0.0f;
            for (int i = 32 * j; i < 32 * j + 32; i += 2) {
                const float* xp = xf + 256 * k + i;
                s = single ? q4amd::dot2acc_single(s, m[i], xp[0], m[i + 1], xp[1]) : q4amd::dot2acc_split(s, m[i], xp[0], m[i + 1], xp[1]);
            }
            const float dw = d * (0.5f + (float)((s2p1[j] - 1) >> 1)) * 0.5f;
            acc = fmaf(s, dw * xs[8 * k + j], acc);
        }
    }
    return acc;
}

static bool fc_same(float a, float b) { return std::memcmp(&a, &b, 4) == 0; }

static Res dot2(Ctx& x) {
    Res r;
    constexpr int rows = FC_ROWS;
    size_t fr = 0, tot = 0;
    HIPCK(hipMemGetInfo(&fr, &tot));
    if (fr < SLAB + (size_t)rows * 32 + MIB + (size_t)q4amd::VRAM_RESERVE_MIB * MIB) throw Fail{"not enough free VRAM"};
    // byte i is mix32(i), then each block's d is (1 + (mix32(block) & 255) / 256) * 2^-6: random indices, finite positive scales
    std::vector<uint8_t> h(SLAB);
    for (size_t i = 0; i < SLAB; ++i) h[i] = (uint8_t)mix32((uint32_t)i);
    for (uint32_t b = 0; b < (uint32_t)rows * 8; ++b) {
        const uint16_t d = q4amd::f32_to_f16_rn((1.0f + (float)(mix32(b) & 255u) / 256.0f) * 0x1p-6f);
        h[98 * (size_t)b] = (uint8_t)d;
        h[98 * (size_t)b + 1] = (uint8_t)(d >> 8);
    }
    // 8 int8 columns in -127..127, one scale per 32, their FP16 copies; one non-integer FP16 column for the rounding probe
    std::vector<int8_t> xq((size_t)8 * FC_K);
    std::vector<uint16_t> xh(xq.size()), xr(FC_K);
    std::vector<float> xs(8 * 64), xrf(FC_K);
    for (size_t i = 0; i < xq.size(); ++i) {
        xq[i] = (int8_t)((int)(pat(i, 3601) % 255u) - 127);
        xh[i] = q4amd::f32_to_f16_rn((float)xq[i]);
    }
    for (size_t i = 0; i < xs.size(); ++i) xs[i] = (0.5f + (float)(pat(i, 3602) & 1023u) / 1024.0f) * 0x1p-7f;
    for (int i = 0; i < FC_K; ++i) {  // +-(1 + m / 1024) * 2^e, e in -12..3: 11-bit values whose sums need rounding
        const uint32_t v = pat(i, 3603);
        const float f = std::ldexp(1.0f + (float)(v & 1023u) / 1024.0f, (int)((v >> 10) % 16u) - 12);
        xr[i] = q4amd::f32_to_f16_rn(v >> 31 ? -f : f);
        xrf[i] = q4amd::f16_to_f32(xr[i]);
    }
    std::vector<float> ref((size_t)FC_VR * 8);
    for (int rr = 0; rr < FC_VR; ++rr)
        for (int c = 0; c < 8; ++c) ref[(size_t)rr * 8 + c] = q4amd::iq3_row_int8(&h[(size_t)rr * FC_ROW], 8, &xq[(size_t)c * FC_K], &xs[c * 64]);
    DMem dslab(SLAB), dq(xq.size()), dh(xh.size() * 2), dr(xr.size() * 2), ds(xs.size() * 4), dy((size_t)rows * 32), dhas(4);
    HIPCK(hipMemcpy(dslab.p, h.data(), dslab.n, hipMemcpyHostToDevice));
    HIPCK(hipMemcpy(dq.p, xq.data(), dq.n, hipMemcpyHostToDevice));
    HIPCK(hipMemcpy(dh.p, xh.data(), dh.n, hipMemcpyHostToDevice));
    HIPCK(hipMemcpy(dr.p, xr.data(), dr.n, hipMemcpyHostToDevice));
    HIPCK(hipMemcpy(ds.p, xs.data(), ds.n, hipMemcpyHostToDevice));
    const uint8_t* ws = dslab.as<const uint8_t>();
    const i4v *xqp = dq.as<const i4v>(), *xhp = dh.as<const i4v>();
    const float* xsp = ds.as<const float>();
    float* yp = dy.as<float>();
    unsigned* hp = dhas.as<unsigned>();

    // rounding probe, untimed: k_amd_fc_dot2<1> on the non-integer column over FC_VR rows; it also answers has_fdot2
    HIPCK(hipMemset(dhas.p, 0xFF, 4));
    const int n1 = occ_grid(x, k_amd_fc_dot2<1>, 256);
    timed(x, [&] { k_amd_fc_dot2<1><<<n1, 256>>>(ws, FC_VR, dr.as<const i4v>(), xsp, yp, hp); });
    const bool has = download<unsigned>(dhas, 1)[0] == 1;
    const std::vector<float> gr = download<float>(dy, FC_VR);
    int differ = 0;
    bool single = true, split = true;
    for (int rr = 0; rr < FC_VR; ++rr) {
        const uint8_t* row = &h[(size_t)rr * FC_ROW];
        const float a = fc_dot2_host(row, xrf.data(), xs.data(), true), b = fc_dot2_host(row, xrf.data(), xs.data(), false);
        differ += !fc_same(a, b);
        single = single && fc_same(gr[rr], a);
        split = split && fc_same(gr[rr], b);
    }

    // each kernel: occupancy grid, med3 over the slab, then its first FC_VR rows (bit for bit; fdot2 within 1e-4 relative)
    const char* const kinds[4] = {"sudot4", "lut", "dot2", "iu8"};
    double tm[4][4], gb[4][4];  // [kind][log2 C]
    std::fill_n(&tm[0][0], 16, NAN);
    std::fill_n(&gb[0][0], 16, NAN);
    bool ints_ok = true, dot2_exact = true, dot2_close = true;
    std::string bad;
    J occ, wgs;
    auto time_one = [&](int kind, int C, int n, auto&& launch) {
        const std::string name = std::string(kinds[kind]) + "_c" + std::to_string(C);
        const int ci = C == 8 ? 3 : C / 2;
        occ.i(name.c_str(), x.occ);
        wgs.i(name.c_str(), n);
        HIPCK(hipMemset(dy.p, 0xFF, dy.n));
        const float ms = med3(x, [&] { launch(n); });
        tm[kind][ci] = (double)rows * FC_K * C / ((double)ms * 1e9);
        gb[kind][ci] = (double)rows * FC_ROW / ((double)ms * 1e6);
        const std::vector<float> got = download<float>(dy, (size_t)FC_VR * C);
        bool exact = true, within = true;
        for (int rr = 0; rr < FC_VR; ++rr)
            for (int c = 0; c < C; ++c) {
                const float g = got[(size_t)rr * C + c], e = ref[(size_t)rr * 8 + c];
                exact = exact && fc_same(g, e);
                within = within && std::fabs((double)g - e) <= 1e-4 * std::max(std::fabs((double)e), 1e-6);
            }
        if (kind == 2) {
            dot2_exact = dot2_exact && exact;
            dot2_close = dot2_close && within;
        } else {
            ints_ok = ints_ok && exact;
        }
        if (!(kind == 2 ? within : exact)) bad += (bad.empty() ? "" : " ") + name;
    };
    auto per_c = [&](auto cc) {
        constexpr int C = decltype(cc)::value;
        time_one(0, C, occ_grid(x, k_amd_fc_sudot4<C>, 256), [&](int n) { k_amd_fc_sudot4<C><<<n, 256>>>(ws, rows, xqp, xsp, yp); });
        time_one(1, C, occ_grid(x, k_amd_fc_lut<C>, 256), [&](int n) { k_amd_fc_lut<C><<<n, 256>>>(ws, rows, xqp, xsp, yp); });
        if (has) time_one(2, C, occ_grid(x, k_amd_fc_dot2<C>, 256), [&](int n) { k_amd_fc_dot2<C><<<n, 256>>>(ws, rows, xhp, xsp, yp, hp); });
        if constexpr (C >= 4)
            time_one(3, C, occ_grid(x, k_amd_fc_iu8<C>, 256), [&](int n) { k_amd_fc_iu8<C><<<n, 256>>>(ws, rows, xqp, xsp, yp); });
    };
    per_c(std::integral_constant<int, 1>{});
    per_c(std::integral_constant<int, 2>{});
    per_c(std::integral_constant<int, 4>{});
    per_c(std::integral_constant<int, 8>{});

    r.m.b("has_fdot2", has);
    for (int k = 0; k < 3; ++k)
        for (int ci = 0; ci < 4; ++ci) r.m.f(("tmacs_" + std::string(kinds[k]) + "_c" + std::to_string(1 << ci)).c_str(), tm[k][ci]);
    r.m.f("tmacs_iu8_c4", tm[3][2]).f("tmacs_iu8_c8", tm[3][3]);
    r.m.f("gbps_sudot4_c4", gb[0][2]).f("gbps_lut_c4", gb[1][2]).f("gbps_dot2_c4", gb[2][2]);
    const bool d2eq = has && dot2_exact;
    r.m.b("dot2_ints_equal", d2eq);
    if (has) r.m.str("round_model", single && differ ? "single" : split && differ ? "split" : "other");
    else r.m.raw("round_model", "null");
    int best = 0;
    for (int k : {1, 3, 2})
        if ((k != 2 || d2eq) && tm[k][2] > tm[best][2]) best = k;
    r.m.str("best_c4", kinds[best]).f("tmacs_best_c4", tm[best][2]).b("meets_6p4", tm[best][2] >= 6.4);
    r.m.b("lut_beats_reg", tm[1][2] >= 1.10 * tm[0][2]);
    r.m.b("dot2_beats_sudot4", d2eq && tm[2][2] >= 1.15 * std::max(tm[0][2], tm[1][2]));
    r.m.i("round_rows_differ", differ).obj("occ", occ).obj("workgroups", wgs);
    r.pass = ints_ok && (!has || dot2_close) && x.longest <= 250;
    if (!bad.empty()) r.note = "differs from host: " + bad;
    return r;
}
