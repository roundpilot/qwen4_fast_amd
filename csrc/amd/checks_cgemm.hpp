// Check cgemm (Task 37): included once by selftest_amd.cpp after its helpers and checks; IQ3_XXS GEMM on compressed operands.
#pragma once
#include "amd/cgemm_decode.hpp"

constexpr int CG_K = 2048, CG_RMAX = 8192, CG_RING_ROWS = 4096, CG_TMAX = 64;
constexpr size_t CG_SLAB = 64 * MIB;
constexpr int CG_SLAB_ROWS = (int)(CG_SLAB / 784);
constexpr int CG_XI8 = 17, CG_XF16 = 33;  // 16-byte chunks per staged token: 256 int8 or FP16 columns and one chunk of padding
constexpr int CG_LDS_I8 = 4 * 512 + 4 * 128 * q4amd::CG_SLOT + 16 * 16 * CG_XI8 + 4 * 128;
constexpr int CG_LDS_F16 = 4 * 1024 + 4 * 128 * q4amd::CG_SLOT + 16 * 16 * CG_XF16;
static_assert(CG_LDS_I8 <= 28 * 1024 && CG_LDS_F16 <= 28 * 1024, "cgemm LDS is at most 28 KiB");

// Lane l gets lane l ^ 16's word: the other half-wave's decoded columns of the same weight row.
__device__ inline uint32_t cg_xchg(uint32_t v) { return __builtin_amdgcn_permlanex16(v, v, 0x76543210u, 0xfedcba98u, false, false); }

// The workgroup's 128 rows of block kb into LDS slots.
__device__ inline void cg_stage_w(uint32_t* s, const uint32_t* w, int kb) {
    for (int e = threadIdx.x; e < 128 * q4amd::CG_SLOT; e += 256) {
        const int r = e / q4amd::CG_SLOT;
        s[e] = q4amd::cg_slot_word(w + r * q4amd::CG_ROW_WORDS, kb, e - r * q4amd::CG_SLOT);
    }
}

// K-slice kb of the 16 gathered tokens into LDS: CH 16-byte chunks per token.
template <int CH> __device__ inline void cg_stage_x(i4v* s, const i4v* x, const int* tok, int kb) {
    for (int e = threadIdx.x; e < 16 * CH; e += 256) {
        const int m = e / CH, c = e % CH;
        s[m * (CH + 1) + c] = x[(size_t)tok[m] * (8 * CH) + kb * CH + c];
    }
}

// Output is [row][position]; lane element i is position p0 + 2i.
__device__ inline void cg_store(float* y, int T, int row, int p0, const float (&acc)[8]) {
#pragma unroll
    for (int i = 0; i < 8; ++i) y[(size_t)row * T + p0 + 2 * i] = acc[i];
}

// Rule K1 int8 form: wave wv takes 16 of the workgroup's 128 rows for one 16-token tile; A is tokens (LDS), B weights decoded per half-wave.
__global__ __launch_bounds__(256) void k_amd_cgemm_i8(const uint8_t* w, const uint32_t* tabs, const int* tok, const int8_t* xq,
                                                      const float* xs, int T, float* y) {
    __shared__ uint32_t s_tab[512];  // grid words, then byte masks
    __shared__ uint32_t s_w[128 * q4amd::CG_SLOT];
    __shared__ i4v s_x[16 * CG_XI8];
    __shared__ float s_xs[128];      // [sub-block][token parity][token / 2]
    const int t = threadIdx.x, n = t & 15, h = (t >> 4) & 1, wv = t >> 5, nt = T >> 4, tt = blockIdx.x % nt, rg = blockIdx.x / nt;
    s_tab[t] = tabs[t];
    s_tab[t + 256] = tabs[t + 256];
    const uint32_t* wg = reinterpret_cast<const uint32_t*>(w) + (size_t)rg * 128 * q4amd::CG_ROW_WORDS;
    const uint32_t* slot = s_w + (wv * 16 + n) * q4amd::CG_SLOT;
    tok += tt * 16;
    float acc[8] = {};
    for (int kb = 0; kb < 8; ++kb) {
        __syncthreads();
        cg_stage_w(s_w, wg, kb);
        cg_stage_x<16>(s_x, reinterpret_cast<const i4v*>(xq), tok, kb);
        if (t < 128) s_xs[(t & 7) * 16 + ((t >> 3) & 1) * 8 + (t >> 4)] = xs[(size_t)tok[t >> 3] * 64 + kb * 8 + (t & 7)];
        __syncthreads();
        const float d = q4amd::f16_to_f32((uint16_t)(slot[0] >> 16));
        for (int j = 0; j < 8; ++j) {
            const uint32_t aux = slot[17 + j];
            i8v c = {};
#pragma unroll
            for (int st = 0; st < 2; ++st) {
                uint32_t o[2];
                q4amd::cg_i8_group(slot[1 + 2 * j + st], aux, 2 * st + h, s_tab, s_tab + 256, o);
                const uint32_t x0 = cg_xchg(o[0]), x1 = cg_xchg(o[1]);
                const i4v b = h ? i4v{(int)x0, (int)x1, (int)o[0], (int)o[1]} : i4v{(int)o[0], (int)o[1], (int)x0, (int)x1};
                c = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, s_x[n * CG_XI8 + 2 * j + st], true, b, c, false);
            }
            const float dw = d * (0.5f + (float)(aux >> 28)) * 0.5f;  // iq3_row_int8's dw
            const float* xv = s_xs + j * 16 + h * 8;
#pragma unroll
            for (int i = 0; i < 8; ++i) acc[i] = __builtin_fmaf((float)c[i], dw * xv[i], acc[i]);
        }
    }
    cg_store(y, T, (rg * 8 + wv) * 16 + n, tt * 16 + h, acc);
}

// Rule K1 folded FP16 form, same tiling: B is (2s + 1) * m in FP16, and a block's FP32 sum is scaled once by d / 4.
__global__ __launch_bounds__(256) void k_amd_cgemm_f16(const uint8_t* w, const uint32_t* tabs, const int* tok, const uint16_t* xh, int T,
                                                       float* y) {
    __shared__ uint32_t s_tab[1024];  // FP16 grid pairs, then half sign bits
    __shared__ uint32_t s_w[128 * q4amd::CG_SLOT];
    __shared__ i4v s_x[16 * CG_XF16];
    const int t = threadIdx.x, n = t & 15, h = (t >> 4) & 1, wv = t >> 5, nt = T >> 4, tt = blockIdx.x % nt, rg = blockIdx.x / nt;
    for (int e = t; e < 1024; e += 256) s_tab[e] = tabs[512 + e];
    const uint32_t* wg = reinterpret_cast<const uint32_t*>(w) + (size_t)rg * 128 * q4amd::CG_ROW_WORDS;
    const uint32_t* slot = s_w + (wv * 16 + n) * q4amd::CG_SLOT;
    tok += tt * 16;
    float acc[8] = {};
    for (int kb = 0; kb < 8; ++kb) {
        __syncthreads();
        cg_stage_w(s_w, wg, kb);
        cg_stage_x<32>(s_x, reinterpret_cast<const i4v*>(xh), tok, kb);
        __syncthreads();
        f8v c = {};
        for (int j = 0; j < 8; ++j) {
            const uint32_t aux = slot[17 + j];
#pragma unroll
            for (int st = 0; st < 2; ++st) {
                uint32_t o[4];
                q4amd::cg_f16_group(slot[1 + 2 * j + st], aux, 2 * st + h, s_tab, s_tab + 512, o);
                const uint32_t x0 = cg_xchg(o[0]), x1 = cg_xchg(o[1]), x2 = cg_xchg(o[2]), x3 = cg_xchg(o[3]);
                const u8v b = h ? u8v{x0, x1, x2, x3, o[0], o[1], o[2], o[3]} : u8v{o[0], o[1], o[2], o[3], x0, x1, x2, x3};
                const int e = n * CG_XF16 + 2 * (2 * j + st);
                const i8v a = __builtin_shufflevector(s_x[e], s_x[e + 1], 0, 1, 2, 3, 4, 5, 6, 7);
                c = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(__builtin_bit_cast(h16v, a), __builtin_bit_cast(h16v, b), c);
            }
        }
        const float dq = q4amd::f16_to_f32((uint16_t)(slot[0] >> 16)) * 0.25f;
#pragma unroll
        for (int i = 0; i < 8; ++i) acc[i] = __builtin_fmaf(c[i], dq, acc[i]);
    }
    cg_store(y, T, (rg * 8 + wv) * 16 + n, tt * 16 + h, acc);
}

// Carbon #6 decode: folded FP16 operands of 16-row tiles into the ring as [tile][k step][16 rows][16 columns], d / 4 per row and block.
__global__ __launch_bounds__(256) void k_amd_cgemm_ring_decode(const uint8_t* w, const uint32_t* tabs, int tiles, i4v* ring, float* dq) {
    __shared__ uint32_t s_tab[1024];
    __shared__ uint32_t s_w[16 * 8 * q4amd::CG_SLOT];  // [row][block][slot word]
    const int t = threadIdx.x;
    for (int e = t; e < 1024; e += 256) s_tab[e] = tabs[512 + e];
    for (int tile = blockIdx.x; tile < tiles; tile += gridDim.x) {
        __syncthreads();
        const uint32_t* wt = reinterpret_cast<const uint32_t*>(w) + (size_t)tile * 16 * q4amd::CG_ROW_WORDS;
        for (int e = t; e < 16 * 8 * q4amd::CG_SLOT; e += 256) {
            const int r = e / (8 * q4amd::CG_SLOT), kb = (e / q4amd::CG_SLOT) % 8;
            s_w[e] = q4amd::cg_slot_word(wt + r * q4amd::CG_ROW_WORDS, kb, e % q4amd::CG_SLOT);
        }
        __syncthreads();
        for (int u = t; u < 4096; u += 256) {  // 16-byte units in ring order: k step, row, half of the step's columns
            const int hh = u & 1, r = (u >> 1) & 15, ks = u >> 5, kb = ks >> 4, j = (ks >> 1) & 7, st = ks & 1;
            const uint32_t* slot = s_w + (r * 8 + kb) * q4amd::CG_SLOT;
            uint32_t o[4];
            q4amd::cg_f16_group(slot[1 + 2 * j + st], slot[17 + j], 2 * st + hh, s_tab, s_tab + 512, o);
            ring[(size_t)tile * 4096 + u] = i4v{(int)o[0], (int)o[1], (int)o[2], (int)o[3]};
            if ((ks & 15) == 0 && hh == 0) dq[((size_t)tile * 16 + r) * 8 + kb] = q4amd::f16_to_f32((uint16_t)(slot[0] >> 16)) * 0.25f;
        }
    }
}

// Carbon #6 product: the FP16 form's tiling and arithmetic, with B loaded from the ring.
__global__ __launch_bounds__(256) void k_amd_cgemm_ring_mm(const h16v* ring, const float* dq, const int* tok, const uint16_t* xh, int T, float* y) {
    __shared__ i4v s_x[16 * CG_XF16];
    const int t = threadIdx.x, n = t & 15, h = (t >> 4) & 1, wv = t >> 5, nt = T >> 4, tt = blockIdx.x % nt, rg = blockIdx.x / nt;
    const int tile = rg * 8 + wv;
    const h16v* bp = ring + (size_t)tile * 2048 + n;
    tok += tt * 16;
    float acc[8] = {};
    for (int kb = 0; kb < 8; ++kb) {
        __syncthreads();
        cg_stage_x<32>(s_x, reinterpret_cast<const i4v*>(xh), tok, kb);
        __syncthreads();
        f8v c = {};
#pragma unroll 4
        for (int s = 0; s < 16; ++s) {
            const int e = n * CG_XF16 + 2 * s;
            const i8v a = __builtin_shufflevector(s_x[e], s_x[e + 1], 0, 1, 2, 3, 4, 5, 6, 7);
            c = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(__builtin_bit_cast(h16v, a), bp[(kb * 16 + s) * 16], c);
        }
        const float q = dq[((size_t)tile * 16 + n) * 8 + kb];
#pragma unroll
        for (int i = 0; i < 8; ++i) acc[i] = __builtin_fmaf(c[i], q, acc[i]);
    }
    cg_store(y, T, tile * 16 + n, tt * 16 + h, acc);
}

// A fixed shuffle of 0 to T - 1.
static std::vector<int> cg_shuffle(int T, uint32_t seed) {
    std::vector<int> v(T);
    for (int i = 0; i < T; ++i) v[i] = i;
    for (int i = T - 1; i > 0; --i) std::swap(v[i], v[pat(i, seed) % (uint32_t)(i + 1)]);
    return v;
}

struct CgRun { int rows; double ms; std::vector<float> first; };

// Rows per launch double from start up to max while twice the last launch fits in 100 ms; those launches use window 0, kept in first.
template <class F> static CgRun cg_run(Ctx& x, int start, int max, const DMem& dy, F&& launch) {
    CgRun o{start, 0.0, {}};
    float ms = timed(x, [&] { launch(o.rows, 0); });
    while (o.rows < max && 2 * ms <= 100) {
        o.rows *= 2;
        ms = timed(x, [&] { launch(o.rows, 0); });
    }
    o.first = download<float>(dy, 2048);
    // sustained: back to back for 3 s, window after window, the median of the launches that end in the last second
    const int windows = CG_SLAB_ROWS / o.rows;
    std::vector<double> last;
    const auto t0 = clk::now();
    for (int i = 1; since_us(t0) < 3e6; ++i) {
        const float t = timed(x, [&] { launch(o.rows, i % windows * o.rows); });
        if (since_us(t0) >= 2e6) last.push_back(t);
    }
    if (last.empty()) throw Fail{"no sustained launch"};
    o.ms = pct(last, 0.5);
    return o;
}

static double cg_tflops(const CgRun& r, int T) { return 2.0 * r.rows * CG_K * T / (r.ms * 1e9); }

static Res cgemm(Ctx& x) {
    Res r;
    size_t fr = 0, tot = 0;
    HIPCK(hipMemGetInfo(&fr, &tot));
    if (fr < CG_SLAB + 24 * MIB + (size_t)q4amd::VRAM_RESERVE_MIB * MIB) throw Fail{"not enough free VRAM"};
    // Task 36's slab: mix32 bytes, then a finite positive d per block
    std::vector<uint8_t> slab(CG_SLAB);
    for (size_t i = 0; i < slab.size(); ++i) slab[i] = (uint8_t)mix32((uint32_t)i);
    for (size_t b = 0; b < slab.size() / 98; ++b) {
        const uint16_t d = q4amd::f32_to_f16_rn((1.0f + (float)(mix32((uint32_t)b) & 255u) / 256.0f) * 0.015625f);
        slab[98 * b] = (uint8_t)d;
        slab[98 * b + 1] = (uint8_t)(d >> 8);
    }
    // activations: int8 with one scale per 32 columns, FP16 integers of size at most 15, random FP16 of size at most 1
    std::vector<int8_t> xq((size_t)CG_TMAX * CG_K);
    std::vector<float> xs((size_t)CG_TMAX * 64), xi(xq.size()), xr(xq.size());
    std::vector<uint16_t> hi(xq.size()), hr(xq.size());
    for (size_t i = 0; i < xq.size(); ++i) {
        xq[i] = (int8_t)((int)(pat(i, 3701) % 255u) - 127);
        xi[i] = (float)((int)(pat(i, 3702) % 31u) - 15);
        xr[i] = q4amd::f16_round((float)(pat(i, 3703) >> 8) * 0x1p-23f - 1.0f);
        hi[i] = q4amd::f32_to_f16_rn(xi[i]);
        hr[i] = q4amd::f32_to_f16_rn(xr[i]);
    }
    for (size_t i = 0; i < xs.size(); ++i) xs[i] = (0.5f + (float)(pat(i, 3704) & 1023u) / 1024.0f) * 0.0078125f;
    const std::vector<int> tok64 = cg_shuffle(64, 3705), tok16 = cg_shuffle(16, 3706);
    std::vector<uint32_t> tabs(1536);
    q4amd::cg_tables(tabs.data(), tabs.data() + 256, tabs.data() + 512, tabs.data() + 1024);

    DMem dslab(CG_SLAB), dtabs(tabs.size() * 4), dt64(64 * 4), dt16(16 * 4), dxq(xq.size()), dxs(xs.size() * 4), dxi(hi.size() * 2),
        dxr(hr.size() * 2), dy((size_t)CG_RMAX * CG_TMAX * 4), dring((size_t)CG_RING_ROWS * CG_K * 2), ddq((size_t)CG_RING_ROWS * 8 * 4);
    auto up = [](const DMem& d, const void* p) { HIPCK(hipMemcpy(d.p, p, d.n, hipMemcpyHostToDevice)); };
    up(dslab, slab.data());
    up(dtabs, tabs.data());
    up(dt64, tok64.data());
    up(dt16, tok16.data());
    up(dxq, xq.data());
    up(dxs, xs.data());
    up(dxi, hi.data());
    up(dxr, hr.data());

    occ_grid(x, k_amd_cgemm_i8, 256);
    const int occ_i8 = x.occ;
    occ_grid(x, k_amd_cgemm_f16, 256);
    const int occ_f16 = x.occ;
    occ_grid(x, k_amd_cgemm_ring_mm, 256);
    const int occ_mm = x.occ;
    const int dec_grid = occ_grid(x, k_amd_cgemm_ring_decode, 256);
    const int occ_dec = x.occ;

    const uint8_t* ws = dslab.as<const uint8_t>();
    const uint32_t* tb = dtabs.as<const uint32_t>();
    float* yp = dy.as<float>();
    auto i8 = [&](const DMem& tk, int T, int rows, int base) {
        k_amd_cgemm_i8<<<rows / 128 * (T / 16), 256>>>(ws + (size_t)base * 784, tb, tk.as<const int>(), dxq.as<const int8_t>(),
                                                        dxs.as<const float>(), T, yp);
    };
    auto f16 = [&](const DMem& xh, int rows, int base) {
        k_amd_cgemm_f16<<<rows / 128 * 4, 256>>>(ws + (size_t)base * 784, tb, dt64.as<const int>(), xh.as<const uint16_t>(), 64, yp);
    };
    auto ring = [&](int rows, int base) {
        k_amd_cgemm_ring_decode<<<dec_grid, 256>>>(ws + (size_t)base * 784, tb, rows / 16, dring.as<i4v>(), ddq.as<float>());
        k_amd_cgemm_ring_mm<<<rows / 128 * 4, 256>>>(dring.as<const h16v>(), ddq.as<const float>(), dt64.as<const int>(),
                                                     dxi.as<const uint16_t>(), 64, yp);
    };
    const CgRun a64 = cg_run(x, 1024, CG_RMAX, dy, [&](int rows, int base) { i8(dt64, 64, rows, base); });
    const CgRun a16 = cg_run(x, 1024, CG_RMAX, dy, [&](int rows, int base) { i8(dt16, 16, rows, base); });
    const CgRun fh = cg_run(x, 1024, CG_RMAX, dy, [&](int rows, int base) { f16(dxi, rows, base); });
    timed(x, [&] { f16(dxr, fh.rows, 0); });  // untimed: random FP16 activations on window 0
    const std::vector<float> card = download<float>(dy, 2048);
    const CgRun rn = cg_run(x, 512, CG_RING_ROWS, dy, ring);

    // host forms of the first 2,048 outputs of window 0: output e is row e / T at position e % T, token tok[e % T]
    auto refs = [&](int T, const std::vector<int>& tk, auto f) {
        std::vector<float> v(2048);
        for (int e = 0; e < 2048; ++e) v[e] = f(&slab[(size_t)(e / T) * 784], tk[e % T]);
        return v;
    };
    auto int8_ref = [&](const uint8_t* row, int tkn) { return q4amd::iq3_row_int8(row, 8, &xq[(size_t)tkn * CG_K], &xs[(size_t)tkn * 64]); };
    const std::vector<float> ri64 = refs(64, tok64, int8_ref), ri16 = refs(16, tok16, int8_ref);
    const std::vector<float> rf = refs(64, tok64, [&](const uint8_t* row, int tkn) { return q4amd::iq3_row_folded(row, 8, &xi[(size_t)tkn * CG_K]); });
    auto same = [](const std::vector<float>& a, const std::vector<float>& b) { return std::memcmp(a.data(), b.data(), 2048 * 4) == 0; };
    auto within = [](const std::vector<float>& a, const std::vector<float>& b) {
        for (int e = 0; e < 2048; ++e)
            if (!(std::fabs(a[e] - b[e]) <= 1e-4f * std::max(std::fabs(b[e]), 1e-6f))) return false;
        return true;
    };
    double emax = 0, esum = 0;
    for (int e = 0; e < 2048; ++e) {
        const uint8_t* row = &slab[(size_t)(e / 64) * 784];
        const float* xv = &xr[(size_t)tok64[e % 64] * CG_K];
        double ref = 0;
        for (int k = 0; k < 8; ++k) ref += q4amd::iq3_dot_f64(row + 98 * k, xv + 256 * k);
        const double err = std::fabs((double)card[e] - ref) / std::max(std::fabs(ref), 1e-6);
        emax = std::max(emax, err);
        esum += err;
    }

    const bool eq64 = same(a64.first, ri64), eq16 = same(a16.first, ri16), f16_in = within(fh.first, rf), ring_in = within(rn.first, rf);
    const double ti64 = cg_tflops(a64, 64), ti16 = cg_tflops(a16, 16), tf16 = cg_tflops(fh, 64), tring = cg_tflops(rn, 64);
    r.m.f("tflops_i8_t64", ti64).f("tflops_i8_t16", ti16).f("tflops_f16_t64", tf16).f("tflops_ring_t64", tring).f("tflops_cgemm", ti64)
        .f("tmacs_cgemm", ti64 / 2).b("meets_79tflops", ti64 >= 78.7).b("meets_74tflops", ti64 >= 74.3).b("meets_68tflops", ti64 >= 68)
        .f("nongemm_budget_pct", std::max(0.0, 100 * (1 - 66.86 / ti64))).b("meets_f16_1p10", tf16 >= 1.10 * ti64)
        .b("meets_ring_1p10", tring >= 1.10 * tf16).b("f16_ints_equal", same(fh.first, rf)).b("ring_ints_equal", same(rn.first, rf))
        .f("card_rel_err_max", emax).f("card_rel_err_mean", esum / 2048).f("lds_kib", std::max(CG_LDS_I8, CG_LDS_F16) / 1024.0)
        .b("i8_equal_t64", eq64).b("i8_equal_t16", eq16).b("f16_within", f16_in).b("ring_within", ring_in)
        .i("occ", occ_i8).i("workgroups", a64.rows / 128 * 4).i("occ_f16", occ_f16).i("occ_ring_decode", occ_dec).i("occ_ring_mm", occ_mm);
    r.pass = eq64 && eq16 && f16_in && ring_in && x.longest <= 250;
    return r;
}
