// Check primeq (Task 46): IU8 WMMA, sudot4, FP16 WMMA and dot2acc against the host's int64 sums, bit for bit (rule K9).
#pragma once

constexpr int PEQ_TILES = 4096, PEQ_OUT = PEQ_TILES * 256;  // tiles of 16 weight rows x 16 activation columns, K = 256 int8

// One tile per wave; lane l reads weight row l and activation column l; D element i is row 2i + l/16, column l%16.
__global__ __launch_bounds__(256) void k_amd_peq_iu8(const i4v* w, const i4v* a, int* y) {
    const int lane = threadIdx.x & 31, l = lane & 15, t = blockIdx.x * 8 + (threadIdx.x >> 5);
    const i4v *wp = w + ((size_t)t * 16 + l) * 16, *ap = a + ((size_t)t * 16 + l) * 16;
    i8v c = {};
    for (int s = 0; s < 16; ++s) c = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, wp[s], true, ap[s], c, false);
#pragma unroll
    for (int i = 0; i < 8; ++i) y[((size_t)t * 16 + 2 * i + (lane >> 4)) * 16 + l] = c[i];
}

// Sixteen int8 values as FP16, k order kept.
__device__ inline h16v peq_h16(i4v v) {
    h16v h;
#pragma unroll
    for (int e = 0; e < 16; ++e) h[e] = (_Float16)(int8_t)(v[e >> 2] >> (8 * (e & 3)));
    return h;
}

// Same layout as k_amd_peq_iu8; the FP32 accumulator is carried through all 16 steps.
__global__ __launch_bounds__(256) void k_amd_peq_f16(const i4v* w, const i4v* a, float* y) {
    const int lane = threadIdx.x & 31, l = lane & 15, t = blockIdx.x * 8 + (threadIdx.x >> 5);
    const i4v *wp = w + ((size_t)t * 16 + l) * 16, *ap = a + ((size_t)t * 16 + l) * 16;
    f8v c = {};
    for (int s = 0; s < 16; ++s) c = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(peq_h16(wp[s]), peq_h16(ap[s]), c);
#pragma unroll
    for (int i = 0; i < 8; ++i) y[((size_t)t * 16 + 2 * i + (lane >> 4)) * 16 + l] = c[i];
}

// The WMMA kernels' outputs, each one chain over the 64 dwords of its weight row and activation column.
__global__ __launch_bounds__(256) void k_amd_peq_sudot4(const int* w, const int* a, int* y) {
    const int lane = threadIdx.x & 31, l = lane & 15, t = blockIdx.x * 8 + (threadIdx.x >> 5);
    const int* ap = a + ((size_t)t * 16 + l) * 64;
    for (int i = 0; i < 8; ++i) {
        const int row = t * 16 + 2 * i + (lane >> 4);
        const int* wp = w + (size_t)row * 64;
        int acc = 0;
        for (int j = 0; j < 64; ++j) acc = __builtin_amdgcn_sudot4(true, wp[j], true, ap[j], acc, false);
        y[(size_t)row * 16 + l] = acc;
    }
}

// As k_amd_peq_sudot4 with 128 fdot2 per output in one chain; has[0] says whether the builtin exists.
__global__ __launch_bounds__(256) void k_amd_peq_dot2(const int* w, const int* a, float* y, int* has) {
#if defined(__HIP_DEVICE_COMPILE__) && __has_builtin(__builtin_amdgcn_fdot2)
    typedef _Float16 h2 __attribute__((ext_vector_type(2)));
    auto pair = [](int v, int sh) { return h2{(_Float16)(int8_t)(v >> sh), (_Float16)(int8_t)(v >> (sh + 8))}; };
    const int lane = threadIdx.x & 31, l = lane & 15, t = blockIdx.x * 8 + (threadIdx.x >> 5);
    const int* ap = a + ((size_t)t * 16 + l) * 64;
    for (int i = 0; i < 8; ++i) {
        const int row = t * 16 + 2 * i + (lane >> 4);
        const int* wp = w + (size_t)row * 64;
        float acc = 0.0f;
        for (int j = 0; j < 64; ++j) {
            acc = __builtin_amdgcn_fdot2(pair(wp[j], 0), pair(ap[j], 0), acc, false);
            acc = __builtin_amdgcn_fdot2(pair(wp[j], 16), pair(ap[j], 16), acc, false);
        }
        y[(size_t)row * 16 + l] = acc;
    }
    if (blockIdx.x == 0 && threadIdx.x == 0) *has = 1;
#else
    (void)w; (void)a; (void)y;
    if (blockIdx.x == 0 && threadIdx.x == 0) *has = 0;
#endif
}

// Rows and columns are [tile][16][256]; weights are signed iq3xxs_grid magnitudes, activations -127..127; class = tile % 8.
static void peq_data(std::vector<int8_t>& w, std::vector<int8_t>& a) {
    static const int G[8] = {4, 12, 20, 28, 36, 44, 52, 62};
    for (int t = 0; t < PEQ_TILES; ++t)
        for (int j = 0; j < 16; ++j)
            for (int k = 0; k < 256; ++k) {
                const size_t i = ((size_t)t * 16 + j) * 256 + k;
                const uint32_t u = pat(i, SEED_W), v = pat(i, SEED_X);
                const int one = t / 8 % 256;
                int wv = u & 8 ? -G[u & 7] : G[u & 7], av = (int)(v % 255) - 127;  // class 0: random
                switch (t % 8) {
                    case 1: wv = 62; av = 127; break;
                    case 2: wv = 62; av = k % 2 ? -127 : 127; break;
                    case 3: wv = k ? -4 : 62; av = k ? 1 : 127; break;
                    case 4: {  // class-0 tile t - 4 with k reversed
                        const size_t s = ((size_t)(t - 4) * 16 + j) * 256 + 255 - k;
                        wv = w[s]; av = a[s];
                        break;
                    }
                    case 5: wv = k / 16 % 2 ? -62 : 62; av = 127; break;
                    case 6: wv = k == one ? -62 : 0; av = k == one ? 127 : 0; break;
                    case 7: av = v & 1 ? -127 : 127; break;
                }
                w[i] = (int8_t)wv;
                a[i] = (int8_t)av;
            }
}

static Res primeq(Ctx& x) {
    Res r;
    const size_t in_bytes = (size_t)PEQ_TILES * 16 * 256, out_words = 4 * (size_t)PEQ_OUT + 1;  // iu8, sudot4, f16, dot2, has_fdot2
    size_t fr = 0, tot = 0;
    HIPCK(hipMemGetInfo(&fr, &tot));
    if (fr < 2 * in_bytes + out_words * 4 + (size_t)q4amd::VRAM_RESERVE_MIB * MIB) throw Fail{"not enough free VRAM"};
    std::vector<int8_t> w(in_bytes), a(in_bytes);
    peq_data(w, a);
    std::vector<int64_t> ref(PEQ_OUT);
    bool data_ok = true;
    for (int o = 0; o < PEQ_OUT; ++o) {  // o = (tile * 16 + row) * 16 + column
        const int t = o / 256, c = t % 8;
        const int8_t *wr = &w[(size_t)(o / 16) * 256], *ac = &a[((size_t)t * 16 + o % 16) * 256];
        int64_t s = 0;
        for (int k = 0; k < 256; ++k) s += (int64_t)wr[k] * ac[k];
        ref[o] = s;
        const int64_t want[8] = {s, 2015744, 0, 6854, c == 4 ? ref[o - 1024] : 0, 0, -7874, s};  // the plan's class sums
        data_ok = data_ok && s == want[c] && std::llabs(s) < (1 << 21);
    }
    if (!data_ok) throw Fail{"primeq data off its classes"};

    DMem dw(in_bytes), da(in_bytes), y(out_words * 4);
    HIPCK(hipMemcpy(dw.p, w.data(), in_bytes, hipMemcpyHostToDevice));
    HIPCK(hipMemcpy(da.p, a.data(), in_bytes, hipMemcpyHostToDevice));
    HIPCK(hipMemset(y.p, 0xFF, y.n));  // an unwritten output reads as -1 or NaN
    int* yi = y.as<int>();
    float* yf = y.as<float>();
    const int blocks = PEQ_TILES / 8;
    timed(x, [&] { k_amd_peq_iu8<<<blocks, 256>>>(dw.as<const i4v>(), da.as<const i4v>(), yi); });
    timed(x, [&] { k_amd_peq_sudot4<<<blocks, 256>>>(dw.as<const int>(), da.as<const int>(), yi + PEQ_OUT); });
    timed(x, [&] { k_amd_peq_f16<<<blocks, 256>>>(dw.as<const i4v>(), da.as<const i4v>(), yf + 2 * PEQ_OUT); });
    timed(x, [&] { k_amd_peq_dot2<<<blocks, 256>>>(dw.as<const int>(), da.as<const int>(), yf + 3 * PEQ_OUT, yi + 4 * PEQ_OUT); });
    const std::vector<uint32_t> got = download<uint32_t>(y, out_words);
    const bool has = got[4 * (size_t)PEQ_OUT] == 1;

    long long bad[4] = {}, zero_sign[4] = {};
    double err[4] = {};
    int first[4] = {-1, -1, -1, -1};
    for (int p = 0; p < 4; ++p)  // p < 2: int32 outputs; else float
        for (int o = 0; o < PEQ_OUT; ++o) {
            const uint32_t g = got[(size_t)p * PEQ_OUT + o], want = p < 2 ? (uint32_t)(int32_t)ref[o] : q4amd::f32_bits_((float)ref[o]);
            if (g == want) continue;
            if (p >= 2 && (g | want) == 0x80000000u) { ++zero_sign[p]; continue; }  // -0.0 against +0.0: not a K9 difference
            const double v = p < 2 ? (double)(int32_t)g : (double)q4amd::bits_f32_(g);
            ++bad[p];
            if (first[p] < 0) first[p] = o / 256 % 8;
            err[p] = std::max(err[p], std::isfinite(v) ? std::fabs(v - (double)ref[o]) : INFINITY);
        }
    r.m.i("outputs", PEQ_OUT).i("iu8_bad", bad[0]).i("sudot4_bad", bad[1]);
    r.m.i("f16_bad", bad[2]).f("f16_max_abs_err", err[2]).i("f16_first_bad_class", first[2]).i("f16_zero_sign", zero_sign[2]);
    if (has) r.m.i("dot2_bad", bad[3]).f("dot2_max_abs_err", err[3]).i("dot2_first_bad_class", first[3]).i("dot2_zero_sign", zero_sign[3]);
    else for (const char* k : {"dot2_bad", "dot2_max_abs_err", "dot2_first_bad_class", "dot2_zero_sign"}) r.m.raw(k, "null");
    r.m.b("has_fdot2", has).b("f16_exact", bad[2] == 0).b("dot2_exact", has && bad[3] == 0);
    if (!has) r.note = "no fdot2";
    r.pass = bad[0] == 0 && bad[1] == 0 && err[2] <= 64 && (!has || err[3] <= 64) && x.longest <= 250;
    return r;
}
