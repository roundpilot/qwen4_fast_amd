// Host test for csrc/amd/fast/fp_math.hpp, fp_q8.hpp and fp_prod.hpp (Task 49): bit-exact maths, the fixed tree, Q8 quantise, the chain and both bodies.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <initializer_list>
#include <random>
#include <utility>
#include <vector>

#include "amd/fast/fp_prod.hpp"

using namespace q4amd::fp;
using namespace q4iq;

static int g_fail = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL line %d: %s\n", __LINE__, #c); g_fail++; } } while (0)

static const uint32_t kInt[] = {GGML_TYPE_Q8_0, GGML_TYPE_Q6_K, GGML_TYPE_Q5_K, GGML_TYPE_Q4_K, GGML_TYPE_IQ4_XS,
                                GGML_TYPE_IQ4_NL, GGML_TYPE_Q4_0, GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ3_S};
static const std::pair<int, int> kRows[] = {{0, 40}, {16, 24}, {5, 3}};  // (row0, rows): two c8 groups, a tile-aligned tail, a lone short tile
constexpr uint32_t GUARD = 0x7FBADBADu;

static uint32_t bits(float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; }
static float from_bits(uint32_t u) { float f; std::memcpy(&f, &u, 4); return f; }
static int64_t ord(float f) { const uint32_t u = bits(f); return u & 0x80000000u ? -(int64_t)(u & 0x7FFFFFFFu) : (int64_t)u; }
static int64_t ulps(float a, float b) { const int64_t d = ord(a) - ord(b); return d < 0 ? -d : d; }
static void put16(uint8_t* p, uint16_t h) { p[0] = (uint8_t)h; p[1] = (uint8_t)(h >> 8); }

// +-(1 + m / 1024) * 2^e with e in [lo, lo + span): values whose sums need rounding.
static float rand_mag(std::mt19937& rng, int lo = -20, int span = 40) {
    const float f = std::ldexp(1.0f + (float)(rng() & 1023u) / 1024.0f, lo + (int)(rng() % (uint32_t)span));
    return rng() & 1u ? -f : f;
}

// n random rows of type t and k columns in file order (raw) and tile-major (packed, as w), every FP16 scale moderate.
struct Tensor { std::vector<uint8_t> raw, packed; FpW w; };
static void make_tensor(Tensor& T, std::mt19937& rng, uint32_t t, uint32_t n, uint32_t k) {
    const size_t bytes = fp_w_bytes(t, n, k), bb = (size_t)fp_blk_bytes(t);
    T.raw.resize(bytes);
    for (auto& b : T.raw) b = (uint8_t)rng();
    for (size_t o = 0; o < bytes; o += bb) {
        put16(&T.raw[o + (t == GGML_TYPE_Q6_K ? 208 : 0)], q4amd::f32_to_f16_rn(rand_mag(rng, -12, 7)));
        if (t == GGML_TYPE_Q4_K || t == GGML_TYPE_Q5_K) put16(&T.raw[o + 2], q4amd::f32_to_f16_rn(rand_mag(rng, -12, 7)));
    }
    T.packed.assign(bytes, 0);
    fp_repack(t, n, k, T.raw.data(), T.packed.data());
    T.w = FpW{T.packed.data(), t, n, k, (uint32_t)(bytes / n)};
}

// tokens rows of k / 32 blocks: codes in -127..127, d a positive FP16 value, sum the codes' sum.
static std::vector<FpQ8> make_x(std::mt19937& rng, int tokens, uint32_t k) {
    std::vector<FpQ8> x((size_t)tokens * (k / 32));
    for (auto& b : x) {
        b.sum = 0;
        for (auto& q : b.q) {
            q = (int8_t)((int)(rng() % 255u) - 127);
            b.sum += q;
        }
        b.d = q4amd::f16_round(std::fabs(rand_mag(rng, -9, 5)));
    }
    return x;
}

// A fixed shuffle of 0 .. from - 1, cut to T.
static std::vector<int> pick(std::mt19937& rng, int from, int T) {
    std::vector<int> v(from);
    for (int i = 0; i < from; ++i) v[i] = i;
    for (int i = from - 1; i > 0; --i) std::swap(v[i], v[rng() % (uint32_t)(i + 1)]);
    v.resize(T);
    return v;
}

// The C columns of a c8 call: slot s < T is token src[s] of x (nb blocks each); pad slots have NaN scales and random codes.
static std::vector<FpQ8> slots(const std::vector<FpQ8>& x, int nb, const int* src, int T, int C, std::mt19937& rng) {
    std::vector<FpQ8> v((size_t)C * nb);
    for (int s = 0; s < C; ++s)
        for (int b = 0; b < nb; ++b) {
            FpQ8& o = v[(size_t)s * nb + b];
            if (s < T) {
                o = x[(size_t)src[s] * nb + b];
            } else {
                for (auto& q : o.q) q = (int8_t)(rng() & 0xFFu);
                o.d = from_bits(0x7FC00000u);
                o.sum = 0;
            }
        }
    return v;
}

// fp_model_c8<C> with T used slots (tokens src) on rows row0 .. row0 + rows - 1: mismatches against fp_row_chain.
template <int C>
static long c8_case(const Tensor& T, const std::vector<FpQ8>& x, int nb, const int* src, int Tn, int row0, int rows, std::mt19937& rng) {
    const std::vector<FpQ8> xc = slots(x, nb, src, Tn, C, rng);
    std::vector<uint32_t> lds(fp_c8_lds_words(C), 0xFFFFFFFFu);
    std::vector<float> y((size_t)rows * C + 16, from_bits(GUARD));
    fp_model_c8<C>(T.w, row0, rows, xc.data(), nb, y.data(), lds.data());
    long bad = 0;
    for (int r = 0; r < rows; ++r)
        for (int s = 0; s < Tn; ++s) bad += bits(y[(size_t)r * C + s]) != bits(fp_row_chain(T.w, (uint32_t)(row0 + r), &x[(size_t)src[s] * nb]));
    for (size_t i = (size_t)rows * C; i < y.size(); ++i) bad += bits(y[i]) != GUARD;
    return bad;
}

// fp_model_w16 over the token list: mismatches against fp_row_chain, plus any write past [rows][T]; y keeps the output.
static long w16_case(const Tensor& T, const std::vector<FpQ8>& x, int nb, const std::vector<int>& tok, int row0, int rows, std::vector<float>& y) {
    std::vector<uint32_t> lds(FP_W16_LDS_WORDS, 0xFFFFFFFFu);  // stale LDS reads as NaN scales and -1 codes
    const int n_tok = (int)tok.size();
    y.assign((size_t)rows * n_tok + 64, from_bits(GUARD));
    fp_model_w16(T.w, row0, rows, tok.data(), n_tok, x.data(), nb, y.data(), lds.data());
    long bad = 0;
    for (int r = 0; r < rows; ++r)
        for (int p = 0; p < n_tok; ++p)
            bad += bits(y[(size_t)r * n_tok + p]) != bits(fp_row_chain(T.w, (uint32_t)(row0 + r), &x[(size_t)tok[p] * nb]));
    for (size_t i = (size_t)rows * n_tok; i < y.size(); ++i) bad += bits(y[i]) != GUARD;
    return bad;
}

// Column counts to test: 768 for every type (3 slices of 256), and 288 (a short last slice) where a block is 32 columns.
static std::vector<uint32_t> ks(uint32_t t) {
    if (fp_blk_subs(t) * fp_sub_len(t) == 32) return {768u, 288u};
    return {768u};
}

static void test_chain_equals_iq3_row_int8() {
    std::mt19937 rng(4901);
    Tensor T;
    make_tensor(T, rng, GGML_TYPE_IQ3_XXS, 20, 2048);
    long bad = 0;
    for (int tk = 0; tk < 4; ++tk) {
        const std::vector<FpQ8> x = make_x(rng, 1, 2048);
        int8_t xq[2048] = {};
        float xs[64] = {};
        for (int b = 0; b < 64; ++b) {
            xs[b] = x[b].d;
            std::memcpy(xq + 32 * b, x[b].q, 32);
        }
        for (uint32_t r = 0; r < 20; ++r)
            bad += bits(fp_row_chain(T.w, r, x.data())) != bits(q4amd::iq3_row_int8(T.raw.data() + 784 * (size_t)r, 8, xq, xs));
    }
    CHECK(bad == 0);
}

static void test_c8_equals_chain_every_slot() {
    std::mt19937 rng(4902);
    for (uint32_t t : kInt)
        for (uint32_t k : ks(t)) {
            Tensor T;
            make_tensor(T, rng, t, 40, k);
            const int nb = (int)k / 32;
            const std::vector<FpQ8> x = make_x(rng, 8, k);
            long bad = 0;
            for (int Tn = 1; Tn <= 8; ++Tn) {
                int src[8] = {};
                for (int s = 0; s < Tn; ++s) src[s] = (3 * s + Tn) % 8;  // each T places the tokens differently
                for (const auto& rr : kRows) {
                    if (Tn <= 1) bad += c8_case<1>(T, x, nb, src, Tn, rr.first, rr.second, rng);
                    if (Tn <= 2) bad += c8_case<2>(T, x, nb, src, Tn, rr.first, rr.second, rng);
                    if (Tn <= 4) bad += c8_case<4>(T, x, nb, src, Tn, rr.first, rr.second, rng);
                    bad += c8_case<8>(T, x, nb, src, Tn, rr.first, rr.second, rng);
                }
            }
            if (bad) std::printf("c8 type %u k %u: %ld mismatches\n", t, k, bad);
            CHECK(bad == 0);
        }
}

static void test_w16_equals_chain() {
    std::mt19937 rng(4903);
    for (uint32_t t : kInt)
        for (uint32_t k : ks(t)) {
            Tensor T;
            make_tensor(T, rng, t, 40, k);
            const int nb = (int)k / 32;
            const std::vector<FpQ8> x = make_x(rng, 136, k);
            std::vector<float> y;
            long bad = 0;
            for (int Tn : {9, 15, 16, 17, 64, 128})
                for (const auto& rr : kRows) bad += w16_case(T, x, nb, pick(rng, 136, Tn), rr.first, rr.second, y);
            if (bad) std::printf("w16 type %u k %u: %ld mismatches\n", t, k, bad);
            CHECK(bad == 0);
        }
}

static void test_c8_and_w16_agree() {
    std::mt19937 rng(4904);
    for (uint32_t t : kInt) {
        Tensor T;
        make_tensor(T, rng, t, 40, 768);
        const int nb = 24;
        const std::vector<FpQ8> x = make_x(rng, 20, 768);
        const std::vector<int> tok = pick(rng, 20, 9);
        std::vector<float> yw;
        CHECK(w16_case(T, x, nb, tok, 0, 40, yw) == 0);
        std::vector<uint32_t> lds(FP_LDS_WORDS, 0xFFFFFFFFu);
        std::vector<float> y1(40), y8(40 * 8);
        const int one[1] = {tok[7]}, eight[8] = {tok[0], tok[1], tok[2], tok[3], tok[4], tok[7], tok[5], tok[6]};  // tok[7] in c8 slot 5
        const std::vector<FpQ8> x1 = slots(x, nb, one, 1, 1, rng), x8 = slots(x, nb, eight, 8, 8, rng);
        fp_model_c8<1>(T.w, 0, 40, x1.data(), nb, y1.data(), lds.data());
        fp_model_c8<8>(T.w, 0, 40, x8.data(), nb, y8.data(), lds.data());
        long bad = 0;
        for (int r = 0; r < 40; ++r) bad += bits(y1[r]) != bits(yw[(size_t)r * 9 + 7]) || bits(y8[(size_t)r * 8 + 5]) != bits(yw[(size_t)r * 9 + 7]);
        CHECK(bad == 0);
    }
}

static void test_partial_tile_does_not_leak() {
    std::mt19937 rng(4905);
    for (uint32_t t : kInt) {
        Tensor T;
        make_tensor(T, rng, t, 40, 768);
        const int nb = 24;
        std::vector<FpQ8> x = make_x(rng, 34, 768);
        std::vector<int> odd;
        for (int i = 1; i < 34; i += 2) odd.push_back(i);
        for (int i = 0; i < 34; i += 2)  // unlisted tokens are poisoned: a read of one reaches y as NaN
            for (int b = 0; b < nb; ++b) x[(size_t)i * nb + b].d = from_bits(0x7FC00000u);
        for (int Tn : {9, 15, 17}) {
            const std::vector<int> tok(odd.begin(), odd.begin() + Tn);
            std::vector<float> y;
            long bad = 0;
            for (const auto& rr : kRows) bad += w16_case(T, x, nb, tok, rr.first, rr.second, y);
            CHECK(bad == 0);
        }
    }
}

static void test_q8_minus_128_weights() {
    std::mt19937 rng(4906);
    Tensor T;
    make_tensor(T, rng, GGML_TYPE_Q8_0, 40, 768);
    for (size_t o = 0; o < T.raw.size(); o += 34) std::memset(&T.raw[o + 2], 0x80, 32);
    fp_repack(GGML_TYPE_Q8_0, 40, 768, T.raw.data(), T.packed.data());
    const int nb = 24;
    std::vector<FpQ8> x = make_x(rng, 20, 768);
    for (int b = 0; b < nb; ++b) {  // token 0 all +127, token 1 all -127: the widest sums
        std::memset(x[b].q, 127, 32);
        x[b].sum = 127 * 32;
        std::memset(x[(size_t)nb + b].q, 0x81, 32);
        x[(size_t)nb + b].sum = -127 * 32;
    }
    long bad = 0;
    for (int tk = 0; tk < 20; ++tk)
        for (uint32_t r = 0; r < 40; ++r) {  // every code is -128, so a block's sum is -128 times the activation codes' sum
            float acc = 0.0f;
            for (int b = 0; b < nb; ++b) {
                const float dw = q4amd::f16_to_f32((uint16_t)(T.raw[34 * ((size_t)r * nb + b)] | (T.raw[34 * ((size_t)r * nb + b) + 1] << 8)));
                const FpQ8& xb = x[(size_t)tk * nb + b];
                acc = std::fma((float)(-128 * xb.sum), dw * xb.d, acc);
            }
            bad += bits(fp_row_chain(T.w, r, &x[(size_t)tk * nb])) != bits(acc);
        }
    CHECK(bad == 0);
    const int src[8] = {0, 1, 2, 3, 4, 5, 6, 7};
    for (const auto& rr : kRows) CHECK(c8_case<8>(T, x, nb, src, 8, rr.first, rr.second, rng) == 0);
    std::vector<float> y;
    for (int Tn : {9, 16}) CHECK(w16_case(T, x, nb, pick(rng, 20, Tn), 0, 40, y) == 0);
}

// The written-out tree: lanes of 8 in order (zero padded to 8 times a power of two), then levels of adjacent pairs; parts of 2,048 in order.
static float tree_ref(const float* v, int n) {
    float acc = 0.0f;
    for (int p = 0; p < n; p += 2048) {
        const int m = std::min(2048, n - p);
        size_t L = 1;
        while (8 * L < (size_t)m) L *= 2;
        std::vector<float> lv(L);
        for (size_t i = 0; i < L; ++i) {
            float s = 8 * (int)i < m ? v[p + 8 * i] : 0.0f;
            for (int j = 1; j < 8; ++j) s += 8 * (int)i + j < m ? v[p + 8 * i + j] : 0.0f;
            lv[i] = s;
        }
        while (lv.size() > 1) {
            std::vector<float> up(lv.size() / 2);
            for (size_t i = 0; i < up.size(); ++i) up[i] = lv[2 * i] + lv[2 * i + 1];
            lv.swap(up);
        }
        acc = p == 0 ? lv[0] : acc + lv[0];
    }
    return acc;
}

static void test_tree_sum_is_fixed() {
    std::mt19937 rng(4907);
    std::vector<float> v(8192);
    for (int it = 0; it < 20; ++it) {
        for (auto& f : v) f = rand_mag(rng);
        for (int n : {128, 256, 2048, 8192, 100, 2148, 1, 8, 9})
            CHECK(bits(fp_tree_sum(v.data(), n)) == bits(tree_ref(v.data(), n)));
    }
    CHECK(bits(fp_tree_sum(v.data(), 0)) == 0u);
    // 1 then 127 values of 2^-24: a left fold keeps 1; the tree sums the small values first
    v.assign(128, 0x1p-24f);
    v[0] = 1.0f;
    float fold = 0.0f;
    for (float f : v) fold += f;
    CHECK(fold == 1.0f);
    CHECK(fp_tree_sum(v.data(), 128) == 1.0f + 15.0f * 0x1p-21f);
}

static void test_tree_finish_equals_whole() {
    std::mt19937 rng(4908);
    std::vector<float> v(2048);
    float part[64] = {};
    for (int it = 0; it < 50; ++it) {
        for (auto& f : v) f = rand_mag(rng);
        for (int i = 0; i < 64; ++i) part[i] = fp_tree_sum(v.data() + 32 * i, 32);
        CHECK(bits(fp_tree_finish(part, 64)) == bits(fp_tree_sum(v.data(), 2048)));
        for (int i = 0; i < 16; ++i) part[i] = fp_tree_sum(v.data() + 8 * i, 8);
        CHECK(bits(fp_tree_finish(part, 16)) == bits(fp_tree_sum(v.data(), 128)));
        for (int i = 0; i < 8; ++i) part[i] = fp_tree_sum(v.data() + 32 * i, 32);
        CHECK(bits(fp_tree_finish(part, 8)) == bits(fp_tree_sum(v.data(), 256)));
    }
}

// k_hc_mix_finalize_q8 as written: fmaxf amax, d = amax * (1 / 127), inv_d, __float2int_rn (NaN 0, saturating), clamp; ds.x as FP16.
static void quant_ref(const float* y, FpQ8* o) {
    float amax = 0.0f;
    for (int j = 0; j < 32; ++j) amax = std::fmax(amax, std::fabs(y[j]));
    const float d = amax * (1.0f / 127.0f), inv_d = amax > 0.0f ? 127.0f / amax : 0.0f;
    int sum = 0;
    for (int j = 0; j < 32; ++j) {
        const float v = std::nearbyint(y[j] * inv_d);
        const int r = std::isnan(v) ? 0 : v >= 2147483648.0f ? INT32_MAX : v < -2147483648.0f ? INT32_MIN : (int)v;
        const int q = std::max(-127, std::min(127, r));
        o->q[j] = (int8_t)q;
        sum += q;
    }
    o->d = q4amd::f16_round(d);
    o->sum = sum;
}

static bool same_q8(const FpQ8& a, const FpQ8& b) { return bits(a.d) == bits(b.d) && a.sum == b.sum && std::memcmp(a.q, b.q, 32) == 0; }

static void test_quant_matches_reference_rule() {
    std::mt19937 rng(4909);
    const float nan = from_bits(0x7FC00000u);
    float y[32] = {};
    FpQ8 got{}, want{};
    fp_q8_quant(y, &got);  // all zero
    CHECK(bits(got.d) == 0u && got.sum == 0);
    for (int it = 0; it < 4000; ++it) {
        for (auto& f : y) f = rand_mag(rng, -30 + (int)(it % 50u), 8);
        if (it % 8 == 1) y[5] = 3e38f;  // one huge value: FP16 d overflows to inf
        if (it % 8 == 2) y[3] = nan;    // NaN: code 0, ignored by amax
        if (it % 8 == 3) std::fill(y, y + 32, nan);  // all NaN
        if (it % 8 == 4) y[0] = INFINITY;            // inf: amax inf, every code 0
        if (it % 8 == 5) {                           // one tiny value: d rounds to FP16 zero
            std::fill(y, y + 32, 0.0f);
            y[9] = -1e-30f;
        }
        fp_q8_quant(y, &got);
        quant_ref(y, &want);
        int s = 0;
        for (int8_t q : got.q) s += q;
        CHECK(same_q8(got, want) && s == got.sum);
        if (it % 8 == 1) CHECK(std::isinf(got.d) && got.q[5] == 127);
        if (it % 8 == 3 || it % 8 == 4) CHECK(got.sum == 0 && (it % 8 == 3 ? got.d == 0.0f : std::isinf(got.d)));
        if (it % 8 == 5) CHECK(got.d == 0.0f && got.q[9] == -127);
    }
    // ties go to even: amax 127 makes inv_d exactly 1
    const float ties[8] = {127.0f, 0.5f, 1.5f, 2.5f, -0.5f, -2.5f, 126.5f, -127.0f};
    for (int j = 0; j < 32; ++j) y[j] = j < 8 ? ties[j] : 0.0f;
    fp_q8_quant(y, &got);
    const int8_t want_q[8] = {127, 0, 2, 2, 0, -2, 126, -127};
    CHECK(std::memcmp(got.q, want_q, 8) == 0 && got.sum == 127 + 0 + 2 + 2 + 0 - 2 + 126 - 127);
    CHECK(bits(got.d) == bits(q4amd::f16_round(127.0f * (1.0f / 127.0f))));
}

static void test_float_row_is_one_ascending_chain() {
    std::mt19937 rng(4910);
    const uint32_t K = 1000, N = 6;
    for (uint32_t t : {GGML_TYPE_F32, GGML_TYPE_BF16}) {
        const size_t es = t == GGML_TYPE_F32 ? 4 : 2;
        std::vector<uint8_t> wb(N * K * es);
        std::vector<float> wf(N * K);
        for (size_t i = 0; i < wf.size(); ++i) {
            const float f = rand_mag(rng, -10, 12);
            if (t == GGML_TYPE_F32) {
                wf[i] = f;
                std::memcpy(&wb[4 * i], &f, 4);
            } else {
                const uint16_t h = q4amd::f32_to_bf16_rn(f);
                wf[i] = q4amd::bf16_to_f32(h);
                std::memcpy(&wb[2 * i], &h, 2);
            }
        }
        const FpW w{wb.data(), t, N, K, (uint32_t)(K * es)};
        std::vector<uint16_t> x(4 * K);  // four token slots
        for (auto& h : x) h = q4amd::f32_to_bf16_rn(rand_mag(rng, -10, 12));
        long bad = 0;
        for (uint32_t r = 0; r < N; ++r)
            for (uint32_t s = 0; s < 4; ++s) {
                float acc = 0.0f;
                for (uint32_t i = 0; i < K; ++i) acc = std::fma(wf[r * K + i], q4amd::bf16_to_f32(x[s * K + i]), acc);
                bad += bits(fp_row_float(w, r, &x[s * K])) != bits(acc);
            }
        CHECK(bad == 0);
    }
    const uint8_t blk[34] = {};
    const uint16_t x0[32] = {};
    CHECK(std::isnan(fp_row_float(FpW{blk, GGML_TYPE_Q8_0, 1, 32, 34}, 0, x0)));
}

struct SinPin { int pos, freq; uint32_t sn, cs; };

static void test_exp_and_sincos_are_close_and_fixed() {
    // exp(-x) for x = i / 1024 over the range that is neither 0 nor clamped, against libm in double: the engine's polynomial reaches 3 ulp (12 of 180,281)
    int64_t worst = 0;
    for (int i = -90848; i <= 89432; ++i) {
        const float x = (float)i / 1024.0f;
        worst = std::max(worst, ulps(fp_exp_neg(x), (float)std::exp(-(double)x)));
    }
    CHECK(worst <= 3);
    static const float kExpIn[32] = {0.0f, 1.0f, -1.0f, 0.5f, -0.5f, 10.0f, -10.0f, 87.0f, -88.5f, 3.140625f, 0.0009765625f, -0.0009765625f, 20.25f,
                                     -40.125f, 80.0f, -80.0f, 0.693359375f, -0.34765625f, 0.0625f, -0.0625f, 5.5f, -5.5f, 30.0f, -30.0f, 60.75f,
                                     -60.75f, 0.125f, 2.0f, -2.0f, 44.0f, -44.0f, 86.5f};
    static const uint32_t kExpBits[32] = {0x3F800000u, 0x3EBC5AB3u, 0x402DF854u, 0x3F1B4598u, 0x3FD3094Cu, 0x383E6BCEu, 0x46AC14EEu, 0x00B33686u,
                                          0x7F4CDCC4u, 0x3D312CF2u, 0x3F7FC008u, 0x3F802004u, 0x30DC9EF1u, 0x5C6CE693u, 0x05BFECBBu, 0x792ABBCDu,
                                          0x3EFFF218u, 0x3FB53728u, 0x3F707D60u, 0x3F88415Bu, 0x3B85EA53u, 0x4374B122u, 0x29D2B706u, 0x551B8238u,
                                          0x13A3DAE4u, 0x6B47FB4Du, 0x3F61EB51u, 0x3E0A9555u, 0x40EC7326u, 0x1FB7BA10u, 0x5F325A0Eu, 0x0113BC74u};
    for (int i = 0; i < 32; ++i) CHECK(bits(fp_exp_neg(kExpIn[i])) == kExpBits[i]);
    CHECK(bits(fp_exp_neg(from_bits(0x7FC01234u))) == 0x7FC01234u && fp_exp_neg(INFINITY) == 0.0f && fp_exp_neg(100.0f) == 0.0f);
    CHECK(fp_exp_neg(-INFINITY) == 3.40282347e38f && fp_exp_neg(-100.0f) == 3.40282347e38f);
    CHECK(fp_sigmoid(0.0f) == 0.5f && bits(fp_silu(2.0f)) == bits(2.0f / (1.0f + fp_exp_neg(2.0f))));

    // sin and cos: against libm on the same quarter-turn remainder (the polynomial), and against libm on the angle itself (the reduction)
    const double fr[4] = {1.0, 0.604296390238132752, 0.0294272717620928173, 1.65481709994318162e-07};
    int64_t su = 0;
    double sa = 0.0;
    for (int p = 0; p < 1048576; p += 4099)
        for (double f : fr) {
            const double ang = (double)p * f;
            float sn = 0.0f, cs = 0.0f;
            fp_sincos(ang, &sn, &cs);
            int q = 0;
            const double a = fp_quarter(ang, &q), s = std::sin(a), c = std::cos(a);
            const float rs = (float)(q == 0 ? s : q == 1 ? c : q == 2 ? -s : -c), rc = (float)(q == 0 ? c : q == 1 ? -s : q == 2 ? -c : s);
            su = std::max(su, std::max(ulps(sn, rs), ulps(cs, rc)));
            sa = std::max(sa, std::max(std::fabs(sn - std::sin(ang)), std::fabs(cs - std::cos(ang))));
        }
    CHECK(su <= 2);
    CHECK(sa <= 0x1p-22);
    static const SinPin kSinPins[32] = {
        {0, 0, 0x00000000u, 0x3F800000u}, {1, 1, 0x3F117475u, 0x3F52A9B6u}, {2, 2, 0x3D70EDD7u, 0x3F7F8E87u}, {3, 3, 0x35054373u, 0x3F800000u},
        {7, 0, 0x3F283046u, 0x3F40FFBDu}, {100, 1, 0xBF2C800Du, 0xBF3D27BAu}, {1000, 2, 0xBF69F94Au, 0xBECFC58Eu}, {2051, 3, 0x39B1F1E6u, 0x3F7FFFFFu},
        {4096, 0, 0xBF183A75u, 0x3F4DD254u}, {12345, 1, 0x3F726B70u, 0xBEA48B50u}, {65535, 2, 0xBED18982u, 0x3F699471u}, {65536, 3, 0x3C31AE60u, 0x3F7FFC25u},
        {100000, 0, 0x3D126D55u, 0xBF7FD61Cu}, {131071, 1, 0xBDD02975u, 0x3F7EAC98u}, {262143, 2, 0xBF7FE74Bu, 0xBCE0EB37u}, {262144, 3, 0x3D31A100u, 0x3F7FC259u},
        {333333, 0, 0xBF0F6BEDu, 0xBF540D6Fu}, {400000, 1, 0xBF74EFD3u, 0xBE94E37Fu}, {524287, 2, 0x3CD0CDA6u, 0xBF7FEAB5u}, {524288, 3, 0x3DB17639u, 0x3F7F0980u},
        {600001, 0, 0x3F3507E3u, 0x3F350204u}, {700000, 1, 0xBF7E0B94u, 0xBDFC9B10u}, {777777, 2, 0xBF79EF12u, 0xBE5D98B0u}, {800000, 3, 0x3E072AC0u, 0x3F7DC28Du},
        {876543, 0, 0x3F505072u, 0x3F14CC92u}, {900000, 1, 0x3EFBD369u, 0x3F5EE4FBu}, {999999, 2, 0x3D657756u, 0xBF7F9914u}, {1000000, 3, 0x3E28AE52u, 0x3F7C80B8u},
        {1048000, 0, 0x3F2ED236u, 0xBF3B0321u}, {1048574, 1, 0x3EA614CEu, 0xBF722852u}, {1048575, 2, 0xBCB091EBu, 0x3F7FF0C6u}, {31415, 3, 0x3BAA58E3u, 0x3F7FFF1Du}};
    for (const SinPin& pin : kSinPins) {
        float sn = 0.0f, cs = 0.0f;
        fp_sincos((double)pin.pos * fr[pin.freq], &sn, &cs);
        CHECK(bits(sn) == pin.sn && bits(cs) == pin.cs);
    }

    CHECK(fp_rint(0.5f) == 0.0f && fp_rint(1.5f) == 2.0f && fp_rint(2.5f) == 2.0f && fp_rint(-2.5f) == -2.0f && fp_rint(126.5f) == 126.0f);
    CHECK(fp_rint(0.49999997f) == 0.0f && fp_rint(8388609.0f) == 8388609.0f && fp_rint(-1e30f) == -1e30f);
    CHECK(bits(fp_rint(-0.3f)) == 0x80000000u && bits(fp_rint(-0.0f)) == 0x80000000u && std::isnan(fp_rint(from_bits(0x7FC00000u))));
    CHECK(fp_inv_sqrt(4.0f) == 0.5f && bits(fp_inv_sqrt(2.0f)) == bits(1.0f / std::sqrt(2.0f)));
}

int main() {
    test_chain_equals_iq3_row_int8();
    test_c8_equals_chain_every_slot();
    test_w16_equals_chain();
    test_c8_and_w16_agree();
    test_partial_tile_does_not_leak();
    test_q8_minus_128_weights();
    test_tree_sum_is_fixed();
    test_tree_finish_equals_whole();
    test_quant_matches_reference_rule();
    test_float_row_is_one_ascending_chain();
    test_exp_and_sincos_are_close_and_fixed();
    if (g_fail) {
        std::printf("test_fp_prod: %d failures\n", g_fail);
        return 1;
    }
    std::printf("test_fp_prod: OK\n");
    return 0;
}
