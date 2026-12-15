// Host test for csrc/amd/arith_host.hpp: conversions, PTX-layout mma emulation, indexer score, exact top-512.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <random>
#include <vector>

#include "amd/arith_host.hpp"
#include "gguf_trunk.hpp"

static int g_fail = 0;
#define CHECK(cond, msg) do { if (!(cond)) { std::fprintf(stderr, "FAIL: %s (%s:%d)\n", msg, __FILE__, __LINE__); ++g_fail; } } while (0)

static uint32_t fbits(float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; }
static float bitsf(uint32_t u) { float f; std::memcpy(&f, &u, 4); return f; }

static void test_conversions(std::mt19937& rng) {
    using namespace q4amd;
    for (uint32_t h = 0; h < 65536; ++h) {
        const bool bnan = (h & 0x7F80u) == 0x7F80u && (h & 0x7Fu);
        const bool hnan = (h & 0x7C00u) == 0x7C00u && (h & 0x3FFu);
        const float bf = bf16_to_f32((uint16_t)h), hf = f16_to_f32((uint16_t)h);
        CHECK(fbits(bf) == h << 16, "bf16_to_f32 bits");
        if (bnan) CHECK(std::isnan(bf16_to_f32(f32_to_bf16_rn(bf))), "bf16 NaN stays NaN");
        else CHECK((uint32_t)f32_to_bf16_rn(bf) == h, "bf16 round trip");
        if (hnan) CHECK(std::isnan(hf) && std::isnan(f16_to_f32(f32_to_f16_rn(hf))), "f16 NaN stays NaN");
        else {
            CHECK(fbits(hf) == fbits(gguf_trunk::f16_to_f32((uint16_t)h)), "f16_to_f32 vs gguf_trunk");
            CHECK((uint32_t)f32_to_f16_rn(hf) == h, "f16 round trip");
        }
        if (g_fail > 20) return;
    }

    const uint32_t edges[] = {0x00000000u, 0x80000000u, 0x7F800000u, 0xFF800000u, 0x00000001u, 0x007FFFFFu,
                              0x80000001u, 0x807FFFFFu, 0x3F808000u, 0x3F818000u, 0x7F7FFFFFu, 0xFF7FFFFFu,
                              0x7FC00000u, 0x7F800001u, 0xFFFFFFFFu};
    for (uint32_t u : edges) CHECK(f32_to_bf16_rn(bitsf(u)) == gguf_trunk::f32_to_bf16(bitsf(u)), "bf16 edge vs gguf_trunk");
    CHECK((uint32_t)f32_to_bf16_rn(bitsf(0x3F808000u)) == 0x3F80u, "bf16 tie down to even");
    CHECK((uint32_t)f32_to_bf16_rn(bitsf(0x3F818000u)) == 0x3F82u, "bf16 tie up to even");
    for (int i = 0; i < 1000000 && g_fail <= 20; ++i) {
        const float f = bitsf(rng());
        CHECK(f32_to_bf16_rn(f) == gguf_trunk::f32_to_bf16(f), "bf16 random vs gguf_trunk");
    }

    // f16 rounding oracle: around each midpoint of adjacent finite f16 values, nearest wins and ties go to even.
    for (uint32_t h = 0; h < 0x7C00u && g_fail <= 20; ++h) {
        const float lo = gguf_trunk::f16_to_f32((uint16_t)h);
        const float hi = h == 0x7BFFu ? 65536.0f : gguf_trunk::f16_to_f32((uint16_t)(h + 1));
        const float mid = (lo + hi) * 0.5f;
        const uint32_t up = h + 1, even = (h & 1u) ? up : h;
        for (uint32_t s : {0u, 0x8000u}) {
            const float sg = s ? -1.0f : 1.0f;
            CHECK((uint32_t)f32_to_f16_rn(sg * mid) == (s | even), "f16 tie to even");
            CHECK((uint32_t)f32_to_f16_rn(sg * std::nextafter(mid, 0.0f)) == (s | h), "f16 below midpoint");
            CHECK((uint32_t)f32_to_f16_rn(sg * std::nextafter(mid, 1e30f)) == (s | up), "f16 above midpoint");
        }
    }
    CHECK((uint32_t)f32_to_f16_rn(bitsf(0x00000001u)) == 0x0000u && (uint32_t)f32_to_f16_rn(bitsf(0x807FFFFFu)) == 0x8000u, "f16 f32 denormal");
    CHECK((uint32_t)f32_to_f16_rn(std::numeric_limits<float>::infinity()) == 0x7C00u, "f16 inf");
    CHECK((uint32_t)f32_to_f16_rn(-std::numeric_limits<float>::infinity()) == 0xFC00u, "f16 -inf");
    CHECK((uint32_t)f32_to_f16_rn(bitsf(0x7F800001u)) == 0x7E00u, "f16 signalling low-payload NaN is quiet");
    CHECK((uint32_t)f32_to_f16_rn(bitsf(0xFF800001u)) == 0xFE00u, "f16 negative signalling NaN keeps sign");
}

// PTX ISA "Matrix Fragments for mma.m16n8k*" tables: lane l, element i -> (row, col); g = groupID, t = threadID_in_group.
using Map = void (*)(int, int, int&, int&);
static void a_k32(int l, int i, int& r, int& c) {
    const int g = l >> 2, t = l & 3;
    r = (i < 4 || (i >= 8 && i < 12)) ? g : g + 8;
    c = i < 8 ? t * 4 + (i & 3) : t * 4 + (i & 3) + 16;
}
static void b_k32(int l, int i, int& r, int& c) {
    const int g = l >> 2, t = l & 3;
    r = i < 4 ? t * 4 + (i & 3) : t * 4 + (i & 3) + 16;
    c = g;
}
static void a_k16s8(int l, int i, int& r, int& c) {
    const int g = l >> 2, t = l & 3;
    r = i < 4 ? g : g + 8;
    c = t * 4 + (i & 3);
}
static void b_k16s8(int l, int i, int& r, int& c) {
    const int g = l >> 2, t = l & 3;
    r = t * 4 + i;
    c = g;
}
static void a_k16f(int l, int i, int& r, int& c) {
    const int g = l >> 2, t = l & 3;
    r = (i < 2 || (i >= 4 && i < 6)) ? g : g + 8;
    c = i < 4 ? t * 2 + (i & 1) : t * 2 + (i & 1) + 8;
}
static void b_k16f(int l, int i, int& r, int& c) {
    const int g = l >> 2, t = l & 3;
    r = i < 2 ? t * 2 + (i & 1) : t * 2 + (i & 1) + 8;
    c = g;
}
static void cd_map(int l, int i, int& r, int& c) {
    const int g = l >> 2, t = l & 3;
    r = i < 2 ? g : g + 8;
    c = t * 2 + (i & 1);
}

// Element bit patterns: A[16][K], B[K][8], C[16][8].
struct Tile { uint32_t a[16][32]; uint32_t b[32][8]; uint32_t c[16][8]; };

template <class L>
static void pack(const Tile& t, L* lanes, Map ma, Map mb, int bits) {
    const int per = 32 / bits, na = (int)sizeof(lanes[0].a) / 4 * per, nb = (int)sizeof(lanes[0].b) / 4 * per;
    std::memset(lanes, 0, 32 * sizeof(L));
    for (int l = 0; l < 32; ++l) {
        int r = 0, c = 0;
        for (int i = 0; i < na; ++i) { ma(l, i, r, c); lanes[l].a[i / per] |= t.a[r][c] << (bits * (i % per)); }
        for (int i = 0; i < nb; ++i) { mb(l, i, r, c); lanes[l].b[i / per] |= t.b[r][c] << (bits * (i % per)); }
        for (int i = 0; i < 4; ++i) { cd_map(l, i, r, c); std::memcpy(&lanes[l].d[i], &t.c[r][c], 4); }
    }
}

template <class L>
static void unpack_d(const L* lanes, uint32_t d[16][8]) {
    for (int l = 0; l < 32; ++l)
        for (int i = 0; i < 4; ++i) { int r = 0, c = 0; cd_map(l, i, r, c); std::memcpy(&d[r][c], &lanes[l].d[i], 4); }
}

template <class L>
static int nonzero_words(const L* lanes) {
    uint32_t w[sizeof(L) * 8];
    std::memcpy(w, lanes, sizeof(w));
    int n = 0;
    for (uint32_t x : w) n += x != 0u;
    return n;
}

static void test_mma_hand() {
    using namespace q4amd;
    Tile t{};
    t.a[11][21] = 7; t.b[21][5] = 3;
    MmaK32Lane k32[32];
    pack(t, k32, a_k32, b_k32, 8);
    CHECK(k32[13].a[3] == 0x00000700u && k32[21].b[1] == 0x00000300u && nonzero_words(k32) == 2, "k32 pack lane map");
    mma_m16n8k32_s8_emul(k32);
    CHECK(k32[14].d[3] == 21 && nonzero_words(k32) == 3, "k32 emul lane map");

    t = Tile{};
    t.a[11][13] = 7; t.b[13][5] = 3;
    MmaK16Lane k16[32];
    pack(t, k16, a_k16s8, b_k16s8, 8);
    CHECK(k16[15].a[1] == 0x00000700u && k16[23].b[0] == 0x00000300u && nonzero_words(k16) == 2, "k16 s8 pack lane map");
    mma_m16n8k16_s8_emul(k16);
    CHECK(k16[14].d[3] == 21 && nonzero_words(k16) == 3, "k16 s8 emul lane map");

    t = Tile{};
    t.a[11][13] = 0x4000u; t.b[13][5] = 0x4200u;
    MmaK16F16Lane f16[32];
    pack(t, f16, a_k16f, b_k16f, 16);
    CHECK(f16[14].a[3] == 0x40000000u && f16[22].b[1] == 0x42000000u && nonzero_words(f16) == 2, "f16 pack lane map");
    mma_m16n8k16_f16_emul(f16);
    CHECK(f16[14].d[3] == 6.0f && nonzero_words(f16) == 3, "f16 emul lane map");

    t = Tile{};
    t.a[11][13] = 0x4000u; t.b[13][5] = 0x4040u;
    MmaK16Bf16Lane b16[32];
    pack(t, b16, a_k16f, b_k16f, 16);
    CHECK(b16[14].a[3] == 0x40000000u && b16[22].b[1] == 0x40400000u && nonzero_words(b16) == 2, "bf16 pack lane map");
    mma_m16n8k16_bf16_emul(b16);
    CHECK(b16[14].d[3] == 6.0f && nonzero_words(b16) == 3, "bf16 emul lane map");
}

// Device path: each lane fetches the other lanes' fragment registers (shuffles on device); must equal the emul bit for bit.
template <int KW, bool BF, class L>
static bool lane_path_ok(const L* in, const L* out) {
    for (int l = 0; l < 32; ++l) {
        L x = in[l];
        q4amd::mma_lane_<KW, BF>(l, x.d, [&](int r, int s) { return in[s].a[r]; }, [&](int r, int s) { return in[s].b[r]; });
        if (std::memcmp(x.d, out[l].d, sizeof x.d) != 0) return false;
    }
    return true;
}

template <int K, class L>
static void run_s8(std::mt19937& rng, Map ma, Map mb, void (*emul)(L*), const char* msg) {
    for (int it = 0; it < 1000; ++it) {
        Tile t{};
        for (int r = 0; r < 16; ++r) for (int k = 0; k < K; ++k) t.a[r][k] = rng() & 0xFFu;
        for (int k = 0; k < K; ++k) for (int c = 0; c < 8; ++c) t.b[k][c] = rng() & 0xFFu;
        for (int r = 0; r < 16; ++r) for (int c = 0; c < 8; ++c) t.c[r][c] = rng();
        L lanes[32], in[32];
        pack(t, lanes, ma, mb, 8);
        std::copy(lanes, lanes + 32, in);
        emul(lanes);
        if (!lane_path_ok<K / 4, false>(in, lanes)) { CHECK(false, "mma s8 lane path"); return; }
        uint32_t d[16][8] = {};
        unpack_d(lanes, d);
        bool ok = true;
        for (int r = 0; r < 16; ++r)
            for (int c = 0; c < 8; ++c) {
                int64_t ref = (int32_t)t.c[r][c];
                for (int k = 0; k < K; ++k) ref += (int64_t)(int8_t)t.a[r][k] * (int8_t)t.b[k][c];
                ok = ok && d[r][c] == (uint32_t)ref;
            }
        CHECK(ok, msg);
        if (!ok) return;
    }
}

static uint32_t rand_half(std::mt19937& rng, bool bf) {
    if (bf) return (rng() & 0x807Fu) | ((107u + rng() % 41u) << 7);
    for (;;) { const uint32_t h = rng() & 0xFFFFu; if ((h & 0x7C00u) != 0x7C00u) return h; }
}

static float ref_cvt(uint32_t h, bool bf) { return bf ? bitsf(h << 16) : gguf_trunk::f16_to_f32((uint16_t)h); }

template <bool BF, class L>
static void run_f(std::mt19937& rng, void (*emul)(L*), const char* msg) {
    const bool bf = BF;
    std::uniform_real_distribution<float> cd(-1000.0f, 1000.0f);
    for (int it = 0; it < 1000; ++it) {
        Tile t{};
        for (int r = 0; r < 16; ++r) for (int k = 0; k < 16; ++k) t.a[r][k] = rand_half(rng, bf);
        for (int k = 0; k < 16; ++k) for (int c = 0; c < 8; ++c) t.b[k][c] = rand_half(rng, bf);
        for (int r = 0; r < 16; ++r) for (int c = 0; c < 8; ++c) t.c[r][c] = fbits(cd(rng));
        L lanes[32], in[32];
        pack(t, lanes, a_k16f, b_k16f, 16);
        std::copy(lanes, lanes + 32, in);
        emul(lanes);
        if (!lane_path_ok<8, BF>(in, lanes)) { CHECK(false, "mma f16/bf16 lane path"); return; }
        uint32_t d[16][8] = {};
        unpack_d(lanes, d);
        bool ok = true;
        for (int r = 0; r < 16; ++r)
            for (int c = 0; c < 8; ++c) {
                float acc = bitsf(t.c[r][c]);
                for (int k = 0; k < 16; ++k) { volatile float p = ref_cvt(t.a[r][k], bf) * ref_cvt(t.b[k][c], bf); acc = acc + p; }
                ok = ok && d[r][c] == fbits(acc);
            }
        CHECK(ok, msg);
        if (!ok) return;
    }
}

static void test_mma_random(std::mt19937& rng) {
    run_s8<32, q4amd::MmaK32Lane>(rng, a_k32, b_k32, q4amd::mma_m16n8k32_s8_emul, "mma k32 s8 random");
    run_s8<16, q4amd::MmaK16Lane>(rng, a_k16s8, b_k16s8, q4amd::mma_m16n8k16_s8_emul, "mma k16 s8 random");
    run_f<false, q4amd::MmaK16F16Lane>(rng, q4amd::mma_m16n8k16_f16_emul, "mma k16 f16 random");
    run_f<true, q4amd::MmaK16Bf16Lane>(rng, q4amd::mma_m16n8k16_bf16_emul, "mma k16 bf16 random");
}

static int64_t ref_dot(const int8_t* x, const int8_t* y) {
    int64_t s = 0;
    for (int i = 0; i < 128; ++i) s += (int64_t)x[i] * y[i];
    return s;
}

static float ref_score(const int8_t* key, float ks, const int8_t* q, const float* qs) {
    float h[4];
    for (int j = 0; j < 4; ++j) { const float p = (float)ref_dot(key, q + 128 * j) * qs[j] * ks; h[j] = p > 0.0f ? p : 0.0f; }
    return (h[0] + h[1]) + (h[2] + h[3]);
}

static void test_idx(std::mt19937& rng) {
    using namespace q4amd;
    std::uniform_real_distribution<float> sd(1e-4f, 1e-1f);
    int8_t key[128], q[4 * 128];
    for (int it = 0; it < 10000 && g_fail <= 20; ++it) {
        for (int8_t& v : key) v = (int8_t)(rng() & 0xFFu);
        for (int8_t& v : q) v = (int8_t)(rng() & 0xFFu);
        const float ks = sd(rng), qs[4] = {sd(rng), sd(rng), sd(rng), sd(rng)};
        CHECK(idx_dot(key, q) == ref_dot(key, q), "idx_dot random");
        CHECK(fbits(idx_score(key, ks, q, qs)) == fbits(ref_score(key, ks, q, qs)), "idx_score random");
    }
    for (int8_t& v : key) v = -128;
    for (int8_t& v : q) v = -128;
    CHECK(idx_dot(key, q) == 128 * 16384, "idx_dot all -128");

    for (int i = 0; i < 128; ++i) { key[i] = (int8_t)(i % 7 + 1); q[i] = 1; q[128 + i] = (int8_t)-key[i]; q[256 + i] = 2; q[384 + i] = 3; }
    const float qs[4] = {0.5f, 0.25f, 0.125f, 0.0625f};
    const float h0 = (float)idx_dot(key, q) * 0.5f * 0.01f, h2 = (float)idx_dot(key, q + 256) * 0.125f * 0.01f;
    const float h3 = (float)idx_dot(key, q + 384) * 0.0625f * 0.01f;
    CHECK(idx_dot(key, q + 128) < 0 && fbits(idx_score(key, 0.01f, q, qs)) == fbits((h0 + 0.0f) + (h2 + h3)), "idx_score negative head adds 0");
}

static std::vector<uint32_t> topk_ref(const std::vector<float>& s) {
    std::vector<uint32_t> idx(s.size());
    for (size_t i = 0; i < s.size(); ++i) idx[i] = (uint32_t)i;
    std::stable_sort(idx.begin(), idx.end(), [&s](uint32_t x, uint32_t y) {
        if (std::isnan(s[x])) return false;
        if (std::isnan(s[y])) return true;
        return -s[x] < -s[y];
    });
    if (idx.size() > 512) idx.resize(512);
    std::sort(idx.begin(), idx.end());
    idx.resize(512, 0xFFFFFFFFu);
    return idx;
}

static std::vector<uint32_t> topk(const std::vector<float>& s) {
    std::vector<uint32_t> out(512, 0x12345678u);
    q4amd::topk512_exact(s.data(), (uint32_t)s.size(), out.data());
    return out;
}

static void test_topk(std::mt19937& rng) {
    std::uniform_real_distribution<float> ud(-1.0f, 1.0f);
    std::vector<float> s(65536);
    for (float& v : s) v = ud(rng);
    CHECK(topk(s) == topk_ref(s), "topk n=65536 random");

    s.assign(131072, 0.0f);
    for (float& v : s) v = (float)(rng() % 2000u) * 0.25f - 250.0f;
    CHECK(topk(s) == topk_ref(s), "topk n=131072 random with ties");

    s.assign(4096, 1.5f);
    std::vector<uint32_t> want(512);
    for (uint32_t i = 0; i < 512; ++i) want[i] = i;
    CHECK(topk(s) == want, "topk all equal");

    s.assign(100, 0.0f);
    for (float& v : s) v = ud(rng);
    for (uint32_t i = 0; i < 512; ++i) want[i] = i < 100 ? i : 0xFFFFFFFFu;
    CHECK(topk(s) == want, "topk n=100");

    s.clear();
    for (uint32_t i = 0; i < 512; ++i) want[i] = 0xFFFFFFFFu;
    CHECK(topk(s) == want, "topk n=0");

    s.assign(512, 0.0f);
    for (float& v : s) v = ud(rng);
    for (uint32_t i = 0; i < 512; ++i) want[i] = i;
    CHECK(topk(s) == want, "topk n=512 keeps all");

    s.assign(1000, 0.0f);
    for (float& v : s) v = rng() % 10u < 7u ? std::numeric_limits<float>::quiet_NaN() : ud(rng);
    const std::vector<uint32_t> got = topk(s);
    size_t finite = 0;
    for (uint32_t i : got) finite += !std::isnan(s[i]);
    CHECK(got == topk_ref(s) && finite == (size_t)std::count_if(s.begin(), s.end(), [](float v) { return !std::isnan(v); }), "topk NaN ranks last");
}

static void test_q4_dot(std::mt19937& rng) {
    const int k = 4096;
    std::vector<uint8_t> q(k);
    std::vector<int8_t> x(k);
    for (int it = 0; it < 100000; ++it) {
        for (int i = 0; i < k; ++i) { q[i] = (uint8_t)(rng() & 15u); x[i] = (int8_t)(rng() & 255u); }
        if (q4amd::q4_dot_nib(q.data(), x.data(), k) != q4amd::q4_dot_ref(q.data(), x.data(), k)) { CHECK(false, "q4_dot_nib random"); return; }
    }
    for (int qv : {0, 15})
        for (int xv : {-128, 127}) {
            std::fill(q.begin(), q.end(), (uint8_t)qv);
            std::fill(x.begin(), x.end(), (int8_t)xv);
            CHECK(q4amd::q4_dot_nib(q.data(), x.data(), k) == q4amd::q4_dot_ref(q.data(), x.data(), k), "q4_dot_nib extremes");
        }
}

static void check_carry(const std::vector<float>& s, float t0, float s512, bool have512, const char* what) {
    std::vector<uint32_t> out(512, 0x12345678u);
    bool second = false;
    const float r = q4amd::topk512_carry(s.data(), (uint32_t)s.size(), t0, out.data(), &second);
    CHECK(out == topk(s), what);
    if (!have512) { CHECK(r == -std::numeric_limits<float>::infinity() && second, "carry n<512"); return; }
    CHECK(fbits(r) == fbits(s512), "carry returns 512th");
    CHECK(second == !(t0 <= s512), "carry second_pass");
}

static void test_carry(std::mt19937& rng) {
    const float inf = std::numeric_limits<float>::infinity(), nan = std::numeric_limits<float>::quiet_NaN();
    std::uniform_real_distribution<float> ud(-1.0f, 1.0f);
    std::vector<float> s(65536);
    for (float& v : s) v = ud(rng);
    std::vector<float> d(s);
    std::stable_sort(d.begin(), d.end(), std::greater<float>());
    for (float t0 : {-inf, d[32768], d[511], std::nextafter(d[511], inf), inf, nan}) check_carry(s, t0, d[511], true, "carry random");
    s.assign(4096, 1.5f);
    for (float t0 : {-inf, 1.5f, std::nextafter(1.5f, inf), inf, nan}) check_carry(s, t0, 1.5f, true, "carry all equal");
    s.assign(100, 0.0f);
    for (float& v : s) v = ud(rng);
    for (float t0 : {-inf, 0.0f, inf, nan}) check_carry(s, t0, 0.0f, false, "carry n=100");
}

int main() {
    std::mt19937 rng(20261214);
    test_conversions(rng);
    test_mma_hand();
    test_mma_random(rng);
    test_idx(rng);
    test_topk(rng);
    test_q4_dot(rng);
    test_carry(rng);
    if (g_fail) { std::fprintf(stderr, "%d failures\n", g_fail); return 1; }
    std::printf("arith_host OK\n");
    return 0;
}
