// Host test for csrc/amd/probe_host.hpp: iu4ord's decoding on simulated IU4 WMMAs, and hwid's layout report.
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <random>
#include <utility>
#include <vector>

#include "amd/probe_host.hpp"

static int g_fail = 0;
#define CHECK(cond, msg) do { if (!(cond)) { std::fprintf(stderr, "FAIL: %s (%s:%d)\n", msg, __FILE__, __LINE__); ++g_fail; } } while (0)

// Simulated IU4 WMMA: A lane r feeds row ra[r], its nibble p at K ka[r][p]; B lane c feeds column cb[c], its nibble q at K kb[c][q].
struct Hw {
    int ra[16], cb[16], ka[16][16], kb[16][16];
    bool d_transposed;  // D's lane l, element i holds row l % 16, column 2i + l / 16
};

static Hw same_position() {
    Hw h{};
    for (int l = 0; l < 16; ++l) {
        h.ra[l] = h.cb[l] = l;
        for (int p = 0; p < 16; ++p) h.ka[l][p] = h.kb[l][p] = p;
    }
    return h;
}

static int nib(uint64_t w, int i) { return (int)(w >> 4 * i & 15); }

// The tiles as k_amd_iu4_probe stores them: tile t, lane l, element i at (t * 32 + l) * 8 + i.
static std::vector<int32_t> run(const Hw& h) {
    std::vector<int32_t> d((size_t)q4amd::IU4_TILES * 256);
    for (int t = 0; t < q4amd::IU4_TILES; ++t) {
        long long A[16][16] = {}, B[16][16] = {};
        for (int l = 0; l < 16; ++l)
            for (int p = 0; p < 16; ++p) {
                A[h.ra[l]][h.ka[l][p]] += nib(q4amd::iu4_probe_a(t, l), p);
                B[h.kb[l][p]][h.cb[l]] += nib(q4amd::iu4_probe_b(t, l), p);
            }
        for (int l = 0; l < 32; ++l)
            for (int i = 0; i < 8; ++i) {
                int m = 2 * i + l / 16, n = l % 16;
                if (h.d_transposed) std::swap(m, n);
                long long s = 0;
                for (int k = 0; k < 16; ++k) s += A[m][k] * B[k][n];
                d[((size_t)t * 32 + l) * 8 + i] = (int32_t)s;
            }
    }
    return d;
}

static bool pairs_are(const q4amd::Iu4Pairing& r, int shift, int x) {
    for (int p = 0; p < 16; ++p)
        if (r.pair_of[p] != (((p + shift) & 15) ^ x)) return false;
    return true;
}

static void test_operands() {
    using q4amd::iu4_probe_a;
    using q4amd::iu4_probe_b;
    for (int t = 0; t < 32; ++t)
        for (int l = 0; l < 16; ++l)
            for (int q = 0; q < 16; ++q) {
                CHECK(nib(iu4_probe_a(t, l), q) == (q == t / 2 ? 1 : 0), "pairing tile A: 1 in nibble p only, every lane");
                CHECK(nib(iu4_probe_b(t, l), q) == (t % 2 ? 15 - q : q), "pairing tile B: q or 15 - q in nibble q, every lane");
            }
    for (int l = 0; l < 16; ++l)
        for (int q = 0; q < 16; ++q) {
            CHECK(nib(iu4_probe_a(32, l), q) == (q ? 0 : l), "row tile A: the lane in nibble 0");
            CHECK(nib(iu4_probe_b(32, l), q) == 1, "row tile B: 1 in every nibble");
            CHECK(nib(iu4_probe_a(33, l), q) == (q ? 0 : 1), "column tile A: 1 in nibble 0");
            CHECK(nib(iu4_probe_b(33, l), q) == l, "column tile B: the lane in every nibble");
        }
}

static void test_iu4() {
    using q4amd::iu4_pairing;
    const std::vector<int32_t> base = run(same_position());
    {
        const q4amd::Iu4Pairing r = iu4_pairing(base.data());
        CHECK(pairs_are(r, 0, 0) && r.pairs_same_position && r.is_permutation && r.cells_uniform && r.lanes_as_assumed, "same position");
    }
    {  // B's nibble q sits at K q ^ 1: A's nibble p meets B's nibble p ^ 1
        Hw h = same_position();
        for (int l = 0; l < 16; ++l)
            for (int q = 0; q < 16; ++q) h.kb[l][q] = q ^ 1;
        const q4amd::Iu4Pairing r = iu4_pairing(run(h).data());
        CHECK(pairs_are(r, 0, 1) && !r.pairs_same_position && r.is_permutation && r.cells_uniform && r.lanes_as_assumed,
              "B nibbles swapped in each byte");
    }
    {  // B's nibble q sits at K q + 3: A's nibble p meets B's nibble p - 3
        Hw h = same_position();
        for (int l = 0; l < 16; ++l)
            for (int q = 0; q < 16; ++q) h.kb[l][q] = (q + 3) & 15;
        const q4amd::Iu4Pairing r = iu4_pairing(run(h).data());
        CHECK(pairs_are(r, 13, 0) && !r.pairs_same_position && r.is_permutation && r.cells_uniform, "B nibbles rotated");
    }
    {  // A's nibbles 0 and 1 both sit at K 0: single products, but B's nibble 0 is met twice
        Hw h = same_position();
        for (int l = 0; l < 16; ++l) h.ka[l][1] = 0;
        const q4amd::Iu4Pairing r = iu4_pairing(run(h).data());
        CHECK(r.pair_of[0] == 0 && r.pair_of[1] == 0 && !r.is_permutation && r.cells_uniform, "two A nibbles meet one B nibble");
    }
    {  // one K order shared by A and B leaves every cell as it is, so nothing can see it and no product depends on it
        Hw h = same_position(), g = same_position();
        for (int l = 0; l < 16; ++l)
            for (int q = 0; q < 16; ++q) {
                h.ka[l][q] = h.kb[l][q] = 15 - q;
                g.ka[l][q] = g.kb[l][q] = q ^ 1;
            }
        CHECK(run(h) == base && run(g) == base, "shared K order is invisible");
    }
    {  // one lane permutation shared by A's rows and B's columns
        Hw h = same_position();
        for (int l = 0; l < 16; ++l) h.ra[l] = h.cb[l] = (l + 1) & 15;
        const q4amd::Iu4Pairing r = iu4_pairing(run(h).data());
        CHECK(pairs_are(r, 0, 0) && r.cells_uniform && !r.lanes_as_assumed, "shared lane permutation");
    }
    {  // A's rows alone, B's columns alone, and D transposed
        Hw a = same_position(), b = same_position(), t = same_position();
        for (int l = 0; l < 16; ++l) {
            a.ra[l] = l ^ 1;
            b.cb[l] = 15 - l;
        }
        t.d_transposed = true;
        CHECK(!iu4_pairing(run(a).data()).lanes_as_assumed, "A lane permutation");
        CHECK(!iu4_pairing(run(b).data()).lanes_as_assumed, "B lane permutation");
        CHECK(!iu4_pairing(run(t).data()).lanes_as_assumed, "D transposed");
        CHECK(pairs_are(iu4_pairing(run(t).data()), 0, 0), "D transposed keeps the pairing");
    }
    {  // pairing that depends on the lane: B lanes 8 to 15 swap nibbles in each byte
        Hw h = same_position();
        for (int l = 8; l < 16; ++l)
            for (int q = 0; q < 16; ++q) h.kb[l][q] = q ^ 1;
        CHECK(!iu4_pairing(run(h).data()).cells_uniform, "lane-dependent pairing");
    }
    {  // B's nibbles 2j and 2j + 1 both at K 2j: even A nibbles meet two, odd ones none
        Hw h = same_position();
        for (int l = 0; l < 16; ++l)
            for (int q = 0; q < 16; ++q) h.kb[l][q] = q & ~1;
        const q4amd::Iu4Pairing r = iu4_pairing(run(h).data());
        bool none = true;
        for (int p = 0; p < 16; ++p) none = none && r.pair_of[p] == -1;
        CHECK(none && !r.is_permutation && !r.pairs_same_position && r.cells_uniform, "no single partner");
    }
    {  // one cell off, and nothing stored
        std::vector<int32_t> d = base;
        d[5 * 256 + 77] += 1;
        CHECK(!iu4_pairing(d.data()).cells_uniform && pairs_are(iu4_pairing(d.data()), 0, 0), "one cell off");
        const std::vector<int32_t> blank(base.size(), -1);
        const q4amd::Iu4Pairing r = iu4_pairing(blank.data());
        bool none = true;
        for (int p = 0; p < 16; ++p) none = none && r.pair_of[p] == -1;
        CHECK(none && !r.is_permutation && !r.lanes_as_assumed, "nothing stored");
    }
}

// A made-up layout: wave [4:0], simd [9:8], wgp [12:10], sa [16], se [19:18], and bit 30 always set.
static uint32_t hwv(uint32_t wave, uint32_t simd, uint32_t wgp, uint32_t sa, uint32_t se) {
    return wave | simd << 8 | wgp << 10 | sa << 16 | se << 18 | 1u << 30;
}

static void test_hwid() {
    using q4amd::hwid_layout;
    constexpr size_t L = 1000, N = 192;  // 4 se x 2 sa x 6 wgp x 4 simd
    std::mt19937 rng(7);
    std::vector<uint32_t> v, u;
    for (size_t l = 0; l < L; ++l)
        for (uint32_t j = 0; j < N; ++j) {
            const uint32_t se = j / 48, wave = rng() % 32;
            v.push_back(hwv(wave, j % 4, j / 4 % 6, j / 24 % 2, se));
            u.push_back(hwv(wave, j % 4, j / 4 % 6, j / 24 % 2, l >= L - 100 && se == 3 ? 0 : se));
        }
    const q4amd::HwidLayout h = hwid_layout(v, N, 100);
    const uint32_t vary = 31u | 31u << 8 | 1u << 16 | 3u << 18;
    CHECK(h.field_and == 1u << 30 && h.field_or == (vary | 1u << 30) && h.varying_mask == vary, "or, and, varying");
    CHECK(h.distinct_values == 32 * 192, "distinct values");
    CHECK(h.runs.size() == 4, "four runs");
    if (h.runs.size() == 4) {
        const int want[4][3] = {{0, 5, 32}, {8, 5, 24}, {16, 1, 2}, {18, 2, 4}};  // simd and wgp are adjacent, so one run
        for (int i = 0; i < 4; ++i)
            CHECK(h.runs[i].lo == want[i][0] && h.runs[i].width == want[i][1] && h.runs[i].distinct == want[i][2], "run");
    }
    CHECK(h.stable, "the lowest run (wave) is masked out, the placements repeat");
    CHECK(!hwid_layout(u, N, 100).stable, "one shader engine missing from the last 100 launches");

    const q4amd::HwidLayout z = hwid_layout(std::vector<uint32_t>(L * N, 0u), N, 100);
    CHECK(z.field_or == 0 && z.field_and == 0 && z.varying_mask == 0 && z.runs.empty() && z.distinct_values == 1 && z.stable, "all zero");

    const q4amd::HwidLayout f = hwid_layout({0u, ~0u}, 1, 100);
    CHECK(f.varying_mask == ~0u && f.runs.size() == 1 && f.runs[0].lo == 0 && f.runs[0].width == 32 && f.runs[0].distinct == 2 && f.stable,
          "a run of all 32 bits");

    const q4amd::HwidLayout e = hwid_layout({}, 0, 100);
    CHECK(e.field_or == 0 && e.field_and == 0 && e.distinct_values == 0 && e.runs.empty() && e.stable, "no values");
}

int main() {
    test_operands();
    test_iu4();
    test_hwid();
    if (g_fail) {
        std::fprintf(stderr, "%d failures\n", g_fail);
        return 1;
    }
    std::printf("probe_host: OK\n");
    return 0;
}
