// Host test for csrc/amd/fast/fp_program.hpp (Task 58): the forward program's stages, counts, grids, query tiles and deps.
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <initializer_list>
#include <iterator>
#include <set>
#include <stdexcept>
#include <utility>
#include <vector>

#include "amd/fast/fp_program.hpp"

using namespace q4amd::fp;

static int g_fail = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL line %d: %s\n", __LINE__, #c); g_fail++; } } while (0)

static const FpDims DIMS{128, 2048, 262144};
constexpr uint32_t SLICES = 96;  // a QSA_SCORE slice count, as FastPath's occ_grid gives it
constexpr uint32_t NO_TAP = 0xFFFFFFFFu;
using Tiles = std::vector<std::pair<uint32_t, uint32_t>>;

// T nodes from pos0 with these parents (a chain when none are given; chain = 1 past FP_MAX_T), depth and sparse filled as FastPath does.
static FpStep step(int T, int pos0, bool writes_state, std::initializer_list<int> parents = {}) {
    FpStep s{};
    s.T = T;
    s.pos0 = pos0;
    s.writes_state = writes_state;
    s.chain = T > FP_MAX_T;
    if (!s.chain) {
        for (int i = 0; i < T; ++i) s.parent[i] = (int8_t)(i - 1);
        int i = 0;
        for (int p : parents) s.parent[i++] = (int8_t)p;
        fp_step_fill(s);
    }
    s.sparse = fp_step_sparse(s);
    return s;
}

static std::vector<FpStage> build(const FpStep& s, bool head = true, bool cvec = false, uint32_t slices = SLICES, const FpDims& d = DIMS) {
    std::vector<FpStage> p(2048);
    p.resize((size_t)fp_build_forward(s, d, head, cvec, slices, p.data(), (int)p.size()));
    return p;
}

template <class F> static bool throws(F&& f) {
    try {
        f();
    } catch (const std::invalid_argument&) {
        return true;
    }
    return false;
}

static int count_kind(const std::vector<FpStage>& p, uint32_t kind) {
    return (int)std::count_if(p.begin(), p.end(), [&](const FpStage& x) { return x.kind == kind; });
}

// Index of the nth stage of a kind in a layer, or -1.
static int index_of(const std::vector<FpStage>& p, uint32_t kind, int layer, int nth = 0) {
    for (size_t i = 0; i < p.size(); ++i)
        if (p[i].kind == kind && p[i].layer == layer && nth-- == 0) return (int)i;
    return -1;
}

static std::vector<int> deps(const FpStage& s) {
    std::vector<int> d;
    for (uint16_t x : s.dep)
        if (x != FP_NO_DEP) d.push_back(x);
    return d;
}

static Tiles tiles(const std::vector<FpStage>& p, uint32_t kind, int layer) {
    Tiles t;
    for (const FpStage& x : p)
        if (x.kind == kind && x.layer == layer) t.push_back({x.arg[0], x.arg[1]});
    return t;
}

// The kinds of a layer in program order, EMBED and PLE left out.
static std::vector<uint32_t> layer_kinds(const std::vector<FpStage>& p, int layer) {
    std::vector<uint32_t> k;
    for (const FpStage& x : p)
        if (x.layer == layer && x.kind != EMBED && x.kind != PLE_KV && x.kind != PLE_GATE && x.kind != PLE_CONV) k.push_back(x.kind);
    return k;
}

// Breaks of the dep shape: a dep forward or to itself, a used dep after FP_NO_DEP, a repeated dep, stage 0 waited on by
// anything but layer 0's first HC_DOWN, or a stage with no dep other than EMBED and PLE_KV.
static int shape_violations(const std::vector<FpStage>& p) {
    int bad = 0;
    for (size_t i = 0; i < p.size(); ++i) {
        const FpStage& s = p[i];
        bool gap = false;
        for (uint16_t d : s.dep) {
            if (d == FP_NO_DEP) { gap = true; continue; }
            bad += gap || (size_t)d >= i;
            bad += d == 0 && !(s.kind == HC_DOWN && s.layer == 0 && s.arg[2] == 0);
        }
        const std::vector<int> d = deps(s);
        bad += std::set<int>(d.begin(), d.end()).size() != d.size();
        bad += d.empty() != (s.kind == EMBED || s.kind == PLE_KV);
    }
    return bad;
}

// Breaks of "every read sees its writer in any dep-respecting order", on a model of scratch by buffer: the writers of a buffer
// run in program order, a read runs after the last writer before it, and every later writer runs after the read.
static int scratch_violations(const std::vector<FpStage>& p, const FpStep& s) {
    const int n = (int)p.size();
    std::vector<std::vector<char>> after(n, std::vector<char>(n, 0));  // after[i][j]: stage i runs after stage j in every order
    for (int i = 0; i < n; ++i)
        for (uint16_t d : p[i].dep) {
            if (d == FP_NO_DEP || d >= i) continue;
            after[i][d] = 1;
            for (int j = 0; j < d; ++j) after[i][j] |= after[d][j];
        }
    std::vector<FpUse> u;
    for (const FpStage& x : p) u.push_back(fp_stage_use(x, s));
    int bad = 0;
    for (uint32_t b = 0; b < FB_COUNT; ++b) {
        std::vector<int> w;
        for (int i = 0; i < n; ++i)
            if (u[i].wr[b]) w.push_back(i);
        for (size_t k = 1; k < w.size(); ++k) bad += !after[w[k]][w[k - 1]];
        for (int i = 0; i < n; ++i) {
            if (!u[i].rd[b]) continue;
            int e = -1;
            for (int x : w)
                if (x < i) e = x;
            if (e >= 0) bad += !after[i][e];
            for (int x : w)
                if (x > i) bad += !after[x][i];
        }
    }
    return bad;
}

static void test_layer_pattern() {
    for (const FpStep& s : {step(1, 3000, true), step(8, 100, false), step(40, 3000, true)}) {
        const std::vector<FpStage> p = build(s);
        int prev_layer = 0;
        std::vector<std::pair<int, uint32_t>> taps;
        for (const FpStage& x : p) {
            const bool qsa = x.layer % 4 == 3;
            CHECK(x.layer >= prev_layer && x.layer <= q4iq::NUM_LAYERS);
            prev_layer = x.layer;
            switch (x.kind) {
                case QSA_IN: case QSA_SCORE: case QSA_PICK: case QSA_ATT: case QSA_MERGE: CHECK(qsa && x.layer < 40); break;
                case GDN_IN: CHECK(!qsa && x.arg[2] == (s.writes_state ? 0u : 1u)); break;
                case GDN_CORE: CHECK(!qsa); break;
                case BLOCK_OUT: CHECK(x.arg[2] == (qsa ? 1u : 0u)); break;
                case PLE_KV: case PLE_GATE: case PLE_CONV: CHECK(x.layer == 1); break;
                case MOE_GATE: CHECK(x.arg[2] == (uint32_t)(s.T + 7) / 8); break;
                case MOE_GU: CHECK(x.arg[2] == (s.T * 8 <= 256 ? 0u : 1u)); break;
                case HC_UP: if (x.arg[3] != NO_TAP) { CHECK(x.arg[2] == 0); taps.push_back({x.layer, x.arg[3]}); } break;
                default: break;
            }
        }
        CHECK((taps == std::vector<std::pair<int, uint32_t>>{{20, 0}, {24, 1}, {28, 2}, {32, 3}, {36, 4}}));

        const int ple = index_of(p, PLE_KV, 1);
        CHECK(ple > 0 && p[ple - 1].kind == MOE_OUT && p[ple - 1].layer == 0);
        CHECK(p[ple + 1].kind == PLE_GATE && p[ple + 2].kind == PLE_CONV && p[ple + 3].kind == HC_DOWN && p[ple + 3].layer == 1);
        CHECK(count_kind(p, PLE_KV) == 1 && count_kind(p, PLE_GATE) == 1 && count_kind(p, PLE_CONV) == 1);

        const std::vector<uint32_t> gdn = {HC_DOWN, HC_UP, GDN_IN, GDN_CORE, BLOCK_OUT, HC_DOWN, HC_UP, MOE_GATE, MOE_GU, MOE_OUT};
        std::vector<uint32_t> qsa = {HC_DOWN, HC_UP, QSA_IN};
        if (s.sparse) qsa.insert(qsa.end(), {QSA_SCORE, QSA_PICK});
        qsa.insert(qsa.end(), {QSA_ATT, QSA_MERGE, BLOCK_OUT, HC_DOWN, HC_UP, MOE_GATE, MOE_GU, MOE_OUT});
        for (int l = 0; l < q4iq::NUM_LAYERS; ++l) CHECK(layer_kinds(p, l) == (l % 4 == 3 ? qsa : gdn));
        for (int l = 0; l < q4iq::NUM_LAYERS; ++l) {
            CHECK(p[index_of(p, HC_DOWN, l, 0)].arg[2] == 0 && p[index_of(p, HC_DOWN, l, 1)].arg[2] == 1);
            CHECK(p[index_of(p, HC_UP, l, 0)].arg[2] == 0 && p[index_of(p, HC_UP, l, 1)].arg[2] == 1 && p[index_of(p, HC_UP, l, 1)].arg[3] == NO_TAP);
        }

        // The head: output HC, then the argmax over the step's last row (writing step) or every row (verify).
        const size_t h = p.size() - 4;
        CHECK(layer_kinds(p, 40) == (std::vector<uint32_t>{HC_DOWN, HC_UP, HEAD, HEAD_MERGE}) && p[h].layer == 40);
        CHECK(p[h].arg[2] == 2 && p[h + 1].arg[2] == 2 && p[h + 1].arg[3] == NO_TAP);
        const uint32_t rows = s.writes_state ? 1u : (uint32_t)s.T;
        for (size_t i : {h + 2, h + 3}) CHECK(p[i].arg[0] == (uint32_t)s.T - rows && p[i].arg[1] == rows && p[i].arg[2] == FP_HEAD_ARGMAX);
        CHECK(p[h + 2].n_tasks == (uint32_t)FP_HEAD_PARTS * ((rows + 15) / 16) && p[h + 3].n_tasks == rows);
    }
}

static void test_stage_counts() {
    CHECK(build(step(1, 100, true)).size() == 418);
    CHECK(build(step(8, 100, false)).size() == 418);
    CHECK(build(step(64, 0, false)).size() == 418);
    CHECK(build(step(1, 3000, true)).size() == 438);
    CHECK(build(step(8, 3000, false)).size() == 438);
    CHECK(build(step(64, 3000, false)).size() == 438);
    CHECK(build(step(128, 0, false)).size() == 438);
    CHECK(build(step(128, 3000, false)).size() == 478);
    CHECK(build(step(1, 100, true), true, true).size() == 458);
    CHECK(build(step(1, 3000, true), true, true).size() == 478);
    CHECK(build(step(1, 100, true), false).size() == 414);
    CHECK(build(step(1, 3000, true), false).size() == 434);
    CHECK(build(step(128, 3000, false), false, true).size() == 514);

    const std::vector<FpStage> c = build(step(8, 3000, false), true, true);
    CHECK(count_kind(c, HC_CVEC) == 40);
    for (int l = 0; l < q4iq::NUM_LAYERS; ++l) {
        const int i = index_of(c, HC_CVEC, l);
        CHECK(i > 0 && c[i - 1].kind == MOE_OUT && c[i - 1].layer == l && c[i].n_tasks == 4 * 8);
    }
}

static void test_narrow_stages_are_the_listed_ones() {
    const FpStep s = step(1, 3000, true);
    std::set<uint32_t> narrow;
    for (const FpStage& x : build(s))
        if (x.n_tasks < 16) narrow.insert(x.kind);
    CHECK((narrow == std::set<uint32_t>{QSA_PICK, HEAD_MERGE, PLE_GATE}));

    // Every other grid is fp_grid's at the step's width.
    for (const FpStep& t : {s, step(8, 3000, false), step(9, 3000, false), step(65, 3000, false), step(128, 3000, false), step(130, 3000, true)})
        for (const FpStage& x : build(t)) {
            CHECK(x.n_tasks > 0);
            CHECK(x.n_tasks == (x.kind == QSA_SCORE ? SLICES : fp_grid(x.kind, t.T, fp_width(t.T), x.arg)));
        }
}

static void test_score_slices_come_from_the_caller() {
    for (uint32_t n : {1u, 96u, 1000u})
        for (const FpStage& x : build(step(8, 3000, false), true, false, n))
            if (x.kind == QSA_SCORE) CHECK(x.n_tasks == n);
    CHECK(throws([] { build(step(1, 3000, true), true, false, 0); }));
    CHECK(build(step(1, 100, true), true, false, 0).size() == 418);  // a dense step has no scoring stage
}

static void test_deps_cover_scratch_reuse() {
    const std::vector<FpStep> steps = {
        step(1, 100, true), step(1, 3000, true), step(2, 3000, false), step(8, 100, false), step(8, 3000, false),
        step(9, 3000, false), step(33, 100, false), step(64, 3000, false), step(65, 100, false), step(65, 3000, false),
        step(128, 100, false), step(128, 3000, false), step(130, 3000, true),
        step(8, 3000, false, {-1, 0, 0, 1, 1, 2, 2, 3}), step(8, 2050, false, {-1, -1, -1, -1, -1, -1, -1, -1})};
    for (const FpStep& s : steps)
        for (bool head : {false, true})
            for (bool cvec : {false, true}) {
                const std::vector<FpStage> p = build(s, head, cvec);
                const int shape = shape_violations(p), scratch = scratch_violations(p, s);
                if (shape || scratch) std::printf("T=%d pos0=%d head=%d cvec=%d: shape %d, scratch %d\n", s.T, s.pos0, head, cvec, shape, scratch);
                CHECK(shape == 0 && scratch == 0);
            }

    // A GDN layer and a one-tile QSA layer are chains: each stage waits on the one before it only.
    const std::vector<FpStage> p = build(step(8, 3000, false));
    for (int l : {5, 7})
        for (int i = index_of(p, HC_DOWN, l) + 1; i <= index_of(p, MOE_OUT, l); ++i) CHECK(deps(p[i]) == std::vector<int>{i - 1});
    CHECK(deps(p[index_of(p, HC_DOWN, 0)]) == std::vector<int>{0});
    CHECK(deps(p[index_of(p, PLE_KV, 1)]).empty());
    CHECK((deps(p[index_of(p, PLE_GATE, 1)]) == std::vector<int>{index_of(p, MOE_OUT, 0), index_of(p, PLE_KV, 1)}));

    // Two query tiles reuse scores and att_part: tile 2 waits on tile 1's readers of them.
    const std::vector<FpStage> t = build(step(128, 3000, false));
    const int score2 = index_of(t, QSA_SCORE, 3, 1), pick1 = index_of(t, QSA_PICK, 3), pick2 = index_of(t, QSA_PICK, 3, 1);
    const int att1 = index_of(t, QSA_ATT, 3), att2 = index_of(t, QSA_ATT, 3, 1), merge1 = index_of(t, QSA_MERGE, 3), merge2 = index_of(t, QSA_MERGE, 3, 1);
    CHECK(deps(t[score2]) == std::vector<int>{pick1});
    CHECK((deps(t[pick2]) == std::vector<int>{att1, score2}));
    CHECK((deps(t[att2]) == std::vector<int>{merge1, pick2}));
    CHECK(deps(t[merge2]) == std::vector<int>{att2});
    CHECK(deps(t[index_of(t, BLOCK_OUT, 3)]) == std::vector<int>{merge2});
    const std::vector<FpStage> dense = build(step(128, 100, false));
    CHECK(deps(dense[index_of(dense, QSA_ATT, 3, 1)]) == std::vector<int>{index_of(dense, QSA_MERGE, 3)});

    // The check is not vacuous: without the att_part dep, tile 2's QSA_ATT could overwrite it under tile 1's QSA_MERGE.
    std::vector<FpStage> cut = t;
    for (uint16_t& d : cut[att2].dep)
        if (d == merge1) d = FP_NO_DEP;
    std::sort(std::begin(cut[att2].dep), std::end(cut[att2].dep));
    CHECK(scratch_violations(cut, step(128, 3000, false)) > 0);
}

static void test_no_stage_needs_five_deps() {
    for (const FpStep& s : {step(1, 3000, true), step(128, 3000, false), step(8, 3000, false, {-1, 0, 0, 1, 1, 2, 2, 3})}) {
        size_t most = 0;
        for (const FpStage& x : build(s, true, true)) most = std::max(most, deps(x).size());
        CHECK(most == 2);
    }

    // Five unordered writers of what one stage reads: five deps, so the build fails; four fit.
    const uint32_t bufs[5] = {FB_hyp, FB_down, FB_mixed, FB_q, FB_act};
    std::vector<FpStage> p(7, FpStage{EMBED, 0, 1});
    std::vector<FpUse> u(7);
    for (int i = 0; i < 5; ++i) {
        u[i].wr.set(bufs[i]);
        u[5].rd.set(bufs[i]);
    }
    CHECK(throws([&] { fp_set_deps(p.data(), 6, u.data()); }));
    u[5].rd.reset(FB_act);
    CHECK(!throws([&] { fp_set_deps(p.data(), 6, u.data()); }));
    CHECK((deps(p[5]) == std::vector<int>{0, 1, 2, 3}));

    // Writers in a chain: the reader waits on the last one only.
    u[5].rd.set(FB_act);
    for (int i = 1; i < 5; ++i) u[i].rd.set(bufs[i - 1]);
    fp_set_deps(p.data(), 6, u.data());
    CHECK(deps(p[5]) == std::vector<int>{4});

    // Five unordered readers of a buffer a stage overwrites: five deps.
    std::vector<FpUse> r(7);
    r[0].wr.set(FB_hyp);
    for (int i = 1; i <= 5; ++i) r[i].rd.set(FB_hyp);
    r[6].wr.set(FB_hyp);
    CHECK(throws([&] { fp_set_deps(p.data(), 7, r.data()); }));
}

static void test_sparse_flag_is_any_token_past_2050() {
    for (int T : {1, 2, 8, 16, 64, 128})
        for (int pos0 = 1900; pos0 <= 2100; ++pos0) CHECK(fp_step_sparse(step(T, pos0, false)) == (pos0 + T > 2051));
    CHECK(!fp_step_sparse(step(130, 1921, true)) && fp_step_sparse(step(130, 1922, true)));

    // A tree's tokens sit at pos0 + depth: eight roots at 2,050 are all dense, though pos0 + T > 2051.
    CHECK(!step(8, 2050, false, {-1, -1, -1, -1, -1, -1, -1, -1}).sparse);
    CHECK(!step(8, 2047, false, {-1, 0, 0, 1, 1, 2, 2, 3}).sparse && step(8, 2048, false, {-1, 0, 0, 1, 1, 2, 2, 3}).sparse);

    // Scoring stages come with the flag, and the builder refuses a step whose flag disagrees.
    CHECK(count_kind(build(step(1, 2050, true)), QSA_SCORE) == 0 && count_kind(build(step(1, 2051, true)), QSA_SCORE) == 10);
    CHECK(count_kind(build(step(1, 2051, true)), QSA_PICK) == 10);
    FpStep wrong = step(1, 3000, true);
    wrong.sparse = 0;
    CHECK(throws([&] { build(wrong); }));
    wrong = step(1, 100, true);
    wrong.sparse = 1;
    CHECK(throws([&] { build(wrong); }));
}

static void test_query_tiles() {
    for (int pos0 : {100, 3000}) {
        const bool sparse = pos0 > 2051;
        const std::vector<FpStage> one = build(step(64, pos0, false)), two = build(step(65, pos0, false));
        CHECK((tiles(one, QSA_ATT, 3) == Tiles{{0, 64}} && tiles(one, QSA_MERGE, 3) == Tiles{{0, 64}}));
        CHECK((tiles(two, QSA_ATT, 3) == Tiles{{0, 64}, {64, 1}} && tiles(two, QSA_MERGE, 3) == Tiles{{0, 64}, {64, 1}}));
        CHECK((tiles(two, QSA_SCORE, 3) == (sparse ? Tiles{{0, 64}, {64, 1}} : Tiles{})));
        CHECK((tiles(two, QSA_PICK, 3) == (sparse ? Tiles{{0, 64}, {64, 1}} : Tiles{})));
        CHECK((tiles(build(step(128, pos0, false)), QSA_ATT, 39) == Tiles{{0, 64}, {64, 64}}));

        // Per tile in order: scoring, then attention, then merge.
        const int i = index_of(two, QSA_ATT, 3, 1);
        CHECK(two[i].n_tasks == 1 * 2 * 16 && two[i + 1].kind == QSA_MERGE && two[i + 1].n_tasks == 16);
        CHECK(two[i - 1].kind == (sparse ? QSA_PICK : QSA_MERGE));
        if (sparse) CHECK(two[i - 1].n_tasks == 1 && two[i - 2].kind == QSA_SCORE && two[i - 3].kind == QSA_MERGE);
    }
}

static void test_refusals() {
    CHECK(throws([] {
        std::vector<FpStage> p(417);
        fp_build_forward(step(1, 100, true), DIMS, true, false, SLICES, p.data(), (int)p.size());
    }));
    CHECK(throws([] { build(step(130, 3000, true), true, false, SLICES, FpDims{128, 0, 262144}); }));   // more tokens than per-row rows
    CHECK(throws([] { build(step(65, 100, false), true, false, SLICES, FpDims{64, 2048, 262144}); }));  // a verify window past max_t
    CHECK(!throws([] { build(step(65, 100, true), true, false, SLICES, FpDims{64, 2048, 262144}); }));
    CHECK(throws([] { build(step(1, 4099, true), true, false, SLICES, FpDims{128, 2048, 1024}); }));   // 1,025 groups to score
    CHECK(!throws([] { build(step(1, 4098, true), true, false, SLICES, FpDims{128, 2048, 1024}); }));
}

int main() {
    test_layer_pattern();
    test_stage_counts();
    test_narrow_stages_are_the_listed_ones();
    test_score_slices_come_from_the_caller();
    test_deps_cover_scratch_reuse();
    test_no_stage_needs_five_deps();
    test_sparse_flag_is_any_token_past_2050();
    test_query_tiles();
    test_refusals();
    if (g_fail) { std::printf("%d failed\n", g_fail); return 1; }
    std::printf("ok\n");
    return 0;
}
