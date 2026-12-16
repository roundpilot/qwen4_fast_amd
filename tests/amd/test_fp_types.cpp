// Host test for csrc/amd/fast (Tasks 47, 47a): types, scratch layout, kind table, grids, steps, stubs, launcher, the case harness.
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <initializer_list>
#include <memory>
#include <set>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#include "amd/fast/fp_case.hpp"
#include "amd/fast/fp_launch.hpp"

using namespace q4amd::fp;

static int g_fail = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL line %d: %s\n", __LINE__, #c); g_fail++; } } while (0)

namespace t47 {
using namespace q4amd::fp;
FP_STUB(pf_gdn_out)  // a stub of the test's own, so this test outlives the real stub lines
}  // namespace t47

static size_t block_of(const FpCase& cs, const void* p) {
    for (size_t i = 0; i < cs.blk.size(); ++i)
        if ((const uint8_t*)p >= cs.blk[i].p && (const uint8_t*)p < cs.blk[i].p + cs.blk[i].n) return i;
    return SIZE_MAX;
}

static void test_scratch_offsets_are_64bit_and_disjoint() {
    static_assert(std::is_same<decltype(fp_buf_off(0, FpDims{})), size_t>::value, "offsets are size_t");
    static_assert(std::is_same<decltype(fp_buf_bytes(0, FpDims{})), size_t>::value, "sizes are size_t");
    const FpDims d{16, 32, 1024};
    for (uint32_t b = 0; b < FB_COUNT; ++b) {
        CHECK(fp_buf_bytes(b, d) > 0);
        CHECK(fp_buf_off(b, d) % 256 == 0);
        CHECK(fp_buf_off(b, d) + fp_buf_bytes(b, d) <= fp_buf_off(b + 1, d));
    }
    CHECK(fp_scratch_bytes(d) == fp_buf_off(FB_COUNT, d));
    CHECK(fp_buf_bytes(FB_hyp, d) == (size_t)32 * 8192 * 2);
    CHECK(fp_buf_bytes(FB_act, d) == (size_t)32 * 8 * 16 * sizeof(FpQ8));
    CHECK(fp_buf_bytes(FB_sel, d) == (size_t)32 * 512 * 4);
    CHECK(fp_buf_bytes(FB_win_kv, d) == (size_t)2 * 30 * 8 * 6144 * 2);
    CHECK(fp_buf_bytes(FB_win_ba, d) == (size_t)2 * 30 * 8 * 64 * 4);

    std::vector<uint8_t> arena(fp_scratch_bytes(d));
    FpScratch s{};
    fp_scratch_bind(s, arena.data(), d);
    CHECK((uint8_t*)s.hyp == arena.data() + fp_buf_off(FB_hyp, d));
    CHECK((uint8_t*)s.act == arena.data() + fp_buf_off(FB_act, d));
    CHECK((uint8_t*)s.win_ba == arena.data() + fp_buf_off(FB_win_ba, d));
    std::vector<uintptr_t> seen;
    fp_each_ptr(s, [&](auto& p) { seen.push_back((uintptr_t)p); });
    CHECK(seen.size() == FB_COUNT);
    for (uint32_t b = 0; b < FB_COUNT && b < seen.size(); ++b) CHECK(seen[b] == (uintptr_t)arena.data() + fp_buf_off(b, d));
}

// Bytes of each scratch buffer at d, written out from the plan's table; 0 for a buffer the test does not know.
static size_t want_bytes(uint32_t b, const FpDims& d) {
    const size_t row = (size_t)std::max(d.max_t, d.pf_chunk), win = (size_t)d.max_t, q8 = 40;
    switch (b) {
        case FB_hyp: return row * 8192 * 2;
        case FB_hyp_ss: return row * 4 * 64 * 4;
        case FB_hc_inv: return row * 4 * 4;
        case FB_down: return row * 256 * 2;
        case FB_inj: return row * 4 * 4;
        case FB_mixed: return row * 2048 * 2;
        case FB_mixed_q8: return row * 64 * q8;
        case FB_taps: return row * 5 * 2048 * 2;
        case FB_ple_k: return row * 8192 * 2;
        case FB_ple_v: return row * 2048 * 2;
        case FB_ple_gv: return row * 8192 * 2;
        case FB_ple_gvn: return row * 8192 * 2;
        case FB_qkvz: return row * 12288 * 2;
        case FB_ba: return row * 64 * 4;
        case FB_gdn_save: return win * 30 * 12288 * 2;
        case FB_ba_save: return win * 30 * 64 * 4;
        case FB_win_kv: return (size_t)2 * 30 * 8 * 6144 * 2;
        case FB_win_ba: return (size_t)2 * 30 * 8 * 64 * 4;
        case FB_core: return row * 4096 * 2;
        case FB_core_ss: return row * 32 * 16 * 4;
        case FB_core_q8: return row * 128 * q8;
        case FB_q: return row * 4096 * 2;
        case FB_gate: return row * 4096 * 2;
        case FB_idx_q: return row * 512;
        case FB_idx_qs: return row * 4 * 4;
        case FB_spec_gk: return row * 128;
        case FB_spec_gk_sc: return row * 4;
        case FB_sel: return row * 512 * 4;
        case FB_idx_save: return win * 10 * 128 * 2;
        case FB_scores: return (size_t)64 * (size_t)d.max_groups * 4;
        case FB_att_part: return (size_t)64 * 16 * 16 * 258 * 4;
        case FB_ex_id: return row * 8 * 4;
        case FB_ex_w: return row * 8 * 4;
        case FB_sh_gate: return row * 4;
        case FB_sh_act: return row * 16 * q8;
        case FB_act: return row * 8 * 16 * q8;
        case FB_head_v: return win * 512 * 4;
        case FB_head_i: return win * 512 * 4;
        default: return 0;
    }
}

static void test_scratch_scales_with_dims() {
    static_assert(std::is_same<decltype(fp_buf_off(0, FpDims{})), size_t>::value, "offsets are size_t");
    static_assert(std::is_same<decltype(fp_scratch_bytes(FpDims{})), size_t>::value, "sizes are size_t");
    CHECK(sizeof(FpQ8) == 40 && offsetof(FpQ8, sum) == 4 && offsetof(FpQ8, q) == 8);
    // the plan's three, then one past 4 GiB: offsets must not wrap
    for (const FpDims d : {FpDims{128, 2048, 131072}, FpDims{64, 512, 65536}, FpDims{8, 0, 512}, FpDims{128, 65536, 262144}}) {
        size_t sum = 0;
        for (uint32_t b = 0; b < FB_COUNT; ++b) {
            CHECK(want_bytes(b, d) > 0 && fp_buf_bytes(b, d) == want_bytes(b, d));
            CHECK(fp_buf_off(b, d) % 256 == 0 && fp_buf_off(b, d) == sum);
            CHECK(fp_buf_off(b, d) + fp_buf_bytes(b, d) <= fp_buf_off(b + 1, d));
            sum += (fp_buf_bytes(b, d) + 255) / 256 * 256;
        }
        CHECK(fp_scratch_bytes(d) == sum && fp_scratch_bytes(d) == fp_buf_off(FB_COUNT, d));
    }
    CHECK(fp_scratch_bytes(FpDims{128, 65536, 262144}) > ((size_t)1 << 32));
    CHECK(fp_buf_bytes(FB_COUNT, FpDims{8, 0, 512}) == 0);

    const FpDims d{8, 0, 512};
    std::vector<uint8_t> arena(fp_scratch_bytes(d));
    FpScratch s{};
    fp_scratch_bind(s, arena.data(), d);
    CHECK(s.dims.max_t == 8 && s.dims.pf_chunk == 0 && s.dims.max_groups == 512);
    std::vector<uintptr_t> seen;
    fp_each_ptr(s, [&](auto& p) { seen.push_back((uintptr_t)p); });
    CHECK(seen.size() == FB_COUNT);
    for (uint32_t b = 0; b < FB_COUNT && b < seen.size(); ++b) CHECK(seen[b] == (uintptr_t)arena.data() + fp_buf_off(b, d));
}

static void test_no_slot_buffer() {
#define NAME_(name, type, cls, count) #name,
    const std::set<std::string> names = {FP_SCRATCH_LIST(NAME_)};
#undef NAME_
    CHECK(names.size() == FB_COUNT);
    for (const char* gone : {"slot", "sh_out", "normed", "pend_kv", "pend_ba"}) CHECK(names.count(gone) == 0);
    for (const char* kept : {"hyp", "hyp_ss", "act", "win_kv", "win_ba", "gdn_save", "scores", "att_part", "spec_gk"}) CHECK(names.count(kept) == 1);
}

static void test_stage_is_32_bytes_with_four_deps() {
    static_assert(std::is_same<decltype(FpStage::kind), uint16_t>::value && std::is_same<decltype(FpStage::layer), uint16_t>::value, "16-bit kind and layer");
    CHECK(sizeof(FpStage) == 32 && offsetof(FpStage, n_tasks) == 4 && offsetof(FpStage, dep) == 8 && offsetof(FpStage, arg) == 16);
    CHECK(sizeof(FpStage::dep) == 4 * sizeof(uint16_t) && FP_NO_DEP == 0xFFFF);
    const FpStage none{};
    for (uint16_t x : none.dep) CHECK(x == FP_NO_DEP);  // an unnamed dep is no dep, never stage 0
    const FpStage s{HEAD, 40, 512, {3, 7, 300, FP_NO_DEP}, {1, 2, 3, 4}};
    CHECK(s.kind == HEAD && s.layer == 40 && s.n_tasks == 512 && s.dep[2] == 300 && s.dep[3] == FP_NO_DEP && s.arg[3] == 4);
}

// A step of T = parents.size() nodes with these parents, filled.
static FpStep step_of(std::initializer_list<int> parents) {
    FpStep s{};
    s.T = (int)parents.size();
    int i = 0;
    for (int p : parents) s.parent[i++] = (int8_t)p;
    fp_step_fill(s);
    return s;
}

static bool refused(FpStep s) {
    try {
        fp_step_fill(s);
    } catch (const std::invalid_argument&) {
        return true;
    }
    return false;
}

static void test_step_fill_depth_and_anc() {
    CHECK(offsetof(FpStep, chain) == 12 && offsetof(FpStep, pend_buf) == 13 && offsetof(FpStep, pend_path) == 14);
    CHECK(offsetof(FpStep, parent) == 22 && offsetof(FpStep, depth) == 22 + FP_MAX_T && sizeof(FpStep) == 280);

    FpStep chain{};
    chain.T = FP_MAX_T;
    for (int i = 0; i < FP_MAX_T; ++i) chain.parent[i] = (int8_t)(i - 1);
    fp_step_fill(chain);
    for (int i = 0; i < FP_MAX_T; ++i) {
        CHECK(chain.depth[i] == i);
        for (int d = 0; d <= i; ++d) CHECK(fp_anc(chain, i, d) == d);
        CHECK(fp_anc(chain, i, i + 1) == -1 && fp_anc(chain, i, -1) == -1);
    }

    // comb: a spine 0, 2, 4, 6 with a leaf 1, 3, 5, 7 hanging off each
    const FpStep comb = step_of({-1, 0, 0, 2, 2, 4, 4, 6});
    const int comb_depth[8] = {0, 1, 1, 2, 2, 3, 3, 4};
    for (int i = 0; i < 8; ++i) CHECK(comb.depth[i] == comb_depth[i]);
    CHECK(fp_anc(comb, 7, 4) == 7 && fp_anc(comb, 7, 3) == 6 && fp_anc(comb, 7, 2) == 4 && fp_anc(comb, 7, 1) == 2 && fp_anc(comb, 7, 0) == 0);
    CHECK(fp_anc(comb, 5, 1) == 2 && fp_anc(comb, 1, 1) == 1 && fp_anc(comb, 1, 0) == 0 && fp_anc(comb, 1, 2) == -1);

    // three leaves: 2 and 3 under 1, 5 under 4, both branches from root 0
    const FpStep tree = step_of({-1, 0, 1, 1, 0, 4});
    const int tree_depth[6] = {0, 1, 2, 2, 1, 2};
    for (int i = 0; i < 6; ++i) CHECK(tree.depth[i] == tree_depth[i]);
    CHECK(fp_anc(tree, 3, 1) == 1 && fp_anc(tree, 2, 1) == 1 && fp_anc(tree, 5, 1) == 4 && fp_anc(tree, 5, 0) == 0);
    CHECK(fp_anc(tree, 3, 2) == 3 && fp_anc(tree, 4, 2) == -1);

    // every slot a root: depth 0, and only itself at depth 0
    const FpStep flat = step_of({-1, -1, -1, -1});
    for (int i = 0; i < 4; ++i) CHECK(flat.depth[i] == 0 && fp_anc(flat, i, 0) == i && fp_anc(flat, i, 1) == -1);

    FpStep bad{};
    bad.T = 2;
    bad.parent[0] = -1;
    bad.parent[1] = 1;  // itself
    CHECK(refused(bad));
    bad.T = 3;
    bad.parent[1] = 2;  // a later slot
    bad.parent[2] = 0;
    CHECK(refused(bad));
    bad.parent[1] = -2;  // below the committed state
    CHECK(refused(bad));
    bad.parent[1] = 0;
    CHECK(!refused(bad));
    bad.T = 0;
    CHECK(refused(bad));
    bad.T = FP_MAX_T + 1;  // past the parent list without chain
    CHECK(refused(bad));
}

static void test_chain_step_ignores_parents() {
    FpStep s;
    std::memset(&s, 0x55, sizeof s);  // parents 85: later slots, refused on a tree step
    s.T = 2048;
    s.pos0 = 0;
    s.chain = 1;
    const FpStep before = s;
    CHECK(!refused(s));
    fp_step_fill(s);
    CHECK(std::memcmp(&s, &before, sizeof s) == 0);  // parent and depth are neither read nor written
    for (int i = 0; i < 2048; i += 7)
        for (int d : {0, i / 2, i}) CHECK(fp_anc(s, i, d) == d);
    CHECK(fp_anc(s, 2047, 2047) == 2047 && fp_anc(s, 5, 6) == -1 && fp_anc(s, 5, -1) == -1);
    s.chain = 0;
    CHECK(refused(s));
}

static void test_grid_matches_contract() {
    const uint32_t none[4] = {0, 0, 0, 0}, by_expert[4] = {0, 0, 1, 0};
    for (int T : {1, 8, 16, 130, 2048}) {
        const int W = fp_width(T);
        const uint32_t t = (uint32_t)T, segs = W == 8 ? 1 : (t + FP_SEG - 1) / FP_SEG, nq = std::min<uint32_t>(t, FP_SEL_Q);
        const uint32_t tile[4] = {0, nq, 0, 0}, rows[4] = {0, t, 0, 0};
        CHECK(fp_grid(EMBED, T, W, none) == 64 * segs);
        CHECK(fp_grid(HC_DOWN, T, W, none) == 17 * segs);
        CHECK(fp_grid(HC_UP, T, W, none) == 64 * segs);
        CHECK(fp_grid(HC_CVEC, T, W, none) == 4 * t);
        CHECK(fp_grid(PLE_KV, T, W, none) == 320 * segs);
        CHECK(fp_grid(PLE_GATE, T, W, none) == 4 * t);
        CHECK(fp_grid(PLE_CONV, T, W, none) == 32);
        CHECK(fp_grid(GDN_IN, T, W, none) == 386 * segs);
        CHECK(fp_grid(GDN_CORE, T, W, none) == 512);
        CHECK(fp_grid(QSA_IN, T, W, none) == 24 * segs + 1);
        CHECK(fp_grid(QSA_SCORE, T, W, tile) == 0);  // occ_grid's, not the contract's
        CHECK(fp_grid(QSA_PICK, T, W, tile) == nq);
        CHECK(fp_grid(QSA_ATT, T, W, tile) == nq * 2 * 16);
        CHECK(fp_grid(QSA_MERGE, T, W, tile) == nq * 16);
        CHECK(fp_grid(BLOCK_OUT, T, W, none) == 64 * segs);
        CHECK(fp_grid(MOE_GATE, T, W, none) == 32 * segs + (t + 7) / 8);
        CHECK(fp_grid(MOE_GU, T, W, none) == (t * 8 <= 256 ? t * 8 * 4 : 0u));  // by slot only while T x 8 <= 256
        CHECK(fp_grid(MOE_GU, T, W, by_expert) == 256 * 4);
        CHECK(fp_grid(MOE_OUT, T, W, none) == 64 * segs);
        CHECK(fp_grid(HEAD, T, W, rows) == 512 * ((t + 15) / 16));
        CHECK(fp_grid(HEAD_MERGE, T, W, rows) == t);
    }
    CHECK(fp_grid(EMBED, 130, 16, none) == 3 * 64 && fp_grid(MOE_GU, 32, 16, none) == 1024 && fp_grid(MOE_GU, 33, 16, none) == 0);
    CHECK(fp_grid(EMBED, 8, 16, none) == 64);  // w16 below 9 tokens is one segment
    const uint32_t tile2[4] = {64, 64, 0, 0}, tail[4] = {128, 2, 0, 0}, last[4] = {129, 1, 0, 0};
    CHECK(fp_grid(QSA_ATT, 130, 16, tile2) == 64 * 32 && fp_grid(QSA_PICK, 130, 16, tail) == 2 && fp_grid(HEAD, 130, 16, last) == 512);
    const uint32_t over[4] = {0, 65, 0, 0}, past[4] = {100, 31, 0, 0}, wrap[4] = {0xFFFFFFFFu, 2, 0, 0}, mode2[4] = {0, 0, 2, 0};
    CHECK(fp_grid(QSA_PICK, 130, 16, over) == 0 && fp_grid(QSA_ATT, 130, 16, past) == 0 && fp_grid(HEAD, 130, 16, wrap) == 0);
    CHECK(fp_grid(HEAD_MERGE, 130, 16, past) == 0 && fp_grid(MOE_GU, 8, 8, mode2) == 0);
    CHECK(fp_grid(EMBED, 9, 8, none) == 0 && fp_grid(EMBED, 0, 8, none) == 0 && fp_grid(EMBED, 4, 12, none) == 0);
    CHECK(fp_grid(KIND_COUNT, 1, 8, none) == 0 && fp_grid(0xFFFFu, 1, 8, none) == 0);
}

static void test_kind_table_has_every_kind_once() {
    static const char* const want[] = {"embed", "hc_down", "hc_up", "hc_cvec", "ple_kv", "ple_gate", "ple_conv", "gdn_in", "gdn_core",
                                       "qsa_in", "qsa_score", "qsa_pick", "qsa_att", "qsa_merge", "block_out", "moe_gate", "moe_gu",
                                       "moe_out", "head", "head_merge", "df_embed", "df_coef", "df_qkv", "df_att", "df_merge", "df_o",
                                       "df_gu", "df_dn", "df_head", "df_select", "df_ctx", "cm_gdn", "cm_conv", "cm_kv", "cm_idx",
                                       "pf_gdn_prep", "pf_gdn_out"};
    CHECK(KIND_COUNT == 37 && sizeof(want) / sizeof(want[0]) == 37);
    CHECK(EMBED == 0 && HC_CVEC == 3 && PLE_CONV == 6 && QSA_MERGE == 13 && HEAD_MERGE == 19 && DF_EMBED == 20 && DF_CTX == 30);
    CHECK(CM_GDN == 31 && CM_IDX == 34 && PF_GDN_PREP == 35 && PF_GDN_OUT == 36);
    CHECK(sizeof(FP_KIND_NAMES) / sizeof(FP_KIND_NAMES[0]) == KIND_COUNT);
    for (uint32_t k = 0; k < KIND_COUNT && k < 37; ++k) CHECK(std::strcmp(FP_KIND_NAMES[k], want[k]) == 0);
    const std::set<std::string> names(FP_KIND_NAMES, FP_KIND_NAMES + KIND_COUNT);
    CHECK(names.size() == KIND_COUNT);
    for (uint32_t k = 0; k < KIND_COUNT; ++k) CHECK(fp_kind_index(FP_KIND_NAMES[k]) == k);
    CHECK(fp_kind_index("nope") == KIND_COUNT && fp_kind_index("embe") == KIND_COUNT && fp_kind_index("embedx") == KIND_COUNT);
    CHECK(fp_kind_index("qsa_sel") == KIND_COUNT && fp_kind_index("pf_qsa") == KIND_COUNT);  // revision 1 names are gone
}

static void test_q_bound_is_separate() {
    const int8_t want[4] = {5, -128, 0, 127}, got[4] = {5, -127, 0, 127};
    const FpDiff d = fp_diff(FpOut{want, FP_I8, 2, 2}, got);
    CHECK(d.q == 1 && d.q_flips == 1 && d.ulp == 0);
    CHECK(!d.within(0, 0) && d.within(0, 1) && !d.within(UINT32_MAX, 0));  // the ULP bound never covers codes
    const int8_t two_off[4] = {7, -128, 1, 127};
    const FpDiff e = fp_diff(FpOut{want, FP_I8, 2, 2}, two_off);
    CHECK(e.q == 2 && e.q_flips == 2 && !e.within(0, 1) && e.within(0, 2));
    const float f[2] = {1.0f, 2.0f}, g[2] = {std::nextafter(1.0f, 2.0f), 2.0f};
    const FpDiff u = fp_diff(FpOut{f, FP_F32, 1, 2}, g);
    CHECK(u.ulp == 1 && u.q == 0 && u.q_flips == 0 && !u.within(0, 1) && u.within(1, 0));  // nor the code bound ULPs
    const int32_t a[1] = {5}, b[1] = {6};
    CHECK(!fp_diff(FpOut{a, FP_I32, 1, 1}, b).within(UINT32_MAX - 1, UINT32_MAX));  // other integers stay exact
    CHECK(fp_diff(FpOut{want, FP_I8, 2, 2}, want).within(0, 0) && fp_diff(FpOut{want, FP_I8, 2, 2}, want).q_flips == 0);
}

static void test_stub_sets_abort() {
    FpCase cs(4, false);
    for (const FpBlock& b : cs.blk) std::memset(b.p, 0xA5, b.n);
    std::vector<std::vector<uint8_t>> before;
    for (const FpBlock& b : cs.blk) before.emplace_back(b.p, b.p + b.n);
    const FpState st0 = cs.st;
    const FpIo io0 = cs.io;
    FpStage st{EMBED, 0, 1};  // the stub writes its own kind, not the stage's
    t47::fp_ref_pf_gdn_out(&cs.c, &st);
    CHECK(cs.io.abort == 1u + PF_GDN_OUT);
    for (size_t i = 0; i < cs.blk.size(); ++i) CHECK(std::memcmp(cs.blk[i].p, before[i].data(), cs.blk[i].n) == 0);
    CHECK(std::memcmp(&cs.st, &st0, sizeof st0) == 0);
    CHECK(std::memcmp(&cs.io, &io0, offsetof(FpIo, abort)) == 0);  // every member before abort, no padding

    cs.io.abort = 0;
    st.kind = KIND_COUNT;  // the host dispatch stops an unknown kind the same way
    fp_ref_stage(&cs.c, &st);
    CHECK(cs.io.abort == 1u + KIND_COUNT);
}

static void test_standalone_order_is_program_order() {
    const FpStage prog[5] = {{EMBED, 0, 16}, {HC_DOWN, 0, 17, {0, FP_NO_DEP, FP_NO_DEP, FP_NO_DEP}},
                             {HC_UP, 0, 18, {1, FP_NO_DEP, FP_NO_DEP, FP_NO_DEP}}, {GDN_IN, 0, 19, {2, FP_NO_DEP, FP_NO_DEP, FP_NO_DEP}},
                             {HEAD, 39, 20, {3, FP_NO_DEP, FP_NO_DEP, FP_NO_DEP}}};
    FpCtx c{};
    c.step.T = 3;
    std::vector<int> seen;
    int rc = fp_run_program(c, prog, 5, [&](const FpStage& s, int i, int w) {
        CHECK(&s == &prog[i] && w == 8);
        seen.push_back(i);
        return 0;
    });
    CHECK(rc == 0 && seen == std::vector<int>({0, 1, 2, 3, 4}));
    seen.clear();
    rc = fp_run_program(c, prog, 5, [&](const FpStage&, int i, int) {
        seen.push_back(i);
        return i == 2 ? 7 : 0;
    });
    CHECK(rc == 7 && seen == std::vector<int>({0, 1, 2}));  // stops at the first failed launch
    seen.clear();
    rc = fp_run_program(c, prog, 0, [&](const FpStage&, int i, int) { seen.push_back(i); return 0; });
    CHECK(rc == 0 && seen.empty());
}

static void test_width_choice() {
    for (int T = 1; T <= 8; ++T) CHECK(fp_width(T) == 8);
    for (int T : {9, 16, 64, 128}) CHECK(fp_width(T) == 16);
    for (int T : {1, 8, 16, 64}) {
        FpCtx c{};
        c.step.T = T;
        const FpStage one{EMBED, 0, 1};
        int got = 0;
        fp_run_program(c, &one, 1, [&](const FpStage&, int, int w) { got = w; return 0; });
        CHECK(got == (T <= 8 ? 8 : 16));
    }
}

static void test_head_mode() {
    CHECK(fp_head_mode(false, false, false) == FP_HEAD_ARGMAX);
    CHECK(fp_head_mode(true, false, false) == FP_HEAD_ARGMAX);
    CHECK(fp_head_mode(false, true, false) == FP_HEAD_ARGMAX);
    CHECK(fp_head_mode(true, true, false) == FP_HEAD_TOP64);
    CHECK(fp_head_mode(false, false, true) == FP_HEAD_TOP64);
}

static void test_layouts() {
    CHECK(sizeof(FpW) == 24 && sizeof(FpStage) == 32);
    CHECK(offsetof(FpStep, parent) == 22 && sizeof(FpStep) == 22 + 2 * FP_MAX_T + 2);
    CHECK(FP_LDS_WORDS * 4 == 28 * 1024);
}

static void test_case_setup() {
    FpCase chain(4, false), flat(3, true);
    CHECK(chain.c.m == chain.m.get() && chain.c.s == &chain.s && chain.c.st == &chain.st && chain.c.io == &chain.io);
    CHECK(chain.c.step.T == 4 && chain.c.step.pos0 == 0);
    CHECK(chain.c.step.parent[0] == -1 && chain.c.step.parent[1] == 0 && chain.c.step.parent[3] == 2 && chain.c.step.chain == 0);
    for (int i = 0; i < 4; ++i) CHECK(chain.c.step.depth[i] == i);
    for (int i = 0; i < 3; ++i) CHECK(flat.c.step.parent[i] == -1 && flat.c.step.depth[i] == 0);
    CHECK(chain.io.tok_ids == chain.tok && chain.tok[0] == 0 && chain.tok[3] == 3);
    CHECK(block_of(chain, chain.s.hyp) == 0 && block_of(chain, chain.s.win_ba) == 0);
    CHECK(chain.s.dims.max_t == 4 && chain.s.dims.pf_chunk == 4 && chain.s.dims.max_groups == 4096);
    CHECK(chain.blk[0].n == fp_scratch_bytes(chain.s.dims) && block_of(chain, chain.tok) == 1 && chain.blk[1].n == 4 * sizeof(int64_t));
    FpCase burst(130, false);  // past FP_MAX_T: a chain step, scratch rows for all 130
    CHECK(burst.c.step.chain == 1 && burst.s.dims.max_t == FP_MAX_T && burst.s.dims.pf_chunk == 130 && burst.tok[129] == 129);
    const uint8_t* p = chain.alloc(10);
    CHECK((uintptr_t)p % 256 == 0 && p[0] == 0 && p[9] == 0);
    FpW w{};
    uint8_t* q = chain.tensor(w, q4iq::GGML_TYPE_Q8_0, 3, 64, 68);
    CHECK(w.p == q && w.type == q4iq::GGML_TYPE_Q8_0 && w.n == 3 && w.k == 64 && w.row_bytes == 68);
    CHECK(chain.blk.back().n == 3 * 68);
}

static void test_walkers_cover_every_pointer() {
    const auto left = [](const void* o, size_t n) {  // 8-byte words still holding the fill pattern
        size_t k = 0;
        for (size_t i = 0; i + 8 <= n; i += 8) {
            uint64_t v = 0;
            std::memcpy(&v, (const uint8_t*)o + i, 8);
            k += v == 0xA5A5A5A5A5A5A5A5ull;
        }
        return k;
    };
    const auto null = [](auto& p) { p = nullptr; };
    FpState st;
    std::memset(&st, 0xA5, sizeof st);
    fp_each_ptr(st, null);
    st.kv_mode = st.max_seq = 0;
    CHECK(left(&st, sizeof st) == 0);
    FpIo io;
    std::memset(&io, 0xA5, sizeof io);
    fp_each_ptr(io, null);
    io.ple_fmt = io.ple_row_bytes = io.abort = 0;
    CHECK(left(&io, sizeof io) == 0);

    auto m = std::make_unique<FpModel>();
    size_t n = 0;
    fp_each_ptr(*m, [&](auto& p) { p = reinterpret_cast<std::remove_reference_t<decltype(p)>>((uintptr_t)1); ++n; });
    CHECK(n == sizeof(FpModel) / sizeof(FpW));
    const uint8_t* one = reinterpret_cast<const uint8_t*>((uintptr_t)1);
    CHECK(m->layer[0].ahc_norm.p == one && m->layer[39].exp_down[255].p == one && m->lm_head.p == one && m->df[4].dn.p == one);
    CHECK(m->layer[39].exp_down[255].n == 0);  // walking touches only p
}

static void test_case_relocation() {
    FpCase cs(2, false);
    uint8_t* w = cs.tensor(cs.m->layer[3].attn_q, q4iq::GGML_TYPE_Q8_0, 4, 64, 68);
    cs.st.gdn_state[0] = cs.alloc_n<float>(16);
    cs.io.emb = cs.alloc_n<uint16_t>(2 * 2048);
    std::vector<uintptr_t> dev;
    for (size_t i = 0; i < cs.blk.size(); ++i) dev.push_back(0x100000000ull * (i + 1));
    auto m = std::make_unique<FpModel>();
    FpScratch s{};
    FpState st{};
    FpIo io{};
    std::string err;
    CHECK(fp_relocate(cs, dev, *m, s, st, io, err) && err.empty());
    const size_t iw = block_of(cs, w);
    CHECK(iw < dev.size() && (uintptr_t)m->layer[3].attn_q.p == dev[iw]);
    CHECK(m->layer[3].attn_q.n == 4 && m->layer[3].attn_q.row_bytes == 68 && m->layer[2].attn_q.p == nullptr);
    CHECK((uintptr_t)s.hyp == dev[0] + fp_buf_off(FB_hyp, cs.s.dims) && (uintptr_t)s.win_ba == dev[0] + fp_buf_off(FB_win_ba, cs.s.dims));
    CHECK(s.dims.max_t == 2 && s.dims.max_groups == cs.s.dims.max_groups);
    CHECK((uintptr_t)io.tok_ids == dev[block_of(cs, cs.tok)] && (uintptr_t)io.emb == dev[block_of(cs, cs.io.emb)]);
    CHECK((uintptr_t)st.gdn_state[0] == dev[block_of(cs, cs.st.gdn_state[0])] && st.gdn_state[1] == nullptr);
    CHECK(cs.m->layer[3].attn_q.p == w && cs.s.hyp != s.hyp);  // the case itself keeps host pointers
    CHECK(fp_case_dev(cs, dev, w + 5) == dev[iw] + 5);
    CHECK(fp_case_dev(cs, dev, &err) == 0);

    float outside = 0;
    cs.st.gdn_conv[2] = &outside;
    CHECK(!fp_relocate(cs, dev, *m, s, st, io, err) && !err.empty());
}

static void test_ulp() {
    const float a[5] = {1.0f, -0.0f, NAN, 1.0f, -1.0f};
    const float b[5] = {std::nextafter(1.0f, 2.0f), 0.0f, NAN, NAN, std::nextafter(-1.0f, -2.0f)};
    CHECK(fp_ulp(FP_F32, a, b, 0) == 1 && fp_ulp(FP_F32, a, b, 1) == 0 && fp_ulp(FP_F32, a, b, 2) == 0);
    CHECK(fp_ulp(FP_F32, a, b, 3) == UINT32_MAX && fp_ulp(FP_F32, a, b, 4) == 1);
    const float d[2] = {std::nextafter(0.0f, 1.0f), std::nextafter(0.0f, -1.0f)};
    CHECK(fp_ulp(FP_F32, d, d + 1, 0) == 2);
    const uint16_t h[4] = {0x3F80, 0x3F81, 0x7FC0, 0xBF80};
    CHECK(fp_ulp(FP_BF16, h, h + 1, 0) == 1 && fp_ulp(FP_BF16, h, h + 2, 0) == UINT32_MAX && fp_ulp(FP_BF16, h, h + 3, 0) == 2 * 0x3F80);
    const int32_t i[2] = {5, 6};
    const int64_t l[2] = {7, 7};
    CHECK(fp_ulp(FP_I32, i, i + 1, 0) == UINT32_MAX && fp_ulp(FP_I32, i, i, 1) == 0 && fp_ulp(FP_I64, l, l + 1, 0) == 0);
    const float want[4] = {1.0f, 2.0f, 3.0f, 4.0f};
    const float got[4] = {1.0f, std::nextafter(2.0f, 0.0f), 3.0f, std::nextafter(std::nextafter(4.0f, 9.0f), 9.0f)};
    CHECK(fp_max_ulp(FpOut{want, FP_F32, 2, 2}, got) == 2 && fp_max_ulp(FpOut{want, FP_F32, 1, 2}, got) == 1);
    CHECK(fp_elem_bytes(FP_F32) == 4 && fp_elem_bytes(FP_BF16) == 2 && fp_elem_bytes(FP_I64) == 8 && fp_elem_bytes(FP_I8) == 1);
}

int main() {
    test_scratch_offsets_are_64bit_and_disjoint();
    test_scratch_scales_with_dims();
    test_no_slot_buffer();
    test_stage_is_32_bytes_with_four_deps();
    test_step_fill_depth_and_anc();
    test_chain_step_ignores_parents();
    test_grid_matches_contract();
    test_kind_table_has_every_kind_once();
    test_q_bound_is_separate();
    test_stub_sets_abort();
    test_standalone_order_is_program_order();
    test_width_choice();
    test_head_mode();
    test_layouts();
    test_case_setup();
    test_walkers_cover_every_pointer();
    test_case_relocation();
    test_ulp();
    if (g_fail) { std::printf("%d failed\n", g_fail); return 1; }
    std::printf("ok\n");
    return 0;
}
