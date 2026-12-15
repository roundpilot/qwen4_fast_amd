// Host test for csrc/amd/fast (Task 47): types, scratch layout, kind table, stubs, launcher order and width, the case harness.
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <set>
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
FP_STUB(pf_qsa)  // a stub of the test's own, so this test outlives the real stub lines
}  // namespace t47

static size_t block_of(const FpCase& cs, const void* p) {
    for (size_t i = 0; i < cs.blk.size(); ++i)
        if ((const uint8_t*)p >= cs.blk[i].p && (const uint8_t*)p < cs.blk[i].p + cs.blk[i].n) return i;
    return SIZE_MAX;
}

static void test_scratch_offsets_are_64bit_and_disjoint() {
    static_assert(std::is_same<decltype(fp_buf_off(0)), size_t>::value, "offsets are size_t");
    static_assert(std::is_same<decltype(fp_buf_bytes(0)), size_t>::value, "sizes are size_t");
    for (uint32_t b = 0; b < FB_COUNT; ++b) {
        CHECK(fp_buf_bytes(b) > 0);
        CHECK(fp_buf_off(b) % 256 == 0);
        CHECK(fp_buf_off(b) + fp_buf_bytes(b) <= fp_buf_off(b + 1));
        if (b != FB_pend_kv && b != FB_pend_ba) CHECK(fp_buf_bytes(b) % FP_MAX_T == 0);
    }
    CHECK(FP_SCRATCH_BYTES == fp_buf_off(FB_COUNT));
    CHECK(fp_buf_bytes(FB_hyper) == (size_t)FP_MAX_T * 8192 * 2);
    CHECK(fp_buf_bytes(FB_slot) == (size_t)FP_MAX_T * 8 * 2048 * 4);
    CHECK(fp_buf_bytes(FB_sel) == (size_t)FP_MAX_T * 512 * 4);
    CHECK(fp_buf_bytes(FB_pend_kv) == (size_t)30 * 8 * 6144 * 2);
    CHECK(fp_buf_bytes(FB_pend_ba) == (size_t)30 * 8 * 64 * 4);

    std::vector<uint8_t> arena(FP_SCRATCH_BYTES);
    FpScratch s{};
    fp_scratch_bind(s, arena.data());
    CHECK((uint8_t*)s.hyper == arena.data() + fp_buf_off(FB_hyper));
    CHECK((uint8_t*)s.slot == arena.data() + fp_buf_off(FB_slot));
    CHECK((uint8_t*)s.pend_ba == arena.data() + fp_buf_off(FB_pend_ba));
    std::vector<uintptr_t> seen;
    fp_each_ptr(s, [&](auto& p) { seen.push_back((uintptr_t)p); });
    CHECK(seen.size() == FB_COUNT);
    for (uint32_t b = 0; b < FB_COUNT && b < seen.size(); ++b) CHECK(seen[b] == (uintptr_t)arena.data() + fp_buf_off(b));
}

static void test_kind_table_has_every_kind_once() {
    CHECK(KIND_COUNT == 26 && EMBED == 0 && PF_QSA == 25);
    CHECK(sizeof(FP_KIND_NAMES) / sizeof(FP_KIND_NAMES[0]) == KIND_COUNT);
    const std::set<std::string> names(FP_KIND_NAMES, FP_KIND_NAMES + KIND_COUNT);
    CHECK(names.size() == KIND_COUNT);
    for (uint32_t k = 0; k < KIND_COUNT; ++k) CHECK(fp_kind_index(FP_KIND_NAMES[k]) == k);
    CHECK(std::string(FP_KIND_NAMES[QSA_SEL]) == "qsa_sel" && std::string(FP_KIND_NAMES[HEAD_MERGE]) == "head_merge");
    CHECK(fp_kind_index("nope") == KIND_COUNT && fp_kind_index("embe") == KIND_COUNT && fp_kind_index("embedx") == KIND_COUNT);
}

static void test_stub_sets_abort() {
    FpCase cs(4, false);
    for (const FpBlock& b : cs.blk) std::memset(b.p, 0xA5, b.n);
    std::vector<std::vector<uint8_t>> before;
    for (const FpBlock& b : cs.blk) before.emplace_back(b.p, b.p + b.n);
    const FpState st0 = cs.st;
    const FpIo io0 = cs.io;
    FpStage st{EMBED, 0, q4amd::TAPE_NO_DEP, 1, {}};  // the stub writes its own kind, not the stage's
    t47::fp_ref_pf_qsa(&cs.c, &st);
    CHECK(cs.io.abort == 1u + PF_QSA);
    for (size_t i = 0; i < cs.blk.size(); ++i) CHECK(std::memcmp(cs.blk[i].p, before[i].data(), cs.blk[i].n) == 0);
    CHECK(std::memcmp(&cs.st, &st0, sizeof st0) == 0);
    FpIo io1 = cs.io;
    io1.abort = io0.abort;
    CHECK(std::memcmp(&io1, &io0, sizeof io0) == 0);

    cs.io.abort = 0;
    st.kind = KIND_COUNT;  // the host dispatch stops an unknown kind the same way
    fp_ref_stage(&cs.c, &st);
    CHECK(cs.io.abort == 1u + KIND_COUNT);
}

static void test_standalone_order_is_program_order() {
    const FpStage prog[5] = {{EMBED, 0, q4amd::TAPE_NO_DEP, 16, {}}, {HC_DOWN, 0, 0, 17, {}}, {HC_UP, 0, 1, 18, {}},
                             {GDN_IN, 0, 2, 19, {}}, {HEAD, 39, 3, 20, {}}};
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
        const FpStage one{EMBED, 0, q4amd::TAPE_NO_DEP, 1, {}};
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
    CHECK(offsetof(FpStep, parent) == 12 && sizeof(FpStep) == 12 + FP_MAX_T);
    CHECK(FP_LDS_WORDS * 4 == 28 * 1024);
}

static void test_case_setup() {
    FpCase chain(4, false), flat(3, true);
    CHECK(chain.c.m == chain.m.get() && chain.c.s == &chain.s && chain.c.st == &chain.st && chain.c.io == &chain.io);
    CHECK(chain.c.step.T == 4 && chain.c.step.pos0 == 0);
    CHECK(chain.c.step.parent[0] == -1 && chain.c.step.parent[1] == 0 && chain.c.step.parent[3] == 2);
    for (int i = 0; i < 3; ++i) CHECK(flat.c.step.parent[i] == -1);
    CHECK(chain.io.tok_ids == chain.tok && chain.tok[0] == 0 && chain.tok[3] == 3);
    CHECK(block_of(chain, chain.s.hyper) == 0 && block_of(chain, chain.s.pend_ba) == 0);
    CHECK(chain.blk[0].n == FP_SCRATCH_BYTES);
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
    CHECK((uintptr_t)s.hyper == dev[0] + fp_buf_off(FB_hyper) && (uintptr_t)s.pend_ba == dev[0] + fp_buf_off(FB_pend_ba));
    CHECK((uintptr_t)io.tok_ids == dev[block_of(cs, cs.tok)] && (uintptr_t)io.emb == dev[block_of(cs, cs.io.emb)]);
    CHECK((uintptr_t)st.gdn_state[0] == dev[block_of(cs, cs.st.gdn_state[0])] && st.gdn_state[1] == nullptr);
    CHECK(cs.m->layer[3].attn_q.p == w && cs.s.hyper != s.hyper);  // the case itself keeps host pointers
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
    test_kind_table_has_every_kind_once();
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
