// Check fpk (Tasks 47, 47a): each built fast-path kind on the card against fp_ref_<kind>, then token 0 in other slots against T = 1, bit for bit.
#pragma once
#include "amd/fast/fp_case.hpp"
#include "amd/fast/fp_launch.hpp"
#include "amd/fast/fp_prod.hpp"

namespace fp = q4amd::fp;

// Spill-report probes (Task 49), never launched: each product body with the runtime type switch, rows in tiles of 32.
__global__ __launch_bounds__(fp::FP_BLOCK) void k_amd_fp_probe_c8(const fp::FpW* w, int T, const fp::FpQ8* x, float* y) {
    __shared__ uint32_t lds[fp::FP_LDS_WORDS];
    const int row0 = (int)blockIdx.x * 32, xs = (int)(w->k / 32);
    float* yt = y + (size_t)row0 * 8;
    switch (T) {
        case 1: fp::fp_rows_c8<1>(*w, row0, 32, x, xs, yt, lds); break;
        case 2: fp::fp_rows_c8<2>(*w, row0, 32, x, xs, yt, lds); break;
        case 3: case 4: fp::fp_rows_c8<4>(*w, row0, 32, x, xs, yt, lds); break;
        default: fp::fp_rows_c8<8>(*w, row0, 32, x, xs, yt, lds); break;
    }
}

__global__ __launch_bounds__(fp::FP_BLOCK) void k_amd_fp_probe_w16(const fp::FpW* w, const int* tok, int n_tok, const fp::FpQ8* x, float* y) {
    __shared__ uint32_t lds[fp::FP_LDS_WORDS];
    const int row0 = (int)blockIdx.x * 32;
    fp::fp_rows_w16(*w, row0, 32, tok, n_tok, x, (int)(w->k / 32), y + (size_t)row0 * n_tok, lds);
}

// One kind's fpk entry.
struct FpKindInfo {
    const char* name;
    uint32_t max_ulp, max_q;                            // bounds against fp_ref_<kind>: ULP for F32 and BF16, code distance for FP_I8
    fp::FpStage (*fill)(fp::FpCase&, uint64_t seed);   // case builder, null for a stub; n_tasks 0 for a T or step it does not support
    fp::FpOut (*out)(const fp::FpCtx&);                // the output judged
    uint64_t (*macs)(const fp::FpCase&);               // multiply-accumulates of the case's stage, for tmac_s; null when not counted
};

// One row per kind in enum order; a stage task sets its rows' fill, out and macs to fp_fill_<kind>, fp_out_<kind> and fp_macs_<kind>.
static const FpKindInfo FP_KIND_INFO[] = {
    {"embed", 0, 0, nullptr, nullptr, nullptr},

    {"hc_down", 0, 0, nullptr, nullptr, nullptr},

    {"hc_up", 0, 0, nullptr, nullptr, nullptr},

    {"hc_cvec", 0, 0, nullptr, nullptr, nullptr},

    {"ple_kv", 0, 0, nullptr, nullptr, nullptr},

    {"ple_gate", 0, 0, nullptr, nullptr, nullptr},

    {"ple_conv", 0, 0, nullptr, nullptr, nullptr},

    {"gdn_in", 0, 0, nullptr, nullptr, nullptr},

    {"gdn_core", 0, 0, nullptr, nullptr, nullptr},

    {"qsa_in", 0, 0, nullptr, nullptr, nullptr},

    {"qsa_score", 0, 0, nullptr, nullptr, nullptr},

    {"qsa_pick", 0, 0, nullptr, nullptr, nullptr},

    {"qsa_att", 0, 0, nullptr, nullptr, nullptr},

    {"qsa_merge", 0, 0, nullptr, nullptr, nullptr},

    {"block_out", 0, 0, nullptr, nullptr, nullptr},

    {"moe_gate", 0, 0, nullptr, nullptr, nullptr},

    {"moe_gu", 0, 0, nullptr, nullptr, nullptr},

    {"moe_out", 0, 0, nullptr, nullptr, nullptr},

    {"head", 0, 0, nullptr, nullptr, nullptr},

    {"head_merge", 0, 0, nullptr, nullptr, nullptr},

    {"df_embed", 0, 0, nullptr, nullptr, nullptr},

    {"df_coef", 0, 0, nullptr, nullptr, nullptr},

    {"df_qkv", 0, 0, nullptr, nullptr, nullptr},

    {"df_att", 0, 0, nullptr, nullptr, nullptr},

    {"df_merge", 0, 0, nullptr, nullptr, nullptr},

    {"df_o", 0, 0, nullptr, nullptr, nullptr},

    {"df_gu", 0, 0, nullptr, nullptr, nullptr},

    {"df_dn", 0, 0, nullptr, nullptr, nullptr},

    {"df_head", 0, 0, nullptr, nullptr, nullptr},

    {"df_select", 0, 0, nullptr, nullptr, nullptr},

    {"df_ctx", 0, 0, nullptr, nullptr, nullptr},

    {"cm_gdn", 0, 0, nullptr, nullptr, nullptr},

    {"cm_conv", 0, 0, nullptr, nullptr, nullptr},

    {"cm_kv", 0, 0, nullptr, nullptr, nullptr},

    {"cm_idx", 0, 0, nullptr, nullptr, nullptr},

    {"pf_gdn_prep", 0, 0, nullptr, nullptr, nullptr},

    {"pf_gdn_out", 0, 0, nullptr, nullptr, nullptr},
};
static_assert(sizeof(FP_KIND_INFO) / sizeof(FP_KIND_INFO[0]) == fp::KIND_COUNT, "one FP_KIND_INFO row per kind");

constexpr uint64_t FPK_SEED = 47;
constexpr int FPK_T[] = {1, 2, 4, 8, 16, 64, 130};  // 130 is a chain step of three segments, for kinds whose fill supports one
constexpr int FPK_CHAIN_SLOTS[] = {0, 63, 64, 129};  // the invariance slots of T = 130: each segment's edges

static void emit(const std::string& c, const Res& r);  // defined after the check table

// A case on the card: a device copy of every host block, then a header of the structs and the stage the kernels read.
struct FpkDev {
    std::vector<DMem> blk;
    std::vector<uintptr_t> base;
    fp::FpCtx* c = nullptr;
    fp::FpStage* st = nullptr;
    fp::FpIo* io = nullptr;
};

static void fpk_upload(FpkDev& d, const fp::FpCase& cs, const fp::FpStage& st) {
    const size_t hdr = sizeof(fp::FpModel) + sizeof(fp::FpScratch) + sizeof(fp::FpState) + sizeof(fp::FpIo) + sizeof(fp::FpCtx) + sizeof st;
    size_t need = hdr, fr = 0, tot = 0;
    for (const fp::FpBlock& b : cs.blk) need += b.n;
    HIPCK(hipMemGetInfo(&fr, &tot));
    if (fr < need + (size_t)q4amd::VRAM_RESERVE_MIB * MIB) throw Fail{"not enough free VRAM"};
    for (const fp::FpBlock& b : cs.blk) {
        d.blk.emplace_back(b.n);
        HIPCK(hipMemcpy(d.blk.back().p, b.p, b.n, hipMemcpyHostToDevice));
        d.base.push_back(reinterpret_cast<uintptr_t>(d.blk.back().p));
    }
    auto m = std::make_unique<fp::FpModel>();
    fp::FpScratch s{};
    fp::FpState sv{};
    fp::FpIo io{};
    std::string err;
    if (!fp::fp_relocate(cs, d.base, *m, s, sv, io, err)) throw Fail{err};
    d.blk.emplace_back(hdr);
    uint8_t* h = d.blk.back().as<uint8_t>();
    size_t o = 0;  // every struct size is a multiple of 8, so each piece stays aligned
    const auto put = [&](const void* src, size_t n) {
        uint8_t* p = h + o;
        HIPCK(hipMemcpy(p, src, n, hipMemcpyHostToDevice));
        o += n;
        return p;
    };
    fp::FpCtx dc = cs.c;
    dc.m = reinterpret_cast<const fp::FpModel*>(put(m.get(), sizeof *m));
    dc.s = reinterpret_cast<fp::FpScratch*>(put(&s, sizeof s));
    dc.st = reinterpret_cast<fp::FpState*>(put(&sv, sizeof sv));
    dc.io = d.io = reinterpret_cast<fp::FpIo*>(put(&io, sizeof io));
    d.c = reinterpret_cast<fp::FpCtx*>(put(&dc, sizeof dc));
    d.st = reinterpret_cast<fp::FpStage*>(put(&st, sizeof st));
}

static uint32_t fpk_abort(const FpkDev& d) {
    uint32_t ab = 0;
    HIPCK(hipMemcpy(&ab, reinterpret_cast<uint8_t*>(d.io) + offsetof(fp::FpIo, abort), 4, hipMemcpyDeviceToHost));
    return ab;
}

// The case's stage through the standalone launcher: device rows of o, launch time (median of 3 when asked) and io->abort.
static std::vector<uint8_t> fpk_run(Ctx& x, const fp::FpCase& cs, const fp::FpStage& st, const fp::FpOut& o, bool median, float& ms,
                                    uint32_t& abort) {
    FpkDev d;
    fpk_upload(d, cs, st);
    const auto launch = [&] { HIPCK(fp::fp_run_standalone(cs.c, &st, 1, d.c, d.st, nullptr)); };
    ms = timed(x, launch);
    std::vector<uint8_t> got((size_t)o.rows * o.cols * fp::fp_elem_bytes(o.elem));
    if (!got.empty()) {
        const uintptr_t src = fp::fp_case_dev(cs, d.base, o.p);
        if (src == 0 || fp::fp_case_dev(cs, d.base, static_cast<const uint8_t*>(o.p) + got.size() - 1) != src + got.size() - 1)
            throw Fail{"output outside one block of the case"};
        HIPCK(hipMemcpy(got.data(), reinterpret_cast<const void*>(src), got.size(), hipMemcpyDeviceToHost));
    }
    abort = fpk_abort(d);
    if (median) ms = med3(x, launch);  // after the copies, since a stage may write its own inputs
    return got;
}

// A built kind: device against fp_ref_<kind> at each supported T, then token 0 in the slots of a flat step (T = 130: a chain) against T = 1.
static Res fpk_kind(Ctx& x, uint32_t k, const FpKindInfo& ki) {
    Res r;
    fp::FpDiff worst;
    bool aborted = false, shape = true, inv = true;
    float t1 = 0;
    std::string tested, rates;
    std::vector<uint8_t> base;  // the T = 1 device output
    const auto num = [](double v) {
        char t[32];
        std::snprintf(t, sizeof t, "%.6g", v);
        return std::isfinite(v) ? std::string(t) : std::string("null");
    };
    for (int T : FPK_T) {
        fp::FpCase cs(T, false);
        const fp::FpStage st = ki.fill(cs, FPK_SEED);
        if (st.n_tasks == 0) continue;
        if ((uint32_t)st.kind != k) throw Fail{"fill returned another kind"};
        const fp::FpOut o = ki.out(cs.c);
        float ms = 0;
        uint32_t ab = 0;
        const std::vector<uint8_t> got = fpk_run(x, cs, st, o, T == 1 || ki.macs, ms, ab);
        fp::fp_ref_stage(&cs.c, &st);
        aborted = aborted || ab != 0 || cs.io.abort != 0;
        const fp::FpDiff d = fp::fp_diff(o, got.data());
        worst.ulp = std::max(worst.ulp, d.ulp);
        worst.q = std::max(worst.q, d.q);
        worst.q_flips += d.q_flips;
        tested += (tested.empty() ? "" : ", ") + std::to_string(T);
        if (ki.macs) rates += (rates.empty() ? "" : ", ") + num((double)ki.macs(cs) / ((double)ms * 1e9));  // T MAC/s, median launch
        shape = shape && o.rows == (uint32_t)T;
        const size_t row = o.cols * fp::fp_elem_bytes(o.elem);
        if (T == 1) {
            t1 = ms;
            base.assign(got.begin(), got.begin() + (ptrdiff_t)std::min(row, got.size()));
            continue;
        }
        for (int s = 0; s < T && !base.empty(); ++s) {
            if (T > fp::FP_MAX_T && std::count(std::begin(FPK_CHAIN_SLOTS), std::end(FPK_CHAIN_SLOTS), s) == 0) continue;
            fp::FpCase ci(T, true);
            for (int j = 0; j < T; ++j) ci.tok[j] = j == s ? 0 : 1000 + j;
            const fp::FpStage si = ki.fill(ci, FPK_SEED);
            const fp::FpOut oi = ki.out(ci.c);
            float ms2 = 0;
            uint32_t ab2 = 0;
            const std::vector<uint8_t> g = fpk_run(x, ci, si, oi, false, ms2, ab2);
            aborted = aborted || ab2 != 0;
            inv = inv && oi.cols * fp::fp_elem_bytes(oi.elem) == base.size() && g.size() >= (size_t)(s + 1) * base.size() &&
                  std::memcmp(g.data() + (size_t)s * base.size(), base.data(), base.size()) == 0;
        }
    }
    const float mx = x.longest;  // fpk reset it before this kind: every launch above, warm-ups and medians included
    r.m.b("built", true).raw("t", "[" + tested + "]").i("max_ulp", worst.ulp).i("ulp_bound", ki.max_ulp);
    r.m.i("max_q", worst.q).i("q_bound", ki.max_q).i("q_flips", (long long)worst.q_flips);
    if (base.empty()) r.m.raw("invariant", "null");  // no T = 1 output to compare with
    else r.m.b("invariant", inv);
    r.m.f("max_launch_ms", mx).f("stage_us", base.empty() ? NAN : t1 * 1000.0);
    if (ki.macs) r.m.raw("tmac_s", "[" + rates + "]");  // one per entry of t
    r.pass = !tested.empty() && !aborted && shape && worst.within(ki.max_ulp, ki.max_q) && (base.empty() || inv) && mx <= 250;
    if (tested.empty()) r.note = "no T supported";
    else if (aborted) r.note = "stage aborted";
    else if (!shape) r.note = "output rows differ from T";
    else if (mx > 250) r.note = "launch over 250 ms";
    return r;
}

// A stub: one workgroup at each width must set io->abort to 1 + the kind, which checks the launcher's dispatch on the card.
static Res fpk_stub(Ctx& x, uint32_t k, fp::FpCase& cs, const FpkDev& d) {
    Res r;
    bool ok = true;
    for (int T : {1, 16}) {
        const fp::FpStage st{(uint16_t)k, 0, 1};
        HIPCK(hipMemcpy(d.st, &st, sizeof st, hipMemcpyHostToDevice));
        HIPCK(hipMemset(reinterpret_cast<uint8_t*>(d.io) + offsetof(fp::FpIo, abort), 0, 4));
        cs.c.step.T = T;  // the launcher picks the width from the host step
        timed(x, [&] { HIPCK(fp::fp_run_standalone(cs.c, &st, 1, d.c, d.st, nullptr)); });
        ok = ok && fpk_abort(d) == 1 + k;
    }
    r.m.b("built", false).b("stub_abort", ok);
    r.pass = ok;
    r.note = "not built";
    return r;
}

// One line per kind as "fpk.<kind>", then fpk's own: kinds, built, and the kinds that failed.
static Res fpk(Ctx& x) {
    for (uint32_t k = 0; k < fp::KIND_COUNT; ++k) {
        if (std::strcmp(FP_KIND_INFO[k].name, fp::FP_KIND_NAMES[k]) != 0) throw Fail{"FP_KIND_INFO row " + std::to_string(k) + " is not " + fp::FP_KIND_NAMES[k]};
        if (FP_KIND_INFO[k].fill && !FP_KIND_INFO[k].out) throw Fail{std::string("FP_KIND_INFO row ") + fp::FP_KIND_NAMES[k] + " has fill without out"};
    }
    fp::FpCase sc(1, false);
    FpkDev sd;
    fpk_upload(sd, sc, fp::FpStage{});
    int built = 0;
    std::string failed;
    for (uint32_t k = 0; k < fp::KIND_COUNT; ++k) {
        const FpKindInfo& ki = FP_KIND_INFO[k];
        Res kr;
        const float longest = x.longest;
        x.longest = 0;  // this kind's launches only, for its max_launch_ms
        try {
            kr = ki.fill ? fpk_kind(x, k, ki) : fpk_stub(x, k, sc, sd);
        } catch (const Fail& f) {
            kr = Res{};
            kr.m.b("built", ki.fill != nullptr);
            kr.note = f.what;
        } catch (const std::bad_alloc&) {
            kr = Res{};
            kr.m.b("built", ki.fill != nullptr);
            kr.note = "host memory";
        }
        x.longest = std::max(longest, x.longest);
        built += ki.fill != nullptr;
        if (!kr.pass) failed += (failed.empty() ? "" : ", ") + jstr(ki.name);
        emit(std::string("fpk.") + ki.name, kr);
    }
    Res r;
    r.m.i("kinds", fp::KIND_COUNT).i("built", built).raw("failed", "[" + failed + "]");
    r.pass = failed.empty();
    return r;
}
