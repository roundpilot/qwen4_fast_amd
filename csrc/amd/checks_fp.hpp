// Check fpk (Task 47): each built fast-path kind on the card against fp_ref_<kind>, then token 0 in every slot against T = 1, bit for bit.
#pragma once
#include "amd/fast/fp_case.hpp"
#include "amd/fast/fp_launch.hpp"

namespace fp = q4amd::fp;

// Name, ULP bound against fp_ref_<kind>, case builder (null for a stub; its stage has n_tasks 0 for an unsupported T), output judged.
struct FpKindInfo {
    const char* name;
    uint32_t max_ulp;
    fp::FpStage (*fill)(fp::FpCase&, uint64_t seed);
    fp::FpOut (*out)(const fp::FpCtx&);
};

// One row per kind in enum order; a stage task sets its rows' fill and out to fp_fill_<kind> and fp_out_<kind>.
static const FpKindInfo FP_KIND_INFO[] = {
    {"embed", 0, nullptr, nullptr},

    {"hc_down", 4, nullptr, nullptr},

    {"hc_up", 0, nullptr, nullptr},

    {"ple", 4, nullptr, nullptr},

    {"gdn_in", 4, nullptr, nullptr},

    {"gdn_core", 4, nullptr, nullptr},

    {"qsa_in", 0, nullptr, nullptr},

    {"qsa_sel", 0, nullptr, nullptr},

    {"qsa_att", 4, nullptr, nullptr},

    {"block_out", 0, nullptr, nullptr},

    {"moe_gate", 4, nullptr, nullptr},

    {"moe_exp", 4, nullptr, nullptr},

    {"moe_sum", 0, nullptr, nullptr},

    {"head", 0, nullptr, nullptr},

    {"head_merge", 0, nullptr, nullptr},

    {"df_body", 0, nullptr, nullptr},

    {"df_head", 0, nullptr, nullptr},

    {"df_select", 0, nullptr, nullptr},

    {"df_ctx", 0, nullptr, nullptr},

    {"cm_gdn", 0, nullptr, nullptr},

    {"cm_conv", 0, nullptr, nullptr},

    {"cm_kv", 0, nullptr, nullptr},

    {"cm_idx", 0, nullptr, nullptr},

    {"pf_moe", 0, nullptr, nullptr},

    {"pf_gdn", 0, nullptr, nullptr},

    {"pf_qsa", 0, nullptr, nullptr},
};
static_assert(sizeof(FP_KIND_INFO) / sizeof(FP_KIND_INFO[0]) == fp::KIND_COUNT, "one FP_KIND_INFO row per kind");

constexpr uint64_t FPK_SEED = 47;
constexpr int FPK_T[] = {1, 2, 4, 8, 16, 64};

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

// A built kind: device against fp_ref_<kind> at each supported T, then token 0 in every slot of a flat step against T = 1.
static Res fpk_kind(Ctx& x, uint32_t k, const FpKindInfo& ki) {
    Res r;
    uint32_t worst = 0;
    bool aborted = false, shape = true, inv = true;
    float mx = 0, t1 = 0;
    std::string tested;
    std::vector<uint8_t> base;  // the T = 1 device output
    for (int T : FPK_T) {
        fp::FpCase cs(T, false);
        const fp::FpStage st = ki.fill(cs, FPK_SEED);
        if (st.n_tasks == 0) continue;
        if (st.kind != k) throw Fail{"fill returned another kind"};
        const fp::FpOut o = ki.out(cs.c);
        float ms = 0;
        uint32_t ab = 0;
        const std::vector<uint8_t> got = fpk_run(x, cs, st, o, T == 1, ms, ab);
        fp::fp_ref_stage(&cs.c, &st);
        aborted = aborted || ab != 0 || cs.io.abort != 0;
        worst = std::max(worst, fp::fp_max_ulp(o, got.data()));
        mx = std::max(mx, ms);
        tested += (tested.empty() ? "" : ", ") + std::to_string(T);
        shape = shape && o.rows == (uint32_t)T;
        const size_t row = o.cols * fp::fp_elem_bytes(o.elem);
        if (T == 1) {
            t1 = ms;
            base.assign(got.begin(), got.begin() + (ptrdiff_t)std::min(row, got.size()));
            continue;
        }
        for (int s = 0; s < T && !base.empty(); ++s) {
            fp::FpCase ci(T, true);
            for (int j = 0; j < T; ++j) ci.tok[j] = j == s ? 0 : 1000 + j;
            const fp::FpStage si = ki.fill(ci, FPK_SEED);
            const fp::FpOut oi = ki.out(ci.c);
            float ms2 = 0;
            uint32_t ab2 = 0;
            const std::vector<uint8_t> g = fpk_run(x, ci, si, oi, false, ms2, ab2);
            mx = std::max(mx, ms2);
            aborted = aborted || ab2 != 0;
            inv = inv && oi.cols * fp::fp_elem_bytes(oi.elem) == base.size() && g.size() >= (size_t)(s + 1) * base.size() &&
                  std::memcmp(g.data() + (size_t)s * base.size(), base.data(), base.size()) == 0;
        }
    }
    r.m.b("built", true).raw("t", "[" + tested + "]").i("max_ulp", worst).i("ulp_bound", ki.max_ulp);
    if (base.empty()) r.m.raw("invariant", "null");  // no T = 1 output to compare with
    else r.m.b("invariant", inv);
    r.m.f("max_launch_ms", mx).f("stage_us", base.empty() ? NAN : t1 * 1000.0);
    r.pass = !tested.empty() && !aborted && shape && worst <= ki.max_ulp && (base.empty() || inv) && mx <= 250;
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
        const fp::FpStage st{k, 0, q4amd::TAPE_NO_DEP, 1, {}};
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
        built += ki.fill != nullptr;
        if (!kr.pass) failed += (failed.empty() ? "" : ", ") + jstr(ki.name);
        emit(std::string("fpk.") + ki.name, kr);
    }
    Res r;
    r.m.i("kinds", fp::KIND_COUNT).i("built", built).raw("failed", "[" + failed + "]");
    r.pass = failed.empty();
    return r;
}
