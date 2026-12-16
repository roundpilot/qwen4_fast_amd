// Check paging (Task 40): WDDM paging threshold sweep, past the VRAM reserve by design; runs only with --allow-overcommit.
#pragma once

#include "amd/paging_rule.hpp"

#include "amd/dxgi_budget.hpp"

// Fills 256 MiB slabs up to --paging-from-mib of card usage, then adds one per step up to --paging-to-mib; each step streams every slab.
static Res paging(Ctx& x) {
    Res r;
    hipDeviceProp_t p{};
    HIPCK(hipGetDeviceProperties(&p, x.dev));
    const DxgiBudget dx(p);
    const size_t from = (size_t)x.paging_from_mib * MIB, to = (size_t)x.paging_to_mib * MIB;
    const long long reserve = q4amd::VRAM_RESERVE_MIB;
    std::vector<DMem> slabs;
    q4amd::PagingRule rule;  // drop under half of a slab's first rate or of the first step's median
    std::string tot, gmin, slow, bud, use;
    auto add = [](std::string& s, const std::string& v) { s += (s.empty() ? "" : ", ") + v; };
    bool sum_ok = true;
    const char* stop = "end";
    long long thr = -1, total0 = -1;  // total MiB at the last step with no stop condition, and at the first step
    int steps = 0;
    for (;;) {
        size_t fr = 0, cap = 0;
        HIPCK(hipMemGetInfo(&fr, &cap));
        if (std::max(cap - fr, slabs.size() * SLAB) + SLAB > to) break;  // own slabs bound it too, should usage miss them
        try {
            slabs.emplace_back(SLAB);
        } catch (const Fail&) {
            (void)hipGetLastError();  // clear the failed hipMalloc for any later check
            stop = "alloc_failed";
            break;
        }
        HIPCK(hipMemset(slabs.back().p, 1, SLAB));
        HIPCK(hipMemGetInfo(&fr, &cap));
        if (cap - fr < from) continue;
        const long long total = (long long)((cap - fr) / MIB);
        std::vector<float> best(slabs.size(), INFINITY);
        for (int k = 0; k < 3; ++k)
            for (size_t s = 0; s < slabs.size(); ++s) best[s] = std::min(best[s], stream_sum(x, slabs[s].p, SLAB, sum_ok));
        std::vector<double> rates(slabs.size());
        for (size_t s = 0; s < slabs.size(); ++s) rates[s] = (double)SLAB / (best[s] * 1e6);
        const bool drop = rule.step(rates);
        const size_t lo = (size_t)(std::min_element(rates.begin(), rates.end()) - rates.begin());
        const double rate = rates[lo];
        char g[32];
        std::snprintf(g, sizeof g, "%.6g", rate);
        uint64_t b = 0, u = 0;
        const bool q = dx.query(b, u);
        if (steps++ == 0) total0 = total;
        add(tot, std::to_string(total));
        add(gmin, std::isfinite(rate) ? g : "null");
        add(slow, std::to_string(lo));
        add(bud, q ? std::to_string(b / MIB) : "null");
        add(use, q ? std::to_string(u / MIB) : "null");
        if (drop || (q && u > b)) {
            stop = drop ? "rate_drop" : "over_budget";
            break;
        }
        thr = total;
    }
    slabs.clear();
    // with no good step the threshold is under the first step's total, which settles a bar that total can't clear
    auto meets = [&](long long bar) -> std::string {
        if (thr >= 0) return thr - reserve >= bar ? "true" : "false";
        return total0 >= 0 && total0 - reserve <= bar ? "false" : "null";
    };
    const bool has_dx = std::strcmp(dx.match, "none") != 0;
    r.m.raw("threshold_mib", thr >= 0 ? std::to_string(thr) : "null").raw("usable_mib", thr >= 0 ? std::to_string(thr - reserve) : "null")
        .str("stop_reason", stop).i("steps", steps).raw("total_mib", "[" + tot + "]").raw("gbps_min", "[" + gmin + "]")
        .f("gbps_ref", rule.ref).raw("slow_slab", "[" + slow + "]").raw("dxgi_budget_mib", has_dx ? "[" + bud + "]" : "null")
        .raw("dxgi_usage_mib", has_dx ? "[" + use + "]" : "null").str("dxgi_match", dx.match)
        .raw("meets_512k", meets(21811)).raw("meets_1m", meets(22221));  // 21.3 and 21.7 GiB: section 5's high figures
    r.pass = sum_ok && x.longest <= 250;
    return r;
}
