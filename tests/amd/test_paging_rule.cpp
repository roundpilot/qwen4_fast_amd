// Host test for csrc/amd/paging_rule.hpp, with a fake card standing in for the sweep's slab reads.
#include <cstdio>
#include <vector>
#include "amd/paging_rule.hpp"

static int g_fail = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL line %d: %s\n", __LINE__, #c); g_fail++; } } while (0)

// Fake card: slabs read near 900 GB/s; from slow_from on a slab is slow from allocation; slab 1 is evicted from evict_step on.
struct FakeCard {
    size_t slow_from = 1000;
    int evict_step = 1000;
    std::vector<double> rates(size_t n, int step) const {
        std::vector<double> g(n);
        for (size_t s = 0; s < n; ++s) g[s] = s >= slow_from ? 25.0 : s == 1 && step >= evict_step ? 40.0 : 900.0 - 60.0 * (double)(s % 3);
        return g;
    }
};

// The step at which the rule first drops: 4 slabs at step 0, one more per step; -1 if none in 12 steps.
static int sweep(const FakeCard& c, q4amd::PagingRule& r) {
    for (int k = 0; k < 12; ++k)
        if (r.step(c.rates(4 + (size_t)k, k))) return k;
    return -1;
}

int main() {
    using q4amd::PagingRule;
    {
        PagingRule r;  // healthy card with read jitter: no drop
        CHECK(sweep(FakeCard{}, r) == -1);
        CHECK(r.ref == 870.0);  // median of {900, 840, 780, 900}
    }
    {
        PagingRule r;  // slab 7 comes in slow from allocation (step 4); its own first rate is the slow one, so only ref catches it
        FakeCard c;
        c.slow_from = 7;
        CHECK(sweep(c, r) == 4);
        CHECK(r.first.size() == 8 && r.first[7] == 25.0);
    }
    {
        PagingRule r;  // an older slab falls under half of its first rate at step 5
        FakeCard c;
        c.evict_step = 5;
        CHECK(sweep(c, r) == 5);
    }
    {
        PagingRule r;  // a first-step slab far under the median drops at step 0
        CHECK(r.step({800, 900, 1000, 100}));
        CHECK(r.ref == 850.0);
    }
    {
        PagingRule r;  // the cutoff is half of ref, and ref is fixed at the first step
        CHECK(!r.step({1000, 1000, 1000}));
        CHECK(!r.step({1000, 1000, 1000, 501}));
        CHECK(r.ref == 1000.0);
        CHECK(r.step({1000, 1000, 1000, 501, 499}));
    }
    if (g_fail) { std::printf("%d failed\n", g_fail); return 1; }
    std::printf("ok\n");
    return 0;
}
