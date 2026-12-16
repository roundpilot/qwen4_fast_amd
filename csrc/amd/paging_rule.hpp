// The paging sweep's rate rule (Task 40) as pure host C++, so a test can feed it rates.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <vector>

namespace q4amd {

// A slab drops when under half of its own first rate or of ref, the median first rate of the first step's slabs.
struct PagingRule {
    std::vector<double> first;  // each slab's GB/s at the step it was first measured
    double ref = NAN;           // median of the first step's rates; NaN until a step is fed
    // One step's best rates in allocation order, new slabs last; true when any slab drops.
    bool step(const std::vector<double>& g) {
        for (size_t s = first.size(); s < g.size(); ++s) first.push_back(g[s]);
        if (std::isnan(ref) && !first.empty()) {
            std::vector<double> v(first);
            std::sort(v.begin(), v.end());
            const size_t n = v.size();
            ref = n % 2 ? v[n / 2] : (v[n / 2 - 1] + v[n / 2]) / 2;
        }
        bool drop = false;
        for (size_t s = 0; s < g.size(); ++s) drop = drop || g[s] < first[s] / 2 || g[s] < ref / 2;
        return drop;
    }
};

}  // namespace q4amd
