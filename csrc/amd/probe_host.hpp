// Host-compilable parts of checks iu4ord and hwid: the IU4 probe operands, the pairing decode and the hardware id layout report.
#pragma once
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "amd/compat_int.hpp"

namespace q4amd {

// iu4ord tiles: 2p + h pair nibbles (A: 1 in nibble p; B: q, or 15 - q when h = 1, in nibble q); 32 tags rows, 33 columns.
constexpr int IU4_TILES = 34;

// A operand of a lane assumed to feed row r: 16 nibbles, nibble p at bits 4p.
Q4AMD_FN uint64_t iu4_probe_a(int t, int r) { return t < 32 ? 1ull << 4 * (t >> 1) : t == 32 ? (uint64_t)r : 1ull; }

// B operand of a lane assumed to feed column c.
Q4AMD_FN uint64_t iu4_probe_b(int t, int c) {
    if (t < 32) return t & 1 ? 0x0123456789ABCDEFull : 0xFEDCBA9876543210ull;
    return (t == 32 ? 1ull : (uint64_t)c) * 0x1111111111111111ull;
}

struct Iu4Pairing {
    int pair_of[16];           // the B nibble that A's nibble p meets, or -1 when its cell is not one single product
    bool pairs_same_position;  // pair_of[p] == p for every p
    bool is_permutation;       // pair_of holds each of 0 to 15 once
    bool cells_uniform;        // every cell of each pairing tile equals the tile's first cell
    bool lanes_as_assumed;     // A lane r feeds row r and B lane c column c, read at D lane l, element i: row 2i + l / 16, column l % 16
};

// d holds IU4_TILES tiles of 32 lanes x 8 elements, as k_amd_iu4_probe stores them.
inline Iu4Pairing iu4_pairing(const int32_t* d) {
    Iu4Pairing r{};
    r.pairs_same_position = r.is_permutation = r.cells_uniform = r.lanes_as_assumed = true;
    bool seen[16] = {};
    for (int p = 0; p < 16; ++p) {
        const int32_t* t1 = d + 2 * p * 256;
        const int32_t* t2 = t1 + 256;
        for (int j = 0; j < 256; ++j) r.cells_uniform = r.cells_uniform && t1[j] == t1[0] && t2[j] == t2[0];
        const int64_t v1 = t1[0], v2 = t2[0];
        const int q = v1 >= 0 && v1 <= 15 && v1 + v2 == 15 ? (int)v1 : -1;
        r.pair_of[p] = q;
        r.pairs_same_position = r.pairs_same_position && q == p;
        r.is_permutation = r.is_permutation && q >= 0 && !seen[q];
        if (q >= 0) seen[q] = true;
    }
    for (int l = 0; l < 32; ++l)
        for (int i = 0; i < 8; ++i)
            r.lanes_as_assumed = r.lanes_as_assumed && d[(32 * 32 + l) * 8 + i] == 2 * i + l / 16 && d[(33 * 32 + l) * 8 + i] == l % 16;
    return r;
}

struct HwidRun { int lo, width, distinct; };

struct HwidLayout {
    uint32_t field_or, field_and, varying_mask;  // OR and AND of every value; varying_mask = field_or & ~field_and
    int distinct_values;
    std::vector<HwidRun> runs;  // each run of adjacent varying bits, lowest first, with its number of distinct field values
    bool stable;                // with the lowest run masked out, the first and the last `window` launches hold the same set of values
};

inline std::vector<uint32_t> distinct_sorted(std::vector<uint32_t> v) {
    std::sort(v.begin(), v.end());
    v.erase(std::unique(v.begin(), v.end()), v.end());
    return v;
}

// v holds `per` values per launch, launch after launch.
inline HwidLayout hwid_layout(const std::vector<uint32_t>& v, size_t per, size_t window) {
    HwidLayout h{0, v.empty() ? 0u : ~0u, 0, (int)distinct_sorted(v).size(), {}, true};
    for (uint32_t x : v) {
        h.field_or |= x;
        h.field_and &= x;
    }
    h.varying_mask = h.field_or & ~h.field_and;
    int lo = 0;
    while (lo < 32) {
        if (!(h.varying_mask >> lo & 1u)) {
            ++lo;
            continue;
        }
        int w = 0;
        while (lo + w < 32 && (h.varying_mask >> (lo + w) & 1u)) ++w;
        const uint32_t m = w == 32 ? ~0u : (1u << w) - 1u;
        std::vector<uint32_t> f(v.size());
        for (size_t i = 0; i < v.size(); ++i) f[i] = v[i] >> lo & m;
        h.runs.push_back({lo, w, (int)distinct_sorted(f).size()});
        lo += w;
    }
    const uint32_t keep = h.runs.empty() ? ~0u : h.runs[0].width == 32 ? 0u : ~(((1u << h.runs[0].width) - 1u) << h.runs[0].lo);
    const std::ptrdiff_t n = (std::ptrdiff_t)(per ? std::min(window, v.size() / per) * per : 0);
    std::vector<uint32_t> a(v.begin(), v.begin() + n), b(v.end() - n, v.end());
    for (uint32_t& x : a) x &= keep;
    for (uint32_t& x : b) x &= keep;
    h.stable = distinct_sorted(a) == distinct_sorted(b);
    return h;
}

}  // namespace q4amd
