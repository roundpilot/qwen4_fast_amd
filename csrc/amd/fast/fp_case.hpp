// Host harness for fpk and the stage tests: a one-layer synthetic case owning its buffers, its device relocation, ULP compares.
#pragma once
#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <type_traits>
#include <vector>

#include "amd/fast/fp_types.hpp"

namespace q4amd::fp {

enum FpElem : uint32_t { FP_F32, FP_BF16, FP_I32, FP_I64, FP_I8 };

inline size_t fp_elem_bytes(uint32_t e) { return e == FP_F32 || e == FP_I32 ? 4 : e == FP_BF16 ? 2 : e == FP_I64 ? 8 : 1; }

// The output fpk judges a stage on: rows (a row per token slot) of cols elements at host pointer p inside the case.
struct FpOut { const void* p; uint32_t elem, rows; size_t cols; };

// Distance of element i: ULP for F32 and BF16 (-0 is +0, two NaNs 0, NaN and a number UINT32_MAX), |a - b| for FP_I8, else 0 or UINT32_MAX.
inline uint32_t fp_ulp(uint32_t elem, const void* a, const void* b, size_t i) {
    const size_t n = fp_elem_bytes(elem);
    const uint8_t *pa = static_cast<const uint8_t*>(a) + i * n, *pb = static_cast<const uint8_t*>(b) + i * n;
    if (elem == FP_I8) return (uint32_t)std::abs((int)(int8_t)*pa - (int)(int8_t)*pb);
    if (elem != FP_F32 && elem != FP_BF16) return std::memcmp(pa, pb, n) ? UINT32_MAX : 0;
    uint32_t x = 0, y = 0;
    std::memcpy(&x, pa, n);
    std::memcpy(&y, pb, n);
    const uint32_t sign = elem == FP_F32 ? 0x80000000u : 0x8000u, inf = elem == FP_F32 ? 0x7F800000u : 0x7F80u;
    const bool nx = (x & (sign - 1)) > inf, ny = (y & (sign - 1)) > inf;
    if (nx || ny) return nx && ny ? 0 : UINT32_MAX;
    const auto ord = [sign](uint32_t u) { return (u & sign) ? -(int64_t)(u & (sign - 1)) : (int64_t)u; };
    const int64_t d = ord(x) - ord(y);
    return (uint32_t)std::min<int64_t>(d < 0 ? -d : d, UINT32_MAX);
}

// Worst ULP over an output: o.p holds the host reference, got the device rows.
inline uint32_t fp_max_ulp(const FpOut& o, const void* got) {
    uint32_t w = 0;
    for (size_t i = 0; i < (size_t)o.rows * o.cols; ++i) w = std::max(w, fp_ulp(o.elem, o.p, got, i));
    return w;
}

// An output against its reference: worst ULP (F32, BF16; other integers exact), worst FP_I8 code distance and how many codes differ.
struct FpDiff {
    uint32_t ulp = 0, q = 0;
    uint64_t q_flips = 0;
    bool within(uint32_t max_ulp, uint32_t max_q) const { return ulp <= max_ulp && q <= max_q; }
};

// o.p holds the host reference, got the device rows.
inline FpDiff fp_diff(const FpOut& o, const void* got) {
    FpDiff d;
    for (size_t i = 0; i < (size_t)o.rows * o.cols; ++i) {
        const uint32_t e = fp_ulp(o.elem, o.p, got, i);
        if (o.elem != FP_I8) {
            d.ulp = std::max(d.ulp, e);
        } else {
            d.q = std::max(d.q, e);
            d.q_flips += e != 0;
        }
    }
    return d;
}

struct FpBlock { uint8_t* p; size_t n; };

// A one-layer synthetic case on the host: the structs, every buffer they point to (zeroed, 256-byte aligned) and the step.
struct FpCase {
    std::unique_ptr<FpModel> m = std::make_unique<FpModel>();
    FpScratch s{};
    FpState st{};
    FpIo io{};
    FpCtx c{};
    int64_t* tok = nullptr;  // io.tok_ids [T]: slot i's synthetic inputs are made from (seed, tok[i])
    std::vector<FpBlock> blk;
    std::vector<std::unique_ptr<uint8_t[]>> own;

    // T tokens at position 0, tok[i] = i, parents a chain or, flat, all roots; T over FP_MAX_T is a chain step; scratch is block 0, at s.dims.
    FpCase(int T, bool flat, int max_groups = 4096) {
        c = FpCtx{m.get(), &s, &st, &io, FpStep{}};
        c.step.T = T;
        c.step.chain = T > FP_MAX_T;
        for (int i = 0; i < FP_MAX_T; ++i) c.step.parent[i] = (int8_t)(flat ? -1 : i - 1);
        fp_step_fill(c.step);
        const FpDims d{std::min(T, FP_MAX_T), T, max_groups};
        fp_scratch_bind(s, alloc(fp_scratch_bytes(d)), d);
        tok = alloc_n<int64_t>((size_t)T);
        for (int i = 0; i < T; ++i) tok[i] = i;
        io.tok_ids = tok;
    }
    FpCase(const FpCase&) = delete;
    FpCase& operator=(const FpCase&) = delete;

    uint8_t* alloc(size_t bytes) {
        own.emplace_back(new uint8_t[bytes + 256]());
        uint8_t* p = own.back().get() + (256 - reinterpret_cast<uintptr_t>(own.back().get()) % 256);
        blk.push_back({p, std::max<size_t>(bytes, 1)});
        return p;
    }
    template <class T> T* alloc_n(size_t n) { return reinterpret_cast<T*>(alloc(n * sizeof(T))); }
    // Points w at a new tensor of n rows of row_bytes and returns its bytes to fill.
    uint8_t* tensor(FpW& w, uint32_t type, uint32_t n, uint32_t k, uint32_t row_bytes) {
        uint8_t* p = alloc((size_t)n * row_bytes);
        w = FpW{p, type, n, k, row_bytes};
        return p;
    }
};

// Device address of host pointer p inside block i of the case (dev[i] is that block's copy), or 0 outside every block.
inline uintptr_t fp_case_dev(const FpCase& cs, const std::vector<uintptr_t>& dev, const void* p) {
    const uintptr_t a = reinterpret_cast<uintptr_t>(p);
    for (size_t i = 0; i < cs.blk.size() && i < dev.size(); ++i) {
        const uintptr_t b = reinterpret_cast<uintptr_t>(cs.blk[i].p);
        if (a >= b && a < b + cs.blk[i].n) return dev[i] + (a - b);
    }
    return 0;
}

// Device copies of the case's structs, every pointer moved by fp_case_dev; false with err when one points outside the case.
inline bool fp_relocate(const FpCase& cs, const std::vector<uintptr_t>& dev, FpModel& m, FpScratch& s, FpState& st, FpIo& io,
                        std::string& err) {
    m = *cs.m;
    s = cs.s;
    st = cs.st;
    io = cs.io;
    err.clear();
    const auto mv = [&](auto& p) {
        if (p == nullptr) return;
        const uintptr_t d = fp_case_dev(cs, dev, p);
        if (d == 0) err = "pointer outside the case";
        p = reinterpret_cast<std::remove_reference_t<decltype(p)>>(d);
    };
    fp_each_ptr(m, mv);
    fp_each_ptr(s, mv);
    fp_each_ptr(st, mv);
    fp_each_ptr(io, mv);
    return err.empty();
}

}  // namespace q4amd::fp
