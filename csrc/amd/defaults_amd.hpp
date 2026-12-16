// AMD build defaults as pure host functions (no HIP types).
#pragma once
#include <cstdint>
#include <string>

namespace q4amd {

constexpr int VRAM_RESERVE_MIB = 1024;
constexpr bool WANT_HYBRID = false;

// kv_mode: 1 = INT8, 2 = INT4.
inline int kv_mode_default(int max_seq) { return max_seq <= 65536 ? 1 : 2; }

inline bool pf_chunk_valid(long long n) {
    return n == 256 || n == 512 || n == 1024 || n == 2048 || n == 4096 || n == 8192;
}

inline const char* ple_io_default() { return "direct"; }

inline bool ple_io_allowed(const std::string& v) {
    if (v == "direct") return true;
#ifdef Q4_AMD_PLE_RAM_OK
    if (v == "ram") return true;
#endif
    return false;
}

struct BandPlan { const char* name; int max_seq; int kv_mode; double need_gib; };

inline const BandPlan BANDS[3] = {
    {"64k", 65536, 1, 21.1},
    {"256k", 262144, 2, 21.9},
    {"512k_mixed", 524288, 2, 22.3},
};

constexpr uint64_t ALLOC_GRANULE = 64 << 10;  // selftest r4 allocates in multiples of this

// A band's need in bytes, rounded up to ALLOC_GRANULE.
inline uint64_t band_need_bytes(double need_gib) {
    const uint64_t n = (uint64_t)(need_gib * (double)(1ull << 30));
    return (n + ALLOC_GRANULE - 1) & ~(ALLOC_GRANULE - 1);
}

constexpr int REF_BLAS_SCRATCH_MIB = 288;  // the reference's FP32 BLAS scratch, counted in every band

// A band's whole need for the reference: its model need plus the BLAS scratch.
inline uint64_t band_total_bytes(const BandPlan& b) { return band_need_bytes(b.need_gib + REF_BLAS_SCRATCH_MIB / 1024.0); }

inline uint64_t plan_alloc_bytes(uint64_t free_bytes, double need_gib) {
    const uint64_t reserve = (uint64_t)VRAM_RESERVE_MIB << 20;
    if (free_bytes <= reserve) return 0;
    const uint64_t need = band_need_bytes(need_gib);
    const uint64_t avail = free_bytes - reserve;
    return need < avail ? need : avail;
}

// Decision 8: min(HIP free, DXGI budget - usage) less the reserve, never below 0.
inline uint64_t fp_budget_bytes(uint64_t hip_free, bool has_dxgi, uint64_t dxgi_budget, uint64_t dxgi_usage) {
    uint64_t avail = hip_free;
    if (has_dxgi) {
        const uint64_t d = dxgi_budget > dxgi_usage ? dxgi_budget - dxgi_usage : 0;
        if (d < avail) avail = d;
    }
    const uint64_t reserve = (uint64_t)VRAM_RESERVE_MIB << 20;
    return avail > reserve ? avail - reserve : 0;
}

struct KvPick { int mode; const char* reason; };  // mode 0 is a refusal

// req_mode 0 = no --kv. A flag is never overridden; otherwise INT8 to 512K when it fits, else INT4 when it fits, else a refusal.
inline KvPick fp_kv_pick(int req_mode, int max_seq, uint64_t need_int8, uint64_t need_int4, uint64_t budget) {
    if (req_mode == 1 || req_mode == 2) return {(req_mode == 1 ? need_int8 : need_int4) <= budget ? req_mode : 0, "flag"};
    const bool int8_default = max_seq <= 524288;
    if (int8_default && need_int8 <= budget) return {1, "default"};
    if (need_int4 <= budget) return {2, int8_default ? "fit" : "default"};
    return {0, "none fits"};
}

}  // namespace q4amd
