// Host test for csrc/amd/defaults_amd.hpp.
#include <cstdio>
#include <cstdint>
#include "amd/defaults_amd.hpp"

static int g_fail = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL line %d: %s\n", __LINE__, #c); g_fail++; } } while (0)

int main() {
    using namespace q4amd;
    const uint64_t GiB = 1ull << 30, MiB = 1ull << 20;
    CHECK(kv_mode_default(65536) == 1);
    CHECK(kv_mode_default(65537) == 2);
    CHECK(kv_mode_default(524288) == 2);
    for (long long n : {256, 512, 1024, 2048, 4096, 8192}) CHECK(pf_chunk_valid(n));
    for (long long n : {0, 64, 3000, 16384, -4096}) CHECK(!pf_chunk_valid(n));
    CHECK(ple_io_allowed("direct"));
    CHECK(!ple_io_allowed("ram"));
    CHECK(!ple_io_allowed(""));
    CHECK(std::string(ple_io_default()) == "direct");
    CHECK(VRAM_RESERVE_MIB == 1024);
    CHECK(WANT_HYBRID == false);
    CHECK(BANDS[0].max_seq == 65536 && BANDS[0].kv_mode == 1 && BANDS[0].need_gib == 21.1);
    CHECK(BANDS[1].max_seq == 262144 && BANDS[1].kv_mode == 2 && BANDS[1].need_gib == 21.9);
    CHECK(BANDS[2].max_seq == 524288 && BANDS[2].kv_mode == 2 && BANDS[2].need_gib == 22.3);
    CHECK(ALLOC_GRANULE == 64 * 1024);
    for (const BandPlan& b : BANDS) {
        const uint64_t raw = (uint64_t)(b.need_gib * (double)GiB), need = band_need_bytes(b.need_gib);
        CHECK(raw % ALLOC_GRANULE != 0);  // so the rounding below is exercised
        CHECK(need % ALLOC_GRANULE == 0 && need >= raw && need - raw < ALLOC_GRANULE);
        // r4 allocates the plan rounded down to the granule, so a band that fits has no shortfall
        CHECK((plan_alloc_bytes(48 * GiB, b.need_gib) & ~(ALLOC_GRANULE - 1)) == need);
    }
    CHECK(plan_alloc_bytes(24 * GiB, 21.1) == band_need_bytes(21.1));
    CHECK(plan_alloc_bytes(20 * GiB, 21.9) == 19 * GiB);
    CHECK(plan_alloc_bytes(512 * MiB, 21.1) == 0);
    CHECK(plan_alloc_bytes(1024 * MiB, 21.1) == 0);
    if (g_fail) { std::printf("%d failed\n", g_fail); return 1; }
    std::printf("ok\n");
    return 0;
}
