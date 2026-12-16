// Host test (Task 48a): fp_dec.hpp in engine_iq.cu's include order, where arith_host.hpp comes first without the tables.
#include <cstdint>
#include <cstdio>

#include "amd/arith_host.hpp"  // engine_iq.cu gets it first, from amd/compat_hip.hpp
#define __device__
#include "ggml_iq_tables.cuh"  // the engine's tables, with q4iq::NGRID_IQ1S
#undef __device__
#include "ggml_iq_tables_host.hpp"  // as cpu_moe_iq.hpp includes it
using namespace q4iq;  // as engine_iq.cu does
#define Q4AMD_HAVE_NGRID_IQ1S  // Task 62's line before the fast includes
#include "amd/fast/fp_dec.hpp"

int main() {
    int fail = 0;
    // d = 1, every grid index, sign and scale 0: weight 31 is byte 3 of grid entry 0
    uint8_t blk[110] = {0x00, 0x3C};
    q4amd::fp::FpSub o{};
    fail += q4amd::fp::fp_dec_sub(GGML_TYPE_IQ3_XXS, blk, 0, &o) != 0 || o.q[31] != (int8_t)(iq3xxs_grid[0] >> 24) || o.dw != 0.25f;
    fail += q4amd::fp::fp_dec_sub(GGML_TYPE_IQ3_S, blk, 0, &o) != 0 || o.q[31] != (int8_t)(iq3s_grid[0] >> 24) || o.dw != 1.0f;
    if (fail) { std::printf("%d failures\n", fail); return 1; }
    std::printf("fp_engine_tu OK\n");
    return 0;
}
