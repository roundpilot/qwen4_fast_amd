// Host test (Task 48a): a TU that already has NGRID_IQ1S defines Q4AMD_HAVE_NGRID_IQ1S before any fast header; it compiles and links.
#include <cstdint>
#include <cstdio>

constexpr int NGRID_IQ1S = 2048;  // the TU's own, as the host tables header expects of its includer
#define Q4AMD_HAVE_NGRID_IQ1S
#include "amd/fast/fp_dec.hpp"

using namespace q4amd::fp;

int main() {
    int fail = 0;
    fail += sizeof(q4iq::h_iq1s_grid_gpu) != sizeof(uint32_t) * NGRID_IQ1S;
    // d = 1, every grid index, sign and scale 0: weight 31 is byte 3 of grid entry 0
    uint8_t blk[110] = {0x00, 0x3C};
    FpSub o{};
    fail += fp_dec_sub(q4iq::GGML_TYPE_IQ3_XXS, blk, 0, &o) != 0 || o.q[31] != (int8_t)(q4iq::h_iq3xxs_grid[0] >> 24) || o.dw != 0.25f;
    fail += fp_dec_sub(q4iq::GGML_TYPE_IQ3_S, blk, 0, &o) != 0 || o.q[31] != (int8_t)(q4iq::h_iq3s_grid[0] >> 24) || o.dw != 1.0f;
    if (fail) { std::printf("%d failures\n", fail); return 1; }
    std::printf("fp_tables_tu OK\n");
    return 0;
}
