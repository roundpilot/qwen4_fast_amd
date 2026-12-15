// Host test for the cgemm operand decode: staged slots and decoded words equal iq3_unpack on random rows.
#define Q4AMD_WITH_IQ3_TABLES
#include <cstdint>
#include <cstdio>
#include <random>
#include <vector>

#include "amd/cgemm_decode.hpp"

using namespace q4amd;

static int g_fail = 0;
#define CHECK(cond) do { if (!(cond)) { std::fprintf(stderr, "FAIL: %s (%s:%d)\n", #cond, __FILE__, __LINE__); ++g_fail; } } while (0)

int main() {
    std::vector<uint32_t> grid(256), m8(256), g16(512), m16(512);
    cg_tables(grid.data(), m8.data(), g16.data(), m16.data());
    std::mt19937 rng(37);
    // two rows: row 0 has nothing before it, row 1's first slot reads the end of row 0
    std::vector<uint32_t> buf(2 * CG_ROW_WORDS);
    long long words = 0;
    for (int it = 0; it < 2000 && g_fail < 20; ++it) {
        for (uint32_t& v : buf) v = (uint32_t)rng();
        const uint32_t* row = buf.data() + CG_ROW_WORDS * (it & 1);
        const uint8_t* bytes = reinterpret_cast<const uint8_t*>(row);
        for (int kb = 0; kb < 8; ++kb) {
            uint32_t slot[CG_SLOT];
            for (int w = 0; w < CG_SLOT; ++w) slot[w] = cg_slot_word(row, kb, w);
            int8_t m[256];
            uint8_t s2p1[8];
            uint16_t db = 0;
            iq3_unpack(bytes + 98 * kb, m, s2p1, &db);
            CHECK((slot[0] >> 16) == db);
            for (int j = 0; j < 8; ++j)
                for (int g = 0; g < 4; ++g) {
                    const uint32_t qw = slot[1 + 2 * j + (g >> 1)], aux = slot[17 + j];
                    uint32_t w8[2], w16[4];
                    cg_i8_group(qw, aux, g, grid.data(), m8.data(), w8);
                    cg_f16_group(qw, aux, g, g16.data(), m16.data(), w16);
                    for (int i = 0; i < 8; ++i) {
                        const int v = m[32 * j + 8 * g + i];
                        CHECK((int8_t)(uint8_t)(w8[i >> 2] >> (8 * (i & 3))) == v);
                        CHECK((uint16_t)(w16[i >> 1] >> (16 * (i & 1))) == f32_to_f16_rn((float)(s2p1[j] * v)));
                    }
                    words += 6;
                }
        }
    }
    if (g_fail) {
        std::fprintf(stderr, "cgemm decode: %d failures\n", g_fail);
        return 1;
    }
    std::printf("cgemm decode: %lld words OK\n", words);
    return 0;
}
