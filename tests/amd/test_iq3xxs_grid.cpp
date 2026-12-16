// Host test: every byte of q4iq::h_iq3xxs_grid is a magnitude the N6 weight map covers.
#include <cstdint>
#include <cstdio>
#include <initializer_list>

constexpr int NGRID_IQ1S = 2048;  // the header expects the engine to define it
#include "ggml_iq_tables_host.hpp"

static int g_fail = 0;
#define CHECK(cond) do { if (!(cond)) { std::fprintf(stderr, "FAIL: %s (%s:%d)\n", #cond, __FILE__, __LINE__); ++g_fail; } } while (0)

int main() {
    const int mags[] = {4, 12, 20, 28, 36, 44, 52, 62};
    int n62 = 0;
    for (uint32_t w : q4iq::h_iq3xxs_grid)
        for (int b = 0; b < 4; ++b) {
            const int g = (int)((w >> (8 * b)) & 0xFFu);
            bool ok = false;
            for (int m : mags) ok = ok || g == m;
            CHECK(ok);
            n62 += g == 62;
        }
    for (int g : mags)
        for (int s : {-1, 1}) {
            const int w = s * g, k = g == 62 ? 7 : (g - 4) / 8, m = s > 0 ? k : -k - 1, e = (w == 62) - (w == -62);
            CHECK(w == 8 * m + 4 + 2 * e);
            CHECK(-8 <= m && m <= 7);
        }
    std::printf("iq3xxs_grid 62 bytes: %d\n", n62);
    if (g_fail) { std::fprintf(stderr, "%d failures\n", g_fail); return 1; }
    std::printf("iq3xxs_grid OK\n");
    return 0;
}
