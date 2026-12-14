// Host test for csrc/amd/compat_int.hpp against per-byte scalar references.
#include <cstdint>
#include <cstdio>
#include <random>
#include <vector>

#include "amd/compat_int.hpp"

static int g_fail = 0;
#define CHECK(cond, msg) do { if (!(cond)) { std::fprintf(stderr, "FAIL: %s (%s:%d)\n", msg, __FILE__, __LINE__); ++g_fail; } } while (0)

static uint32_t bytev(uint32_t x, int i) { return (x >> (8 * i)) & 0xFFu; }

static uint32_t ref_perm(uint32_t x, uint32_t y, uint32_t s) {
    const uint64_t v = ((uint64_t)y << 32) | x;
    uint32_t r = 0;
    for (int i = 0; i < 4; ++i) r |= (uint32_t)((v >> (8 * ((s >> (4 * i)) & 7))) & 0xFFu) << (8 * i);
    return r;
}
static uint32_t ref_add(uint32_t a, uint32_t b) {
    uint32_t r = 0;
    for (int i = 0; i < 4; ++i) r |= ((bytev(a, i) + bytev(b, i)) & 0xFFu) << (8 * i);
    return r;
}
static uint32_t ref_sub(uint32_t a, uint32_t b) {
    uint32_t r = 0;
    for (int i = 0; i < 4; ++i) r |= ((bytev(a, i) - bytev(b, i)) & 0xFFu) << (8 * i);
    return r;
}
static uint32_t ref_eq(uint32_t a, uint32_t b) {
    uint32_t r = 0;
    for (int i = 0; i < 4; ++i) if (bytev(a, i) == bytev(b, i)) r |= 0xFFu << (8 * i);
    return r;
}
static uint32_t ref_dot(uint32_t a, bool as, uint32_t b, bool bs, uint32_t acc) {
    uint32_t r = acc;
    for (int i = 0; i < 4; ++i) {
        const int32_t x = as ? (int32_t)(int8_t)bytev(a, i) : (int32_t)bytev(a, i);
        const int32_t y = bs ? (int32_t)(int8_t)bytev(b, i) : (int32_t)bytev(b, i);
        r += (uint32_t)(x * y);
    }
    return r;
}

static int ref_pop(uint32_t x) { int c = 0; for (; x; x >>= 1) c += (int)(x & 1u); return c; }

int main() {
    using namespace q4amd;
    std::vector<uint32_t> v = {0u, 0xFFFFFFFFu, 0x80808080u, 0x7F7F7F7Fu, 0x00FF00FFu};
    std::mt19937 rng(1234);
    for (int i = 0; i < 1000000; ++i) v.push_back(rng());
    const size_t n = v.size();

    for (size_t i = 0; i < n; ++i) {
        const uint32_t a = v[i], b = v[(i * 7 + 3) % n], c = v[(i * 13 + 5) % n];
        CHECK(byte_perm(a, b, c & 0x7777u) == ref_perm(a, b, c & 0x7777u), "byte_perm");
        CHECK(vadd4(a, b) == ref_add(a, b), "vadd4");
        CHECK(vsub4(a, b) == ref_sub(a, b), "vsub4");
        CHECK(vcmpeq4(a, b) == ref_eq(a, b), "vcmpeq4");
        CHECK(vcmpne4(a, b) == ~ref_eq(a, b), "vcmpne4");
        CHECK(vcmpeq4(a, a) == 0xFFFFFFFFu && vcmpne4(a, a) == 0u, "vcmp self");
        CHECK((uint32_t)dp4a_ss((int)a, (int)b, (int)c) == ref_dot(a, true, b, true, c), "dp4a_ss");
        CHECK((uint32_t)dp4a_us(a, (int)b, (int)c) == ref_dot(a, false, b, true, c), "dp4a_us");
        CHECK(dp4a_uu(a, b, c) == ref_dot(a, false, b, false, c), "dp4a_uu");
        CHECK(popc32(a) == ref_pop(a), "popc32");
        if (g_fail > 20) break;
    }
    for (uint32_t s = 0; s < 65536; ++s) CHECK(byte_perm(0x03020100u, 0x07060504u, s) == ref_perm(0x03020100u, 0x07060504u, s), "byte_perm all selectors");
    CHECK(dp4a_ss((int)0x80808080u, (int)0x80808080u, 5) == 5 + 4 * 16384, "dp4a_ss -128*-128");
    CHECK(ballot32(0xFFFFFFFF00000001ull) == 1u, "ballot32");

    if (g_fail) { std::fprintf(stderr, "%d failures\n", g_fail); return 1; }
    std::printf("compat_int OK\n");
    return 0;
}
