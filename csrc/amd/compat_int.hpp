// Exact integer helpers for CUDA intrinsics, host scalar and HIP device.
#pragma once
#include <cstdint>

#if defined(__HIPCC__)
#define Q4AMD_FN static inline __host__ __device__
#else
#define Q4AMD_FN static inline
#endif

#if defined(__HIP_DEVICE_COMPILE__)
#define Q4AMD_DEV 1
#else
#define Q4AMD_DEV 0
#endif

namespace q4amd {

// Selector nibble n picks byte (n & 7) of {y:x}.
Q4AMD_FN uint32_t byte_perm(uint32_t x, uint32_t y, uint32_t s) {
    const uint64_t v = ((uint64_t)y << 32) | x;
    uint32_t r = 0;
    for (int i = 0; i < 4; ++i) r |= (uint32_t)((v >> (8 * ((s >> (4 * i)) & 7u))) & 0xFFu) << (8 * i);
    return r;
}

Q4AMD_FN uint32_t vadd4(uint32_t a, uint32_t b) {
    return ((a & 0x7F7F7F7Fu) + (b & 0x7F7F7F7Fu)) ^ ((a ^ b) & 0x80808080u);
}

Q4AMD_FN uint32_t vsub4(uint32_t a, uint32_t b) {
    return ((a | 0x80808080u) - (b & 0x7F7F7F7Fu)) ^ ((a ^ ~b) & 0x80808080u);
}

Q4AMD_FN uint32_t vcmpeq4(uint32_t a, uint32_t b) {
    const uint32_t d = a ^ b;
    const uint32_t nz = (((d & 0x7F7F7F7Fu) + 0x7F7F7F7Fu) | d) & 0x80808080u;
    return ((nz ^ 0x80808080u) >> 7) * 0xFFu;
}

Q4AMD_FN uint32_t vcmpne4(uint32_t a, uint32_t b) { return ~vcmpeq4(a, b); }

#if Q4AMD_DEV
Q4AMD_FN int dp4a_ss(int a, int b, int acc) { return __builtin_amdgcn_sudot4(true, a, true, b, acc, false); }
Q4AMD_FN int dp4a_us(unsigned a, int b, int acc) { return __builtin_amdgcn_sudot4(false, (int)a, true, b, acc, false); }
Q4AMD_FN unsigned dp4a_uu(unsigned a, unsigned b, unsigned acc) {
    return (unsigned)__builtin_amdgcn_sudot4(false, (int)a, false, (int)b, (int)acc, false);
}
#else
Q4AMD_FN uint32_t dot4_(uint32_t a, bool as, uint32_t b, bool bs, uint32_t acc) {
    for (int i = 0; i < 4; ++i) {
        const uint32_t x = (a >> (8 * i)) & 0xFFu, y = (b >> (8 * i)) & 0xFFu;
        const int32_t xs = as ? (int32_t)(int8_t)(uint8_t)x : (int32_t)x;
        const int32_t ys = bs ? (int32_t)(int8_t)(uint8_t)y : (int32_t)y;
        acc += (uint32_t)(xs * ys);
    }
    return acc;
}
Q4AMD_FN int dp4a_ss(int a, int b, int acc) { return (int)dot4_((uint32_t)a, true, (uint32_t)b, true, (uint32_t)acc); }
Q4AMD_FN int dp4a_us(unsigned a, int b, int acc) { return (int)dot4_(a, false, (uint32_t)b, true, (uint32_t)acc); }
Q4AMD_FN unsigned dp4a_uu(unsigned a, unsigned b, unsigned acc) { return dot4_(a, false, b, false, acc); }
#endif

Q4AMD_FN uint32_t ballot32(uint64_t m) { return (uint32_t)m; }

Q4AMD_FN int popc32(uint32_t x) {
    x = x - ((x >> 1) & 0x55555555u);
    x = (x & 0x33333333u) + ((x >> 2) & 0x33333333u);
    x = (x + (x >> 4)) & 0x0F0F0F0Fu;
    return (int)((x * 0x01010101u) >> 24);
}

}  // namespace q4amd
