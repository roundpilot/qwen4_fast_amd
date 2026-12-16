// IQ3_XXS operand decode of the cgemm check's kernels, plain inline code shared with its host test; a row is 8 blocks of 98 B (K = 2,048).
#pragma once
#include <cstdint>

#include "amd/arith_host.hpp"

namespace q4amd {

constexpr int CG_ROW_WORDS = 196;  // one 784-byte row
constexpr int CG_SLOT = 25;        // words per staged block: block byte b at slot byte 2 + b, so qs and the aux words are word-aligned

// Slot word w of block kb of a word-aligned row: block bytes 4w - 2 to 4w + 1; bytes before the row read as 0.
Q4AMD_FN uint32_t cg_slot_word(const uint32_t* row, int kb, int w) {
    const int o = 98 * kb + 4 * w - 2;  // row byte of the word's first byte, 2 past a word boundary when kb is even
    if ((o & 3) == 0) return row[o >> 2];
    return (o < 2 ? 0u : row[(o - 2) >> 2] >> 16) | (row[(o + 2) >> 2] << 16);
}

// Two FP16 products in one word (exact here: integers up to 1,922).
Q4AMD_FN uint32_t cg_hmul2(uint32_t a, uint32_t b) {
#if Q4AMD_DEV
    typedef _Float16 h2_ __attribute__((ext_vector_type(2)));
    return __builtin_bit_cast(uint32_t, __builtin_bit_cast(h2_, a) * __builtin_bit_cast(h2_, b));
#else
    uint32_t r = 0;
    for (int s = 0; s < 32; s += 16)
        r |= (uint32_t)f32_to_f16_rn(f16_to_f32((uint16_t)(a >> s)) * f16_to_f32((uint16_t)(b >> s))) << s;
    return r;
#endif
}

// FP16 bits of 2s + 1 from an aux word's scale, in both halves; an odd integer up to 31 converts exactly by rebiasing.
Q4AMD_FN uint32_t cg_s2p1_h2(uint32_t aux) {
    const uint32_t h = (f32_bits_((float)(2 * (aux >> 28) + 1)) >> 13) - (112u << 10);
    return h | (h << 16);
}

// Signed int8 weights of group g (columns 8g to 8g + 7) of a sub-block, as two words; qw is the slot word holding qs[8j + 4(g >> 1)].
Q4AMD_FN void cg_i8_group(uint32_t qw, uint32_t aux, int g, const uint32_t* grid, const uint32_t* m8, uint32_t out[2]) {
    const uint32_t q = qw >> (16 * (g & 1)), s = (aux >> (7 * g)) & 127u;
    for (int k = 0; k < 2; ++k) {
        const uint32_t m = m8[2 * s + k];  // 0xFF in each negative byte; grid bytes are nonzero, so no carry crosses a byte
        out[k] = (grid[(q >> (8 * k)) & 255u] ^ m) + (m & 0x01010101u);
    }
}

// Folded FP16 operands (2s + 1) * m of group g, as four words of two halves; grid16 holds the grid as FP16 pairs, m16 the sign bits.
Q4AMD_FN void cg_f16_group(uint32_t qw, uint32_t aux, int g, const uint32_t* grid16, const uint32_t* m16, uint32_t out[4]) {
    const uint32_t q = qw >> (16 * (g & 1)), s = (aux >> (7 * g)) & 127u, sc = cg_s2p1_h2(aux);
    for (int p = 0; p < 4; ++p) out[p] = cg_hmul2(grid16[2 * ((q >> (8 * (p >> 1))) & 255u) + (p & 1)], sc) ^ m16[4 * s + p];
}

#ifdef Q4AMD_WITH_IQ3_TABLES
// Device tables: grid words (256), byte masks m8 (128 x 2), FP16 grid pairs grid16 (256 x 2), half sign bits m16 (128 x 4).
inline void cg_tables(uint32_t* grid, uint32_t* m8, uint32_t* grid16, uint32_t* m16) {
    for (int i = 0; i < 256; ++i) {
        grid[i] = q4iq::h_iq3xxs_grid[i];
        for (int p = 0; p < 2; ++p)
            grid16[2 * i + p] = (uint32_t)f32_to_f16_rn((float)((grid[i] >> (16 * p)) & 255u)) |
                                ((uint32_t)f32_to_f16_rn((float)((grid[i] >> (16 * p + 8)) & 255u)) << 16);
    }
    for (int s = 0; s < 128; ++s) {
        m8[2 * s] = m8[2 * s + 1] = 0;
        m16[4 * s] = m16[4 * s + 1] = m16[4 * s + 2] = m16[4 * s + 3] = 0;
        for (int b = 0; b < 8; ++b)
            if ((q4iq::h_ksigns_iq2xs[s] >> b) & 1) {
                m8[2 * s + b / 4] |= 0xFFu << (8 * (b % 4));
                m16[4 * s + b / 2] |= 0x8000u << (16 * (b % 2));
            }
    }
}
#endif

}  // namespace q4amd
