// Host test for the IQ3_XXS integer forms: integer operands are exact, pre-scaled FP16 weights are not (rule K1).
#define Q4AMD_WITH_IQ3_TABLES
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#include "amd/arith_host.hpp"

using namespace q4amd;

static int g_fail = 0;
#define CHECK(cond) do { if (!(cond)) { std::fprintf(stderr, "FAIL: %s (%s:%d)\n", #cond, __FILE__, __LINE__); ++g_fail; } } while (0)

static const int kMags[] = {4, 12, 20, 28, 36, 44, 52, 62};

static void rand_block(std::mt19937& rng, uint8_t* blk) {
    for (int i = 0; i < 98; ++i) blk[i] = (uint8_t)rng();
    const uint16_t d = (uint16_t)((rng() & 0x8000u) | ((8u + rng() % 14u) << 10) | (rng() & 0x3FFu));  // finite, moderate
    blk[0] = (uint8_t)d; blk[1] = (uint8_t)(d >> 8);
}

// ggml's dequantize_row_iq3_xxs, written independently of iq3_unpack.
static void ggml_dequant(const uint8_t* blk, float* y) {
    const float d = f16_from_bits((uint16_t)(blk[0] | (blk[1] << 8)));
    const uint8_t* qs = blk + 2;
    const uint8_t* sas = qs + 64;
    for (int ib = 0; ib < 8; ++ib) {
        uint32_t aux = 0;
        std::memcpy(&aux, sas + 4 * ib, 4);
        const float db = d * (0.5f + (float)(aux >> 28)) * 0.5f;
        for (int l = 0; l < 4; ++l) {
            const uint8_t signs = q4iq::h_ksigns_iq2xs[(aux >> (7 * l)) & 127];
            const uint8_t* g1 = (const uint8_t*)&q4iq::h_iq3xxs_grid[qs[8 * ib + 2 * l + 0]];
            const uint8_t* g2 = (const uint8_t*)&q4iq::h_iq3xxs_grid[qs[8 * ib + 2 * l + 1]];
            for (int j = 0; j < 4; ++j) {
                y[0] = db * g1[j] * (signs & q4iq::h_kmask_iq2xs[j] ? -1.f : 1.f);
                y[4] = db * g2[j] * (signs & q4iq::h_kmask_iq2xs[j + 4] ? -1.f : 1.f);
                ++y;
            }
            y += 4;
        }
    }
}

int main() {
    // operands
    static_assert(32 * 62 * 127 < (1 << 24), "sub-block integer sum is exact in FP32");
    for (int s = 0; s < 16; ++s)
        for (int g : kMags)
            for (int sg : {-1, 1}) {
                const float v = (float)(sg * (2 * s + 1) * g);
                CHECK(f16_exact(v));
                CHECK(std::fabs(v) <= 1922.0f);
                CHECK(bf16_to_f32(f32_to_bf16_rn((float)g)) == (float)g);
            }
    CHECK(bf16_to_f32(f32_to_bf16_rn(31.0f * 62.0f)) != 31.0f * 62.0f);

    std::mt19937 rng(35);
    std::vector<uint8_t> blk(98);

    // unpack against the ggml rule
    for (int n = 0; n < 10000; ++n) {
        rand_block(rng, blk.data());
        int8_t m[256]; uint8_t s2p1[8]; uint16_t db;
        iq3_unpack(blk.data(), m, s2p1, &db);
        float y[256];
        ggml_dequant(blk.data(), y);
        const float d = f16_from_bits(db);
        for (int i = 0; i < 256; ++i) {
            CHECK(std::abs((int)m[i]) <= 62);
            CHECK(d * (0.5f + (float)((s2p1[i >> 5] - 1) / 2)) * 0.5f * (float)m[i] == y[i]);
        }
        for (int b = 0; b < 8; ++b) CHECK(s2p1[b] >= 1 && s2p1[b] <= 31 && (s2p1[b] & 1));
    }

    // int8 form: exact sub-block sums in any order
    for (int n = 0; n < 2000; ++n) {
        rand_block(rng, blk.data());
        int8_t m[256], xq[256]; uint8_t s2p1[8]; uint16_t db; float xs[8], xf[256];
        iq3_unpack(blk.data(), m, s2p1, &db);
        for (int i = 0; i < 256; ++i) xq[i] = (int8_t)((int)(rng() % 255u) - 127);
        for (int b = 0; b < 8; ++b) xs[b] = f16_round((float)(rng() % 1000u + 1u) * 0.001f);
        for (int i = 0; i < 256; ++i) xf[i] = (float)xq[i] * xs[i >> 5];
        for (int b = 0; b < 8; ++b) {
            int64_t ref = 0;
            for (int i = 0; i < 32; ++i) ref += (int64_t)m[32 * b + i] * xq[32 * b + i];
            int perm[32];
            for (int k = 0; k < 4; ++k) {
                for (int i = 0; i < 32; ++i) perm[i] = k == 1 ? 31 - i : k == 2 ? (i * 5) % 32 : i;
                if (k == 3) std::shuffle(perm, perm + 32, rng);
                float f = 0.0f; int q = 0;
                for (int i = 0; i < 32; ++i) { f += (float)m[32 * b + perm[i]] * (float)xq[32 * b + perm[i]]; q += m[32 * b + perm[i]] * xq[32 * b + perm[i]]; }
                CHECK((int64_t)f == ref && f == (float)ref && q == ref);
            }
        }
        const double ref = iq3_dot_f64(blk.data(), xf);
        double mag = 0;
        for (int i = 0; i < 256; ++i) mag += std::fabs((double)f16_from_bits(db) * (double)(s2p1[i >> 5] * m[i]) * 0.25 * xf[i]);
        CHECK(std::fabs((double)iq3_dot_int8(blk.data(), xq, xs) - ref) <= 1e-5 * mag + 1e-30);
    }

    // folded form with integer x is exact in any column order
    for (int n = 0; n < 2000; ++n) {
        rand_block(rng, blk.data());
        int8_t m[256]; uint8_t s2p1[8]; uint16_t db; float x[256];
        iq3_unpack(blk.data(), m, s2p1, &db);
        for (int i = 0; i < 256; ++i) x[i] = (float)((int)(rng() % 31u) - 15);
        int64_t sum = 0;
        for (int i = 0; i < 256; ++i) sum += (int64_t)s2p1[i >> 5] * m[i] * (int64_t)x[i];
        CHECK(std::abs(sum) < (1 << 24));
        const float scale = f16_from_bits(db) * 0.25f;
        CHECK(iq3_dot_folded(blk.data(), x) == (float)sum * scale);
        int perm[256];
        for (int i = 0; i < 256; ++i) perm[i] = i;
        std::shuffle(perm, perm + 256, rng);
        float f = 0.0f;
        for (int i = 0; i < 256; ++i) f += (float)(s2p1[perm[i] >> 5] * m[perm[i]]) * x[perm[i]];
        CHECK(f == (float)sum);
    }

    // row forms: one block equals the block forms; eight blocks fix the chain
    for (int n = 0; n < 10000; ++n) {
        rand_block(rng, blk.data());
        int8_t xq[256]; float xs[8], xh[256];
        for (int i = 0; i < 256; ++i) { xq[i] = (int8_t)((int)(rng() % 255u) - 127); xh[i] = f16_round((float)((int)(rng() % 2001u) - 1000) * 0.01f); }
        for (int b = 0; b < 8; ++b) xs[b] = f16_round((float)(rng() % 1000u + 1u) * 0.001f);
        const float a = iq3_row_int8(blk.data(), 1, xq, xs), b = iq3_dot_int8(blk.data(), xq, xs);
        const float c = iq3_row_folded(blk.data(), 1, xh), e = iq3_dot_folded(blk.data(), xh);
        CHECK(std::memcmp(&a, &b, 4) == 0);
        CHECK(std::memcmp(&c, &e, 4) == 0);
    }
    for (int n = 0; n < 500; ++n) {
        std::vector<uint8_t> row(8 * 98);
        std::vector<float> xh(8 * 256);
        for (int k = 0; k < 8; ++k) rand_block(rng, row.data() + 98 * k);
        for (auto& v : xh) v = (float)((int)(rng() % 31u) - 15);
        float ref = 0.0f;
        for (int k = 0; k < 8; ++k) {
            int8_t m[256]; uint8_t s2p1[8]; uint16_t db;
            iq3_unpack(row.data() + 98 * k, m, s2p1, &db);
            float S = 0.0f;
            for (int i = 255; i >= 0; --i) S += (float)(s2p1[i >> 5] * m[i]) * xh[256 * k + i];
            ref = fmaf(S, f16_from_bits(db) * 0.25f, ref);
        }
        const float got = iq3_row_folded(row.data(), 8, xh.data());
        CHECK(std::memcmp(&got, &ref, 4) == 0);
    }
    for (int g = 0; g < 256; ++g)
        for (int sg = 0; sg < 16; ++sg) {
            int8_t o[4];
            iq3_presigned((uint8_t)g, (uint8_t)sg, o);
            for (int l = 0; l < 4; ++l) {
                const int mag = (int)((q4iq::h_iq3xxs_grid[g] >> (8 * l)) & 0xFFu);
                CHECK(o[l] == ((sg >> l) & 1 ? -mag : mag));
                CHECK(o[l] >= -62 && o[l] <= 62);
            }
        }

    // pre-scaled FP16 weights lose precision over every finite d
    long total = 0, rounded = 0, overflow = 0;
    double max_rel = 0;
    for (uint32_t bits = 0; bits < 0x10000u; ++bits) {
        if (((bits >> 10) & 0x1Fu) == 31u) continue;
        const float d = f16_from_bits((uint16_t)bits);
        if (d == 0.0f) continue;
        for (int s = 0; s < 16; ++s)
            for (int g : kMags) {
                const float w = d * (0.5f + (float)s) * 0.5f * (float)g;
                ++total;
                if (f16_round(w) == w) continue;
                ++rounded;
                if (std::isinf(f16_round(w))) { ++overflow; continue; }
                max_rel = std::max(max_rel, std::fabs((double)f16_round(w) - (double)w) / std::fabs((double)w));
            }
    }
    const double rounded_share = (double)rounded / (double)total;
    std::printf("scaled fp16 weights: rounded_share=%.4f max_rel_err=%.6g overflow=%ld of %ld\n", rounded_share, max_rel, overflow, total);
    CHECK(rounded_share > 0);

    // folded is at least as accurate as scaled FP16 on random blocks
    double e_fold = 0, e_scaled = 0;
    for (int n = 0; n < 10000; ++n) {
        rand_block(rng, blk.data());
        float x[256];
        for (int i = 0; i < 256; ++i) x[i] = f16_round((float)((int)(rng() % 2001u) - 1000) * 0.01f);
        const double ref = iq3_dot_f64(blk.data(), x);
        e_fold += std::fabs((double)iq3_dot_folded(blk.data(), x) - ref);
        e_scaled += std::fabs((double)iq3_dot_scaled_f16(blk.data(), x) - ref);
    }
    std::printf("mean abs err: folded=%.6g scaled_f16=%.6g\n", e_fold / 10000, e_scaled / 10000);
    CHECK(e_fold <= e_scaled);

    // dot2acc: agree on integers, differ on a rounding case
    for (int n = 0; n < 1000; ++n) {
        const float a0 = (float)(int)(rng() % 2001u) - 1000, b0 = (float)(int)(rng() % 2001u) - 1000;
        const float a1 = (float)(int)(rng() % 2001u) - 1000, b1 = (float)(int)(rng() % 2001u) - 1000, acc = (float)(int)(rng() % 20001u) - 10000;
        CHECK(dot2acc_single(acc, a0, b0, a1, b1) == dot2acc_split(acc, a0, b0, a1, b1));
    }
    CHECK(dot2acc_single(1.0f, 1.0f, 0x1p-24f, 1.0f, 0x1p-24f) != dot2acc_split(1.0f, 1.0f, 0x1p-24f, 1.0f, 0x1p-24f));

    if (g_fail) { std::fprintf(stderr, "%d failures\n", g_fail); return 1; }
    std::printf("iq3_exact OK\n");
    return 0;
}
