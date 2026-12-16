// Host test for csrc/amd/fast/fp_dec.hpp (Tasks 48, 48a): integer decode per GGML type, bit for bit against the dequantisers; the tile-major layout.
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>  // gguf_trunk.hpp uses std::atoi
#include <cstring>
#include <initializer_list>
#include <random>
#include <vector>

#include "amd/fast/fp_dec.hpp"
#include "gguf_trunk.hpp"

using namespace q4amd::fp;
using namespace q4iq;

static int g_fail = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL line %d: %s\n", __LINE__, #c); g_fail++; } } while (0)

static const uint32_t kInt[] = {GGML_TYPE_Q8_0, GGML_TYPE_Q6_K, GGML_TYPE_Q5_K, GGML_TYPE_Q4_K,
                                GGML_TYPE_IQ4_XS, GGML_TYPE_IQ4_NL, GGML_TYPE_Q4_0, GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ3_S};
constexpr int NB = 4;                  // blocks per test row, so sub indices cross blocks
constexpr int ROWS = 4096 / NB;        // 4,096 blocks per type

static uint32_t bits(float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; }
static bool same(const FpSub& a, const FpSub& b) {  // members only: padding is unspecified
    return std::memcmp(a.q, b.q, 32) == 0 && bits(a.dw) == bits(b.dw) && bits(a.mw) == bits(b.mw) && a.n == b.n && a.q_unsigned == b.q_unsigned;
}
static void put_f16(uint8_t* p, uint32_t h) { p[0] = (uint8_t)h; p[1] = (uint8_t)(h >> 8); }

// Any finite FP16: zero, subnormal or normal, either sign.
static uint32_t rand_f16(std::mt19937& rng) {
    const uint32_t h = rng() & 0xFFFFu;
    return ((h >> 10) & 31u) == 31u ? h ^ 0x4000u : h;
}

// nblk random blocks of type t with finite FP16 scales.
static std::vector<uint8_t> rand_row(std::mt19937& rng, uint32_t t, size_t nblk = NB) {
    const size_t bb = ggml_type_size(t);
    std::vector<uint8_t> r(nblk * bb);
    for (auto& b : r) b = (uint8_t)rng();
    for (size_t k = 0; k < nblk; ++k) {
        uint8_t* b = r.data() + k * bb;
        put_f16(t == GGML_TYPE_Q6_K ? b + 208 : b, rand_f16(rng));
        if (t == GGML_TYPE_Q4_K || t == GGML_TYPE_Q5_K) put_f16(b + 2, rand_f16(rng));
    }
    return r;
}

static void test_each_type_matches_dequant_block() {
    std::mt19937 rng(48);
    std::vector<float> x(256);
    for (auto& v : x) v = (float)((int)(rng() % 20001u) - 10000) * 0.0137f;
    for (uint32_t t : kInt) {
        if (t == GGML_TYPE_IQ3_S) continue;  // gguf_trunk has no IQ3_S dequant: test_iq3s_matches_dequant_block
        const int n = fp_sub_len(t), bw = (int)ggml_blck_size(t), bb = (int)ggml_type_size(t);
        long bad = 0;
        for (int it = 0; it < ROWS; ++it) {
            const std::vector<uint8_t> row = rand_row(rng, t);
            std::vector<float> w(NB * bw);
            for (int s = 0; s < NB * bw / n; ++s) {
                FpSub o{};
                if (fp_dec_sub(t, row.data(), s, &o) != 0) { ++bad; continue; }
                // a block anywhere, as a repacked layout would place it: fp_dec_blk gives the same bytes
                const int per = bw / n;
                uint8_t lone[1 + 256];
                std::memcpy(lone + 1, row.data() + (s / per) * bb, bb);
                FpSub ob{};
                bad += fp_dec_blk(t, lone + 1, s % per, &ob) != 0;
                bad += !same(o, ob);
                for (int i = 0; i < n; ++i) {
                    const float v = (float)o.q[i] * o.dw;  // two statements: no contraction on any host compiler
                    w[s * n + i] = v - o.mw;
                }
            }
            for (int k = 0; k < NB; ++k) {
                const uint8_t* blk = row.data() + k * bb;
                const float* wk = w.data() + k * bw;
                if (t == GGML_TYPE_IQ3_XXS) {  // every product is exact in float64, so the ascending sums agree to the bit
                    double acc = 0;
                    for (int i = 0; i < 256; ++i) acc += (double)wk[i] * (double)x[i];
                    bad += acc != q4amd::iq3_dot_f64(blk, x.data());
                } else {
                    float ref[256];
                    gguf_trunk::dequant_block(ref, blk, t);
                    for (int i = 0; i < bw; ++i) bad += bits(wk[i]) != bits(ref[i]);
                }
            }
        }
        if (bad) std::printf("type %u: %ld mismatches\n", t, bad);
        CHECK(bad == 0);
    }
}

static void test_iq3_codes_equal_iq3_unpack() {
    std::mt19937 rng(4801);
    long bad = 0;
    for (int it = 0; it < ROWS; ++it) {
        const std::vector<uint8_t> row = rand_row(rng, GGML_TYPE_IQ3_XXS);
        for (int k = 0; k < NB; ++k) {
            int8_t m[256]; uint8_t s2p1[8]; uint16_t db;
            q4amd::iq3_unpack(row.data() + 98 * k, m, s2p1, &db);
            const float d = q4amd::f16_to_f32(db);
            for (int j = 0; j < 8; ++j) {
                FpSub o{};
                bad += fp_dec_sub(GGML_TYPE_IQ3_XXS, row.data(), 8 * k + j, &o) != 0;
                bad += std::memcmp(o.q, m + 32 * j, 32) != 0;
                bad += bits(o.dw) != bits(d * (float)s2p1[j] / 4.0f);
            }
        }
    }
    CHECK(bad == 0);
    // Every non-NaN d and every 4-bit scale: dw is d * (2s + 1) / 4 to the bit.
    uint8_t blk[98] = {};
    long bad_dw = 0;
    for (uint32_t h = 0; h < 65536; ++h) {
        if ((h & 0x7C00u) == 0x7C00u && (h & 0x3FFu)) continue;
        put_f16(blk, h);
        for (uint32_t s = 0; s < 16; ++s) {
            blk[2 + 64 + 3] = (uint8_t)(s << 4);  // top nibble of sub-block 0's aux word
            FpSub o{};
            fp_dec_sub(GGML_TYPE_IQ3_XXS, blk, 0, &o);
            bad_dw += bits(o.dw) != bits(q4amd::f16_to_f32((uint16_t)h) * (float)(2 * s + 1) / 4.0f);
        }
    }
    CHECK(bad_dw == 0);
}

static void test_integer_ranges() {
    struct R { uint32_t t; int lo, hi; };
    const R rs[] = {{GGML_TYPE_Q8_0, -128, 127}, {GGML_TYPE_Q6_K, -32, 31}, {GGML_TYPE_Q5_K, 0, 31}, {GGML_TYPE_Q4_K, 0, 15},
                    {GGML_TYPE_IQ4_XS, -127, 113}, {GGML_TYPE_IQ4_NL, -127, 113}, {GGML_TYPE_Q4_0, -8, 7}, {GGML_TYPE_IQ3_XXS, -62, 62}};
    std::mt19937 rng(4802);
    for (const R& r : rs) {
        const bool k_min = r.t == GGML_TYPE_Q4_K || r.t == GGML_TYPE_Q5_K;
        const int n = fp_sub_len(r.t), subs = NB * (int)ggml_blck_size(r.t) / n;
        int lo = 999, hi = -999;
        long bad = 0;
        for (int it = 0; it < ROWS; ++it) {
            const std::vector<uint8_t> row = rand_row(rng, r.t);
            for (int s = 0; s < subs; ++s) {
                FpSub o{};
                bad += fp_dec_sub(r.t, row.data(), s, &o) != 0;
                bad += o.n != n || o.q_unsigned != (k_min ? 1 : 0);
                if (!k_min) bad += bits(o.mw) != 0;
                for (int i = 0; i < 32; ++i) {
                    if (i >= n) { bad += o.q[i] != 0; continue; }
                    lo = o.q[i] < lo ? o.q[i] : lo;
                    hi = o.q[i] > hi ? o.q[i] : hi;
                    // Q8_0's q is the stored int8, -128 included
                    if (r.t == GGML_TYPE_Q8_0) bad += o.q[i] != (int8_t)row[34 * s + 2 + i];
                    else bad += o.q[i] < -127;
                }
            }
        }
        if (bad || lo != r.lo || hi != r.hi) std::printf("type %u: range [%d, %d], %ld bad\n", r.t, lo, hi, bad);
        CHECK(bad == 0 && lo == r.lo && hi == r.hi);
    }
}

// Contract: mw is GGML's dmin * m, kept positive; the chain subtracts it: fmaf(sum, dw * xs, acc), then fmaf(xsum, -(mw * xs), acc).
static void test_min_term_is_subtracted() {
    std::mt19937 rng(4803);
    for (uint32_t t : {GGML_TYPE_Q4_K, GGML_TYPE_Q5_K}) {
        const int bb = (int)ggml_type_size(t);
        long bad = 0, wrong_ok = 0, subs = 0;
        for (int it = 0; it < ROWS; ++it) {
            const std::vector<uint8_t> row = rand_row(rng, t);
            for (int s = 0; s < NB * 8; ++s, ++subs) {
                FpSub o{};
                bad += fp_dec_sub(t, row.data(), s, &o) != 0;
                float deq[256];
                gguf_trunk::dequant_block(deq, row.data() + (s >> 3) * bb, t);
                const float xs = (float)(1 + rng() % 1000) * 0.001f;
                int sum = 0, xsum = 0;
                double ref = 0, mag = 0;
                for (int i = 0; i < 32; ++i) {
                    const int xq = (int)(rng() % 255u) - 127;
                    sum += o.q[i] * xq;
                    xsum += xq;
                    const double p = (double)deq[32 * (s & 7) + i] * xq * xs;
                    ref += p;
                    mag += std::fabs(p);
                }
                const float acc = std::fma((float)sum, o.dw * xs, 0.0f);
                const float right = std::fma((float)xsum, -(o.mw * xs), acc), wrong = std::fma((float)xsum, o.mw * xs, acc);
                const double tol = 1e-6 * (std::fabs((double)o.dw * xs * sum) + std::fabs((double)o.mw * xs * xsum) + mag);
                bad += !(std::fabs(right - ref) <= tol);
                wrong_ok += std::fabs(wrong - ref) <= tol;
            }
        }
        if (bad) std::printf("type %u: %ld chains off the dequant\n", t, bad);
        CHECK(bad == 0);
        CHECK(wrong_ok < subs / 2);  // the sign is observable on this data
    }
}

static void test_unknown_type_is_refused() {
    std::vector<uint8_t> row(1024, 0x5A);
    FpSub o, keep;
    std::memset(&keep, 0xA5, sizeof keep);
    for (uint32_t t : {GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ2_XS, GGML_TYPE_IQ2_S, GGML_TYPE_IQ1_M}) {
        std::memcpy(&o, &keep, sizeof o);
        CHECK(fp_dec_sub(t, row.data(), 0, &o) == -1);
        CHECK(std::memcmp(&o, &keep, sizeof o) == 0);
        CHECK(!fp_type_known(t) && !fp_type_float(t) && fp_sub_len(t) == 0);
        CHECK(fp_dec_blk(t, row.data(), 0, &o) == -1 && std::memcmp(&o, &keep, sizeof o) == 0);
    }
    for (uint32_t t : {GGML_TYPE_F32, GGML_TYPE_BF16}) {
        std::memcpy(&o, &keep, sizeof o);
        CHECK(fp_dec_sub(t, row.data(), 0, &o) == -1);
        CHECK(std::memcmp(&o, &keep, sizeof o) == 0);
        CHECK(fp_type_known(t) && fp_type_float(t) && fp_sub_len(t) == 0);
    }
    // Every other id is unknown: the nine integer types and the two float types only.
    for (uint32_t t = 0; t < 300; ++t) {
        bool dec = false;
        for (uint32_t k : kInt) dec = dec || k == t;
        const bool flt = t == GGML_TYPE_F32 || t == GGML_TYPE_BF16;
        CHECK(fp_type_known(t) == (dec || flt));
        CHECK(fp_type_float(t) == flt);
        CHECK((fp_sub_len(t) > 0) == dec);
        CHECK((fp_blk_bytes(t) > 0) == dec && (fp_blk_subs(t) > 0) == dec);
        if (dec) CHECK(fp_blk_bytes(t) == (int)ggml_type_size(t) && fp_blk_subs(t) * fp_sub_len(t) == (int)ggml_blck_size(t));
        if (!dec) { std::memcpy(&o, &keep, sizeof o); CHECK(fp_dec_sub(t, row.data(), 0, &o) == -1); }
    }
    CHECK(fp_sub_len(GGML_TYPE_Q6_K) == 16 && fp_sub_len(GGML_TYPE_Q8_0) == 32 && fp_sub_len(GGML_TYPE_IQ3_XXS) == 32);
    CHECK(!fp_type_known(0xFFFFFFFFu) && fp_dec_sub(0xFFFFFFFFu, row.data(), 0, &o) == -1);
}

// GGML's dequantize_row_iq3_s (ggml-quants.c) for one block, in its own form; gguf_trunk::dequant_block has no IQ3_S.
static void dequant_iq3s_ggml(float* y, const uint8_t* blk) {
    const float d = gguf_trunk::f16_to_f32((uint16_t)(blk[0] | (blk[1] << 8)));
    const uint8_t* qs = blk + 2;
    const uint8_t* qh = blk + 66;
    const uint8_t* signs = blk + 74;
    const uint8_t* scales = blk + 106;
    for (int ib32 = 0; ib32 < 8; ib32 += 2) {
        const float db1 = d * (float)(1 + 2 * (scales[ib32 / 2] & 0xf));
        const float db2 = d * (float)(1 + 2 * (scales[ib32 / 2] >> 4));
        for (int half = 0; half < 2; ++half) {
            const float db = half ? db2 : db1;
            for (int l = 0; l < 4; ++l) {
                const uint8_t* grid1 = (const uint8_t*)(h_iq3s_grid + (qs[2 * l + 0] | ((qh[half] << (8 - 2 * l)) & 256)));
                const uint8_t* grid2 = (const uint8_t*)(h_iq3s_grid + (qs[2 * l + 1] | ((qh[half] << (7 - 2 * l)) & 256)));
                for (int j = 0; j < 4; ++j) {
                    y[j + 0] = db * (float)grid1[j] * (signs[l] & h_kmask_iq2xs[j + 0] ? -1.f : 1.f);
                    y[j + 4] = db * (float)grid2[j] * (signs[l] & h_kmask_iq2xs[j + 4] ? -1.f : 1.f);
                }
                y += 8;
            }
            qs += 8;
            signs += 4;
        }
        qh += 2;
    }
}

static void test_iq3s_matches_dequant_block() {
    std::mt19937 rng(4804);
    long bad = 0;
    int lo = 99, hi = -99;
    for (int it = 0; it < ROWS; ++it) {
        const std::vector<uint8_t> row = rand_row(rng, GGML_TYPE_IQ3_S);
        for (int k = 0; k < NB; ++k) {
            float ref[256];
            dequant_iq3s_ggml(ref, row.data() + 110 * k);
            for (int j = 0; j < 8; ++j) {
                FpSub o{};
                bad += fp_dec_sub(GGML_TYPE_IQ3_S, row.data(), 8 * k + j, &o) != 0;
                bad += o.n != 32 || o.q_unsigned != 0 || bits(o.mw) != 0;
                for (int i = 0; i < 32; ++i) {
                    const float v = (float)o.q[i] * o.dw;
                    bad += bits(v - o.mw) != bits(ref[32 * j + i]);
                    lo = o.q[i] < lo ? o.q[i] : lo;
                    hi = o.q[i] > hi ? o.q[i] : hi;
                }
            }
        }
    }
    if (bad || lo != -15 || hi != 15) std::printf("IQ3_S: range [%d, %d], %ld mismatches\n", lo, hi, bad);
    CHECK(bad == 0 && lo == -15 && hi == 15);
}

constexpr uint32_t LK = 768;  // layout columns: 3 blocks of 256, 24 of 32

static size_t raw_row_bytes(uint32_t t, uint32_t k) { return (size_t)(k / ggml_blck_size(t)) * ggml_type_size(t); }

static void test_layout_round_trips() {
    std::mt19937 rng(4805);
    for (uint32_t t : kInt)
        for (uint32_t n : {16u, 64u, 260u, 2048u}) {
            const size_t rb = raw_row_bytes(t, LK), bytes = n * rb, bb = ggml_type_size(t);
            const uint32_t nb = LK / (uint32_t)ggml_blck_size(t);
            const int per = fp_blk_subs(t);
            const std::vector<uint8_t> raw = rand_row(rng, t, (size_t)n * nb);
            std::vector<uint8_t> dst(bytes + 64, 0xEE);
            fp_repack(t, n, LK, raw.data(), dst.data());
            const FpW w{dst.data(), t, n, LK, (uint32_t)rb};
            long bad = 0;
            for (uint32_t r = 0; r < n; ++r)
                for (uint32_t b = 0; b < nb; ++b) {
                    const uint8_t* p = fp_blk_at(w, r, b);
                    if (p < dst.data() || p + bb > dst.data() + bytes) { ++bad; continue; }
                    for (int j = 0; j < per; ++j) {
                        FpSub a{}, e{};
                        bad += fp_dec_blk(t, p, j, &a) != 0;
                        bad += fp_dec_sub(t, raw.data() + r * rb, (int)b * per + j, &e) != 0;
                        bad += !same(a, e);
                    }
                }
            for (size_t i = bytes; i < dst.size(); ++i) bad += dst[i] != 0xEE;  // nothing written past fp_w_bytes
            if (bad) std::printf("type %u, n %u: %ld bad blocks\n", t, n, bad);
            CHECK(bad == 0);
        }
    // F32 and BF16 stay row-major: the repack is a copy
    for (uint32_t t : {GGML_TYPE_F32, GGML_TYPE_BF16}) {
        const size_t bytes = fp_w_bytes(t, 260, LK);
        std::vector<uint8_t> src(bytes), dst(bytes + 64, 0xEE);
        for (auto& v : src) v = (uint8_t)rng();
        fp_repack(t, 260, LK, src.data(), dst.data());
        CHECK(bytes > 0 && std::memcmp(src.data(), dst.data(), bytes) == 0 && dst[bytes] == 0xEE);
    }
}

static void test_layout_adds_no_bytes() {
    for (uint32_t t : kInt)
        for (uint32_t n : {1u, 15u, 16u, 17u, 260u, 2048u}) CHECK(fp_w_bytes(t, n, LK) == n * raw_row_bytes(t, LK));
    CHECK(fp_w_bytes(GGML_TYPE_F32, 260, LK) == 260u * LK * 4 && fp_w_bytes(GGML_TYPE_BF16, 260, LK) == 260u * LK * 2);
    CHECK(fp_w_bytes(GGML_TYPE_IQ2_XS, 260, LK) == 0 && fp_w_bytes(0xFFFFFFFFu, 260, LK) == 0);  // not packed
    CHECK(fp_w_bytes(GGML_TYPE_Q8_0, 260, 48) == 0 && fp_w_bytes(GGML_TYPE_Q4_K, 16, 32 * 9) == 0);  // k not whole blocks
    CHECK(fp_w_bytes(GGML_TYPE_Q8_0, 248320, 2048) == (size_t)248320 * 64 * 34);  // a vocabulary-sized head
}

static void test_tile_blocks_are_contiguous() {
    for (uint32_t t : kInt)
        for (uint32_t n : {15u, 260u}) {  // a lone short tile; 16 full tiles and a last one of 4 rows
            const size_t rb = raw_row_bytes(t, LK), bb = ggml_type_size(t);
            const uint32_t nb = LK / (uint32_t)ggml_blck_size(t);
            std::vector<uint8_t> buf(fp_w_bytes(t, n, LK));
            const FpW w{buf.data(), t, n, LK, (uint32_t)rb};
            std::vector<int> hit(buf.size() / bb, 0);
            long bad = 0;
            for (uint32_t r0 = 0; r0 < n; r0 += 16) {
                const uint32_t rt = n - r0 < 16u ? n - r0 : 16u;
                for (uint32_t b = 0; b < nb; ++b)
                    for (uint32_t i = 0; i < rt; ++i) {  // column b of the tile is rt blocks from r0 * rb + b * rt * bb
                        const size_t off = (size_t)(fp_blk_at(w, r0 + i, b) - buf.data());
                        bad += off != (size_t)r0 * rb + ((size_t)b * rt + i) * bb;
                        if (off % bb == 0 && off / bb < hit.size()) hit[off / bb]++;
                    }
            }
            for (int h : hit) bad += h != 1;  // every block slot once: a permutation of the raw blocks
            if (bad) std::printf("type %u, n %u: %ld blocks out of place\n", t, n, bad);
            CHECK(bad == 0);
        }
}

int main() {
    test_each_type_matches_dequant_block();
    test_iq3_codes_equal_iq3_unpack();
    test_integer_ranges();
    test_min_term_is_subtracted();
    test_unknown_type_is_refused();
    test_iq3s_matches_dequant_block();
    test_layout_round_trips();
    test_layout_adds_no_bytes();
    test_tile_blocks_are_contiguous();
    if (g_fail) { std::printf("%d failures\n", g_fail); return 1; }
    std::printf("fp_dec OK\n");
    return 0;
}
