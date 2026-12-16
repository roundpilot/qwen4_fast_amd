// Fast-path products (decision 3; rules K1, K9, K11): the row chain, the float row, the c8 (sudot4) and w16 (IU8 WMMA) bodies and their host models.
#pragma once
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <type_traits>

#include "amd/fast/fp_dec.hpp"
#include "amd/fast/fp_q8.hpp"

namespace q4amd::fp {

Q4AMD_FN bool fp_type_mins(uint32_t t) { return t == q4iq::GGML_TYPE_Q4_K || t == q4iq::GGML_TYPE_Q5_K; }

// A T at p: memcpy on the host, a plain load on the device (p aligned to T there).
template <class T> Q4AMD_FN T fp_ld_(const void* p) {
#if Q4AMD_DEV
    return *static_cast<const T*>(p);
#else
    T v;
    std::memcpy(&v, p, sizeof v);
    return v;
#endif
}

// Calls f(std::integral_constant<uint32_t, TYPE>{}) for each type fp_dec_blk decodes; false, with f not called, for any other.
template <class F> Q4AMD_FN FP_INL bool fp_type_switch(uint32_t type, F&& f) {
    switch (type) {
#define FP_CASE_(t) case q4iq::GGML_TYPE_##t: f(std::integral_constant<uint32_t, q4iq::GGML_TYPE_##t>{}); return true;
        FP_CASE_(Q8_0) FP_CASE_(Q4_0) FP_CASE_(IQ4_NL) FP_CASE_(IQ4_XS) FP_CASE_(Q4_K) FP_CASE_(Q5_K) FP_CASE_(Q6_K) FP_CASE_(IQ3_XXS) FP_CASE_(IQ3_S)
#undef FP_CASE_
        default: return false;
    }
}

// Decision 3, one row and one token (x: its k / 32 blocks): per sub-block an exact int32 sum, then fmaf(sum, dw * xs, acc), and for Q4_K and Q5_K fmaf(xsum, -(mw * xs), acc); NaN for a type fp_dec_blk does not decode.
Q4AMD_FN float fp_row_chain(const FpW& w, uint32_t row, const FpQ8* x) {
    const int n = fp_sub_len(w.type), per = fp_blk_subs(w.type);
    if (n == 0) return bits_f32_(0x7FC00000u);
    const int nsub = (int)(w.k / (uint32_t)n);
    float acc = 0.0f;
    for (int j = 0; j < nsub; ++j) {
        FpSub s{};
        fp_dec_blk(w.type, fp_blk_at(w, row, (uint32_t)(j / per)), j % per, &s);
        const FpQ8& b = x[j * n / 32];
        const int8_t* xq = b.q + j * n % 32;
        int sum = 0;
        FP_UNROLL
        for (int i = 0; i < 32; ++i) sum += i < n ? (int)s.q[i] * (int)xq[i] : 0;
        acc = fmaf((float)sum, s.dw * b.d, acc);
        if (fp_type_mins(w.type)) acc = fmaf((float)b.sum, -(s.mw * b.d), acc);
    }
    return acc;
}

// An F32 or BF16 row (row-major) against BF16 x: one fmaf per column, ascending, from 0; NaN for another type.
Q4AMD_FN float fp_row_float(const FpW& w, uint32_t row, const uint16_t* x_bf16) {
    const bool f32 = w.type == q4iq::GGML_TYPE_F32;
    if (!f32 && w.type != q4iq::GGML_TYPE_BF16) return bits_f32_(0x7FC00000u);
    const uint8_t* p = w.p + (size_t)row * w.row_bytes;
    float acc = 0.0f;
    for (uint32_t i = 0; i < w.k; ++i) {
        const float wi = f32 ? bits_f32_(fp_ld_<uint32_t>(p + 4 * (size_t)i)) : bf16_to_f32(fp_ld_<uint16_t>(p + 2 * (size_t)i));
        acc = fmaf(wi, bf16_to_f32(x_bf16[i]), acc);
    }
    return acc;
}

// ---------------------------------------------------------------- c8: C token columns share one decode (sudot4), T up to 8

constexpr int FP_C8_ROWS = 32, FP_C8_SUBS = 8;  // rows per group, sub-blocks per K-slice: 256 decode items, one per thread
Q4AMD_FN constexpr int fp_c8_lds_words(int C) { return FP_C8_ROWS * FP_C8_SUBS * (C + 2); }  // LDS [32][8][C + 2]

// c8 decode item t of slice sl in row group g: row 32 g + t / 8, sub-block 8 sl + t % 8; its C int32 sums, dw and mw go to LDS.
template <int C, uint32_t TYPE>
Q4AMD_FN FP_INL void fp_c8_item_(const FpW& w, int row0, int rows, int g, int sl, const FpQ8* x, int x_stride, uint32_t* lds, int t) {
    const int n = fp_sub_len(TYPE), per = fp_blk_subs(TYPE), r = FP_C8_ROWS * g + (t >> 3), j = FP_C8_SUBS * sl + (t & 7);
    if (r >= rows || j >= (int)(w.k / (uint32_t)n)) return;
    FpSub s{};
    fp_dec_blk(TYPE, fp_blk_at(w, (uint32_t)(row0 + r), (uint32_t)(j / per)), j % per, &s);
    const FpQ8* xb = x + j * n / 32;
    uint32_t* o = lds + t * (C + 2);
    FP_UNROLL
    for (int c = 0; c < C; ++c) {
        const int8_t* xq = xb[c * x_stride].q + j * n % 32;
        int sum = 0;
        FP_UNROLL
        for (int k = 0; k < 32; k += 4)
            if (k < n) sum = dp4a_ss((int)ld_s8x4_(s.q + k), (int)fp_ld_<uint32_t>(xq + k), sum);
        o[c] = (uint32_t)sum;
    }
    o[C] = f32_bits_(s.dw);
    o[C + 1] = f32_bits_(s.mw);
}

// c8 chain thread t < 32 C (row 32 g + t / C, column t % C): the slice's steps of decision 3 from LDS, ascending.
template <int C, uint32_t TYPE>
Q4AMD_FN FP_INL void fp_c8_chain_(const FpW& w, int sl, const FpQ8* x, int x_stride, const uint32_t* lds, int t, float& acc) {
    const int n = fp_sub_len(TYPE), nsub = (int)(w.k / (uint32_t)n), c = t % C;
    for (int js = 0; js < FP_C8_SUBS && FP_C8_SUBS * sl + js < nsub; ++js) {
        const uint32_t* o = lds + ((t / C) * FP_C8_SUBS + js) * (C + 2);
        const FpQ8& b = x[c * x_stride + (FP_C8_SUBS * sl + js) * n / 32];
        acc = fmaf((float)(int32_t)o[c], bits_f32_(o[C]) * b.d, acc);
        if (fp_type_mins(TYPE)) acc = fmaf((float)b.sum, -(bits_f32_(o[C + 1]) * b.d), acc);
    }
}

// ---------------------------------------------------------------- w16: tiles of 16 listed tokens (IU8 WMMA), T of 9 and more

constexpr int FP_W16_XW = 68;                             // LDS words per staged token: 256 int8 columns, 16 bytes of padding
constexpr int FP_W16_SD = FP_SEG * FP_W16_XW;             // then d per token and block of the slice
constexpr int FP_W16_SS = FP_W16_SD + FP_SEG * 8;         // then the blocks' code sums
constexpr int FP_W16_LDS_WORDS = FP_W16_SS + FP_SEG * 8;  // 5,376
static_assert(FP_W16_LDS_WORDS <= FP_LDS_WORDS && fp_c8_lds_words(8) <= FP_LDS_WORDS, "both bodies fit a stage's LDS");

// w16 staging thread t: K-slice sl (columns 256 sl to 256 sl + 255) of the gt listed tokens; blocks past the row are zero.
Q4AMD_FN FP_INL void fp_w16_stage_(const FpQ8* x, int x_stride, const int* tok, int gt, int sl, int nblk, uint32_t* lds, int t) {
    for (int e = t; e < gt * 64; e += FP_BLOCK) {
        const int b = 8 * sl + ((e & 63) >> 3);
        lds[(e >> 6) * FP_W16_XW + (e & 63)] = b < nblk ? fp_ld_<uint32_t>(x[(size_t)tok[e >> 6] * x_stride + b].q + 4 * (e & 7)) : 0u;
    }
    for (int e = t; e < gt * 8; e += FP_BLOCK) {
        const int b = 8 * sl + (e & 7);
        const FpQ8* xb = x + (size_t)tok[e >> 3] * x_stride + (b < nblk ? b : 0);
        lds[FP_W16_SD + e] = b < nblk ? f32_bits_(xb->d) : 0u;
        lds[FP_W16_SS + e] = b < nblk ? (uint32_t)xb->sum : 0u;
    }
}

// Lane l's A for half hf of the slice's sub-block js (n columns each): the staged codes of token 16 tt + l % 16.
Q4AMD_FN const uint32_t* fp_w16_a_(const uint32_t* lds, int tt, int l, int js, int n, int hf) {
    return lds + (16 * tt + (l & 15)) * FP_W16_XW + (js * n + 16 * hf) / 4;
}

// Lane l after a sub-block's WMMA: D element i is the segment's token 16 tt + 2 i + l / 16; xb is the sub-block's block in the slice.
template <uint32_t TYPE>
Q4AMD_FN FP_INL void fp_w16_step_(float* acc, const int32_t* d, float dw, float mw, const uint32_t* lds, int tt, int l, int xb) {
    FP_UNROLL
    for (int i = 0; i < 8; ++i) {
        const int e = 8 * (16 * tt + 2 * i + (l >> 4)) + xb;
        const float xs = bits_f32_(lds[FP_W16_SD + e]);
        acc[i] = fmaf((float)d[i], dw * xs, acc[i]);
        if (fp_type_mins(TYPE)) acc[i] = fmaf((float)(int32_t)lds[FP_W16_SS + e], -(mw * xs), acc[i]);
    }
}

// ---------------------------------------------------------------- device bodies: one type switch per row tile over bodies specialised by TYPE, all forced inline

#if defined(__HIPCC__)
typedef int fp_i4v_ __attribute__((ext_vector_type(4)));
typedef int fp_i8v_ __attribute__((ext_vector_type(8)));

template <int C, uint32_t TYPE>
__device__ FP_INL void fp_rows_c8_t_(const FpW& w, int row0, int rows, const FpQ8* x, int x_stride, float* y, uint32_t* lds) {
    const int t = (int)threadIdx.x, nsub = (int)(w.k / (uint32_t)fp_sub_len(TYPE));
    for (int g = 0; FP_C8_ROWS * g < rows; ++g) {
        const int r = FP_C8_ROWS * g + t / C;
        const bool chain = t < FP_C8_ROWS * C && r < rows;
        float acc = 0.0f;
        for (int sl = 0; FP_C8_SUBS * sl < nsub; ++sl) {
            __syncthreads();
            fp_c8_item_<C, TYPE>(w, row0, rows, g, sl, x, x_stride, lds, t);
            __syncthreads();
            if (chain) fp_c8_chain_<C, TYPE>(w, sl, x, x_stride, lds, t, acc);
        }
        if (chain) y[(size_t)r * C + t % C] = acc;
    }
}

// Rows row0 .. row0 + rows - 1 against C token columns x + c * x_stride (all readable; a pad column reaches only its own y column); y is [rows][C].
// lds: fp_c8_lds_words(C) words. The body syncs before its first LDS write; the caller syncs before reusing lds or reading y across threads.
template <int C>
__device__ FP_INL void fp_rows_c8(const FpW& w, int row0, int rows, const FpQ8* x, int x_stride, float* y, uint32_t* lds) {
    static_assert(C == 1 || C == 2 || C == 4 || C == 8, "c8 takes 1, 2, 4 or 8 columns");
    fp_type_switch(w.type, [&](auto ty) FP_INL { fp_rows_c8_t_<C, decltype(ty)::value>(w, row0, rows, x, x_stride, y, lds); });
}

template <uint32_t TYPE>
__device__ FP_INL void fp_rows_w16_t_(const FpW& w, int row0, int rows, const int* tok, int n_tok, const FpQ8* x, int x_stride, float* y, uint32_t* lds) {
    const int t = (int)threadIdx.x, wv = t >> 5, l = t & 31, n = fp_sub_len(TYPE), per = fp_blk_subs(TYPE);
    const int nsub = (int)(w.k / (uint32_t)n), nblk = (int)(w.k / 32u), spl = 256 / n, nrt = (rows + 15) / 16;
    for (int g0 = 0; g0 < n_tok; g0 += FP_SEG) {
        const int gt = n_tok - g0 < FP_SEG ? n_tok - g0 : FP_SEG, ntt = (gt + 15) / 16, pairs = nrt * ntt;
        for (int p0 = 0; p0 < pairs; p0 += 8) {  // wave wv takes pair p0 + wv: row tile p / ntt, token tile p % ntt
            const int p = p0 + wv, tt = p % ntt, r = 16 * (p / ntt) + (l & 15);
            const uint32_t row = (uint32_t)(row0 + (r < rows ? r : rows - 1));  // a short tile's spare lanes repeat its last row
            float acc[8] = {};
            for (int sl = 0; spl * sl < nsub; ++sl) {
                __syncthreads();
                fp_w16_stage_(x, x_stride, tok + g0, gt, sl, nblk, lds, t);
                __syncthreads();
                if (p >= pairs) continue;
                for (int js = 0; js < spl && spl * sl + js < nsub; ++js) {
                    const int j = spl * sl + js;
                    FpSub s{};
                    fp_dec_blk(TYPE, fp_blk_at(w, row, (uint32_t)(j / per)), j % per, &s);
                    fp_i8v_ d = {};
                    FP_UNROLL
                    for (int hf = 0; hf < 2; ++hf)
                        if (16 * hf < n) {
                            const uint32_t* xa = fp_w16_a_(lds, tt, l, js, n, hf);
                            const fp_i4v_ a = {(int)xa[0], (int)xa[1], (int)xa[2], (int)xa[3]};
                            const fp_i4v_ b = {(int)ld_s8x4_(s.q + 16 * hf), (int)ld_s8x4_(s.q + 16 * hf + 4), (int)ld_s8x4_(s.q + 16 * hf + 8),
                                               (int)ld_s8x4_(s.q + 16 * hf + 12)};
                            d = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a, true, b, d, false);
                        }
                    const int32_t dd[8] = {d[0], d[1], d[2], d[3], d[4], d[5], d[6], d[7]};
                    fp_w16_step_<TYPE>(acc, dd, s.dw, s.mw, lds, tt, l, js * n / 32);
                }
            }
            if (p < pairs && r < rows) {
                FP_UNROLL
                for (int i = 0; i < 8; ++i) {
                    const int m = 16 * tt + 2 * i + (l >> 4);
                    if (m < gt) y[(size_t)r * n_tok + g0 + m] = acc[i];
                }
            }
        }
    }
}

// Rows row0 .. row0 + rows - 1 against the listed tokens x + tok[p] * x_stride, segments of FP_SEG; y is [rows][n_tok], column p.
// lds: FP_W16_LDS_WORDS words. The body syncs before its first LDS write; the caller syncs before reusing lds or reading y across threads.
__device__ inline FP_INL void fp_rows_w16(const FpW& w, int row0, int rows, const int* tok, int n_tok, const FpQ8* x, int x_stride, float* y, uint32_t* lds) {
    if (rows <= 0 || n_tok <= 0) return;
    fp_type_switch(w.type, [&](auto ty) FP_INL { fp_rows_w16_t_<decltype(ty)::value>(w, row0, rows, tok, n_tok, x, x_stride, y, lds); });
}
#endif

// ---------------------------------------------------------------- host models: the device tiling, thread by thread and a phase at a time

// gfx11 V_WMMA_I32_16X16X16_IU8, both signed, wave32: lane l gives A row l % 16 and B column l % 16 (lanes 16 to 31 repeat 0 to 15); D element i of lane l is (2 i + l / 16, l % 16).
inline void fp_wmma_iu8_emul(const uint32_t (*a)[4], const uint32_t (*b)[4], int32_t (*d)[8]) {
    for (int l = 0; l < 32; ++l)
        for (int i = 0; i < 8; ++i)
            for (int v = 0; v < 4; ++v) d[l][i] = dp4a_ss((int)a[2 * i + (l >> 4)][v], (int)b[l & 15][v], d[l][i]);
}

// fp_rows_c8 on the host; lds holds fp_c8_lds_words(C) words.
template <int C>
inline void fp_model_c8(const FpW& w, int row0, int rows, const FpQ8* x, int x_stride, float* y, uint32_t* lds) {
    fp_type_switch(w.type, [&](auto ty) {
        constexpr uint32_t TYPE = decltype(ty)::value;
        const int nsub = (int)(w.k / (uint32_t)fp_sub_len(TYPE));
        for (int g = 0; FP_C8_ROWS * g < rows; ++g) {
            float acc[FP_C8_ROWS * C] = {};
            for (int sl = 0; FP_C8_SUBS * sl < nsub; ++sl) {
                for (int t = 0; t < FP_BLOCK; ++t) fp_c8_item_<C, TYPE>(w, row0, rows, g, sl, x, x_stride, lds, t);
                for (int t = 0; t < FP_C8_ROWS * C && FP_C8_ROWS * g + t / C < rows; ++t) fp_c8_chain_<C, TYPE>(w, sl, x, x_stride, lds, t, acc[t]);
            }
            for (int t = 0; t < FP_C8_ROWS * C && FP_C8_ROWS * g + t / C < rows; ++t) y[(size_t)(FP_C8_ROWS * g + t / C) * C + t % C] = acc[t];
        }
    });
}

// fp_rows_w16 on the host, with fp_wmma_iu8_emul for the WMMA; lds holds FP_W16_LDS_WORDS words.
inline void fp_model_w16(const FpW& w, int row0, int rows, const int* tok, int n_tok, const FpQ8* x, int x_stride, float* y, uint32_t* lds) {
    if (rows <= 0 || n_tok <= 0) return;
    fp_type_switch(w.type, [&](auto ty) {
        constexpr uint32_t TYPE = decltype(ty)::value;
        const int n = fp_sub_len(TYPE), per = fp_blk_subs(TYPE), nsub = (int)(w.k / (uint32_t)n), nblk = (int)(w.k / 32u), spl = 256 / n;
        const int nrt = (rows + 15) / 16;
        for (int g0 = 0; g0 < n_tok; g0 += FP_SEG) {
            const int gt = n_tok - g0 < FP_SEG ? n_tok - g0 : FP_SEG, ntt = (gt + 15) / 16, pairs = nrt * ntt;
            for (int p0 = 0; p0 < pairs; p0 += 8) {
                float acc[8][32][8] = {};  // [wave][lane][D element]
                for (int sl = 0; spl * sl < nsub; ++sl) {
                    for (int t = 0; t < FP_BLOCK; ++t) fp_w16_stage_(x, x_stride, tok + g0, gt, sl, nblk, lds, t);
                    for (int wv = 0; wv < 8 && p0 + wv < pairs; ++wv) {
                        const int p = p0 + wv, tt = p % ntt;
                        for (int js = 0; js < spl && spl * sl + js < nsub; ++js) {
                            const int j = spl * sl + js;
                            uint32_t a[2][32][4] = {}, b[2][32][4] = {};
                            int32_t d[32][8] = {};
                            float dw[32] = {}, mw[32] = {};
                            for (int l = 0; l < 32; ++l) {
                                const int r = 16 * (p / ntt) + (l & 15);
                                FpSub s{};
                                fp_dec_blk(TYPE, fp_blk_at(w, (uint32_t)(row0 + (r < rows ? r : rows - 1)), (uint32_t)(j / per)), j % per, &s);
                                dw[l] = s.dw;
                                mw[l] = s.mw;
                                for (int hf = 0; 16 * hf < n; ++hf)
                                    for (int v = 0; v < 4; ++v) {
                                        a[hf][l][v] = fp_w16_a_(lds, tt, l, js, n, hf)[v];
                                        b[hf][l][v] = ld_s8x4_(s.q + 16 * hf + 4 * v);
                                    }
                            }
                            for (int hf = 0; 16 * hf < n; ++hf) fp_wmma_iu8_emul(a[hf], b[hf], d);
                            for (int l = 0; l < 32; ++l) fp_w16_step_<TYPE>(acc[wv][l], d[l], dw[l], mw[l], lds, tt, l, js * n / 32);
                        }
                    }
                }
                for (int wv = 0; wv < 8 && p0 + wv < pairs; ++wv)
                    for (int l = 0; l < 32; ++l) {
                        const int p = p0 + wv, tt = p % ntt, r = 16 * (p / ntt) + (l & 15);
                        for (int i = 0; i < 8 && r < rows; ++i) {
                            const int m = 16 * tt + 2 * i + (l >> 4);
                            if (m < gt) y[(size_t)r * n_tok + g0 + m] = acc[wv][l][i];
                        }
                    }
            }
        }
    });
}

}  // namespace q4amd::fp
