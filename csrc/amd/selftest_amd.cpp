// Risk-check selftest for gfx1100 (the CHECKS table, near main): one JSON line per check, as in the plan's "Shared formats".
#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#endif

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cerrno>
#include <charconv>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <iterator>
#include <new>
#include <random>
#include <string>
#include <system_error>
#include <vector>

#ifndef _WIN32
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>
#endif

#define Q4AMD_WITH_IQ3_TABLES
#include "amd/arith_host.hpp"
#include "amd/compat_int.hpp"
#include "amd/defaults_amd.hpp"
#include "amd/tape.hpp"

typedef _Float16 h16v __attribute__((ext_vector_type(16)));
typedef float f8v __attribute__((ext_vector_type(8)));
typedef int i2v __attribute__((ext_vector_type(2)));
typedef int i4v __attribute__((ext_vector_type(4)));
typedef int i8v __attribute__((ext_vector_type(8)));
typedef unsigned u8v __attribute__((ext_vector_type(8)));

using clk = std::chrono::steady_clock;
constexpr size_t MIB = 1ull << 20;
constexpr size_t SLAB = 256 * MIB;
constexpr int GEMV_K = 4096, MM_KS = 256;  // GEMV depth; WMMA depth in 16-wide steps (K = 4096)
constexpr int Q4_CH = GEMV_K / 32, Q4_ROWS = (int)(SLAB / (GEMV_K / 2));  // R5n: 32-weight Q4_0 chunks per row; rows in one slab
constexpr int CAND_CAP = 4096;  // R11c candidate list length per row
constexpr uint32_t SEED_A = 501, SEED_B = 502, SEED_W = 503, SEED_X = 504;

// ---------------------------------------------------------------- device code

__host__ __device__ inline uint32_t mix32(uint32_t x) {
    x ^= x >> 16; x *= 0x7FEB352Du; x ^= x >> 15; x *= 0x846CA68Bu; x ^= x >> 16;
    return x;
}
__host__ __device__ inline uint32_t pat(size_t i, uint32_t seed) { return mix32((uint32_t)i ^ mix32(seed + (uint32_t)(i >> 32))); }

template <class T> __device__ inline T wave_sum(T v) {
    for (int o = 16; o; o >>= 1) v += __shfl_xor(v, o, 32);
    return v;
}

__device__ inline int wave_excl(int v) {
    const int lane = threadIdx.x & 31;
    int x = v;
    for (int o = 1; o < 32; o <<= 1) {
        const int y = __shfl_up(x, o, 32);
        if (lane >= o) x += y;
    }
    return x - v;
}

// Exclusive sum over a 1,024-thread block.
__device__ inline int block_excl(int v, int* sh) {
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    const int x = wave_excl(v);
    if (lane == 31) sh[w] = x + v;
    __syncthreads();
    if (w == 0) sh[lane] = wave_excl(sh[lane]);
    __syncthreads();
    const int r = sh[w] + x;
    __syncthreads();
    return r;
}

__global__ void k_amd_noop() {}

__global__ __launch_bounds__(256) void k_amd_fill(uint32_t* p, size_t n, uint32_t seed) {
    for (size_t i = blockIdx.x * 256ull + threadIdx.x; i < n; i += (size_t)gridDim.x * 256) p[i] = pat(i, seed);
}

__global__ __launch_bounds__(256) void k_amd_mix(uint32_t* d, const uint32_t* a, const uint32_t* b, uint32_t k, int n) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= n) return;
    const uint32_t v = (a ? a[i] : (uint32_t)i) * k + (b ? b[i] * 0x9E3779B9u : k);
    d[i] = v ^ (v >> 13);
}

__global__ __launch_bounds__(256) void k_amd_stream_sum(const uint4* p, size_t n16, uint32_t* out) {
    const size_t st = (size_t)gridDim.x * 256;
    size_t i = blockIdx.x * 256ull + threadIdx.x;
    uint32_t acc = 0;
    for (; i + 3 * st < n16; i += 4 * st) {
        const uint4 a = p[i], b = p[i + st], c = p[i + 2 * st], d = p[i + 3 * st];
        acc += a.x + a.y + a.z + a.w + b.x + b.y + b.z + b.w + c.x + c.y + c.z + c.w + d.x + d.y + d.z + d.w;
    }
    for (; i < n16; i += st) {
        const uint4 a = p[i];
        acc += a.x + a.y + a.z + a.w;
    }
    acc = wave_sum(acc);
    if ((threadIdx.x & 31) == 0) atomicAdd(out, acc);
}

// Span y of the counter pattern: sum of (word ^ word index within the span).
__global__ __launch_bounds__(256) void k_amd_span_sum(const uint4* base, const unsigned long long* off16, unsigned n16, uint32_t* out) {
    const uint4* p = base + off16[blockIdx.y];
    uint32_t acc = 0;
    for (unsigned e = blockIdx.x * 256 + threadIdx.x; e < n16; e += gridDim.x * 256) {
        const uint4 v = p[e];
        const uint32_t j = 4 * e;
        acc += (v.x ^ j) + (v.y ^ (j + 1)) + (v.z ^ (j + 2)) + (v.w ^ (j + 3));
    }
    acc = wave_sum(acc);
    if ((threadIdx.x & 31) == 0) atomicAdd(out + blockIdx.y, acc);
}

__global__ __launch_bounds__(256) void k_amd_dp4a_variants(uint32_t seed, int n, int* out) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= n) return;
    const uint32_t a = pat(3 * i, seed), b = pat(3 * i + 1, seed), c = pat(3 * i + 2, seed);
    out[3 * i] = q4amd::dp4a_ss((int)a, (int)b, (int)c);
    out[3 * i + 1] = q4amd::dp4a_us(a, (int)b, (int)c);
    out[3 * i + 2] = (int)q4amd::dp4a_uu(a, b, c);
}

// One wave per row: 4-bit weights (16-byte chunk = 32 weights, low nibbles first) times C int8 columns.
template <int C>
__global__ __launch_bounds__(256) void k_amd_gemv4(const uint4* w, const int4* x, int rows, int* y) {
    constexpr int CH = GEMV_K / 32;
    __shared__ int4 xs[C * GEMV_K / 16];
    for (int i = threadIdx.x; i < C * GEMV_K / 16; i += 256) xs[i] = x[i];
    __syncthreads();
    const int lane = threadIdx.x & 31;
    for (int r = blockIdx.x * 8 + (threadIdx.x >> 5); r < rows; r += gridDim.x * 8) {
        int acc[C];
#pragma unroll
        for (int c = 0; c < C; ++c) acc[c] = 0;
        for (int t = lane; t < CH; t += 32) {
            const uint4 q = w[(size_t)r * CH + t];
            const uint32_t qq[4] = {q.x, q.y, q.z, q.w};
#pragma unroll
            for (int c = 0; c < C; ++c) {
                const int4 xl = xs[(c * GEMV_K + 32 * t) / 16], xh = xs[(c * GEMV_K + 32 * t) / 16 + 1];
                const int lo[4] = {xl.x, xl.y, xl.z, xl.w}, hi[4] = {xh.x, xh.y, xh.z, xh.w};
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    acc[c] = __builtin_amdgcn_sudot4(false, (int)(qq[j] & 0x0F0F0F0Fu), true, lo[j], acc[c], false);
                    acc[c] = __builtin_amdgcn_sudot4(false, (int)((qq[j] >> 4) & 0x0F0F0F0Fu), true, hi[j], acc[c], false);
                }
            }
        }
#pragma unroll
        for (int c = 0; c < C; ++c) {
            const int v = wave_sum(acc[c]);
            if (lane == 0) y[(size_t)r * C + c] = v;
        }
    }
}

// In-register WMMA rate: four independent accumulator chains per wave.
__global__ __launch_bounds__(256) void k_amd_wmma_f16_reg(int iters, float* out) {
    const int l = threadIdx.x & 15;
    h16v a, b;
#pragma unroll
    for (int e = 0; e < 16; ++e) {
        a[e] = (_Float16)((float)((l + e) & 7) * 0.125f);
        b[e] = (_Float16)((float)((l * 3 + e) & 7) * 0.0625f);
    }
    f8v c0 = {}, c1 = {}, c2 = {}, c3 = {};
    c1[0] = 1.0f; c2[0] = 2.0f; c3[0] = 3.0f;
    for (int it = 0; it < iters; ++it) {
        c0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c0);
        c1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c1);
        c2 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c2);
        c3 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c3);
    }
    const f8v s = c0 + c1 + c2 + c3;
    float t = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) t += s[i];
    out[blockIdx.x * 256 + threadIdx.x] = t;
}

// Lane l holds A row l%16 and B column l%16 (16 bytes each); D element i is row 2i + l/16, column l%16.
__global__ __launch_bounds__(256) void k_amd_wmma_iu8_reg(int iters, unsigned* out) {
    const int lane = threadIdx.x & 31, l = lane & 15;
    i4v a, b;
#pragma unroll
    for (int w = 0; w < 4; ++w) {
        a[w] = (int)pat(l * 4 + w, SEED_A);
        b[w] = (int)pat(l * 4 + w, SEED_B);
    }
    i8v c0, c1, c2, c3;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        c0[i] = (int)pat(lane * 8 + i, 10);
        c1[i] = (int)pat(lane * 8 + i, 11);
        c2[i] = (int)pat(lane * 8 + i, 12);
        c3[i] = (int)pat(lane * 8 + i, 13);
    }
    for (int it = 0; it < iters; ++it) {
        c0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a, true, b, c0, false);
        c1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a, true, b, c1, false);
        c2 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a, true, b, c2, false);
        c3 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a, true, b, c3, false);
    }
    const u8v s = (u8v)c0 + (u8v)c1 + (u8v)c2 + (u8v)c3;
#pragma unroll
    for (int i = 0; i < 8; ++i) out[(blockIdx.x * 256 + threadIdx.x) * 8 + i] = s[i];
}

// Streamed WMMA: one wave per 16-row tile; weights tile-major [tile][k step][16 rows][16 k], xt is [16 columns][K].
__global__ __launch_bounds__(256) void k_amd_wmma_f16_stream(const h16v* w, const h16v* xt, int tiles, float* y) {
    const int lane = threadIdx.x & 31, l = lane & 15, tile = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (tile >= tiles) return;
    const h16v* wp = w + (size_t)tile * MM_KS * 16 + l;
    const h16v* xp = xt + (size_t)l * MM_KS;
    f8v c = {};
#pragma unroll 8
    for (int ks = 0; ks < MM_KS; ++ks) c = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(wp[ks * 16], xp[ks], c);
#pragma unroll
    for (int i = 0; i < 8; ++i) y[((size_t)tile * 16 + 2 * i + (lane >> 4)) * 16 + l] = c[i];
}

__global__ __launch_bounds__(256) void k_amd_wmma_iu8_stream(const i4v* w, const i4v* xt, int tiles, int* y) {
    const int lane = threadIdx.x & 31, l = lane & 15, tile = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (tile >= tiles) return;
    const i4v* wp = w + (size_t)tile * MM_KS * 16 + l;
    const i4v* xp = xt + (size_t)l * MM_KS;
    i8v c = {};
#pragma unroll 8
    for (int ks = 0; ks < MM_KS; ++ks) c = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, wp[ks * 16], true, xp[ks], c, false);
#pragma unroll
    for (int i = 0; i < 8; ++i) y[((size_t)tile * 16 + 2 * i + (lane >> 4)) * 16 + l] = c[i];
}

// IU4 twin of k_amd_wmma_iu8_reg with unsigned nibbles: lane l holds A row l%16 and B column l%16 (8 bytes each).
__global__ __launch_bounds__(256) void k_amd_wmma_iu4_reg(int iters, unsigned* out) {
    const int lane = threadIdx.x & 31, l = lane & 15;
    i2v a, b;
#pragma unroll
    for (int w = 0; w < 2; ++w) {
        a[w] = (int)pat(l * 2 + w, SEED_A);
        b[w] = (int)pat(l * 2 + w, SEED_B);
    }
    i8v c0, c1, c2, c3;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        c0[i] = (int)pat(lane * 8 + i, 10);
        c1[i] = (int)pat(lane * 8 + i, 11);
        c2[i] = (int)pat(lane * 8 + i, 12);
        c3[i] = (int)pat(lane * 8 + i, 13);
    }
    for (int it = 0; it < iters; ++it) {
        c0 = __builtin_amdgcn_wmma_i32_16x16x16_iu4_w32(false, a, false, b, c0, false);
        c1 = __builtin_amdgcn_wmma_i32_16x16x16_iu4_w32(false, a, false, b, c1, false);
        c2 = __builtin_amdgcn_wmma_i32_16x16x16_iu4_w32(false, a, false, b, c2, false);
        c3 = __builtin_amdgcn_wmma_i32_16x16x16_iu4_w32(false, a, false, b, c3, false);
    }
    const u8v s = (u8v)c0 + (u8v)c1 + (u8v)c2 + (u8v)c3;
#pragma unroll
    for (int i = 0; i < 8; ++i) out[(blockIdx.x * 256 + threadIdx.x) * 8 + i] = s[i];
}

// R5n slab: Q4_0 nibbles tile-major [16-row tile][32-weight chunk][16 rows] x 16 bytes; byte j holds weight j (low) and j + 16 (high).
__global__ __launch_bounds__(256) void k_amd_q4_rowsum(const i4v* w, int rows, int* sq) {
    const int r = blockIdx.x * 256 + threadIdx.x;
    if (r >= rows) return;
    const i4v* p = w + (size_t)(r / 16) * Q4_CH * 16 + (r & 15);
    unsigned acc = 0;
    for (int t = 0; t < Q4_CH; ++t) {
        const i4v v = p[t * 16];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            acc = q4amd::dp4a_uu((unsigned)v[j] & 0x0F0F0F0Fu, 0x01010101u, acc);
            acc = q4amd::dp4a_uu(((unsigned)v[j] >> 4) & 0x0F0F0F0Fu, 0x01010101u, acc);
        }
    }
    sq[r] = (int)acc;
}

// One wave per tile; the raw chunk halves are the A operands. xb is [k step][16 columns] in A's nibble order: column n < 8 the high plane of token n, else the low plane of token n - 8.
__global__ __launch_bounds__(256) void k_amd_q4_iu4nib_stream(const i4v* w, const i2v* xb, const int* sq, const int* su, int tiles, int* y) {
    __shared__ i2v xs[2 * Q4_CH * 16];
    for (int i = threadIdx.x; i < 2 * Q4_CH * 16; i += 256) xs[i] = xb[i];
    __syncthreads();
    const int lane = threadIdx.x & 31, l = lane & 15;
    for (int tile = blockIdx.x * 8 + (threadIdx.x >> 5); tile < tiles; tile += gridDim.x * 8) {
        const i4v* wp = w + (size_t)tile * Q4_CH * 16 + l;
        i8v c = {};
#pragma unroll 8
        for (int t = 0; t < Q4_CH; ++t) {
            const i4v q = wp[t * 16];
            c = __builtin_amdgcn_wmma_i32_16x16x16_iu4_w32(false, q.xy, false, xs[(2 * t) * 16 + l], c, false);
            c = __builtin_amdgcn_wmma_i32_16x16x16_iu4_w32(false, q.zw, false, xs[(2 * t + 1) * 16 + l], c, false);
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int ql = __shfl_xor(c[i], 8, 32), r = tile * 16 + 2 * i + (lane >> 4);
            if (l < 8) y[(size_t)r * 8 + l] = q4amd::q4_nib_combine(c[i], ql, sq[r], su[l], GEMV_K);
        }
    }
}

// Same slab unpacked to bytes on 8 live IU8 columns (columns 8 to 15 repeat them and are dropped); xb is [k step][8 tokens] x 16 bytes.
__global__ __launch_bounds__(256) void k_amd_q4_iu8_stream(const i4v* w, const i4v* xb, const int* su, int tiles, int* y) {
    __shared__ i4v xs[2 * Q4_CH * 8];
    for (int i = threadIdx.x; i < 2 * Q4_CH * 8; i += 256) xs[i] = xb[i];
    __syncthreads();
    const int lane = threadIdx.x & 31, l = lane & 15;
    for (int tile = blockIdx.x * 8 + (threadIdx.x >> 5); tile < tiles; tile += gridDim.x * 8) {
        const i4v* wp = w + (size_t)tile * Q4_CH * 16 + l;
        i8v c = {};
#pragma unroll 8
        for (int t = 0; t < Q4_CH; ++t) {
            const i4v q = wp[t * 16];
            c = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(false, q & 0x0F0F0F0F, true, xs[(2 * t) * 8 + (l & 7)], c, false);
            c = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(false, (q >> 4) & 0x0F0F0F0F, true, xs[(2 * t + 1) * 8 + (l & 7)], c, false);
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int r = tile * 16 + 2 * i + (lane >> 4);
            if (l < 8) y[(size_t)r * 8 + l] = c[i] - 8 * su[l] + 1024 * GEMV_K;  // sum of (q - 8) x with su = sum of (x + 128)
        }
    }
}

// Indexer scores by the rule of q4amd::idx_score: keys [layer][stride][128], queries [layer][8 x 4 heads][128].
__global__ __launch_bounds__(256) void k_amd_idx_score(const int8_t* keys, const float* kscale, const int8_t* qv, const float* qscale,
                                                       int n, int stride, float* scores) {
    const int g = blockIdx.x * 256 + threadIdx.x, ly = blockIdx.y;
    if (g >= n) return;
    const size_t row = (size_t)ly * stride + g;
    const int4* kp = reinterpret_cast<const int4*>(keys + row * 128);
    int kw[32];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int4 v = kp[j];
        kw[4 * j] = v.x; kw[4 * j + 1] = v.y; kw[4 * j + 2] = v.z; kw[4 * j + 3] = v.w;
    }
    const float ks = kscale[row];
    const int* qb = reinterpret_cast<const int*>(qv) + (size_t)ly * 32 * 32;
    const float* qs = qscale + ly * 32;
    for (int q = 0; q < 8; ++q) {
        float h[4];
#pragma unroll
        for (int hd = 0; hd < 4; ++hd) {
            const int* qw = qb + (q * 4 + hd) * 32;
            int acc = 0;
#pragma unroll
            for (int j = 0; j < 32; ++j) acc = __builtin_amdgcn_sudot4(true, kw[j], true, qw[j], acc, false);
            h[hd] = fmaxf(0.0f, (float)acc * qs[q * 4 + hd] * ks);
        }
        scores[((size_t)ly * 8 + q) * stride + g] = (h[0] + h[1]) + (h[2] + h[3]);
    }
}

// Larger key ranks first: NaN lowest, -0 equal to +0, otherwise IEEE order.
__device__ inline uint32_t score_key(float f) {
    if (f != f) return 0u;
    if (f == 0.0f) return 0x80000000u;
    const uint32_t u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

// Exact top 512 of one (layer, query) row by the rule of q4amd::topk512_exact, written ascending by index.
__global__ __launch_bounds__(1024) void k_amd_idx_top512(const float* scores, int n, int stride, uint32_t* out) {
    __shared__ int hist[2048];
    __shared__ int sh[32], gt_w[32], eq_w[32], eqb_w[32], selb_w[32];
    __shared__ int pick_bin, pick_above;
    const int seg = blockIdx.y * gridDim.x + blockIdx.x, t = threadIdx.x, lane = t & 31, w = t >> 5;
    const float* s = scores + (size_t)seg * stride;
    uint32_t* o = out + (size_t)seg * 512;
    // radix select on the 32-bit key, 11 + 11 + 10 bits from the top
    uint32_t prefix = 0, pmask = 0;
    int krem = 512;
    for (int pass = 0; pass < 3; ++pass) {
        const int lo = pass == 0 ? 21 : pass == 1 ? 10 : 0, nb = pass == 2 ? 1024 : 2048;
        hist[t] = 0;
        hist[t + 1024] = 0;
        __syncthreads();
        for (int i = t; i < n; i += 1024) {
            const uint32_t k = score_key(s[i]);
            if ((k & pmask) == prefix) atomicAdd(&hist[(k >> lo) & (nb - 1)], 1);
        }
        __syncthreads();
        const int bh = nb - 1 - 2 * t, bl = bh - 1;
        const int hh = bh >= 0 ? hist[bh] : 0, hl = bl >= 0 ? hist[bl] : 0;
        const int ex = block_excl(hh + hl, sh);
        if (ex < krem && krem <= ex + hh + hl) {
            if (krem <= ex + hh) { pick_bin = bh; pick_above = ex; }
            else { pick_bin = bl; pick_above = ex + hh; }
        }
        __syncthreads();
        krem -= pick_above;
        prefix |= (uint32_t)pick_bin << lo;
        pmask |= (uint32_t)(nb - 1) << lo;
        __syncthreads();
    }
    // keys above the threshold, then the first krem equal ones by index; each wave owns a contiguous index range
    const uint32_t T = prefix;
    const int per = (n + 1023) / 1024 * 32, beg = min(n, w * per), end = min(n, beg + per);
    int cg = 0, ce = 0;
    for (int i0 = beg; i0 < end; i0 += 32) {
        const int i = i0 + lane;
        const bool v = i < end;
        const uint32_t k = v ? score_key(s[i]) : 0u;
        cg += __popcll(__ballot(v && k > T));
        ce += __popcll(__ballot(v && k == T));
    }
    if (lane == 0) { gt_w[w] = cg; eq_w[w] = ce; }
    __syncthreads();
    if (w == 0) {
        const int e = eq_w[lane], eb = wave_excl(e);
        eqb_w[lane] = eb;
        selb_w[lane] = wave_excl(gt_w[lane] + max(0, min(e, krem - eb)));
    }
    __syncthreads();
    int er = eqb_w[w], pos = selb_w[w];
    const unsigned long long lt = (1ull << lane) - 1;
    for (int i0 = beg; i0 < end; i0 += 32) {
        const int i = i0 + lane;
        const bool v = i < end;
        const uint32_t k = v ? score_key(s[i]) : 0u;
        const bool gt = v && k > T, eq = v && k == T;
        const unsigned long long em = __ballot(eq);
        const bool take = gt || (eq && er + __popcll(em & lt) < krem);
        const unsigned long long tm = __ballot(take);
        if (take) o[pos + __popcll(tm & lt)] = (uint32_t)i;
        er += __popcll(em);
        pos += __popcll(tm);
    }
}

// R11c carry threshold: the previous 512th score minus frac of its magnitude; NaN keeps nothing.
__host__ __device__ inline float carry_t0(float s512, float frac) { return s512 - frac * (s512 < 0.0f ? -s512 : s512); }

// Inverse of score_key; the NaN key gives NaN and both zeros give +0.
__device__ inline float key_score(uint32_t k) { return __uint_as_float((k & 0x80000000u) ? k & 0x7FFFFFFFu : ~k); }

// R11 scores, keeping groups at or above carry_t0 in per-row lists of (score key << 32 | ~index); cnt counts past CAND_CAP, where writes stop.
__global__ __launch_bounds__(256) void k_amd_idx_score_carry(const int8_t* keys, const float* kscale, const int8_t* qv, const float* qscale, int n,
                                                             int stride, const float* thr, float frac, unsigned* cnt, unsigned long long* cand) {
    __shared__ unsigned lc[8], gb[8];
    const int t = threadIdx.x, lane = t & 31, g = blockIdx.x * 256 + t, ly = blockIdx.y;
    const bool valid = g < n;
    const size_t row = (size_t)ly * stride + (valid ? g : 0);
    const int4* kp = reinterpret_cast<const int4*>(keys + row * 128);
    int kw[32];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int4 v = kp[j];
        kw[4 * j] = v.x; kw[4 * j + 1] = v.y; kw[4 * j + 2] = v.z; kw[4 * j + 3] = v.w;
    }
    const float ks = kscale[row];
    const int* qb = reinterpret_cast<const int*>(qv) + (size_t)ly * 32 * 32;
    const float* qs = qscale + ly * 32;
    if (t < 8) lc[t] = 0;
    __syncthreads();
    const unsigned long long lt = (1ull << lane) - 1;
    float sc[8];
    bool keep[8];
    unsigned off[8];
#pragma unroll
    for (int q = 0; q < 8; ++q) {
        float h[4];
#pragma unroll
        for (int hd = 0; hd < 4; ++hd) {
            const int* qw = qb + (q * 4 + hd) * 32;
            int acc = 0;
#pragma unroll
            for (int j = 0; j < 32; ++j) acc = __builtin_amdgcn_sudot4(true, kw[j], true, qw[j], acc, false);
            h[hd] = fmaxf(0.0f, (float)acc * qs[q * 4 + hd] * ks);
        }
        sc[q] = (h[0] + h[1]) + (h[2] + h[3]);
        keep[q] = valid && sc[q] >= carry_t0(thr[ly * 8 + q], frac);
        // wave32 ballot compaction, one LDS counter per row
        const unsigned long long m = __ballot(keep[q]);
        unsigned wo = 0;
        if (lane == 0 && m) wo = atomicAdd(&lc[q], (unsigned)__popcll(m));
        off[q] = __shfl(wo, 0, 32) + (unsigned)__popcll(m & lt);
    }
    __syncthreads();
    if (t < 8 && lc[t]) gb[t] = atomicAdd(&cnt[ly * 8 + t], lc[t]);  // one global atomic per workgroup and row
    __syncthreads();
#pragma unroll
    for (int q = 0; q < 8; ++q) {
        const unsigned pos = keep[q] ? gb[q] + off[q] : (unsigned)CAND_CAP;
        if (pos < (unsigned)CAND_CAP)
            cand[(size_t)(ly * 8 + q) * CAND_CAP + pos] = ((unsigned long long)score_key(sc[q]) << 32) | (uint32_t)~g;
    }
}

// Exact top 512 of a row's list when it holds 512 to CAND_CAP entries (else the row takes the second pass), ascending by index; thr gets the 512th score.
__global__ __launch_bounds__(1024) void k_amd_idx_top512_cand(const unsigned* cnt, const unsigned long long* cand, float* thr, uint32_t* out) {
    __shared__ unsigned long long key[CAND_CAP];
    __shared__ uint32_t top[512];
    const int row = blockIdx.y * gridDim.x + blockIdx.x, t = threadIdx.x;
    const unsigned c = cnt[row];
    if (c < 512u || c > (unsigned)CAND_CAP) return;
    int nn = 512;
    while (nn < (int)c) nn <<= 1;
    for (int i = t; i < nn; i += 1024) key[i] = i < (int)c ? cand[(size_t)row * CAND_CAP + i] : 0ull;
    __syncthreads();
    // bitonic sort, descending: larger score, then lower index, first
    for (int k = 2; k <= nn; k <<= 1)
        for (int j = k >> 1; j > 0; j >>= 1) {
            for (int i = t; i < nn; i += 1024) {
                const int p = i ^ j;
                if (p > i) {
                    const unsigned long long a = key[i], b = key[p];
                    if (((i & k) == 0) == (a < b)) { key[i] = b; key[p] = a; }
                }
            }
            __syncthreads();
        }
    if (t < 512) top[t] = ~(uint32_t)key[t];
    __syncthreads();
    if (t < 512) {
        const uint32_t v = top[t];
        int pos = 0;
        for (int j = 0; j < 512; ++j) pos += top[j] < v;
        out[(size_t)row * 512 + pos] = v;
    }
    if (t == 0) thr[row] = key_score((uint32_t)(key[511] >> 32));
}

__device__ inline float nan_min(float a, float b) { return (a != a || b != b) ? a + b : (b < a ? b : a); }

// Second-pass rows' thr: the 512th score of the exact selection, NaN if any selected score is NaN (topk512_carry's rule).
__global__ __launch_bounds__(32) void k_amd_sel_thr(const float* scores, int stride, const uint32_t* sel, float* thr) {
    const int row = blockIdx.x, lane = threadIdx.x;
    const float* s = scores + (size_t)row * stride;
    const uint32_t* o = sel + (size_t)row * 512;
    float r = s[o[lane]];
    for (int i = lane + 32; i < 512; i += 32) r = nan_min(r, s[o[i]]);
    for (int k = 16; k; k >>= 1) r = nan_min(r, __shfl_xor(r, k, 32));
    if (lane == 0) thr[row] = r;
}

// One whole R1b tape per launch: thread 0 claims and waits, the workgroup loads the dep stage and writes one task.
__global__ __launch_bounds__(q4amd::R1B_WORDS) void k_amd_tape_step(q4amd::TapeState* st, const q4amd::TapeTask* tasks, uint32_t n_tasks,
                                                                     uint32_t* scratch, uint64_t* cks, uint64_t stall_ticks) {
    using namespace q4amd;
    using A = DeviceAtomics;
    constexpr uint32_t SPREAD = R1B_WORDS / R1B_ITEMS;  // one item per 16 threads, so every wave stores
    __shared__ uint32_t dep[R1B_WORDS];
    __shared__ int claim;
    const uint32_t t = threadIdx.x;
    for (;;) {
        if (t == 0) {
            const int i = tape_claim<A>(st, n_tasks);
            claim = (i >= 0 && tape_wait<A>(st, tasks[i].dep_stage, stall_ticks)) ? i : -1;
        }
        __syncthreads();
        const int i = claim;
        if (i < 0) return;
        const TapeTask k = tasks[i];
        const bool has_dep = k.dep_stage != TAPE_NO_DEP;
        if (has_dep) dep[t] = A::load_relaxed(scratch + (k.dep_stage % 2) * R1B_WORDS + t);
        __syncthreads();
        // The next stage's first task checksums its dep before publishing, while the slot cannot be overwritten.
        if (has_dep && k.first == 0 && t == 0) cks[k.dep_stage] = stage_checksum(dep, R1B_WORDS);
        if (t % SPREAD == 0) {
            const uint32_t j = k.first + t / SPREAD;
            scratch[(k.stage % 2) * R1B_WORDS + j] = synth_task(k.stage, j, dep, has_dep ? R1B_WORDS : 0);
        }
        __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");  // each wave waits for its loads and for its stores to reach L2
        __syncthreads();
        if (t == 0) tape_publish<A>(st, k.stage);
    }
}

// ---------------------------------------------------------------- host code

struct Fail { std::string what; };

[[noreturn]] static void fail_hip(const char* call, hipError_t e) {
    const std::string s(call);
    throw Fail{s.substr(0, s.find('(')) + ": " + hipGetErrorName(e)};
}
#define HIPCK(x) do { const hipError_t e_ = (x); if (e_ != hipSuccess) fail_hip(#x, e_); } while (0)

struct DMem {
    void* p = nullptr;
    size_t n = 0;
    DMem() = default;
    explicit DMem(size_t bytes) : n(bytes) { HIPCK(hipMalloc(&p, bytes)); }
    DMem(DMem&& o) noexcept : p(o.p), n(o.n) { o.p = nullptr; }
    DMem(const DMem&) = delete;
    DMem& operator=(const DMem&) = delete;
    ~DMem() { if (p) (void)hipFree(p); }
    template <class T> T* as() const { return static_cast<T*>(p); }
};

struct HMem {
    void* p = nullptr;
    HMem(size_t bytes, unsigned flags) { HIPCK(hipHostMalloc(&p, bytes, flags)); }
    HMem(const HMem&) = delete;
    HMem& operator=(const HMem&) = delete;
    ~HMem() { if (p) (void)hipHostFree(p); }
};

struct Strm {
    hipStream_t s{};
    Strm() { HIPCK(hipStreamCreateWithFlags(&s, hipStreamNonBlocking)); }
    Strm(const Strm&) = delete;
    ~Strm() { (void)hipStreamDestroy(s); }
};

struct Evt {
    hipEvent_t e{};
    Evt() { HIPCK(hipEventCreateWithFlags(&e, hipEventDisableTiming)); }
    Evt(const Evt&) = delete;
    ~Evt() { (void)hipEventDestroy(e); }
};

struct Graph {
    hipGraph_t g{};
    hipGraphExec_t ge{};
    Graph() = default;
    Graph(const Graph&) = delete;
    ~Graph() {
        if (ge) (void)hipGraphExecDestroy(ge);
        if (g) (void)hipGraphDestroy(g);
    }
};

static std::string jstr(const std::string& s) {
    std::string o = "\"";
    for (unsigned char ch : s) {
        if (ch == '"' || ch == '\\') { o += '\\'; o += (char)ch; }
        else if (ch < 0x20) { char b[8]; std::snprintf(b, sizeof b, "\\u%04x", ch); o += b; }
        else o += (char)ch;
    }
    return o + "\"";
}

// JSON object body, keys in insertion order.
struct J {
    std::string s;
    J& raw(const char* k, const std::string& v) { s += (s.empty() ? "" : ", ") + jstr(k) + ": " + v; return *this; }
    J& b(const char* k, bool v) { return raw(k, v ? "true" : "false"); }
    J& i(const char* k, long long v) { return raw(k, std::to_string(v)); }
    J& f(const char* k, double v) {
        char t[32];
        std::snprintf(t, sizeof t, "%.6g", v);
        return raw(k, std::isfinite(v) ? t : "null");
    }
    J& str(const char* k, const std::string& v) { return raw(k, jstr(v)); }
    J& obj(const char* k, const J& v) { return raw(k, "{" + v.s + "}"); }
};

struct Res { bool pass = false; J m; std::string note; };

struct Ctx {
    int dev = -1, cus = 0;
    float longest = 0;
    hipEvent_t e0{}, e1{};
    uint32_t* sum = nullptr;
    // command-line options, parsed and range-checked by main before any check runs
    int minutes = 30;              // --minutes: soak length of r1b and r1m
    std::vector<int> wgs;          // --workgroups: workgroup counts to soak; empty means the check's own set
    bool allow_overcommit = false; // --allow-overcommit: lets a needs_flag check (paging) run
    std::string table;             // --table: r1m's host table file; empty means anonymous memory
    int table_mib = 1024;          // --table-mib: size of r1m's anonymous table, at least 64
    int paging_from_mib = 19456;   // --paging-from-mib: card usage where the paging sweep starts, at least 1024
    int paging_to_mib = 24064;     // --paging-to-mib: card usage where it ends, above paging_from_mib
    int hold_mib = 0;              // --hold-mib: ordinary memory r1m writes and holds for its whole run, 0 to 65536
    int occ = 0;                   // workgroups per CU from the last occ_grid call, for the check's metrics
};

// Times one launch on the null stream with events; feeds the check's longest kernel.
template <class F> static float timed(Ctx& x, F&& launch) {
    HIPCK(hipEventRecord(x.e0, nullptr));
    launch();
    HIPCK(hipGetLastError());
    HIPCK(hipEventRecord(x.e1, nullptr));
    HIPCK(hipEventSynchronize(x.e1));
    float ms = 0;
    HIPCK(hipEventElapsedTime(&ms, x.e0, x.e1));
    x.longest = std::max(x.longest, ms);
    return ms;
}

// Grid of occ * x.cus workgroups for kernel at this block size; occ is kept in x.occ.
template <class K> static int occ_grid(Ctx& x, K kernel, int block) {
    int occ = 0;
    HIPCK(hipOccupancyMaxActiveBlocksPerMultiprocessor(&occ, kernel, block, 0));
    if (occ < 1) throw Fail{"no occupancy"};
    x.occ = occ;
    return occ * x.cus;
}

template <class F> static float med3(Ctx& x, F&& launch) {
    timed(x, launch);
    float t[3];
    for (float& v : t) v = timed(x, launch);
    std::sort(t, t + 3);
    return t[1];
}

static double pct(std::vector<double> v, double p) {
    std::sort(v.begin(), v.end());
    const size_t i = (size_t)std::ceil(p * (double)v.size());
    return v[i ? i - 1 : 0];
}

static J med_p99(const std::vector<double>& v) { return J().f("median", pct(v, 0.5)).f("p99", pct(v, 0.99)); }

static double since_us(clk::time_point t0) { return std::chrono::duration<double, std::micro>(clk::now() - t0).count(); }

static void fill(Ctx& x, void* p, size_t bytes, uint32_t seed) {
    timed(x, [&] { k_amd_fill<<<x.cus * 16, 256>>>(static_cast<uint32_t*>(p), bytes / 4, seed); });
}

template <class T> static std::vector<T> download(const DMem& d, size_t count) {
    std::vector<T> v(count);
    HIPCK(hipMemcpy(v.data(), d.p, count * sizeof(T), hipMemcpyDeviceToHost));
    return v;
}

// Sums a buffer of 0x01 bytes; returns kernel ms and clears ok on a wrong sum.
static float stream_sum(Ctx& x, const void* p, size_t bytes, bool& ok) {
    HIPCK(hipMemset(x.sum, 0, 4));
    const float ms = timed(x, [&] { k_amd_stream_sum<<<x.cus * 16, 256>>>(static_cast<const uint4*>(p), bytes / 16, x.sum); });
    uint32_t got = 0;
    HIPCK(hipMemcpy(&got, x.sum, 4, hipMemcpyDeviceToHost));
    ok = ok && got == (uint32_t)((bytes / 4) * 0x01010101ull);
    return ms;
}

static double slab_gbps(Ctx& x, const DMem& d, bool& ok) {
    HIPCK(hipMemset(d.p, 1, d.n));
    double ms = 0;
    for (int i = 0; i < 3; ++i) ms += stream_sum(x, d.p, d.n, ok);
    return 3.0 * (double)d.n / (ms * 1e6);
}

// Checksums spans of the counter pattern through a device pointer; returns total kernel ms.
static float span_sums(Ctx& x, const void* dbase, const std::vector<unsigned long long>& off16, size_t span, int blocks, size_t batch,
                       bool& ok) {
    const size_t ns = off16.size();
    DMem doff(ns * 8), dout(ns * 4);
    HIPCK(hipMemcpy(doff.p, off16.data(), ns * 8, hipMemcpyHostToDevice));
    HIPCK(hipMemset(dout.p, 0, ns * 4));
    float ms = 0;
    for (size_t b = 0; b < ns; b += batch) {
        const unsigned nb = (unsigned)std::min(batch, ns - b);
        ms += timed(x, [&] {
            k_amd_span_sum<<<dim3(blocks, nb), 256>>>(static_cast<const uint4*>(dbase), doff.as<unsigned long long>() + b,
                                                       (unsigned)(span / 16), dout.as<uint32_t>() + b);
        });
    }
    const std::vector<uint32_t> got = download<uint32_t>(dout, ns);
    ok = true;
    for (size_t i = 0; i < ns; ++i) {
        const uint32_t w0 = (uint32_t)(off16[i] * 4);
        uint32_t e = 0;
        for (uint32_t j = 0; j < span / 4; ++j) e += (w0 + j) ^ j;
        ok = ok && got[i] == e;
    }
    return ms;
}

// ---------------------------------------------------------------- checks

static Res probe(Ctx& x) {
    Res r;
    int n = 0;
    if (hipGetDeviceCount(&n) != hipSuccess || n <= 0) {
        r.note = "no HIP device";
        return r;
    }
    int pick = -1;
    hipDeviceProp_t p{};
    for (int d = 0; d < n && pick < 0; ++d)
        if (hipGetDeviceProperties(&p, d) == hipSuccess && std::strstr(p.gcnArchName, "gfx1100")) pick = d;
    const int dev = pick >= 0 ? pick : 0;
    if (pick < 0 && hipGetDeviceProperties(&p, 0) != hipSuccess) {
        r.note = "no HIP device";
        return r;
    }
    int rt = 0, drv = 0;
    size_t fr = 0, tot = 0;
    (void)hipRuntimeGetVersion(&rt);
    (void)hipDriverGetVersion(&drv);
    const bool set = hipSetDevice(dev) == hipSuccess;
    if (set) (void)hipMemGetInfo(&fr, &tot);
    r.m.i("device", dev).str("name", p.name).str("arch", p.gcnArchName).i("runtime_version", rt).i("driver_version", drv)
        .i("free_mib", (long long)(fr / MIB)).i("total_mib", (long long)(tot / MIB)).i("cu", p.multiProcessorCount);
    if (pick < 0) {
        r.note = "no gfx1100 device";
        return r;
    }
    if (!set) {  // never run the checks on the default device, which may be the integrated GPU
        r.note = "cannot select the gfx1100 device";
        return r;
    }
    try {
        HIPCK(hipEventCreate(&x.e0));
        HIPCK(hipEventCreate(&x.e1));
        HIPCK(hipMalloc(&x.sum, 4));
    } catch (const Fail& f) {
        r.note = f.what;
        return r;
    }
    x.dev = dev;
    x.cus = p.multiProcessorCount;
    r.pass = true;
    return r;
}

static Res r1(Ctx& x) {
    Res r;
    std::vector<double> lu, lw, cp;
    for (int i = 0; i < 1000; ++i) {
        const auto t0 = clk::now();
        k_amd_noop<<<1, 64>>>();
        lu.push_back(since_us(t0));
    }
    HIPCK(hipGetLastError());
    HIPCK(hipDeviceSynchronize());
    for (int i = 0; i < 1000; ++i) {
        const auto t0 = clk::now();
        timed(x, [] { k_amd_noop<<<1, 64>>>(); });
        lw.push_back(since_us(t0));
    }
    const size_t nb = 20000000;
    HMem h(nb, hipHostMallocDefault);
    DMem d(nb);
    std::memset(h.p, 0x5A, nb);
    for (int i = 0; i < 100; ++i) {
        const auto t0 = clk::now();
        HIPCK(hipMemcpyAsync(d.p, h.p, nb, hipMemcpyHostToDevice, nullptr));
        HIPCK(hipStreamSynchronize(nullptr));
        cp.push_back(since_us(t0) / 1000.0);
    }
    r.m.obj("launch_us", med_p99(lu)).obj("launch_wait_us", med_p99(lw)).obj("copy20mb_ms", med_p99(cp));
    r.pass = true;
    return r;
}

static Res r2(Ctx& x) {
    Res r;
    const int n = 1 << 20, blocks = n / 256;
    DMem a(n * 4), b(n * 4), c(n * 4), o(n * 4);
    Strm s1, s2;
    Evt fork, join;
    uint32_t *pa = a.as<uint32_t>(), *pb = b.as<uint32_t>(), *pc = c.as<uint32_t>(), *po = o.as<uint32_t>();
    auto chain = [&] {
        k_amd_mix<<<blocks, 256, 0, s1.s>>>(pa, nullptr, nullptr, 3u, n);
        HIPCK(hipEventRecord(fork.e, s1.s));
        HIPCK(hipStreamWaitEvent(s2.s, fork.e, 0));
        k_amd_mix<<<blocks, 256, 0, s2.s>>>(pb, pa, nullptr, 5u, n);
        HIPCK(hipEventRecord(join.e, s2.s));
        k_amd_mix<<<blocks, 256, 0, s1.s>>>(pc, pa, nullptr, 7u, n);
        HIPCK(hipStreamWaitEvent(s1.s, join.e, 0));
        k_amd_mix<<<blocks, 256, 0, s1.s>>>(po, pb, pc, 11u, n);
        HIPCK(hipGetLastError());
    };
    HIPCK(hipMemsetAsync(po, 0, n * 4, s1.s));
    HIPCK(hipEventRecord(x.e0, s1.s));
    chain();
    HIPCK(hipEventRecord(x.e1, s1.s));
    HIPCK(hipEventSynchronize(x.e1));
    float chain_ms = 0;
    HIPCK(hipEventElapsedTime(&chain_ms, x.e0, x.e1));
    x.longest = chain_ms;  // upper bound: the whole chain
    const std::vector<uint32_t> direct = download<uint32_t>(o, n);

    Graph gr;
    HIPCK(hipStreamBeginCapture(s1.s, hipStreamCaptureModeGlobal));
    try {
        chain();
    } catch (...) {  // end the capture, so later checks don't run inside it
        hipGraph_t dead{};
        (void)hipStreamEndCapture(s1.s, &dead);
        if (dead) (void)hipGraphDestroy(dead);
        throw;
    }
    HIPCK(hipStreamEndCapture(s1.s, &gr.g));
    HIPCK(hipGraphInstantiate(&gr.ge, gr.g, nullptr, nullptr, 0));
    HIPCK(hipMemsetAsync(po, 0, n * 4, s1.s));
    HIPCK(hipGraphLaunch(gr.ge, s1.s));
    HIPCK(hipStreamSynchronize(s1.s));
    const std::vector<uint32_t> replay = download<uint32_t>(o, n);

    auto t0 = clk::now();
    for (int i = 0; i < 100; ++i) HIPCK(hipGraphLaunch(gr.ge, s1.s));
    HIPCK(hipStreamSynchronize(s1.s));
    const double replay_us = since_us(t0) / 100;
    t0 = clk::now();
    for (int i = 0; i < 100; ++i) chain();
    HIPCK(hipStreamSynchronize(s1.s));
    const double direct_us = since_us(t0) / 100;

    const bool equal = direct == replay;
    r.m.b("equal", equal).f("replay_us", replay_us).f("direct_us", direct_us);
    r.pass = equal;
    return r;
}

static Res r3a(Ctx& x) {
    Res r;
    const size_t total = 1536 * MIB, span = 1700000, nspan = 1000;
    HMem h(total, hipHostMallocMapped);
    uint32_t* hp = static_cast<uint32_t*>(h.p);
    for (size_t i = 0; i < total / 4; ++i) hp[i] = (uint32_t)i;
    void* dp = nullptr;
    HIPCK(hipHostGetDevicePointer(&dp, h.p, 0));
    std::mt19937_64 rng(3);
    std::vector<unsigned long long> off(nspan);
    for (auto& o : off) o = rng() % ((total - span) / 16 + 1);
    bool ok = false;
    const float ms = span_sums(x, dp, off, span, 64, 50, ok);
    r.m.b("ok", ok).f("gbps", (double)(nspan * span) / (ms * 1e6));
    r.pass = ok;
    return r;
}

// Counter-pattern temp file: random name, created exclusively, written and mapped through one handle, gone on every exit path.
struct TmpMap {
    void* p = nullptr;  // read-only view; null on failure, with err set
    const char* err = "temp file";
    size_t n;
#ifdef _WIN32
    HANDLE f = INVALID_HANDLE_VALUE, m = nullptr;
#else
    int fd = -1;
#endif
    explicit TmpMap(size_t bytes) : n(bytes) {
        std::vector<uint32_t> buf(16 * MIB);
        std::random_device rd;
        char name[40];
        std::snprintf(name, sizeof name, "q4amd_r3b_%08x%08x.bin", (unsigned)rd(), (unsigned)rd());
        const std::filesystem::path path = std::filesystem::temp_directory_path() / name;
#ifdef _WIN32
        f = CreateFileW(path.c_str(), GENERIC_READ | GENERIC_WRITE, 0, nullptr, CREATE_NEW,
                        FILE_ATTRIBUTE_NORMAL | FILE_FLAG_DELETE_ON_CLOSE, nullptr);
        if (f == INVALID_HANDLE_VALUE) return;
#else
        fd = open(path.c_str(), O_RDWR | O_CREAT | O_EXCL | O_CLOEXEC, 0600);
        if (fd < 0) return;
        (void)unlink(path.c_str());  // the open handle keeps the data until close
#endif
        for (size_t i = 0; i < bytes / 4; i += buf.size()) {
            for (size_t j = 0; j < buf.size(); ++j) buf[j] = (uint32_t)(i + j);
            if (!put(buf.data(), buf.size() * 4)) return;
        }
        err = "file mapping";
#ifdef _WIN32
        m = CreateFileMappingW(f, nullptr, PAGE_READONLY, 0, 0, nullptr);
        if (m) p = MapViewOfFile(m, FILE_MAP_READ, 0, 0, bytes);
#else
        void* q = mmap(nullptr, bytes, PROT_READ, MAP_SHARED, fd, 0);
        if (q != MAP_FAILED) p = q;
#endif
    }
    bool put(const void* b, size_t k) {
        const char* c = static_cast<const char*>(b);
        while (k) {
#ifdef _WIN32
            DWORD w = 0;
            if (!WriteFile(f, c, (DWORD)std::min<size_t>(k, 1u << 30), &w, nullptr) || w == 0) return false;
#else
            const ssize_t w = write(fd, c, k);
            if (w < 0 && errno == EINTR) continue;
            if (w <= 0) return false;
#endif
            c += w;
            k -= (size_t)w;
        }
        return true;
    }
    ~TmpMap() {
#ifdef _WIN32
        if (p) UnmapViewOfFile(p);
        if (m) CloseHandle(m);
        if (f != INVALID_HANDLE_VALUE) CloseHandle(f);  // last handle: FILE_FLAG_DELETE_ON_CLOSE deletes the file
#else
        if (p) munmap(p, n);
        if (fd >= 0) close(fd);
#endif
    }
    TmpMap(const TmpMap&) = delete;
    TmpMap& operator=(const TmpMap&) = delete;
};

struct HostReg {
    void* p = nullptr;
    ~HostReg() { if (p) (void)hipHostUnregister(p); }
};

static Res r3b(Ctx& x) {
    Res r;
    const size_t total = 1ull << 30, row = 16384, nrows = 1000;
    TmpMap mp(total);
    if (!mp.p) throw Fail{mp.err};
    HostReg reg;
    const hipError_t e = hipHostRegister(mp.p, total, hipHostRegisterMapped | hipHostRegisterReadOnly);
    r.m.b("registered", e == hipSuccess);
    if (e != hipSuccess) {
        r.m.b("rows_ok", false);
        r.note = std::string("hipHostRegister: ") + hipGetErrorName(e);
        return r;
    }
    reg.p = mp.p;
    void* dp = nullptr;
    HIPCK(hipHostGetDevicePointer(&dp, mp.p, 0));
    std::mt19937_64 rng(4);
    std::vector<unsigned long long> off(nrows);
    for (auto& o : off) o = (rng() % (total / row)) * (row / 16);
    bool ok = false;
    span_sums(x, dp, off, row, 4, nrows, ok);
    r.m.b("rows_ok", ok);
    r.pass = ok;
    return r;
}

static Res r4(Ctx& x) {
    Res r;
    const size_t reserve = (size_t)q4amd::VRAM_RESERVE_MIB * MIB;
    bool all = true;
    for (const q4amd::BandPlan& band : q4amd::BANDS) {
        size_t fr = 0, tot = 0;
        HIPCK(hipMemGetInfo(&fr, &tot));
        const uint64_t plan = q4amd::plan_alloc_bytes(fr, band.need_gib + q4amd::REF_BLAS_SCRATCH_MIB / 1024.0), need = q4amd::band_total_bytes(band);
        std::vector<DMem> slabs;
        uint64_t got = 0;
        bool stopped = false;
        // remainder first so the last slab is a full one; stop before free would drop under the reserve
        auto grow = [&](uint64_t target) {
            target &= ~(q4amd::ALLOC_GRANULE - 1);
            uint64_t rem = target > got ? (target - got) % SLAB : 0;
            while (!stopped && got < target) {
                const size_t sz = rem ? rem : SLAB;
                rem = 0;
                size_t f = 0, t = 0;
                HIPCK(hipMemGetInfo(&f, &t));
                if (f < sz + reserve) { stopped = true; break; }
                slabs.emplace_back(sz);
                got += sz;
            }
        };
        bool sum_ok = true;
        grow(plan * 8 / 10);
        const double g80 = slabs.empty() ? 0.0 : slab_gbps(x, slabs.back(), sum_ok);
        grow(plan);
        const double gfull = slabs.empty() ? 0.0 : slab_gbps(x, slabs.back(), sum_ok);
        HIPCK(hipMemGetInfo(&fr, &tot));
        const bool fits = plan >= need && !stopped;
        r.m.obj(band.name, J().b("fits", fits).i("shortfall_mib", (long long)(need > got ? (need - got + MIB - 1) / MIB : 0))
                               .f("gbps_80", g80).f("gbps_full", gfull).i("free_after_mib", (long long)(fr / MIB))
                               .i("alloc_mib", (long long)(got / MIB)).b("sum_ok", sum_ok));
        all = all && fits && fr >= reserve && sum_ok;
    }
    r.pass = all;
    return r;
}

static bool check_dp4a(Ctx& x) {
    const int n = 1 << 16;
    DMem d((size_t)n * 3 * 4);
    timed(x, [&] { k_amd_dp4a_variants<<<n / 256, 256>>>(SEED_A, n, d.as<int>()); });
    const std::vector<int> got = download<int>(d, (size_t)n * 3);
    bool ok = true;
    for (int i = 0; i < n; ++i) {
        const uint32_t a = pat(3 * i, SEED_A), b = pat(3 * i + 1, SEED_A), c = pat(3 * i + 2, SEED_A);
        ok = ok && got[3 * i] == q4amd::dp4a_ss((int)a, (int)b, (int)c) && got[3 * i + 1] == q4amd::dp4a_us(a, (int)b, (int)c) &&
             (uint32_t)got[3 * i + 2] == q4amd::dp4a_uu(a, b, c);
    }
    return ok;
}

// 4-bit GEMV with 1, 2, 4, 8 columns over 256 MiB of weights; first 2,048 rows checked against q4amd::dp4a_us.
static bool gemv(Ctx& x, J& m) {
    constexpr int CH = GEMV_K / 32, rows = (int)(SLAB / (GEMV_K / 2)), VR = 2048;
    DMem w(SLAB), xs(8 * GEMV_K), y((size_t)rows * 8 * 4);
    fill(x, w.p, w.n, SEED_W);
    fill(x, xs.p, xs.n, SEED_X);
    std::vector<int> ref((size_t)VR * 8);
    for (int r = 0; r < VR; ++r)
        for (int c = 0; c < 8; ++c) {
            int acc = 0;
            for (int t = 0; t < CH; ++t)
                for (int j = 0; j < 4; ++j) {
                    const uint32_t q = pat(((size_t)r * CH + t) * 4 + j, SEED_W);
                    acc = q4amd::dp4a_us(q & 0x0F0F0F0Fu, (int)pat(c * (GEMV_K / 4) + 8 * t + j, SEED_X), acc);
                    acc = q4amd::dp4a_us((q >> 4) & 0x0F0F0F0Fu, (int)pat(c * (GEMV_K / 4) + 8 * t + 4 + j, SEED_X), acc);
                }
            ref[(size_t)r * 8 + c] = acc;
        }
    bool ok = true;
    const uint4* wp = w.as<const uint4>();
    const int4* xp = xs.as<const int4>();
    int* yp = y.as<int>();
    const int grid = x.cus * 8;
    for (int C : {1, 2, 4, 8}) {
        const float ms = med3(x, [&] {
            if (C == 1) k_amd_gemv4<1><<<grid, 256>>>(wp, xp, rows, yp);
            if (C == 2) k_amd_gemv4<2><<<grid, 256>>>(wp, xp, rows, yp);
            if (C == 4) k_amd_gemv4<4><<<grid, 256>>>(wp, xp, rows, yp);
            if (C == 8) k_amd_gemv4<8><<<grid, 256>>>(wp, xp, rows, yp);
        });
        const std::vector<int> got = download<int>(y, (size_t)VR * C);
        for (int r = 0; r < VR; ++r)
            for (int c = 0; c < C; ++c) ok = ok && got[(size_t)r * C + c] == ref[(size_t)r * 8 + c];
        const std::string k = "tflops_gemv_c" + std::to_string(C);
        m.f(k.c_str(), 2.0 * rows * GEMV_K * C / (ms * 1e9));
    }
    return ok;
}

static void live_cols(J& m, const std::string& base, double tflops16) {
    for (int c : {4, 8, 16}) m.f((base + "_c" + std::to_string(c)).c_str(), tflops16 * c / 16);
}

// In-register WMMA cap: 200 ms at 128 GOPS per CU (a tenth of peak), 32 waves per CU, 4 x 8,192 ops per wave and iteration.
constexpr double WMMA_MAX_IT = 0.2 * 128e9 / (32 * 4 * 8192.0);

// Iterations for about 20 ms from a 256-iteration probe.
static int wmma_iters(float probe_ms) {
    if (!(probe_ms > 0)) throw Fail{"WMMA probe time 0"};
    return (int)std::clamp(256.0 * 20.0 / probe_ms, 256.0, WMMA_MAX_IT);
}

// WMMA in registers (calibrated to about 20 ms per launch) and on 256 MiB of streamed weights; IU8 checked against q4amd::dp4a_ss.
static bool wmma(Ctx& x, J& m) {
    const int blocks = x.cus * 4, threads = blocks * 256;
    const double waves = threads / 32.0;
    bool ok = true;
    {
        DMem out((size_t)threads * 4);
        auto run = [&](int it) { k_amd_wmma_f16_reg<<<blocks, 256>>>(it, out.as<float>()); };
        const int it = wmma_iters(timed(x, [&] { run(256); }));
        const float ms = timed(x, [&] { run(it); });
        live_cols(m, "tflops_wmma_f16_reg", waves * it * 4 * 8192.0 / (ms * 1e9));
        // Sustained: launches of at most 100 ms for 3 s; median of those ending in the last second.
        const int sit = std::max(1, (int)(it * 90.0 / ms));
        std::vector<double> last;
        const auto t0 = clk::now();
        while (since_us(t0) < 3e6) {
            const float lms = timed(x, [&] { run(sit); });
            if (since_us(t0) >= 2e6) last.push_back(lms);
        }
        if (last.empty()) throw Fail{"no sustained launch"};
        const double sus = waves * sit * 4 * 8192.0 / (pct(last, 0.5) * 1e9);
        m.f("tflops_wmma_f16_reg_c16_sus", sus).b("meets_93tflops", sus >= 92.6).b("meets_105tflops", sus >= 105);
    }
    {
        DMem out((size_t)threads * 8 * 4);
        auto run = [&](int it) { k_amd_wmma_iu8_reg<<<blocks, 256>>>(it, out.as<unsigned>()); };
        const int it = wmma_iters(timed(x, [&] { run(256); }));
        const float ms = timed(x, [&] { run(it); });
        live_cols(m, "tflops_wmma_iu8_reg", waves * it * 4 * 8192.0 / (ms * 1e9));
        uint32_t P[16][16];
        for (int mm = 0; mm < 16; ++mm)
            for (int nn = 0; nn < 16; ++nn) {
                int acc = 0;
                for (int w = 0; w < 4; ++w) acc = q4amd::dp4a_ss((int)pat(mm * 4 + w, SEED_A), (int)pat(nn * 4 + w, SEED_B), acc);
                P[mm][nn] = (uint32_t)acc;
            }
        const std::vector<uint32_t> got = download<uint32_t>(out, (size_t)threads * 8);
        for (int g = 0; g < threads; ++g) {
            const int lane = g & 31;
            for (int i = 0; i < 8; ++i) {
                uint32_t e = 4u * (uint32_t)it * P[2 * i + lane / 16][lane & 15];
                for (uint32_t j = 0; j < 4; ++j) e += pat(lane * 8 + i, 10 + j);
                ok = ok && got[(size_t)g * 8 + i] == e;
            }
        }
    }
    {
        const int tiles = (int)(SLAB / ((size_t)MM_KS * 16 * 32));
        DMem w(SLAB), xt((size_t)16 * MM_KS * 32), y((size_t)tiles * 256 * 4);
        HIPCK(hipMemset(w.p, 0x3C, w.n));
        HIPCK(hipMemset(xt.p, 0x3C, xt.n));
        const float ms = med3(x, [&] {
            k_amd_wmma_f16_stream<<<tiles / 8, 256>>>(w.as<const h16v>(), xt.as<const h16v>(), tiles, y.as<float>());
        });
        live_cols(m, "tflops_wmma_f16_stream", 2.0 * tiles * 16 * (MM_KS * 16) * 16 / (ms * 1e9));
    }
    {
        const int tiles = (int)(SLAB / ((size_t)MM_KS * 16 * 16)), VT = 128;
        DMem w(SLAB), xt((size_t)16 * MM_KS * 16), y((size_t)tiles * 256 * 4);
        fill(x, w.p, w.n, SEED_W);
        fill(x, xt.p, xt.n, SEED_X);
        const float ms = med3(x, [&] {
            k_amd_wmma_iu8_stream<<<tiles / 8, 256>>>(w.as<const i4v>(), xt.as<const i4v>(), tiles, y.as<int>());
        });
        live_cols(m, "tflops_wmma_iu8_stream", 2.0 * tiles * 16 * (MM_KS * 16) * 16 / (ms * 1e9));
        const std::vector<int> got = download<int>(y, (size_t)VT * 256);
        for (int tile = 0; tile < VT; ++tile)
            for (int rr = 0; rr < 16; ++rr)
                for (int nn = 0; nn < 16; ++nn) {
                    int acc = 0;
                    for (int ks = 0; ks < MM_KS; ++ks)
                        for (int w4 = 0; w4 < 4; ++w4)
                            acc = q4amd::dp4a_ss((int)pat((((size_t)tile * MM_KS + ks) * 16 + rr) * 4 + w4, SEED_W),
                                                 (int)pat(((size_t)nn * MM_KS + ks) * 4 + w4, SEED_X), acc);
                    ok = ok && got[((size_t)tile * 16 + rr) * 16 + nn] == acc;
                }
    }
    return ok;
}

static Res r5(Ctx& x) {
    Res r;
    size_t fr = 0, tot = 0;
    HIPCK(hipMemGetInfo(&fr, &tot));
    const size_t keep = (size_t)q4amd::VRAM_RESERVE_MIB * MIB + SLAB;
    const size_t ns = fr > keep ? std::min<size_t>(32, (fr - keep) / SLAB) : 0;
    if (ns == 0) throw Fail{"not enough free VRAM"};
    bool sum_ok = true;
    double ms = 0, gms = 0;
    {
        std::vector<DMem> slabs;
        slabs.reserve(ns);
        for (size_t i = 0; i < ns; ++i) {
            slabs.emplace_back(SLAB);
            HIPCK(hipMemset(slabs.back().p, 1, SLAB));
        }
        for (const DMem& s : slabs) stream_sum(x, s.p, s.n, sum_ok);
        for (const DMem& s : slabs) ms += stream_sum(x, s.p, s.n, sum_ok);
        for (const DMem& s : slabs) {
            gms += stream_sum(x, s.p, s.n, sum_ok);
            const auto t0 = clk::now();
            while (since_us(t0) < 100.0) {}  // spin: OS sleeps are too coarse for 0.1 ms
        }
    }
    const double bytes = (double)(ns * SLAB);
    r.m.f("gib", bytes / (1ull << 30)).f("gbps", bytes / (ms * 1e6)).f("gbps_gapped", bytes / (gms * 1e6));
    const bool dp4a_ok = check_dp4a(x), gemv_ok = gemv(x, r.m), iu8_ok = wmma(x, r.m);
    r.m.b("sum_ok", sum_ok).b("dp4a_ok", dp4a_ok).b("gemv_ok", gemv_ok).b("iu8_ok", iu8_ok);
    r.pass = sum_ok && dp4a_ok && gemv_ok && iu8_ok;
    return r;
}

// N4: IU4 in registers, then one slab of Q4_0 times 8 int8 tokens as 16 nibble columns on IU4 against 8 live IU8 columns.
static Res r5n(Ctx& x) {
    Res r;
    constexpr int KS = GEMV_K / 16, tiles = Q4_ROWS / 16, VR = 2048;
    const int blocks = x.cus * 4, threads = blocks * 256;
    size_t fr = 0, tot = 0;
    HIPCK(hipMemGetInfo(&fr, &tot));
    const size_t need = SLAB + (size_t)Q4_ROWS * 9 * 4 + (size_t)threads * 8 * 4 + 64 * 1024;
    if (fr < need + (size_t)q4amd::VRAM_RESERVE_MIB * MIB) throw Fail{"not enough free VRAM"};
    bool reg_ok = true, nib_ok = true, iu8_ok = true;
    {
        DMem out((size_t)threads * 8 * 4);
        auto run = [&](int it) { k_amd_wmma_iu4_reg<<<blocks, 256>>>(it, out.as<unsigned>()); };
        const int it = wmma_iters(timed(x, [&] { run(256); }));
        const float ms = timed(x, [&] { run(it); });
        live_cols(r.m, "tflops_wmma_iu4_reg", threads / 32.0 * it * 4 * 8192.0 / (ms * 1e9));
        uint32_t P[16][16];
        for (int mm = 0; mm < 16; ++mm)
            for (int nn = 0; nn < 16; ++nn) {
                uint32_t acc = 0;
                for (int w = 0; w < 2; ++w)
                    for (int j = 0; j < 8; ++j) acc += ((pat(mm * 2 + w, SEED_A) >> 4 * j) & 15u) * ((pat(nn * 2 + w, SEED_B) >> 4 * j) & 15u);
                P[mm][nn] = acc;
            }
        const std::vector<uint32_t> got = download<uint32_t>(out, (size_t)threads * 8);
        for (int g = 0; g < threads; ++g) {
            const int lane = g & 31;
            for (int i = 0; i < 8; ++i) {
                uint32_t e = 4u * (uint32_t)it * P[2 * i + lane / 16][lane & 15];
                for (uint32_t j = 0; j < 4; ++j) e += pat(lane * 8 + i, 10 + j);
                reg_ok = reg_ok && got[(size_t)g * 8 + i] == e;
            }
        }
    }
    // 8 int8 tokens; su is q4_dot_nib's activation sum, a by-product of quantizing x
    std::vector<int8_t> xv((size_t)8 * GEMV_K);
    for (size_t i = 0; i < xv.size(); ++i) xv[i] = (int8_t)(uint8_t)pat(i, SEED_X);
    std::vector<int> su(8, 0);
    for (int c = 0; c < 8; ++c)
        for (int k = 0; k < GEMV_K; ++k) su[c] += xv[(size_t)c * GEMV_K + k] + 128;
    // nibble p of k step 2t + h pairs with chunk t's weight 8h + p/2 (+16 when p is odd), as in the raw chunk bytes
    std::vector<uint32_t> xb4((size_t)KS * 16 * 2);
    for (int ks = 0; ks < KS; ++ks)
        for (int nn = 0; nn < 16; ++nn) {
            uint64_t v = 0;
            for (int p = 0; p < 16; ++p) {
                const int k = 32 * (ks / 2) + 8 * (ks % 2) + p / 2 + 16 * (p % 2), u = xv[(size_t)(nn & 7) * GEMV_K + k] + 128;
                v |= (uint64_t)(nn < 8 ? u >> 4 : u & 15) << 4 * p;
            }
            xb4[((size_t)ks * 16 + nn) * 2] = (uint32_t)v;
            xb4[((size_t)ks * 16 + nn) * 2 + 1] = (uint32_t)(v >> 32);
        }
    std::vector<int8_t> xb8((size_t)KS * 8 * 16);
    for (int ks = 0; ks < KS; ++ks)
        for (int c = 0; c < 8; ++c) std::memcpy(&xb8[((size_t)ks * 8 + c) * 16], &xv[(size_t)c * GEMV_K + 16 * ks], 16);
    std::vector<int> ref((size_t)VR * 8);
    std::vector<uint8_t> q(GEMV_K);
    for (int rr = 0; rr < VR; ++rr) {
        for (int t = 0; t < Q4_CH; ++t)
            for (int j = 0; j < 16; ++j) {
                const uint8_t b = (uint8_t)(pat((((size_t)(rr / 16) * Q4_CH + t) * 16 + rr % 16) * 4 + j / 4, SEED_W) >> 8 * (j % 4));
                q[32 * t + j] = b & 15;
                q[32 * t + 16 + j] = b >> 4;
            }
        for (int c = 0; c < 8; ++c) ref[(size_t)rr * 8 + c] = q4amd::q4_dot_ref(q.data(), &xv[(size_t)c * GEMV_K], GEMV_K);
    }
    DMem w(SLAB), dx4(xb4.size() * 4), dx8(xb8.size()), dsq((size_t)Q4_ROWS * 4), dsu(8 * 4), y((size_t)Q4_ROWS * 8 * 4);
    fill(x, w.p, w.n, SEED_W);
    HIPCK(hipMemcpy(dx4.p, xb4.data(), dx4.n, hipMemcpyHostToDevice));
    HIPCK(hipMemcpy(dx8.p, xb8.data(), dx8.n, hipMemcpyHostToDevice));
    HIPCK(hipMemcpy(dsu.p, su.data(), dsu.n, hipMemcpyHostToDevice));
    const i4v* wp = w.as<const i4v>();
    timed(x, [&] { k_amd_q4_rowsum<<<Q4_ROWS / 256, 256>>>(wp, Q4_ROWS, dsq.as<int>()); });  // untimed, as a load-time table
    const int grid = x.cus * 2;
    HIPCK(hipMemset(y.p, 0xFF, y.n));
    const float ms4 = med3(x, [&] {
        k_amd_q4_iu4nib_stream<<<grid, 256>>>(wp, dx4.as<const i2v>(), dsq.as<const int>(), dsu.as<const int>(), tiles, y.as<int>());
    });
    nib_ok = download<int>(y, (size_t)VR * 8) == ref;
    HIPCK(hipMemset(y.p, 0xFF, y.n));
    const float ms8 = med3(x, [&] { k_amd_q4_iu8_stream<<<grid, 256>>>(wp, dx8.as<const i4v>(), dsu.as<const int>(), tiles, y.as<int>()); });
    iu8_ok = download<int>(y, (size_t)VR * 8) == ref;
    r.m.f("ms_iu4nib", ms4).f("ms_iu8", ms8).f("speedup_nib", ms8 / ms4).b("meets_1p6x", ms8 >= 1.6 * ms4).b("meets_15pct", ms8 >= 1.15 * ms4).b("nib_ok", nib_ok)
        .b("iu8_ok", iu8_ok).b("reg_ok", reg_ok);
    r.pass = nib_ok && iu8_ok && reg_ok;
    return r;
}

static void fill8(std::vector<int8_t>& v, uint32_t seed) {
    for (size_t i = 0; i < v.size() / 4; ++i) {
        const uint32_t w = pat(i, seed);
        std::memcpy(&v[4 * i], &w, 4);
    }
}

static void fill_scales(std::vector<float>& v, uint32_t seed) {
    for (size_t i = 0; i < v.size(); ++i) v[i] = 0.01f + (float)(pat(i, seed) >> 8) * 5.9604645e-10f;
}

// R11's keys and queries; copies of earlier groups give equal scores, so the lower-index tie rule is exercised.
static void idx_inputs(std::vector<int8_t>& keys, std::vector<float>& ks, std::vector<int8_t>& qv, std::vector<float>& qs, int L, int S) {
    fill8(keys, 1101);
    fill8(qv, 1102);
    fill_scales(ks, 1103);
    fill_scales(qs, 1104);
    for (int l = 0; l < L; ++l)
        for (int g = 61; g < S; g += 61) {
            const size_t d = (size_t)l * S + g, s = d - 5;
            std::memcpy(&keys[d * 128], &keys[s * 128], 128);
            ks[d] = ks[s];
        }
}

static Res r11(Ctx& x) {
    Res r;
    constexpr int L = 10, S = 131072, Q = 8;
    std::vector<int8_t> keys((size_t)L * S * 128), qv((size_t)L * 32 * 128);
    std::vector<float> ks((size_t)L * S), qs((size_t)L * 32);
    idx_inputs(keys, ks, qv, qs, L, S);
    DMem dk(keys.size()), dks(ks.size() * 4), dq(qv.size()), dqs(qs.size() * 4), dsc((size_t)L * Q * S * 4), dout((size_t)L * Q * 512 * 4);
    HIPCK(hipMemcpy(dk.p, keys.data(), dk.n, hipMemcpyHostToDevice));
    HIPCK(hipMemcpy(dks.p, ks.data(), dks.n, hipMemcpyHostToDevice));
    HIPCK(hipMemcpy(dq.p, qv.data(), dq.n, hipMemcpyHostToDevice));
    HIPCK(hipMemcpy(dqs.p, qs.data(), dqs.n, hipMemcpyHostToDevice));
    bool same = true;
    double ms[2];
    const int ns[2] = {65536, 131072};
    std::vector<float> sc(S);
    std::vector<uint32_t> ref(512);
    for (int v = 0; v < 2; ++v) {
        const int n = ns[v];
        auto round = [&] {
            k_amd_idx_score<<<dim3(n / 256, L), 256>>>(dk.as<int8_t>(), dks.as<float>(), dq.as<int8_t>(), dqs.as<float>(), n, S, dsc.as<float>());
            k_amd_idx_top512<<<dim3(Q, L), 1024>>>(dsc.as<float>(), n, S, dout.as<uint32_t>());
        };
        for (int i = 0; i < 3; ++i) timed(x, round);
        std::vector<double> t;
        for (int i = 0; i < 20; ++i) t.push_back(timed(x, round));
        ms[v] = pct(t, 0.5);
        const std::vector<uint32_t> got = download<uint32_t>(dout, (size_t)L * Q * 512);
        for (int l = 0; l < L; ++l)
            for (int q = 0; q < Q; ++q) {
                for (int g = 0; g < n; ++g)
                    sc[g] = q4amd::idx_score(&keys[((size_t)l * S + g) * 128], ks[(size_t)l * S + g], &qv[((size_t)l * 32 + q * 4) * 128],
                                             &qs[(size_t)l * 32 + q * 4]);
                q4amd::topk512_exact(sc.data(), (uint32_t)n, ref.data());
                same = same && std::equal(ref.begin(), ref.end(), got.begin() + ((size_t)l * Q + q) * 512);
            }
    }
    const bool within = ms[0] <= 0.5 && ms[1] <= 0.8;
    r.m.f("ms_256k", ms[0]).f("ms_512k", ms[1]).b("identical", same).b("within_budget", within);
    if (!within) r.note = "budget 0.5 ms at 256K, 0.8 ms at 512K";
    r.pass = same;
    return r;
}

// N8: R11's keys with queries that drift 4 bytes in 128 per step (all rewritten at step 32), selected through a carried threshold.
static Res r11c(Ctx& x) {
    Res r;
    constexpr int L = 10, S = 131072, Q = 8, R = L * Q, STEPS = 64, SHIFT = 32;
    const int ns[2] = {65536, 131072}, mpct[3] = {0, 2, 5};
    const float frac[3] = {0.0f, 0.02f, 0.05f};
    const char* const sz[2] = {"256k", "512k"};
    size_t fr = 0, tot = 0;
    HIPCK(hipMemGetInfo(&fr, &tot));
    const size_t need = (size_t)L * S * 132 + (size_t)L * 32 * 132 + (size_t)R * S * 4 + (size_t)R * CAND_CAP * 8 + (size_t)R * 512 * 8 + (size_t)R * 28;
    if (fr < need + (size_t)q4amd::VRAM_RESERVE_MIB * MIB) throw Fail{"not enough free VRAM"};
    std::vector<int8_t> keys((size_t)L * S * 128), qv((size_t)L * 32 * 128);
    std::vector<float> ks((size_t)L * S), qs((size_t)L * 32);
    idx_inputs(keys, ks, qv, qs, L, S);
    DMem dk(keys.size()), dks(ks.size() * 4), dq(qv.size()), dqs(qs.size() * 4), dsc((size_t)R * S * 4), dref((size_t)R * 512 * 4),
        dsel((size_t)R * 512 * 4), dcnt((size_t)R * 4), dcand((size_t)R * CAND_CAP * 8), dthr((size_t)6 * R * 4);
    HIPCK(hipMemcpy(dk.p, keys.data(), dk.n, hipMemcpyHostToDevice));
    HIPCK(hipMemcpy(dks.p, ks.data(), dks.n, hipMemcpyHostToDevice));
    HIPCK(hipMemset(dthr.p, 0xFF, dthr.n));  // NaN: step 0 keeps nothing and takes the second pass
    float* const sc = dsc.as<float>();
    uint32_t* const sel = dsel.as<uint32_t>();
    // the existing exact path on layers l0 to l0 + nl - 1
    auto exact = [&](int n, int l0, int nl, uint32_t* out) {
        k_amd_idx_score<<<dim3(n / 256, nl), 256>>>(dk.as<int8_t>() + (size_t)l0 * S * 128, dks.as<float>() + (size_t)l0 * S,
                                                    dq.as<int8_t>() + l0 * 32 * 128, dqs.as<float>() + l0 * 32, n, S, sc + (size_t)l0 * Q * S);
        k_amd_idx_top512<<<dim3(Q, nl), 1024>>>(sc + (size_t)l0 * Q * S, n, S, out + l0 * Q * 512);
    };
    double ms[2][3] = {};
    long long second[2][3] = {}, over[2][3] = {};
    bool same = true, host_ok = true;
    std::vector<float> hs, th0(R), th1(R);
    std::vector<uint32_t> hsel(512);
    for (int s = 0; s < STEPS; ++s) {
        if (s == SHIFT) {  // abrupt regime shift: new query bytes and scales
            fill8(qv, 1106);
            fill_scales(qs, 1107);
        } else if (s > 0) {
            for (size_t h = 0; h < qv.size() / 128; ++h) {
                const uint32_t v = pat(h, 1105 + s);
                std::memcpy(&qv[h * 128 + 4 * (s % 32)], &v, 4);
            }
        }
        HIPCK(hipMemcpy(dq.p, qv.data(), dq.n, hipMemcpyHostToDevice));
        HIPCK(hipMemcpy(dqs.p, qs.data(), dqs.n, hipMemcpyHostToDevice));
        const bool host = s == 0 || s == 1 || s == STEPS - 1;
        if (host) {
            hs.resize((size_t)R * S);
            for (int l = 0; l < L; ++l)
                for (int q = 0; q < Q; ++q)
                    for (int g = 0; g < S; ++g)
                        hs[((size_t)l * Q + q) * S + g] = q4amd::idx_score(&keys[((size_t)l * S + g) * 128], ks[(size_t)l * S + g],
                                                                          &qv[((size_t)l * 32 + q * 4) * 128], &qs[(size_t)l * 32 + q * 4]);
        }
        for (int v = 0; v < 2; ++v) {
            const int n = ns[v];
            timed(x, [&] { exact(n, 0, L, dref.as<uint32_t>()); });
            const std::vector<uint32_t> ref = download<uint32_t>(dref, (size_t)R * 512);
            for (int m = 0; m < 3; ++m) {
                float* const th = dthr.as<float>() + (v * 3 + m) * R;
                const bool hc = host && m == 0;
                if (hc) HIPCK(hipMemcpy(th0.data(), th, R * 4, hipMemcpyDeviceToHost));
                HIPCK(hipMemset(sel, 0xFF, dsel.n));
                const float fast = timed(x, [&] {
                    HIPCK(hipMemsetAsync(dcnt.p, 0, dcnt.n, nullptr));
                    k_amd_idx_score_carry<<<dim3(n / 256, L), 256>>>(dk.as<int8_t>(), dks.as<float>(), dq.as<int8_t>(), dqs.as<float>(), n, S, th, frac[m],
                                                                    dcnt.as<unsigned>(), dcand.as<unsigned long long>());
                    k_amd_idx_top512_cand<<<dim3(Q, L), 1024>>>(dcnt.as<unsigned>(), dcand.as<unsigned long long>(), th, sel);
                });
                const std::vector<unsigned> cnt = download<unsigned>(dcnt, R);
                std::vector<int> redo;
                for (int l = 0; l < L; ++l) {
                    int bad = 0;
                    for (int q = 0; q < Q; ++q) {
                        const unsigned c = cnt[l * Q + q];
                        bad += c < 512u || c > (unsigned)CAND_CAP;
                        if (s > 0) over[v][m] += c > (unsigned)CAND_CAP;
                    }
                    if (s > 0) second[v][m] += bad;
                    if (bad) redo.push_back(l);
                }
                // second pass: the existing two kernels on each layer with a short or full list, then its rows' thr
                const float slow = redo.empty() ? 0.0f : timed(x, [&] {
                    for (int l : redo) {
                        exact(n, l, 1, sel);
                        k_amd_sel_thr<<<Q, 32>>>(sc + (size_t)l * Q * S, S, sel + l * Q * 512, th + l * Q);
                    }
                });
                if (s > 0) ms[v][m] += fast + slow;
                const std::vector<uint32_t> got = download<uint32_t>(dsel, (size_t)R * 512);
                same = same && got == ref;
                if (!hc) continue;
                // host rule at margin 0: same selection, kept count and carried score
                HIPCK(hipMemcpy(th1.data(), th, R * 4, hipMemcpyDeviceToHost));
                for (int i = 0; i < R; ++i) {
                    const float* hr = &hs[(size_t)i * S];
                    const float t0 = carry_t0(th0[i], 0.0f);
                    bool sp = false;
                    const float want = q4amd::topk512_carry(hr, (uint32_t)n, t0, hsel.data(), &sp);
                    const long long kept = std::count_if(hr, hr + n, [t0](float z) { return z >= t0; });
                    host_ok = host_ok && kept == (long long)cnt[i] && std::equal(hsel.begin(), hsel.end(), got.begin() + (size_t)i * 512) &&
                              (want == th1[i] || (want != want && th1[i] != th1[i]));
                }
            }
        }
    }
    const double rows = (double)(STEPS - 1) * R;
    double worst[3] = {};
    for (int v = 0; v < 2; ++v)
        for (int m = 0; m < 3; ++m) r.m.f(("ms_" + std::string(sz[v]) + "_m" + std::to_string(mpct[m])).c_str(), ms[v][m] / (STEPS - 1));
    for (int v = 0; v < 2; ++v)
        for (int m = 0; m < 3; ++m) {
            r.m.f(("second_pass_rate_" + std::string(sz[v]) + "_m" + std::to_string(mpct[m])).c_str(), second[v][m] / rows);
            worst[m] = std::max(worst[m], second[v][m] / rows);
        }
    for (int v = 0; v < 2; ++v)
        for (int m = 0; m < 3; ++m) r.m.f(("overflow_rate_" + std::string(sz[v]) + "_m" + std::to_string(mpct[m])).c_str(), over[v][m] / rows);
    const int best = (int)(std::min_element(worst, worst + 3) - worst);
    r.m.i("best_margin_pct", mpct[best]).b("within_rate", worst[best] < 0.05).b("identical", same).b("host_ok", host_ok);
    r.pass = same && host_ok;
    return r;
}

constexpr uint64_t R1B_STALL_MS = 20;  // a wait aborts after 20 ms of polling in which no task finished anywhere
constexpr float R1B_STEP_MS = 50;

static Res r1b(Ctx& x) {
    using namespace q4amd;
    Res r;
    const int minutes = x.minutes;
    std::vector<int> wgs = x.wgs;
    int occ = 0;
    HIPCK(hipOccupancyMaxActiveBlocksPerMultiprocessor(&occ, k_amd_tape_step, (int)R1B_WORDS, 0));
    if (occ < 1) throw Fail{"k_amd_tape_step: no occupancy"};
    const int full = occ * x.cus;
    if (wgs.empty()) wgs = {full, std::max(1, full / 2), std::max(1, full / 4)};
    int clock_khz = 0;
    HIPCK(hipDeviceGetAttribute(&clock_khz, hipDeviceAttributeWallClockRate, x.dev));
    if (clock_khz <= 0) throw Fail{"no wall clock rate"};
    const uint64_t stall = (uint64_t)clock_khz * R1B_STALL_MS;

    std::vector<TapeTask> tasks;
    for (uint32_t s = 0; s < R1B_STAGES; ++s)
        for (uint32_t k = 0; k < R1B_TASKS; ++k) tasks.push_back({s, s ? s - 1 : TAPE_NO_DEP, k * R1B_ITEMS, R1B_ITEMS});
    const std::vector<uint32_t> total(R1B_STAGES, R1B_TASKS);
    DMem dst(sizeof(TapeState)), dtasks(tasks.size() * sizeof(TapeTask)), dscr(2 * R1B_WORDS * 4), dcks(R1B_STAGES * 8);
    char* const st = dst.as<char>();
    HIPCK(hipMemset(st, 0, sizeof(TapeState)));
    HIPCK(hipMemcpy(st + offsetof(TapeState, stage_total), total.data(), R1B_STAGES * 4, hipMemcpyHostToDevice));
    HIPCK(hipMemcpy(dtasks.p, tasks.data(), dtasks.n, hipMemcpyHostToDevice));
    std::vector<uint64_t> want(R1B_STAGES), got(R1B_STAGES);
    for (uint32_t s = 0; s < R1B_STAGES; ++s) want[s] = r1b_expected_checksum(s);
    std::vector<uint32_t> last(R1B_WORDS);
    std::vector<std::vector<uint64_t>> first(wgs.size());
    std::vector<double> ms;
    long long steps = 0, aborts = 0, resets = 0, errors = 0;

    // One launch runs the whole tape; the host waits on its event, then reads abort.
    auto step = [&](int wg) {
        HIPCK(hipMemsetAsync(st, 0, offsetof(TapeState, stage_total), nullptr));
        HIPCK(hipMemsetAsync(dcks.p, 0, dcks.n, nullptr));
        ms.push_back(timed(x, [&] {
            k_amd_tape_step<<<wg, R1B_WORDS>>>(dst.as<TapeState>(), dtasks.as<TapeTask>(), (uint32_t)tasks.size(), dscr.as<uint32_t>(),
                                               dcks.as<uint64_t>(), stall);
        }));
        ++steps;
        uint32_t ab = 0;
        HIPCK(hipMemcpy(&ab, st + offsetof(TapeState, abort), 4, hipMemcpyDeviceToHost));
        aborts += ab != 0;
        return ab == 0;
    };

    const auto end = clk::now() + std::chrono::minutes(minutes);
    try {
        for (size_t n = 0; clk::now() < end; ++n) {
            const size_t w = n % wgs.size();
            if (!step(wgs[w]) && !step(wgs[w])) continue;  // an aborted step is retried once
            HIPCK(hipMemcpy(got.data(), dcks.p, dcks.n, hipMemcpyDeviceToHost));
            HIPCK(hipMemcpy(last.data(), dscr.as<uint32_t>() + (R1B_STAGES - 1) % 2 * R1B_WORDS, R1B_WORDS * 4, hipMemcpyDeviceToHost));
            got[R1B_STAGES - 1] = stage_checksum(last.data(), R1B_WORDS);
            for (uint32_t s = 0; s < R1B_STAGES; ++s) errors += got[s] != want[s];
            if (first[w].empty()) first[w] = got;
        }
    } catch (const Fail& f) {
        ++resets;  // any HIP error inside the step loop counts as a device reset and ends the check
        r.note = f.what;
    }

    bool same = true;
    for (const auto& f : first) same = same && !f.empty() && f == first[0];
    std::string tested;
    for (int w : wgs) tested += (tested.empty() ? "" : ", ") + std::to_string(w);
    const double mx = ms.empty() ? 0.0 : *std::max_element(ms.begin(), ms.end());
    r.m.i("minutes", minutes).i("wall_clock_khz", clock_khz).i("steps", steps).i("aborts", aborts).i("resets", resets).i("checksum_errors", errors);
    if (!ms.empty()) r.m.obj("step_ms", J().f("median", pct(ms, 0.5)).f("p99", pct(ms, 0.99)).f("max", mx));
    r.m.raw("workgroups_tested", "[" + tested + "]").b("identical_across_workgroups", same);
    r.pass = steps > 0 && aborts == 0 && resets == 0 && errors == 0 && mx <= R1B_STEP_MS && same;
    return r;
}

// ---------------------------------------------------------------- checks in their own headers, each defining static Res <name>(Ctx&)

// What a header's check is until built: "static constexpr auto <name> = not_built;". It makes no device call.
static Res not_built(Ctx&) { return Res{false, J(), "not built"}; }

#include "amd/checks_r1m.hpp"
#include "amd/checks_r12.hpp"
#include "amd/checks_dot2.hpp"
#include "amd/checks_cgemm.hpp"
#include "amd/checks_primeq.hpp"
#include "amd/checks_handoff.hpp"
#include "amd/checks_stream.hpp"
#include "amd/checks_probe.hpp"
#include "amd/checks_paging.hpp"
#include "amd/checks_fp.hpp"
static constexpr auto frames = not_built;  // Task 61 replaces this line with #include "amd/checks_frames.hpp"

// ---------------------------------------------------------------- main

struct Check {
    const char* name;  // --list and --check name; the JSON "check" is "R" + the rest for an r name, else the name itself
    Res (*run)(Ctx&);  // the check, or not_built for a stub; null for r0, which main runs before the others
    bool needs_flag;   // refused with "needs --allow-overcommit" unless that flag is given
};

// Every check, in --list order; a header that builds its check replaces its stub line and keeps its row here.
static const Check CHECKS[] = {
    {"r0", nullptr, false},  {"r1", r1, false},         {"r1b", r1b, false},       {"r1m", r1m, false},
    {"r2", r2, false},       {"r3a", r3a, false},       {"r3b", r3b, false},       {"r4", r4, false},
    {"r5", r5, false},       {"r5n", r5n, false},       {"r11", r11, false},       {"r11c", r11c, false},
    {"r12", r12, false},     {"dot2", dot2, false},     {"cgemm", cgemm, false},   {"primeq", primeq, false},
    {"handoff", handoff, false}, {"ntload", ntload, false}, {"phase", phase, false}, {"iu4ord", iu4ord, false},
    {"hwid", hwid, false},   {"paging", paging, true},  {"fpk", fpk, false},       {"frames", frames, false},
};

static bool record_only(const std::string& c) { return c == "r1" || c == "r2" || c == "r3b" || c == "r4"; }

static Res run_check(const Check& k, Ctx& x) {
    x.longest = 0;
    Res r;
    try {
        r = k.run(x);
    } catch (const Fail& f) {
        r = Res{};
        r.note = f.what;
    } catch (const std::bad_alloc&) {
        r = Res{};
        r.note = "host memory";
    } catch (const std::exception& e) {
        r = Res{};
        r.note = e.what();
    }
    if (x.longest > 0) r.m.f("longest_kernel_ms", x.longest);
    if (x.longest > 250 && r.note.empty()) r.note = "kernel over 250 ms";
    return r;
}

static void emit(const std::string& c, const Res& r) {
    std::printf("{\"check\": %s, \"pass\": %s, \"metrics\": {%s}, \"note\": %s}\n", jstr(c[0] == 'r' ? "R" + c.substr(1) : c).c_str(),
                r.pass ? "true" : "false", r.m.s.c_str(), jstr(r.note).c_str());
    std::fflush(stdout);
}

static int usage() {
    std::fprintf(stderr, "usage: selftest_amd --check <r0,r1,...> [--minutes N] [--workgroups a,b,...] [--table FILE | --table-mib M]"
                         " [--hold-mib H] [--allow-overcommit] [--paging-from-mib M] [--paging-to-mib M] | --list\n");
    return 2;
}

// Whole-string decimal integer from lo to hi; empty, spaces, '+' and suffixes fail.
static bool parse_int(const std::string& s, int lo, int hi, int& out) {
    const auto r = std::from_chars(s.data(), s.data() + s.size(), out);
    return r.ec == std::errc{} && r.ptr == s.data() + s.size() && out >= lo && out <= hi;
}

static std::vector<std::string> split_commas(const std::string& v) {
    std::vector<std::string> out;
    for (size_t p = 0; p <= v.size();) {
        const size_t q = std::min(v.find(',', p), v.size());
        out.push_back(v.substr(p, q - p));
        p = q + 1;
    }
    return out;
}

int main(int argc, char** argv) {
    std::vector<std::string> want;
    bool list = false, table_mib_set = false;
    Ctx x;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--list") {
            list = true;
        } else if (a == "--check" && i + 1 < argc) {
            for (const std::string& c : split_commas(argv[++i])) want.push_back(c);
        } else if (a == "--minutes" && i + 1 < argc) {
            if (!parse_int(argv[++i], 1, 1440, x.minutes)) {
                std::fprintf(stderr, "--minutes expects an integer from 1 to 1440\n");
                return 2;
            }
        } else if (a == "--workgroups" && i + 1 < argc) {
            for (const std::string& w : split_commas(argv[++i])) {
                int n = 0;
                if (!parse_int(w, 1, 1000000, n)) {
                    std::fprintf(stderr, "--workgroups expects integers from 1 to 1000000\n");
                    return 2;
                }
                x.wgs.push_back(n);
            }
        } else if (a == "--allow-overcommit") {
            x.allow_overcommit = true;
        } else if (a == "--table" && i + 1 < argc) {
            x.table = argv[++i];
            if (x.table.empty()) {
                std::fprintf(stderr, "--table expects a file path\n");
                return 2;
            }
        } else if (a == "--table-mib" && i + 1 < argc) {
            table_mib_set = true;
            if (!parse_int(argv[++i], 64, INT_MAX, x.table_mib)) {
                std::fprintf(stderr, "--table-mib expects an integer of at least 64\n");
                return 2;
            }
        } else if (a == "--hold-mib" && i + 1 < argc) {
            if (!parse_int(argv[++i], 0, 65536, x.hold_mib)) {
                std::fprintf(stderr, "--hold-mib expects an integer from 0 to 65536\n");
                return 2;
            }
        } else if ((a == "--paging-from-mib" || a == "--paging-to-mib") && i + 1 < argc) {
            if (!parse_int(argv[++i], 1024, INT_MAX, a == "--paging-from-mib" ? x.paging_from_mib : x.paging_to_mib)) {
                std::fprintf(stderr, "%s expects an integer of at least 1024\n", a.c_str());
                return 2;
            }
        } else {
            return usage();
        }
    }
    if (!x.table.empty() && table_mib_set) {
        std::fprintf(stderr, "use --table or --table-mib, not both\n");
        return 2;
    }
    if (x.paging_from_mib >= x.paging_to_mib) {
        std::fprintf(stderr, "--paging-from-mib must be below --paging-to-mib\n");
        return 2;
    }
    if (list) {
        for (size_t i = 0; i < std::size(CHECKS); ++i) std::printf("%s%s", i ? " " : "", CHECKS[i].name);
        std::printf("\n");
        return 0;
    }
    if (want.empty()) return usage();
    std::vector<const Check*> picked;
    for (const std::string& c : want) {
        const Check* k = std::find_if(std::begin(CHECKS), std::end(CHECKS), [&](const Check& e) { return c == e.name; });
        if (k == std::end(CHECKS)) {
            std::fprintf(stderr, "unknown check: %s\n", c.c_str());
            return 2;
        }
        picked.push_back(k);
    }
    const Res r0 = probe(x);
    bool ok = true;
    for (const Check* k : picked) {
        const std::string c = k->name;
        Res r;
        // precedence: r0's own line; needs_flag without the flag; a stub's "not built", device or not; r0's refusal; the check
        if (c == "r0") r = r0;
        else if (k->needs_flag && !x.allow_overcommit) r.note = "needs --allow-overcommit";
        else if (k->run == not_built) r = not_built(x);
        else if (x.dev < 0) r.note = "refused: " + r0.note;
        else r = run_check(*k, x);
        emit(c, r);
        ok = ok && (r.pass || (record_only(c) && x.dev >= 0));
    }
    return ok ? 0 : 1;
}
