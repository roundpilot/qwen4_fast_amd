// Checks iu4ord and hwid (Task 42): included once by selftest_amd.cpp after its helpers and checks.
#pragma once

#include "amd/probe_host.hpp"

// iu4ord: wave w runs tiles w, w + 8, ... of q4amd::iu4_probe_a/b, one IU4 WMMA each, in registers.
__global__ __launch_bounds__(256) void k_amd_iu4_probe(int* out) {
    const int lane = threadIdx.x & 31;
    const i8v z = {};
    for (int t = threadIdx.x >> 5; t < q4amd::IU4_TILES; t += 8) {
        const uint64_t a = q4amd::iu4_probe_a(t, lane & 15), b = q4amd::iu4_probe_b(t, lane & 15);
        const i2v av = {(int)(uint32_t)a, (int)(uint32_t)(a >> 32)}, bv = {(int)(uint32_t)b, (int)(uint32_t)(b >> 32)};
        const i8v c = __builtin_amdgcn_wmma_i32_16x16x16_iu4_w32(false, av, false, bv, z, false);
#pragma unroll
        for (int i = 0; i < 8; ++i) out[(t * 32 + lane) * 8 + i] = c[i];
    }
}

// hwid: thread 0 of each workgroup stores HW_REG_HW_ID1 and a stored marker; workgroup 0 also stores whether each builtin exists.
__global__ __launch_bounds__(256) void k_amd_hwid(uint32_t* out, uint32_t* avail, uint64_t hold_ticks) {
    const uint64_t t0 = (uint64_t)wall_clock64();
    if (threadIdx.x == 0) {
#if defined(__HIP_DEVICE_COMPILE__) && __has_builtin(__builtin_amdgcn_s_getreg)
        out[2 * blockIdx.x] = __builtin_amdgcn_s_getreg((31 << 11) | 23);  // HW_REG_HW_ID1 (id 23), offset 0, width 32
        const uint32_t has_getreg = 1;
#else
        out[2 * blockIdx.x] = 0;
        const uint32_t has_getreg = 0;
#endif
#if defined(__HIP_DEVICE_COMPILE__) && __has_builtin(__builtin_amdgcn_s_setprio)
        __builtin_amdgcn_s_setprio(0);
        const uint32_t has_setprio = 1;
#else
        const uint32_t has_setprio = 0;
#endif
        out[2 * blockIdx.x + 1] = 1;
        if (blockIdx.x == 0) {
            avail[0] = has_getreg;
            avail[1] = has_setprio;
        }
    }
    while ((uint64_t)wall_clock64() - t0 < hold_ticks) {}  // every wave stays for the hold, so the whole grid is resident at once
}

static Res iu4ord(Ctx& x) {
    constexpr size_t N = (size_t)q4amd::IU4_TILES * 256;
    Res r;
    size_t fr = 0, tot = 0;
    HIPCK(hipMemGetInfo(&fr, &tot));
    if (fr < N * 4 + (size_t)q4amd::VRAM_RESERVE_MIB * MIB) throw Fail{"not enough free VRAM"};
    DMem out(N * 4);
    HIPCK(hipMemset(out.p, 0xFF, out.n));
    timed(x, [&] { k_amd_iu4_probe<<<1, 256>>>(out.as<int>()); });  // one workgroup: a fixed set of tiles, not a throughput grid
    const std::vector<int32_t> d = download<int32_t>(out, N);
    const q4amd::Iu4Pairing p = q4amd::iu4_pairing(d.data());
    std::string pairs;
    bool all_paired = true;
    for (int v : p.pair_of) {
        pairs += (pairs.empty() ? "" : ", ") + std::to_string(v);
        all_paired = all_paired && v >= 0;
    }
    r.m.raw("pair_of", "[" + pairs + "]").b("pairs_same_position", p.pairs_same_position).b("is_permutation", p.is_permutation)
        .b("cells_uniform", p.cells_uniform).b("lanes_as_assumed", p.lanes_as_assumed);
    r.pass = p.cells_uniform && all_paired && x.longest <= 250;
    return r;
}

static Res hwid(Ctx& x) {
    constexpr int LAUNCHES = 1000, WINDOW = 100, HOLD_US = 200;
    Res r;
    const int n = occ_grid(x, k_amd_hwid, 256);
    int clock_khz = 0;
    HIPCK(hipDeviceGetAttribute(&clock_khz, hipDeviceAttributeWallClockRate, x.dev));
    if (clock_khz <= 0) throw Fail{"no wall clock rate"};
    const uint64_t hold = (uint64_t)clock_khz * HOLD_US / 1000;
    const size_t words = (size_t)LAUNCHES * n * 2;
    size_t fr = 0, tot = 0;
    HIPCK(hipMemGetInfo(&fr, &tot));
    if (fr < words * 4 + 8 + (size_t)q4amd::VRAM_RESERVE_MIB * MIB) throw Fail{"not enough free VRAM"};
    DMem out(words * 4), avail(8);
    HIPCK(hipMemset(out.p, 0, out.n));
    HIPCK(hipMemset(avail.p, 0xFF, avail.n));  // neither 0 nor 1 until the kernel writes it
    for (int l = 0; l < LAUNCHES; ++l)
        timed(x, [&] { k_amd_hwid<<<n, 256>>>(out.as<uint32_t>() + (size_t)l * n * 2, avail.as<uint32_t>(), hold); });
    const std::vector<uint32_t> got = download<uint32_t>(out, words), av = download<uint32_t>(avail, 2);
    if (av[0] > 1 || av[1] > 1) throw Fail{"no builtin word"};
    std::vector<uint32_t> v((size_t)LAUNCHES * n);
    bool stored = true;
    for (size_t i = 0; i < v.size(); ++i) {
        v[i] = got[2 * i];
        stored = stored && got[2 * i + 1] == 1;
    }
    const q4amd::HwidLayout h = q4amd::hwid_layout(v, (size_t)n, WINDOW);
    const bool has_getreg = av[0] == 1;
    std::string runs;
    for (const q4amd::HwidRun& u : h.runs)
        runs += (runs.empty() ? "{" : ", {") + J().i("lo", u.lo).i("width", u.width).i("distinct", u.distinct).s + "}";
    r.m.b("has_getreg", has_getreg).b("has_setprio", av[1] == 1).i("occ", x.occ).i("workgroups", n).i("launches", LAUNCHES).i("hold_us", HOLD_US)
        .i("distinct_values", h.distinct_values).i("field_or", h.field_or).i("field_and", h.field_and).i("varying_mask", h.varying_mask)
        .raw("runs", "[" + runs + "]").b("stable", h.stable).b("meets_readable", has_getreg && h.varying_mask != 0 && h.stable);
    r.pass = (stored || !has_getreg) && x.longest <= 250;
    if (!stored) r.note = "missing values";
    return r;
}
