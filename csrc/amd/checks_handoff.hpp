// Check handoff (Task 39, rule K7, collector C22): included once by selftest_amd.cpp after its helpers and checks.
#pragma once

// Rounds per launch, blocks per ring, words per 4 KiB block, words per 256-byte control line, timed launches per mode.
constexpr uint32_t HO_ROUNDS = 256, HO_BLOCKS = 256, HO_WORDS = 1024, HO_LINE = 64;
constexpr int HO_TIMED = 407;

// Word w of pair p's block in round r of launch l: injective in (l, r) for fixed p and w (l < 2^23), so an older word always differs.
__host__ __device__ inline uint32_t ho_word(uint32_t p, uint32_t l, uint32_t r, uint32_t w) { return mix32(w ^ mix32((l << 9 | r) ^ mix32(p))); }

// tape_wait's rule on one counter: true once *c >= want, then an acquire if acq; false on abort, or (setting abort) after stall_ticks without *c moving.
__device__ inline bool ho_wait(uint32_t* c, uint32_t want, bool acq, uint32_t* abort, uint64_t stall_ticks) {
    using A = q4amd::DeviceAtomics;
    const uint64_t gap = stall_ticks / 1024 + 1;  // a longer gap between two polls (a preempted queue) counts as this much
    uint32_t seen = A::load_relaxed(c);
    uint64_t prev = A::now(), stalled = 0;
    for (;;) {
        if (A::load_relaxed(abort)) return false;
        const uint32_t v = A::load_relaxed(c);
        if (v >= want) {
            if (acq) A::acquire(c);
            return true;
        }
        const uint64_t t = A::now(), dt = t - prev;
        prev = t;
        if (v != seen) {
            seen = v;
            stalled = 0;
        } else if ((stalled += dt < gap ? dt : gap) >= stall_ticks) {
            A::store_relaxed(abort, 1u);
            return false;
        }
        A::pause();
    }
}

// Workgroup p writes pair p's ring and workgroup p + pairs reads it; ctl is abort, then ready and ack per pair, one line each; out is stale[4], then a sink.
// Modes: 0 acquire, atomic loads; 1 acquire, plain loads (rule K7); 2 relaxed poll, plain loads (the control); 3 as 2 on block r - 1.
__global__ __launch_bounds__(256) void k_amd_handoff(uint32_t* rings, uint32_t* ctl, uint32_t mode, uint32_t launch_no, uint32_t* out,
                                                     uint64_t stall_ticks, uint32_t warm) {
    using A = q4amd::DeviceAtomics;
    __shared__ uint32_t go, nbad;
    const uint32_t t = threadIdx.x, pairs = gridDim.x / 2;
    const bool writer = blockIdx.x < pairs;
    const uint32_t p = writer ? blockIdx.x : blockIdx.x - pairs;
    uint32_t* const ring = rings + (size_t)p * HO_BLOCKS * HO_WORDS;
    uint32_t* const ready = ctl + (1 + 2 * p) * HO_LINE;
    uint32_t* const ack = ready + HO_LINE;
    for (uint32_t r = 1; r <= HO_ROUNDS; ++r) {
        uint32_t* const w = ring + (mode == 3 ? r - 1 : 0) * HO_WORDS + 4 * t;
        auto want = [&](uint32_t k) { return ho_word(p, launch_no, r, 4 * t + k); };
        if (t == 0) {
            // the writer waits for the reader's ack of round r - 1, so it never overwrites a block still being read
            go = writer ? ho_wait(ack, r - 1, true, ctl, stall_ticks) : ho_wait(ready, r, mode < 2, ctl, stall_ticks);
            nbad = 0;
        }
        __syncthreads();
        if (writer || mode < 2) q4amd::wg_acquire_after_barrier();  // mode 2 and 3 readers keep no acquire at all: the controls
        if (!go) return;
        if (writer) {
            *reinterpret_cast<uint4*>(w) = make_uint4(want(0), want(1), want(2), want(3));
            __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");  // each wave's stores reach L2 before ready moves
            __syncthreads();
            if (t == 0) A::store_release(ready, r);
        } else {
            uint32_t bad = 0;
            if (mode == 0) {
                for (uint32_t k = 0; k < 4; ++k) bad += A::load_relaxed(w + k) != want(k);
            } else {
                const uint4 v = *reinterpret_cast<const uint4*>(w);
                bad = (v.x != want(0)) + (v.y != want(1)) + (v.z != want(2)) + (v.w != want(3));
            }
            if (bad) atomicAdd(&nbad, bad);
            __syncthreads();
            if (t == 0) {
                if (nbad) (void)A::fetch_add_relaxed(out + mode, nbad);
                A::store_release(ack, r);
            }
        }
    }
    if (warm && !writer) {
        uint32_t s = 0;
        for (uint32_t i = t; i < HO_BLOCKS * HO_WORDS / 4; i += 256) {
            const uint4 v = reinterpret_cast<const uint4*>(ring)[i];
            s += v.x + v.y + v.z + v.w;
        }
        (void)A::fetch_add_relaxed(out + 4, s);  // keeps the whole-ring reads; the host never reads the sink
    }
}

static Res handoff(Ctx& x) {
    Res r;
    const int n = occ_grid(x, k_amd_handoff, 256) & ~1, pairs = n / 2;
    if (pairs < 1) throw Fail{"no pairs"};
    int clock_khz = 0;
    HIPCK(hipDeviceGetAttribute(&clock_khz, hipDeviceAttributeWallClockRate, x.dev));
    if (clock_khz <= 0) throw Fail{"no wall clock rate"};
    const uint64_t stall = (uint64_t)clock_khz * R1B_STALL_MS;
    const size_t ring_bytes = (size_t)pairs * HO_BLOCKS * HO_WORDS * 4, ctl_bytes = (2 * (size_t)pairs + 1) * HO_LINE * 4, out_bytes = 5 * 4;
    size_t fr = 0, tot = 0;
    HIPCK(hipMemGetInfo(&fr, &tot));
    if (fr < ring_bytes + ctl_bytes + out_bytes + (size_t)q4amd::VRAM_RESERVE_MIB * MIB) throw Fail{"not enough free VRAM"};
    DMem rings(ring_bytes), ctl(ctl_bytes), out(out_bytes);
    HIPCK(hipMemset(out.p, 0, out.n));
    std::vector<double> us[4];
    long long aborts = 0;
    uint32_t launch = 0;  // counts every launch, so no (launch, round) value repeats within the check
    // Each mode's untimed launch, in which readers then read their whole ring, comes first; the timed launches interleave the modes alike.
    for (int i = 0; i <= HO_TIMED; ++i)
        for (uint32_t mode = 0; mode < 4; ++mode) {
            HIPCK(hipMemsetAsync(ctl.p, 0, ctl.n, nullptr));
            ++launch;
            const float ms = timed(x, [&] {
                k_amd_handoff<<<n, 256>>>(rings.as<uint32_t>(), ctl.as<uint32_t>(), mode, launch, out.as<uint32_t>(), stall, i == 0);
            });
            if (i) us[mode].push_back(ms * 1e3 / HO_ROUNDS);
            uint32_t ab = 0;
            HIPCK(hipMemcpy(&ab, ctl.p, 4, hipMemcpyDeviceToHost));
            aborts += ab != 0;
        }
    uint32_t st[5];
    HIPCK(hipMemcpy(st, out.p, out.n, hipMemcpyDeviceToHost));
    // Rule 5: the last launch, mode 3, left block b of pair p as ho_word(p, launch, b + 1, w).
    const std::vector<uint32_t> got = download<uint32_t>(rings, ring_bytes / 4);
    bool host_ok = true;
    for (size_t i = 0; i < got.size() && host_ok; ++i)
        host_ok = got[i] == ho_word((uint32_t)(i / (HO_BLOCKS * HO_WORDS)), launch, (uint32_t)(i / HO_WORDS % HO_BLOCKS) + 1, (uint32_t)(i % HO_WORDS));
    double u[4];
    for (int m = 0; m < 4; ++m) u[m] = pct(us[m], 0.5);
    const bool fresh_clean = st[3] == 0;
    r.m.i("occ", x.occ).i("workgroups", n).i("handoffs", (long long)(HO_TIMED + 1) * HO_ROUNDS * pairs);
    r.m.i("stale_atomic", st[0]).i("stale_acq", st[1]).i("stale_noacq", st[2]).i("stale_fresh", st[3]);
    r.m.f("us_handoff_atomic", u[0]).f("us_handoff_acq", u[1]).f("us_handoff_noacq", u[2]).f("us_handoff_fresh", u[3]);
    r.m.b("acq_clean", st[1] == 0).b("sees_stale", st[2] > 0).b("fresh_clean", fresh_clean).b("meets_acq_1p1x", u[0] >= 1.10 * u[1])
        .b("fresh_beats_acq", fresh_clean && u[1] >= 1.15 * u[3]).i("aborts", aborts).b("host_ok", host_ok);
    r.pass = st[0] == 0 && aborts == 0 && x.longest <= 250 && host_ok;
    return r;
}
