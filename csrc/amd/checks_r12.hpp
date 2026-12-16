// Check r12 (Task 31): second-touch reads across workgroups and the load-ahead tape; included once by selftest_amd.cpp after its helpers.
#pragma once

// Device sizes, local to R12: 28 KiB tasks, 672 per wide stage (18.375 MiB), 64 narrow-wide pairs; Task 26's 60 KiB constants stay host-only.
constexpr uint32_t R12D_TASK_WORDS = 7168, R12D_WIDE_TASKS = 672, R12D_PAIRS = 64, R12D_V = R12D_TASK_WORDS / 4;
static_assert(R12D_V % 256 == 0 && 2 * R12D_PAIRS <= q4amd::MAX_STAGES, "R12 task and tape sizes");
constexpr size_t R12_BUF = 96 * MIB, R12_TRAFFIC = 512 * MIB, R12_EVICT = 512 * MIB;
constexpr uint32_t SEED_R12B = 1201, SEED_R12T = 1202, SEED_R12W = 1203;

// This thread's sum of the four words of every 256th uint4 of p[0, n), from threadIdx.x on; four loads in flight.
__device__ inline uint32_t r12_sum(const uint4* p, size_t n) {
    uint32_t acc = 0;
    size_t e = threadIdx.x;
    for (; e + 768 < n; e += 1024) {
        const uint4 a = p[e], b = p[e + 256], c = p[e + 512], d = p[e + 768];
        acc += a.x + a.y + a.z + a.w + b.x + b.y + b.z + b.w + c.x + c.y + c.z + c.w + d.x + d.y + d.z + d.w;
    }
    for (; e < n; e += 256) {
        const uint4 a = p[e];
        acc += a.x + a.y + a.z + a.w;
    }
    return acc;
}

// Workgroup total of v, valid in thread 0; red holds one word per wave.
__device__ inline uint32_t r12_block_sum(uint32_t v, uint32_t* red) {
    v = wave_sum(v);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = v;
    __syncthreads();
    uint32_t s = 0;
    if (threadIdx.x == 0)
        for (int i = 0; i < 8; ++i) s += red[i];
    __syncthreads();
    return s;
}

// tape_wait's stall rule: a move of the progress word resets the count, else min(dt, gap) accrues; reaching the limit sets abort.
struct R12Stall {
    uint64_t limit, gap, prev, stalled = 0;
    uint32_t seen;
    __device__ R12Stall(uint64_t stall_ticks, uint32_t progress)
        : limit(stall_ticks), gap(stall_ticks / 1024 + 1), prev(q4amd::DeviceAtomics::now()), seen(progress) {}
    __device__ bool over(uint32_t progress, uint32_t* abort) {
        const uint64_t t = q4amd::DeviceAtomics::now(), dt = t - prev;
        prev = t;
        if (progress != seen) {
            seen = progress;
            stalled = 0;
            return false;
        }
        if ((stalled += dt < gap ? dt : gap) < limit) return false;
        q4amd::DeviceAtomics::store_relaxed(abort, 1u);
        return true;
    }
};

// tape_wait's rule with *c as progress: true once *c >= target (then acquire); false on abort or after stall_ticks with *c still.
__device__ inline bool r12_wait_count(uint32_t* c, uint32_t target, uint32_t* abort, uint64_t stall_ticks) {
    using A = q4amd::DeviceAtomics;
    R12Stall sw(stall_ticks, A::load_relaxed(c));
    for (;;) {
        const uint32_t v = A::load_relaxed(c);
        if (v >= target) {
            A::acquire(c);
            return true;
        }
        if (A::load_relaxed(abort) || sw.over(v, abort)) return false;
        A::pause();
    }
}

// R12 part 1, q = gridDim.x / 4: w % 4 == 0 touches part w / 4, w % 4 == 1 reads part (w / 4 + q / 2) % q after every touch, the rest stream traffic.
__global__ __launch_bounds__(256) void k_amd_touch_read(const uint4* buf, size_t words, const uint4* traffic, size_t traffic_words, int mode,
                                                        uint32_t* ctl, unsigned long long* out, uint64_t stall_ticks, uint64_t limit_ticks) {
    using A = q4amd::DeviceAtomics;
    __shared__ uint32_t red[8];
    __shared__ int go;
    const uint32_t t = threadIdx.x, w = blockIdx.x, q = gridDim.x / 4, role = w % 4;
    uint32_t *const ready = ctl, *const done = ctl + 64, *const abort = ctl + 128;  // one 256-byte line each
    unsigned long long* const o = out + 4 * (size_t)w;                             // sum, read start tick, read end tick, traffic passes
    const size_t part = words / q;
    if (role == 0) {
        const uint32_t s = mode ? r12_block_sum(r12_sum(buf + w / 4 * part, part), red) : 0u;
        if (t == 0) {
            o[0] = s;
            A::add_release(ready, 1u);
        }
        return;
    }
    if (role == 1) {
        if (t == 0) {
            go = r12_wait_count(ready, q, abort, stall_ticks);
            o[1] = (unsigned long long)wall_clock64();
        }
        __syncthreads();
        q4amd::wg_acquire_after_barrier();
        if (!go) return;
        const uint32_t s = r12_block_sum(r12_sum(buf + (w / 4 + q / 2) % q * part, part), red);
        if (t == 0) {
            o[2] = (unsigned long long)wall_clock64();
            o[0] = s;
            (void)A::fetch_add_relaxed(done, 1u);
        }
        return;
    }
    if (mode != 2) return;
    const size_t share = traffic_words / (gridDim.x / 2);
    const uint4* const p = traffic + (w / 4 * 2 + role - 2) * share;
    const uint64_t t0 = (uint64_t)wall_clock64();
    uint32_t acc = 0, passes = 0;
    for (bool stop = false; !stop;) {
        acc += r12_sum(p, share);
        ++passes;
        if (t == 0) go = A::load_relaxed(done) >= q || A::load_relaxed(abort) || (uint64_t)wall_clock64() - t0 >= limit_ticks;
        __syncthreads();
        stop = go;
        __syncthreads();
    }
    acc = r12_block_sum(acc, red);
    if (t == 0) {
        o[0] = acc;
        o[3] = passes;
    }
}

// Narrow stage on one workgroup: the previous wide stage's outputs into LDS by glc loads, then r12_narrow on thread 0 (valid there).
__device__ inline uint32_t r12_narrow_stage(uint32_t stage, uint32_t* prev, uint32_t iters, uint32_t* lp) {
    const uint32_t n = prev ? R12D_WIDE_TASKS : 0u;
    for (uint32_t j = threadIdx.x; j < n; j += 256) lp[j] = q4amd::DeviceAtomics::load_relaxed(prev + j);
    __syncthreads();
    return threadIdx.x == 0 ? q4amd::r12_narrow(stage, lp, n, iters) : 0u;
}

// Calibration of narrow_iters: one narrow stage on one workgroup, timed on the device clock.
__global__ __launch_bounds__(256) void k_amd_r12_narrow(uint32_t* prev, uint32_t iters, uint32_t* res, unsigned long long* ticks) {
    __shared__ uint32_t lp[R12D_WIDE_TASKS];
    const long long t0 = wall_clock64();
    const uint32_t v = r12_narrow_stage(1, prev, iters, lp);
    if (threadIdx.x == 0) {
        *res = v;
        *ticks = (unsigned long long)(wall_clock64() - t0);
    }
}

// Word i = 4e + c of a task weighs 2i + 1, as in q4amd::r12_wide.
__device__ inline uint32_t r12_dot(uint4 v, uint32_t e) {
    const uint32_t m = 8 * e + 1;
    return v.x * m + v.y * (m + 2) + v.z * (m + 4) + v.w * (m + 6);
}

// R12 part 2, one whole tape per launch; while a wide task's narrow stage is unpublished, mode 0 polls, 1 copies its tile to LDS, 2 reads LOAD tasks.
__global__ __launch_bounds__(256) void k_amd_tape_load(q4amd::TapeState* st, const q4amd::TapeTask* tasks, uint32_t n_tasks, uint32_t* next_load,
                                                       const q4amd::TapeTask* loads, uint32_t n_loads, const uint4* wts, uint32_t* outs,
                                                       uint32_t* sink, unsigned long long* bar, uint32_t iters, uint64_t stall_ticks, int mode) {
    using namespace q4amd;
    using A = DeviceAtomics;
    constexpr uint32_t W = R12D_WIDE_TASKS, PER = R12D_V / 256;
    __shared__ uint4 tile[R12D_V];  // 28 KiB, declared in every mode so occupancy does not depend on the mode
    __shared__ uint32_t red[8];
    __shared__ int claim, pub, ok, ldj;
    const uint32_t t = threadIdx.x;
    uint32_t fold = 0;                             // mode 2: xor of every LOAD word this thread read
    unsigned long long wait_ticks = 0, waits = 0;  // thread 0: claim-to-published ticks of its wide tasks
    for (;;) {
        uint64_t t_claim = 0;
        if (t == 0) {
            claim = tape_claim<A>(st, n_tasks);
            t_claim = A::now();
        }
        __syncthreads();
        const int i = claim;
        if (i < 0) break;
        const TapeTask k = tasks[i];
        if (k.stage % 2 == 0) {
            if (t == 0) ok = tape_wait<A>(st, k.dep_stage, stall_ticks);
            __syncthreads();
            wg_acquire_after_barrier();
            if (!ok) break;
            const uint32_t v = r12_narrow_stage(k.stage, k.dep_stage == TAPE_NO_DEP ? nullptr : outs + k.dep_stage * W, iters,
                                                reinterpret_cast<uint32_t*>(tile));
            if (t == 0) {
                outs[k.stage * W] = v;
                tape_publish<A>(st, k.stage);
            }
            __syncthreads();  // thread 0 is done with the LDS copy before the next task writes tile
            continue;
        }
        const uint4* const w = wts + ((size_t)(k.stage / 2) * W + k.first) * R12D_V;
        if (t == 0) pub = A::load_relaxed(&st->stage_done[k.dep_stage]) >= st->stage_total[k.dep_stage];
        __syncthreads();
        const bool lds = mode == 1 && !pub;
        if (lds)
            for (uint32_t j = 0; j < PER; ++j) tile[t + 256 * j] = w[t + 256 * j];
        if (mode == 2 && !pub) {
            R12Stall sw(stall_ticks, A::load_relaxed(&st->next_task));
            for (;;) {
                if (t == 0) {
                    int j = -1;
                    while (!A::load_relaxed(&st->abort) && A::load_relaxed(&st->stage_done[k.dep_stage]) < st->stage_total[k.dep_stage]) {
                        if ((j = load_claim<A>(st, next_load, loads, n_loads)) >= 0 || sw.over(A::load_relaxed(&st->next_task), &st->abort)) break;
                        A::pause();
                    }
                    ldj = j;
                }
                __syncthreads();
                const int j = ldj;
                __syncthreads();
                if (j < 0) break;
                const uint4* const lw = wts + ((size_t)(loads[j].stage / 2) * W + loads[j].first) * R12D_V;
                for (uint32_t e = 0; e < PER; ++e) {
                    const uint4 v = lw[t + 256 * e];
                    fold ^= v.x ^ v.y ^ v.z ^ v.w;
                }
            }
        }
        uint32_t dep = 0;
        if (t == 0) {
            ok = tape_wait<A>(st, k.dep_stage, stall_ticks);
            wait_ticks += A::now() - t_claim;
            ++waits;
            if (ok) dep = outs[k.dep_stage * W];  // after tape_wait's acquire in this thread
        }
        __syncthreads();
        wg_acquire_after_barrier();
        if (!ok) break;
        uint32_t acc = 0;
        if (lds) {
            for (uint32_t j = 0; j < PER; ++j) acc += r12_dot(tile[t + 256 * j], t + 256 * j);
        } else {
            for (uint32_t j = 0; j < PER; ++j) acc += r12_dot(w[t + 256 * j], t + 256 * j);
        }
        acc = r12_block_sum(acc, red);
        if (t == 0) {
            outs[k.stage * W + k.first] = acc + r12_wide(k.stage, k.first, nullptr, 0, dep);
            tape_publish<A>(st, k.stage);
        }
    }
    if (mode == 2) atomicXor(sink + blockIdx.x, fold);
    if (t == 0 && waits) {
        atomicAdd(bar + 2 * mode, wait_ticks);
        atomicAdd(bar + 2 * mode + 1, waits);
    }
}

static Res r12(Ctx& x) {
    using namespace q4amd;
    Res r;
    size_t fr = 0, tot = 0;
    HIPCK(hipMemGetInfo(&fr, &tot));
    // one grid for both kernels at the smaller occupancy, so every workgroup of either is resident
    const int g = std::min(occ_grid(x, k_amd_touch_read, 256), occ_grid(x, k_amd_tape_load, 256)), occ = g / x.cus, n = g / 4 * 4, q = n / 4;
    if (q < 1) throw Fail{"no occupancy"};
    constexpr uint32_t W = R12D_WIDE_TASKS, NS = 2 * R12D_PAIRS, n_tasks = R12D_PAIRS * (W + 1), n_loads = R12D_PAIRS * W;
    const size_t wbytes = (size_t)R12D_PAIRS * W * R12D_TASK_WORDS * 4, obytes = (size_t)NS * W * 4;
    const size_t room = fr > (size_t)VRAM_RESERVE_MIB * MIB ? fr - (size_t)VRAM_RESERVE_MIB * MIB : 0;
    const size_t need1 = R12_BUF + R12_TRAFFIC + R12_EVICT + 768 + (size_t)n * 32;
    const size_t need2 = wbytes + sizeof(TapeState) + (size_t)(n_tasks + n_loads) * sizeof(TapeTask) + obytes + (size_t)n * 4 + 64;
    if (need1 > room || need2 > room) throw Fail{"not enough free VRAM"};
    int khz = 0;
    HIPCK(hipDeviceGetAttribute(&khz, hipDeviceAttributeWallClockRate, x.dev));
    if (khz <= 0) throw Fail{"no wall clock rate"};
    const uint64_t stall = (uint64_t)khz * R1B_STALL_MS;
    long long aborts = 0;
    r.m.i("occ", occ).i("workgroups", n).str("placement", "unknown").i("evict_mib", (long long)(R12_EVICT / MIB));

    // Part 1: second touch across workgroups.
    bool sums_ok = true;
    double ratio16 = 0;
    {
        DMem buf(R12_BUF), traffic(R12_TRAFFIC), evict(R12_EVICT), ctl(768), out((size_t)n * 32);
        fill(x, buf.p, buf.n, SEED_R12B);
        fill(x, traffic.p, traffic.n, SEED_R12T);
        HIPCK(hipMemset(evict.p, 1, evict.n));
        // wrapping sum of pat over words [w0, w0 + cnt), as the device adds them
        auto pat_sum = [](size_t w0, size_t cnt, uint32_t seed) {
            uint32_t s = 0;
            for (size_t i = w0; i < w0 + cnt; ++i) s += pat(i, seed);
            return s;
        };
        const size_t share = R12_TRAFFIC / 16 / (n / 2);
        std::vector<uint32_t> tsum(n / 2);
        for (int k = 0; k < n / 2; ++k) tsum[k] = pat_sum((size_t)k * share * 4, share * 4, SEED_R12T);
        for (int mib : {4, 16, 64, 96}) {
            const size_t words = (size_t)mib * MIB / 16, part = words / q;
            std::vector<uint32_t> psum(q);
            for (int i = 0; i < q; ++i) psum[i] = pat_sum((size_t)i * part * 4, part * 4, SEED_R12B);
            double gbps[3];
            for (int mode = 0; mode < 3; ++mode) {
                std::vector<double> rate;
                for (int l = 0; l < 5; ++l) {
                    timed(x, [&] { k_amd_stream_sum<<<x.cus * 16, 256>>>(evict.as<const uint4>(), evict.n / 16, x.sum); });  // eviction, not measured
                    HIPCK(hipMemsetAsync(ctl.p, 0, ctl.n, nullptr));
                    HIPCK(hipMemsetAsync(out.p, 0, out.n, nullptr));
                    timed(x, [&] {
                        k_amd_touch_read<<<n, 256>>>(buf.as<const uint4>(), words, traffic.as<const uint4>(), R12_TRAFFIC / 16, mode, ctl.as<uint32_t>(),
                                                     out.as<unsigned long long>(), stall, (uint64_t)khz * 100);
                    });
                    uint32_t ab = 0;
                    HIPCK(hipMemcpy(&ab, ctl.as<uint32_t>() + 128, 4, hipMemcpyDeviceToHost));
                    aborts += ab != 0;
                    const std::vector<unsigned long long> o = download<unsigned long long>(out, (size_t)n * 4);
                    unsigned long long t0 = ULLONG_MAX, t1 = 0;
                    for (int w = 0; w < n; ++w) {
                        const unsigned long long* e = &o[(size_t)w * 4];
                        const int role = w % 4, j = w / 4;
                        const uint32_t want = role == 0 ? (mode ? psum[j] : 0u) : role == 1 ? psum[(j + q / 2) % q] : (uint32_t)e[3] * tsum[j * 2 + role - 2];
                        sums_ok = sums_ok && e[0] == want && (mode == 2 || e[3] == 0);
                        if (role == 1) {
                            t0 = std::min(t0, e[1]);
                            t1 = std::max(t1, e[2]);
                        }
                    }
                    rate.push_back((double)q * part * 16 * khz / ((double)(t1 - t0) * 1e6));
                }
                gbps[mode] = pct(rate, 0.5);
            }
            const std::string s = std::to_string(mib);
            r.m.f(("gbps_cold_" + s).c_str(), gbps[0]).f(("gbps_touched_" + s).c_str(), gbps[1]).f(("gbps_touched_traffic_" + s).c_str(), gbps[2])
                .f(("touch_ratio_" + s).c_str(), gbps[2] / gbps[0]);
            if (mib == 16) ratio16 = gbps[2] / gbps[0];
        }
    }
    r.m.b("meets_touch_1p3x", ratio16 >= 1.3).b("sums_ok", sums_ok);

    // Part 2: the load-ahead tape; stage 2p is narrow, 2p + 1 wide on its own 18.375 MiB, and LOADs of wide stage s gate on s - 2.
    std::vector<TapeTask> tasks, loads;
    std::vector<uint32_t> total(NS);
    for (uint32_t p = 0; p < R12D_PAIRS; ++p) {
        const uint32_t s = 2 * p;
        tasks.push_back({s, p ? s - 1 : TAPE_NO_DEP, 0, 1});
        total[s] = 1;
        total[s + 1] = W;
        for (uint32_t k = 0; k < W; ++k) {
            tasks.push_back({s + 1, s, k, 1});
            loads.push_back({s + 1, p ? s - 1 : TAPE_NO_DEP, k, 1});
        }
    }
    DMem wts(wbytes), dst(sizeof(TapeState)), dtasks(tasks.size() * sizeof(TapeTask)), dloads(loads.size() * sizeof(TapeTask)), outs(obytes),
        sink((size_t)n * 4), bar(6 * 8), nl(4), cal(16);
    fill(x, wts.p, wts.n, SEED_R12W);
    char* const stp = dst.as<char>();
    HIPCK(hipMemset(stp, 0, sizeof(TapeState)));
    HIPCK(hipMemcpy(stp + offsetof(TapeState, stage_total), total.data(), NS * 4, hipMemcpyHostToDevice));
    HIPCK(hipMemcpy(dtasks.p, tasks.data(), dtasks.n, hipMemcpyHostToDevice));
    HIPCK(hipMemcpy(dloads.p, loads.data(), dloads.n, hipMemcpyHostToDevice));
    HIPCK(hipMemset(bar.p, 0, bar.n));
    HIPCK(hipMemset(sink.p, 0, sink.n));

    // narrow_iters: a straight line through the device time at 1,000 and 100,000 iterations, solved for 20 us
    auto narrow_ticks = [&](uint32_t it) {
        timed(x, [&] { k_amd_r12_narrow<<<1, 256>>>(wts.as<uint32_t>(), it, cal.as<uint32_t>(), cal.as<unsigned long long>() + 1); });
        unsigned long long tk = 0;
        HIPCK(hipMemcpy(&tk, cal.as<unsigned long long>() + 1, 8, hipMemcpyDeviceToHost));
        return (double)tk;
    };
    (void)narrow_ticks(1000);  // warm-up
    const double c1 = narrow_ticks(1000), slope = (narrow_ticks(100000) - c1) / 99000;
    if (!(slope > 0)) throw Fail{"narrow calibration"};
    const uint32_t iters = (uint32_t)std::clamp(std::round((khz / 50.0 - (c1 - 1000 * slope)) / slope), 0.0, 100000.0);
    const double narrow_us = narrow_ticks(iters) * 1000 / khz;

    std::vector<double> ms[3];
    std::vector<uint32_t> ref;
    bool equal = true;
    for (int l = 0; l < 20; ++l)
        for (int mode = 0; mode < 3; ++mode) {
            HIPCK(hipMemsetAsync(stp, 0, offsetof(TapeState, stage_total), nullptr));
            HIPCK(hipMemsetAsync(nl.p, 0, 4, nullptr));
            HIPCK(hipMemsetAsync(outs.p, 0, outs.n, nullptr));
            ms[mode].push_back(timed(x, [&] {
                k_amd_tape_load<<<n, 256>>>(dst.as<TapeState>(), dtasks.as<TapeTask>(), n_tasks, nl.as<uint32_t>(), dloads.as<TapeTask>(), n_loads,
                                            wts.as<const uint4>(), outs.as<uint32_t>(), sink.as<uint32_t>(), bar.as<unsigned long long>(), iters, stall,
                                            mode);
            }));
            uint32_t ab = 0;
            HIPCK(hipMemcpy(&ab, stp + offsetof(TapeState, abort), 4, hipMemcpyDeviceToHost));
            aborts += ab != 0;
            const std::vector<uint32_t> got = download<uint32_t>(outs, (size_t)NS * W);
            if (ref.empty()) ref = got;
            equal = equal && got == ref;
        }

    // wide stages 1 and 3 by the host: the narrow chain, then r12_wide over each task's words of the fill pattern
    std::vector<uint32_t> wv(R12D_TASK_WORDS), want(2 * W);
    uint32_t dep = r12_narrow(0, nullptr, 0, iters);
    for (uint32_t p = 0; p < 2; ++p) {
        for (uint32_t k = 0; k < W; ++k) {
            for (uint32_t i = 0; i < R12D_TASK_WORDS; ++i) wv[i] = pat(((size_t)p * W + k) * R12D_TASK_WORDS + i, SEED_R12W);
            want[p * W + k] = r12_wide(2 * p + 1, k, wv.data(), R12D_TASK_WORDS, dep);
        }
        dep = r12_narrow(2 * p + 2, &want[p * W], W, iters);
    }
    const bool host_ok = std::equal(want.begin(), want.begin() + W, ref.begin() + W) && std::equal(want.begin() + W, want.end(), ref.begin() + 3 * W);

    const std::vector<unsigned long long> b = download<unsigned long long>(bar, 6);
    double med[3], bus[3];
    for (int m = 0; m < 3; ++m) {
        med[m] = pct(ms[m], 0.5);
        bus[m] = (double)b[2 * m] / (double)b[2 * m + 1] * 1000 / khz;
    }
    const double save_lds = 100 * (1 - med[1] / med[0]), save_touch = 100 * (1 - med[2] / med[0]);
    r.m.i("lds_kib", R12D_TASK_WORDS * 4 / 1024).i("narrow_iters", iters).f("narrow_us", narrow_us).f("ms_off", med[0]).f("ms_lds", med[1])
        .f("ms_touch", med[2]).f("saving_pct_lds", save_lds).f("saving_pct_touch", save_touch).f("barrier_us_off", bus[0])
        .f("barrier_us_lds", bus[1]).f("barrier_us_touch", bus[2]).b("meets_25pct", std::max(save_lds, save_touch) >= 25)
        .b("outputs_equal", equal).b("host_ok", host_ok).i("aborts", aborts);
    r.pass = sums_ok && equal && host_ok && aborts == 0 && x.longest <= 250;
    return r;
}
