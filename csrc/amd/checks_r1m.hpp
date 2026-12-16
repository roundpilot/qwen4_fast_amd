// Check r1m (Task 32): R1b's tape with a host mailbox; a host thread answers each launch's request with gathers from a large pageable table.
#pragma once

#include <atomic>
#include <optional>
#include <thread>

#ifdef _WIN32
#include <psapi.h>
#else
#include <sys/resource.h>
#include <sys/stat.h>
#endif

// Device clock ticks and mismatch counts of one r1m launch, zeroed before it.
struct R1mOut { uint64_t t_post, t_copied, wait_ticks; uint32_t mbox_bad, copy_bad; };

constexpr uint32_t R1M_FIRST_READER = 2, R1M_LAST_READER = 13;  // every task of these stages checks the device copy of the reply
constexpr double R1M_LAYER0_US = 110;                           // what layer 0 of a real round covers while the host gathers

// R1b's task loop plus three special tasks: task 0 of stage 0 posts, task 0 of stage 1 waits and copies the reply, stages 2 to 13 check the copy.
__global__ __launch_bounds__(q4amd::R1B_WORDS) void k_amd_tape_mbox(q4amd::TapeState* st, const q4amd::TapeTask* tasks, uint32_t n_tasks,
                                                                     uint32_t* scratch, uint64_t* cks, uint64_t stall_ticks, q4amd::Mailbox* mb,
                                                                     uint32_t seq, uint32_t* copy, R1mOut* out) {
    using namespace q4amd;
    using A = DeviceAtomics;
    using S = DeviceSysAtomics;
    constexpr uint32_t SPREAD = R1B_WORDS / R1B_ITEMS;  // one item per 16 threads, so every wave stores
    __shared__ uint32_t dep[R1B_WORDS];
    __shared__ uint32_t ids[8];
    __shared__ int claim;
    const uint32_t t = threadIdx.x;
    if (t < 8) ids[t] = mix32(seq * 8u + t);
    __syncthreads();
    for (;;) {
        if (t == 0) {
            const int i = tape_claim<A>(st, n_tasks);
            bool ok = i >= 0 && tape_wait<A>(st, tasks[i].dep_stage, stall_ticks);
            if (ok && tasks[i].stage == 0 && tasks[i].first == 0) {
                mbox_post<S>(mb, ids);
                out->t_post = A::now();
            }
            // No stale rep_seq or reply: mbox_wait polls with system-scope loads of fine-grained host memory, then acquires at system scope.
            if (ok && tasks[i].stage == 1 && tasks[i].first == 0) ok = mbox_wait<S>(mb, st, seq, stall_ticks, &out->wait_ticks);
            claim = ok ? i : -1;
        }
        __syncthreads();
        wg_acquire_after_barrier();
        const int i = claim;
        if (i < 0) return;
        const TapeTask k = tasks[i];
        const bool has_dep = k.dep_stage != TAPE_NO_DEP;
        if (has_dep) dep[t] = A::load_relaxed(scratch + (k.dep_stage % 2) * R1B_WORDS + t);
        if (k.stage == 1 && k.first == 0) {
            uint32_t bad = 0;
            for (uint32_t j = t; j < MBOX_WORDS; j += R1B_WORDS) {
                const uint32_t v = S::load_relaxed(&mb->reply[j]);
                bad += v != mbox_word(seq, ids, j) ? 1u : 0u;
                copy[j] = v;
            }
            if (bad) A::fetch_add_relaxed(&out->mbox_bad, bad);
        }
        if (k.stage >= R1M_FIRST_READER && k.stage <= R1M_LAST_READER) {
            // No stale copy: stage 1 stored it before its release publish, and these glc loads skip L0 and GL1 after tape_wait's acquire.
            uint64_t h = 0, e = 0;
            for (uint32_t j = t; j < MBOX_WORDS; j += R1B_WORDS) {
                h = (h ^ A::load_relaxed(copy + j)) * 0x100000001B3ull;
                e = (e ^ mbox_word(seq, ids, j)) * 0x100000001B3ull;
            }
            if (__syncthreads_or(h != e) && t == 0) A::fetch_add_relaxed(&out->copy_bad, 1u);
        }
        __syncthreads();
        // The next stage's first task checksums its dep before publishing, while the slot cannot be overwritten.
        if (has_dep && k.first == 0 && t == 0) cks[k.dep_stage] = stage_checksum(dep, R1B_WORDS);
        if (t % SPREAD == 0) {
            const uint32_t j = k.first + t / SPREAD;
            scratch[(k.stage % 2) * R1B_WORDS + j] = synth_task(k.stage, j, dep, has_dep ? R1B_WORDS : 0);
        }
        __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");  // each wave waits for its loads and for its stores to reach L2
        __syncthreads();
        if (t == 0) {
            if (k.stage == 1 && k.first == 0) out->t_copied = A::now();
            tape_publish<A>(st, k.stage);
        }
    }
}

// Splitmix64 finalizer of (id, seq, row): a request's rows spread over the whole table, as the engine's hashed PLE rows do.
static inline uint64_t mix64(uint64_t id, uint64_t seq, uint64_t row) {
    uint64_t z = id * 0x9E3779B97F4A7C15ull ^ seq * 0xC2B2AE3D27D4EB4Full ^ row * 0x165667B19E3779F9ull;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

// The --table file mapped whole, read-only and unpinned; p is null with err set when it cannot be opened or mapped.
struct R1mFile {
    const unsigned char* p = nullptr;
    size_t n = 0;
    const char* err = "cannot open table";
#ifdef _WIN32
    HANDLE f = INVALID_HANDLE_VALUE, m = nullptr;
#else
    int fd = -1;
#endif
    explicit R1mFile(const std::string& path) {
        if (path.empty()) return;  // anonymous table
#ifdef _WIN32
        f = CreateFileW(std::filesystem::path(path).c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
        LARGE_INTEGER sz{};
        if (f == INVALID_HANDLE_VALUE || !GetFileSizeEx(f, &sz)) return;
        err = "cannot map table";
        n = (size_t)sz.QuadPart;
        m = n ? CreateFileMappingW(f, nullptr, PAGE_READONLY, 0, 0, nullptr) : nullptr;
        if (m) p = static_cast<const unsigned char*>(MapViewOfFile(m, FILE_MAP_READ, 0, 0, 0));
#else
        struct stat s {};
        fd = open(path.c_str(), O_RDONLY | O_CLOEXEC);
        if (fd < 0 || fstat(fd, &s) != 0) return;
        err = "cannot map table";
        n = (size_t)s.st_size;
        void* q = n ? mmap(nullptr, n, PROT_READ, MAP_SHARED, fd, 0) : MAP_FAILED;
        if (q != MAP_FAILED) p = static_cast<const unsigned char*>(q);
#endif
    }
    ~R1mFile() {
#ifdef _WIN32
        if (p) UnmapViewOfFile(p);
        if (m) CloseHandle(m);
        if (f != INVALID_HANDLE_VALUE) CloseHandle(f);
#else
        if (p) munmap(const_cast<unsigned char*>(p), n);
        if (fd >= 0) close(fd);
#endif
    }
    R1mFile(const R1mFile&) = delete;
    R1mFile& operator=(const R1mFile&) = delete;
};

// The host server thread, stopped and joined on every exit path before the table and the mailbox it reads are freed.
struct R1mServer {
    std::atomic<bool> stop{false};
    std::thread th;
    void join() {
        stop.store(true);
        if (th.joinable()) th.join();
    }
    ~R1mServer() { join(); }
};

// Page faults of the whole process so far.
static uint64_t r1m_page_faults() {
#ifdef _WIN32
    PROCESS_MEMORY_COUNTERS c{};
    return K32GetProcessMemoryInfo(GetCurrentProcess(), &c, (DWORD)sizeof c) ? c.PageFaultCount : 0;
#else
    rusage u{};
    return getrusage(RUSAGE_SELF, &u) == 0 ? (uint64_t)(u.ru_minflt + u.ru_majflt) : 0;
#endif
}

// Adds k (the median), k_p99, k_p999 and, with max, k_max; nothing for an empty sample.
static void r1m_tail(J& m, const std::string& k, const std::vector<double>& v, bool max) {
    if (v.empty()) return;
    m.f(k.c_str(), pct(v, 0.5)).f((k + "_p99").c_str(), pct(v, 0.99)).f((k + "_p999").c_str(), pct(v, 0.999));
    if (max) m.f((k + "_max").c_str(), *std::max_element(v.begin(), v.end()));
}

static void* volatile r1m_keep;  // the held memory escapes through it, so its writes cannot be optimized away

static Res r1m(Ctx& x) {
    using namespace q4amd;
    Res r;
    const size_t dev_bytes = sizeof(TapeState) + (size_t)R1B_STAGES * R1B_TASKS * sizeof(TapeTask) + 2 * R1B_WORDS * 4 + R1B_STAGES * 8 +
                             MBOX_WORDS * 4 + sizeof(R1mOut);  // the DMem buffers below
    size_t fr = 0, tot = 0;
    HIPCK(hipMemGetInfo(&fr, &tot));
    if (fr < dev_bytes + (size_t)VRAM_RESERVE_MIB * MIB) throw Fail{"not enough free VRAM"};
    // Stands for the rest of the engine, so the table competes for memory instead of resting in standby.
    std::vector<unsigned char> hold((size_t)x.hold_mib * MIB, 1);
    r1m_keep = hold.data();
    R1mFile file(x.table);
    std::vector<uint32_t> anon;
    if (!x.table.empty() && !file.p) throw Fail{file.err};
    if (x.table.empty()) {
        anon.resize((size_t)x.table_mib * MIB / 4);
        for (size_t i = 0; i < anon.size(); ++i) anon[i] = (uint32_t)i;
    }
    const unsigned char* const tbl = file.p ? file.p : reinterpret_cast<const unsigned char*>(anon.data());
    const size_t tbytes = file.p ? file.n : anon.size() * 4;
    if (tbytes <= 72) throw Fail{"table too small"};
    const auto tp = clk::now();
    const volatile unsigned char* const tv = tbl;
    for (size_t i = 0; i < tbytes; i += 4096) (void)tv[i];
    const double prefetch_s = since_us(tp) / 1e6;

    const int full = occ_grid(x, k_amd_tape_mbox, (int)R1B_WORDS);
    std::vector<int> wgs = x.wgs;
    if (wgs.empty()) wgs = {full, std::max(1, full / 2), std::max(1, full / 4)};
    int clock_khz = 0;
    HIPCK(hipDeviceGetAttribute(&clock_khz, hipDeviceAttributeWallClockRate, x.dev));
    if (clock_khz <= 0) throw Fail{"no wall clock rate"};
    const uint64_t stall = (uint64_t)clock_khz * R1B_STALL_MS;
    const double us_per_tick = 1000.0 / clock_khz;

    std::vector<TapeTask> tasks;
    for (uint32_t s = 0; s < R1B_STAGES; ++s)
        for (uint32_t k = 0; k < R1B_TASKS; ++k) tasks.push_back({s, s ? s - 1 : TAPE_NO_DEP, k * R1B_ITEMS, R1B_ITEMS});
    const std::vector<uint32_t> total(R1B_STAGES, R1B_TASKS);
    DMem dst(sizeof(TapeState)), dtasks(tasks.size() * sizeof(TapeTask)), dscr(2 * R1B_WORDS * 4), dcks(R1B_STAGES * 8),
        dcopy(MBOX_WORDS * 4), dout(sizeof(R1mOut));
    char* const st = dst.as<char>();
    HIPCK(hipMemset(st, 0, sizeof(TapeState)));
    HIPCK(hipMemcpy(st + offsetof(TapeState, stage_total), total.data(), R1B_STAGES * 4, hipMemcpyHostToDevice));
    HIPCK(hipMemcpy(dtasks.p, tasks.data(), dtasks.n, hipMemcpyHostToDevice));
    // Coherent asked for explicitly: the running kernel polls host-written words, and a plain mapped allocation's coherence follows HIP_HOST_COHERENT.
    std::optional<HMem> hmb;
    try {
        hmb.emplace(sizeof(Mailbox), hipHostMallocMapped | hipHostMallocCoherent);
    } catch (const Fail&) {
        throw Fail{"couldn't allocate coherent host memory"};
    }
    Mailbox* const mb = static_cast<Mailbox*>(hmb->p);
    std::memset(mb, 0, sizeof(Mailbox));
    void* dmb = nullptr;
    HIPCK(hipHostGetDevicePointer(&dmb, hmb->p, 0));

    std::vector<double> gather_us;
    gather_us.reserve(1u << 20);  // no reallocation in the server loop for the first million requests
    uint64_t fold = 0;
    R1mServer srv;
    srv.th = std::thread([&] {
#ifdef _WIN32
        SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_TIME_CRITICAL);
#endif
        uint32_t served = 0, ids[8];
        while (!srv.stop.load(std::memory_order_relaxed)) {
            if (HostAtomics::load_relaxed(&mb->req_seq) <= served) continue;
            HostAtomics::acquire(&mb->req_seq);
            const uint32_t seq = served + 1;
            for (uint32_t j = 0; j < 8; ++j) ids[j] = HostAtomics::load_relaxed(&mb->ids[j]);
            const auto t0 = clk::now();
            for (uint32_t row = 0; row < 128; ++row) {
                uint64_t w[9];
                std::memcpy(w, tbl + mix64(ids[row / 16], seq, row) % (tbytes - 72), 72);
                for (uint64_t v : w) fold = (fold ^ v) * 0x100000001B3ull;
            }
            gather_us.push_back(since_us(t0));
            mbox_serve<HostAtomics>(mb, &served);
        }
    });

    std::vector<uint64_t> want(R1B_STAGES), got(R1B_STAGES);
    for (uint32_t s = 0; s < R1B_STAGES; ++s) want[s] = r1b_expected_checksum(s);
    std::vector<uint32_t> last(R1B_WORDS);
    std::vector<std::vector<uint64_t>> first(wgs.size());
    std::vector<double> ms, wait_us, turn_us, late_us;
    long long steps = 0, launches = 0, aborts = 0, resets = 0, errors = 0, mbox_bad = 0, copy_bad = 0;
    const uint64_t faults0 = r1m_page_faults();
    const auto end = clk::now() + std::chrono::minutes(x.minutes);
    try {
        // One post per launch and launches in turn keep one request outstanding; the first abort ends the soak, so no seq is re-used.
        for (size_t n = 0; clk::now() < end; ++n) {
            const size_t w = n % wgs.size();
            const uint32_t seq = (uint32_t)++launches;
            HIPCK(hipMemsetAsync(st, 0, offsetof(TapeState, stage_total), nullptr));
            HIPCK(hipMemsetAsync(dcks.p, 0, dcks.n, nullptr));
            HIPCK(hipMemsetAsync(dout.p, 0, dout.n, nullptr));
            ms.push_back(timed(x, [&] {
                k_amd_tape_mbox<<<wgs[w], R1B_WORDS>>>(dst.as<TapeState>(), dtasks.as<TapeTask>(), (uint32_t)tasks.size(), dscr.as<uint32_t>(),
                                                       dcks.as<uint64_t>(), stall, static_cast<Mailbox*>(dmb), seq, dcopy.as<uint32_t>(),
                                                       dout.as<R1mOut>());
            }));
            uint32_t ab = 0;
            R1mOut o{};
            HIPCK(hipMemcpy(&ab, st + offsetof(TapeState, abort), 4, hipMemcpyDeviceToHost));
            HIPCK(hipMemcpy(&o, dout.p, sizeof o, hipMemcpyDeviceToHost));
            mbox_bad += o.mbox_bad;
            copy_bad += o.copy_bad;
            if (ab) {
                aborts = 1;
                r.note = "abort at launch " + std::to_string(seq);
                break;
            }
            ++steps;
            HIPCK(hipMemcpy(got.data(), dcks.p, dcks.n, hipMemcpyDeviceToHost));
            HIPCK(hipMemcpy(last.data(), dscr.as<uint32_t>() + (R1B_STAGES - 1) % 2 * R1B_WORDS, R1B_WORDS * 4, hipMemcpyDeviceToHost));
            got[R1B_STAGES - 1] = stage_checksum(last.data(), R1B_WORDS);
            for (uint32_t s = 0; s < R1B_STAGES; ++s) errors += got[s] != want[s];
            if (first[w].empty()) first[w] = got;
            wait_us.push_back((double)o.wait_ticks * us_per_tick);
            turn_us.push_back((double)(o.t_copied - o.t_post) * us_per_tick);
            late_us.push_back(std::max(0.0, turn_us.back() - R1M_LAYER0_US));
        }
    } catch (const Fail& f) {
        ++resets;  // any HIP error inside the soak counts as a device reset and ends the check
        r.note = f.what;
    }
    const uint64_t faults = r1m_page_faults() - faults0;
    srv.join();

    bool same = true;
    for (const auto& f : first) same = same && !f.empty() && f == first[0];
    std::string tested;
    for (int w : wgs) tested += (tested.empty() ? "" : ", ") + std::to_string(w);
    const double mx = ms.empty() ? 0.0 : *std::max_element(ms.begin(), ms.end());
    r.m.i("minutes", x.minutes).i("steps", steps).i("aborts", aborts).i("resets", resets).i("checksum_errors", errors).i("wall_clock_khz", clock_khz);
    if (!ms.empty()) r.m.obj("step_ms", J().f("median", pct(ms, 0.5)).f("p99", pct(ms, 0.99)).f("max", mx)).b("meets_50ms", mx <= R1B_STEP_MS);
    r.m.i("mbox_bad", mbox_bad).i("copy_bad", copy_bad);
    r1m_tail(r.m, "wait_us", wait_us, true);
    r1m_tail(r.m, "turn_us", turn_us, true);
    r1m_tail(r.m, "late_us", late_us, true);
    r1m_tail(r.m, "gather_us", gather_us, false);
    r.m.i("page_faults", (long long)faults).i("launches", launches).str("table_kind", file.p ? "file" : "anon").f("table_mib", (double)tbytes / MIB)
        .i("hold_mib", x.hold_mib).f("prefetch_s", prefetch_s).str("host_flags", "hipHostMallocMapped|hipHostMallocCoherent");
    if (!late_us.empty()) r.m.b("meets_100us", pct(late_us, 0.99) <= 100 && pct(late_us, 0.999) <= 120);
    r.m.i("occ", x.occ).i("workgroups", full).raw("workgroups_tested", "[" + tested + "]").b("identical_across_workgroups", same);
    r.pass = steps > 0 && aborts == 0 && resets == 0 && errors == 0 && same && mbox_bad == 0 && copy_bad == 0 && mx <= 250;
    return r;
}
