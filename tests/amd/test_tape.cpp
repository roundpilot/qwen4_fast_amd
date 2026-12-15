// Host test for csrc/amd/tape.hpp: the task tape of spec D1 points 1, 3 and 5, run by std::thread workers.
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <thread>
#include <vector>

#include "amd/tape.hpp"

using namespace q4amd;

static int g_fail = 0;
#define CHECK(cond, msg) do { if (!(cond)) { std::fprintf(stderr, "FAIL: %s (%s:%d)\n", msg, __FILE__, __LINE__); ++g_fail; } } while (0)

static const uint32_t kStages = R1B_STAGES;  // decode-like stage count (spec D1)
static const uint32_t kTasks = R1B_TASKS;    // tasks per stage
static const uint32_t kItems = R1B_ITEMS;    // words per task
static const uint32_t kWords = kTasks * kItems;
static const uint64_t kRunStall = 10000000000ull;  // 10 s in steady_clock ns with no task finished: never in a healthy run
static const uint64_t kAbortStall = 20000000ull;   // 20 ms, the device limit, well under the 1 s join bound

static thread_local uint64_t t_pauses = 0;

// HostAtomics that counts polls per thread.
struct Counting : HostAtomics {
    static void pause() { ++t_pauses; HostAtomics::pause(); }
};

// Main-thread policy with a fake clock: each pause advances it by t_tick, then runs t_event with the pause count.
static uint64_t t_clock = 0, t_tick = 1;
static void (*t_event)(uint64_t) = nullptr;
static TapeState* t_st = nullptr;
struct Scripted : HostAtomics {
    static uint64_t now() { return t_clock; }
    static void pause() { ++t_pauses; t_clock += t_tick; if (t_event) t_event(t_pauses); }
};
static void script(TapeState* s, uint64_t tick, void (*event)(uint64_t)) { t_st = s; t_pauses = 0; t_clock = 1000; t_tick = tick; t_event = event; }
static void other_worker_claims() { HostAtomics::fetch_add_relaxed(&t_st->next_task, 1u); }

// 580 stages of 16 tasks; stage s writes scratch slot s % 2 and depends on stage s - 1.
struct Tape {
    std::vector<TapeTask> tasks;
    std::unique_ptr<TapeState> st{new TapeState()};
    std::vector<uint32_t> scratch = std::vector<uint32_t>(2 * kWords);
    std::vector<uint64_t> cks = std::vector<uint64_t>(kStages);
    std::vector<uint32_t> claims;
    Tape() {
        for (uint32_t s = 0; s < kStages; ++s) {
            for (uint32_t k = 0; k < kTasks; ++k) tasks.push_back({s, s ? s - 1 : TAPE_NO_DEP, k * kItems, kItems});
            st->stage_total[s] = kTasks;
        }
        claims.assign(tasks.size(), 0);
    }
    uint32_t* slot(uint32_t stage) { return scratch.data() + (stage % 2) * kWords; }
};

struct Worker { uint32_t claimed = 0; uint64_t pauses = 0; bool aborted = false; };

static void work(Tape& t, uint64_t stall, uint32_t skip_stage, Worker& w) {
    const uint32_t n = (uint32_t)t.tasks.size();
    for (;;) {
        const int i = tape_claim<Counting>(t.st.get(), n);
        if (i < 0) break;
        const TapeTask& k = t.tasks[(size_t)i];
        HostAtomics::fetch_add_relaxed(&t.claims[(size_t)i], 1u);
        ++w.claimed;
        if (!tape_wait<Counting>(t.st.get(), k.dep_stage, stall)) { w.aborted = true; break; }
        const bool has_dep = k.dep_stage != TAPE_NO_DEP;
        const uint32_t* dep = has_dep ? t.slot(k.dep_stage) : nullptr;
        // Read the dep stage for its checksum before publishing, while its slot cannot be overwritten.
        if (has_dep && k.first == 0) t.cks[k.dep_stage] = stage_checksum(dep, kWords);
        uint32_t* out = t.slot(k.stage);
        for (uint32_t j = k.first; j < k.first + k.count; ++j) out[j] = synth_task(k.stage, j, dep, has_dep ? kWords : 0);
        if (k.stage != skip_stage) tape_publish<Counting>(t.st.get(), k.stage);
    }
    w.pauses = t_pauses;
}

// Runs n workers (the last one late_ms late) and returns seconds from start to the last join.
static double run(Tape& t, uint32_t n, uint64_t stall, uint32_t skip_stage, uint32_t late_ms, std::vector<Worker>& ws) {
    ws.assign(n, Worker());
    const auto t0 = std::chrono::steady_clock::now();
    std::vector<std::thread> th;
    for (uint32_t w = 0; w < n; ++w)
        th.emplace_back([&t, &ws, w, n, stall, skip_stage, late_ms] {
            if (late_ms && w == n - 1) std::this_thread::sleep_for(std::chrono::milliseconds(late_ms));
            work(t, stall, skip_stage, ws[w]);
        });
    for (auto& x : th) x.join();
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

// Straight-line single-threaded computation, one buffer per live stage, no tape.
static std::vector<uint64_t> reference() {
    std::vector<uint64_t> cks(kStages);
    std::vector<uint32_t> prev(kWords), cur(kWords);
    for (uint32_t s = 0; s < kStages; ++s) {
        for (uint32_t j = 0; j < kWords; ++j) cur[j] = synth_task(s, j, s ? prev.data() : nullptr, s ? kWords : 0);
        cks[s] = stage_checksum(cur.data(), kWords);
        std::swap(prev, cur);
    }
    return cks;
}

static void check_complete(Tape& t, const std::vector<uint64_t>& ref, const char* what) {
    t.cks[kStages - 1] = stage_checksum(t.slot(kStages - 1), kWords);
    CHECK(t.cks == ref, what);
    bool once = true, done = true;
    for (uint32_t c : t.claims) once = once && c == 1;
    for (uint32_t s = 0; s < kStages; ++s) done = done && t.st->stage_done[s] == kTasks;
    CHECK(once, what);
    CHECK(done, what);
    CHECK(t.st->abort == 0, what);
}

static void unit_checks() {
    CHECK(stage_checksum(nullptr, 0) == 0xCBF29CE484222325ull, "FNV-1a offset basis");
    const uint32_t two[2] = {1, 2};
    CHECK(stage_checksum(two, 2) == 0x082F2407B4E8902Aull, "FNV-1a over words {1, 2}");

    std::vector<uint32_t> dep(kWords);
    uint32_t x = 12345;
    for (auto& v : dep) { x = x * 1664525u + 1013904223u; v = x; }
    const uint32_t base = synth_task(5, 3, dep.data(), kWords);
    bool every = true;
    for (uint32_t i = 0; i < kWords; ++i) {
        dep[i] ^= 1u;
        every = every && synth_task(5, 3, dep.data(), kWords) != base;
        dep[i] ^= 1u;
    }
    CHECK(every, "synth_task depends on every dep word");
    CHECK(synth_task(5, 3, dep.data(), kWords) != synth_task(5, 4, dep.data(), kWords), "synth_task depends on item");
    CHECK(synth_task(5, 3, dep.data(), kWords) != synth_task(6, 3, dep.data(), kWords), "synth_task depends on stage");

    std::unique_ptr<TapeState> a(new TapeState());
    CHECK(tape_claim<HostAtomics>(a.get(), 3) == 0, "claim 0");
    CHECK(tape_claim<HostAtomics>(a.get(), 3) == 1, "claim 1");
    CHECK(tape_claim<HostAtomics>(a.get(), 3) == 2, "claim 2");
    CHECK(tape_claim<HostAtomics>(a.get(), 3) == -1, "claim past the end");
    CHECK(tape_claim<HostAtomics>(a.get(), 3) == -1, "claim past the end again");

    a->stage_total[0] = 1;
    script(a.get(), 1, nullptr);
    CHECK(!tape_wait<Scripted>(a.get(), 0, 10), "unpublished stage times out");
    CHECK(t_pauses == 10, "timeout after 10 ticks without progress at one tick per poll");
    CHECK(HostAtomics::load_relaxed(&a->abort) == 1, "timeout sets abort");

    // A waiter far ahead of the frontier waits 10 limits, but next_task moves every 50 ticks.
    std::unique_ptr<TapeState> f(new TapeState());
    f->stage_total[9] = 1;
    script(f.get(), 1, [](uint64_t n) {
        if (n % 50 == 0) other_worker_claims();
        if (n == 1000) tape_publish<HostAtomics>(t_st, 9);
    });
    CHECK(tape_wait<Scripted>(f.get(), 9, 100), "a progressing tape never times out");
    CHECK(t_pauses == 1000 && HostAtomics::load_relaxed(&f->abort) == 0, "the wait lasts until the publish");

    std::unique_ptr<TapeState> g(new TapeState());
    g->stage_total[9] = 1;
    script(g.get(), 1, [](uint64_t n) { if (n == 50 || n == 120) other_worker_claims(); });
    CHECK(!tape_wait<Scripted>(g.get(), 9, 100), "a tape that stops progressing times out");
    CHECK(t_pauses == 220 && HostAtomics::load_relaxed(&g->abort) == 1, "the limit counts from the last progress");

    // Device time, not polls: at 64 ticks per poll a limit of 655360 ticks ends after 10240 polls.
    std::unique_ptr<TapeState> h(new TapeState());
    h->stage_total[0] = 1;
    script(h.get(), 64, nullptr);
    CHECK(!tape_wait<Scripted>(h.get(), 0, 655360), "slow polls time out");
    CHECK(t_pauses == 10240, "the limit is in clock ticks");

    // A gap of 100 limits between two polls (a preempted queue) counts as at most limit / 1024 + 1 ticks.
    std::unique_ptr<TapeState> q(new TapeState());
    q->stage_total[0] = 1;
    script(q.get(), 1, [](uint64_t n) { if (n == 5) t_clock += 100 * 2048; });
    CHECK(!tape_wait<Scripted>(q.get(), 0, 2048), "a stall after the gap still times out");
    CHECK(t_pauses > 2000 && t_pauses < 2048, "the gap does not end the wait");

    std::unique_ptr<TapeState> c(new TapeState());
    c->stage_total[0] = 1;
    tape_publish<HostAtomics>(c.get(), 0);
    CHECK(tape_wait<HostAtomics>(c.get(), 0, 0), "limit 0 passes a published stage");
    CHECK(HostAtomics::load_relaxed(&c->abort) == 0, "published stage with limit 0 leaves abort clear");
    c->stage_total[1] = 1;
    CHECK(!tape_wait<Counting>(c.get(), 1, 0), "limit 0 fails an unpublished stage");
    CHECK(HostAtomics::load_relaxed(&c->abort) == 1, "limit 0 timeout sets abort");

    std::unique_ptr<TapeState> d(new TapeState());
    CHECK(!tape_wait<HostAtomics>(d.get(), MAX_STAGES, 10), "wait on stage >= MAX_STAGES fails");
    CHECK(HostAtomics::load_relaxed(&d->abort) == 1, "wait on stage >= MAX_STAGES aborts");
    std::unique_ptr<TapeState> e(new TapeState());
    tape_publish<HostAtomics>(e.get(), MAX_STAGES);
    CHECK(HostAtomics::load_relaxed(&e->abort) == 1, "publish of stage >= MAX_STAGES aborts");

    std::unique_ptr<TapeState> b(new TapeState());
    b->stage_total[0] = 2;
    tape_publish<HostAtomics>(b.get(), 0);
    tape_publish<HostAtomics>(b.get(), 0);
    CHECK(b->stage_done[0] == 2, "publish increments stage_done");
    t_pauses = 0;
    CHECK(tape_wait<Counting>(b.get(), 0, 1), "published stage passes");
    CHECK(tape_wait<Counting>(b.get(), TAPE_NO_DEP, 1), "no dependency passes");
    CHECK(t_pauses == 0, "no polls when ready");
    HostAtomics::store_relaxed(&b->abort, 1u);
    CHECK(!tape_wait<Counting>(b.get(), 0, 1000), "abort set beforehand fails a ready wait");
    CHECK(!tape_wait<Counting>(b.get(), TAPE_NO_DEP, 1000), "abort set beforehand fails a no-dep wait");
    CHECK(t_pauses == 0, "abort set beforehand returns at once");
}

int main() {
    unit_checks();
    const std::vector<uint64_t> ref = reference();

    for (uint32_t n : {1u, 2u, 7u, 64u}) {
        Tape t;
        std::vector<Worker> ws;
        run(t, n, kRunStall, TAPE_NO_DEP, 0, ws);
        check_complete(t, ref, n == 1 ? "1 worker" : n == 2 ? "2 workers" : n == 7 ? "7 workers" : "64 workers");
        if (n == 1) CHECK(ws[0].claimed == kStages * kTasks && ws[0].pauses == 0, "one worker finishes the tape without waiting");
    }

    {
        Tape t;
        std::vector<Worker> ws;
        run(t, 4, kRunStall, TAPE_NO_DEP, 0, ws);
        t.cks[kStages - 1] = stage_checksum(t.slot(kStages - 1), kWords);
        bool same = true;
        for (uint32_t s = 0; s < kStages; ++s) same = same && t.cks[s] == r1b_expected_checksum(s);
        CHECK(same, "host R1b tape with reused scratch gives r1b_expected_checksum");
    }

    {
        Tape t;
        std::vector<Worker> ws;
        run(t, 2, kRunStall, TAPE_NO_DEP, 50, ws);
        check_complete(t, ref, "worker 50 ms late");
        std::printf("late worker claimed %u of %u tasks\n", ws[1].claimed, kStages * kTasks);
    }

    {
        Tape t;
        std::vector<Worker> ws;
        const double secs = run(t, 4, kAbortStall, 3, 0, ws);
        CHECK(t.st->abort == 1, "stall sets abort");
        CHECK(t.st->stage_done[3] < kTasks, "stage 3 never published");
        bool all_false = true;
        for (const Worker& w : ws) all_false = all_false && w.aborted;
        CHECK(all_false, "every waiter returns false");
        CHECK(secs < 1.0, "all threads join within 1 s");
        std::printf("stall: joined in %.3f s\n", secs);
    }

    std::printf("tape: %s (%d failures)\n", g_fail ? "FAILED" : "OK", g_fail);
    return g_fail ? 1 : 0;
}
