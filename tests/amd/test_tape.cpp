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

static Mailbox* t_mb = nullptr;
static uint32_t t_served = 0;
static void host_answers_one() { HostAtomics::add_release(&t_mb->rep_seq, 1u); }

// mbox_wait under the Scripted clock; checks that wait_ticks is the clock's advance over the call.
static bool scripted_mbox_wait(Mailbox* m, TapeState* s, uint32_t seq, uint64_t stall) {
    uint64_t wt = ~0ull;
    const bool ok = mbox_wait<Scripted>(m, s, seq, stall, &wt);
    CHECK(wt == t_clock - 1000, "wait_ticks is the scripted clock's advance over the call");
    return ok;
}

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

static void load_claim_checks() {
    uint32_t v = 5;
    CHECK(HostAtomics::cas_relaxed(&v, 5, 6) && v == 6, "cas stores on a match");
    CHECK(!HostAtomics::cas_relaxed(&v, 5, 7) && v == 6, "cas keeps the word on a mismatch");

    // Loads: stage 1 ungated, then two for stage 3 gated on stage 1.
    std::unique_ptr<TapeState> a(new TapeState());
    a->stage_total[1] = 1;
    a->stage_total[3] = 1;
    const TapeTask la[3] = {{1, TAPE_NO_DEP, 0, 1}, {3, 1, 0, 1}, {3, 1, 1, 1}};
    uint32_t next = 0;
    CHECK(load_claim<HostAtomics>(a.get(), &next, la, 3) == 0, "first load claimed in order");
    CHECK(load_claim<HostAtomics>(a.get(), &next, la, 3) == -1 && next == 1, "unpublished gate: -1, next_load unchanged");
    tape_publish<HostAtomics>(a.get(), 1);
    CHECK(load_claim<HostAtomics>(a.get(), &next, la, 3) == 1 && next == 2, "publishing the gate makes the load claimable");
    tape_publish<HostAtomics>(a.get(), 3);
    CHECK(load_claim<HostAtomics>(a.get(), &next, la, 3) == -1 && next == 3, "a load whose stage is complete is skipped");
    CHECK(load_claim<HostAtomics>(a.get(), &next, la, 3) == -1 && next == 3, "past the end stays -1");

    std::unique_ptr<TapeState> b(new TapeState());
    b->stage_total[1] = 1;
    b->stage_total[3] = 1;
    const TapeTask lb[3] = {{1, TAPE_NO_DEP, 0, 1}, {1, TAPE_NO_DEP, 1, 1}, {3, 1, 0, 1}};
    tape_publish<HostAtomics>(b.get(), 1);
    next = 0;
    CHECK(load_claim<HostAtomics>(b.get(), &next, lb, 3) == 2 && next == 3, "skips both done loads and claims the next");
    CHECK(HostAtomics::load_relaxed(&b->abort) == 0, "claims leave abort clear");

    std::unique_ptr<TapeState> c(new TapeState());
    const TapeTask lc[1] = {{1, MAX_STAGES, 0, 1}};
    next = 0;
    CHECK(load_claim<HostAtomics>(c.get(), &next, lc, 1) == -1 && HostAtomics::load_relaxed(&c->abort) == 1, "gate >= MAX_STAGES aborts");
}

static void r12_unit_checks() {
    static_assert(R12_PAIRS == 64 && R12_WIDE_TASKS == 320 && R12_TASK_WORDS == 15360, "R12 sizes");
    static_assert(R12_WIDE_TASKS * R12_TASK_WORDS * 4u == 19660800u, "R12 loads are 18.75 MiB per wide stage");
    const uint32_t w3[3] = {1, 2, 3};
    CHECK(r12_wide(0, 0, w3, 3, 0) == 22u, "r12_wide weights word i by 2i + 1");
    uint32_t e = 22u;
    e += 0x9E3779B9u;
    e += 0x85EBCA6Bu;
    e += 1u;
    CHECK(r12_wide(1, 1, w3, 3, 1) == e, "r12_wide adds dep, stage and item, wrapping");
    CHECK(r12_narrow(4, w3, 3, 0) == synth_task(4, 0, w3, 3), "r12_narrow with no rounds is synth_task");
    uint32_t h = synth_task(4, 0, w3, 3);
    for (int r = 0; r < 2; ++r) h = (h ^ (h >> 15)) * 0x2C1B3C6Du;
    CHECK(r12_narrow(4, w3, 3, 2) == h, "r12_narrow runs iters rounds");
}

// Small R12 tape: stage 2p narrow (one task), stage 2p + 1 wide (kWide tasks of kTW words) on its own weights.
static const uint32_t kPairs = 8, kWide = 16, kTW = 64, kNarrowIters = 1u << 14;

struct R12 {
    std::vector<TapeTask> tasks, loads;
    std::unique_ptr<TapeState> st{new TapeState()};
    std::vector<uint32_t> w = std::vector<uint32_t>(kPairs * kWide * kTW);
    std::vector<uint32_t> narrow = std::vector<uint32_t>(kPairs), out = std::vector<uint32_t>(kPairs * kWide);
    std::vector<uint32_t> load_claims;
    uint32_t next_load = 0, early = 0;
    R12() {
        uint32_t x = 777;
        for (auto& v : w) { x = x * 1664525u + 1013904223u; v = x; }
        for (uint32_t p = 0; p < kPairs; ++p) {
            const uint32_t s = 2 * p, gate = p ? s - 1 : TAPE_NO_DEP;  // wide stage s + 1 loads on stage (s + 1) - 2
            tasks.push_back({s, gate, 0, 1});
            st->stage_total[s] = 1;
            for (uint32_t j = 0; j < kWide; ++j) {
                tasks.push_back({s + 1, s, j, 1});
                loads.push_back({s + 1, gate, j, 1});
            }
            st->stage_total[s + 1] = kWide;
        }
        load_claims.assign(loads.size(), 0);
    }
    const uint32_t* slice(uint32_t wide_stage, uint32_t j) const { return w.data() + ((wide_stage / 2) * kWide + j) * kTW; }
    bool ready(uint32_t stage) { return stage == TAPE_NO_DEP || HostAtomics::load_relaxed(&st->stage_done[stage]) >= st->stage_total[stage]; }
};

// Mode 0 reads weights in place, mode 1 copies the claimed task's weights first, mode 2 also takes LOAD tasks while waiting.
static void r12_work(R12& r, int mode, uint64_t& sink) {
    const uint32_t n = (uint32_t)r.tasks.size(), nl = (uint32_t)r.loads.size();
    std::vector<uint32_t> lds(kTW);
    for (;;) {
        const int i = tape_claim<HostAtomics>(r.st.get(), n);
        if (i < 0) return;
        const TapeTask k = r.tasks[(size_t)i];
        const bool wide = k.stage % 2 == 1;
        const uint32_t* src = wide ? r.slice(k.stage, k.first) : nullptr;
        if (wide && mode >= 1) { std::copy(src, src + kTW, lds.begin()); src = lds.data(); }
        while (mode == 2 && !r.ready(k.dep_stage)) {
            const int l = load_claim<HostAtomics>(r.st.get(), &r.next_load, r.loads.data(), nl);
            if (l < 0) break;
            const TapeTask& ld = r.loads[(size_t)l];
            HostAtomics::fetch_add_relaxed(&r.load_claims[(size_t)l], 1u);
            if (!r.ready(ld.dep_stage)) HostAtomics::fetch_add_relaxed(&r.early, 1u);
            const uint32_t* b = r.slice(ld.stage, ld.first);
            for (uint32_t q = 0; q < kTW; ++q) sink += b[q];
        }
        if (!tape_wait<HostAtomics>(r.st.get(), k.dep_stage, kRunStall)) return;
        const uint32_t p = k.stage / 2;
        if (wide) r.out[p * kWide + k.first] = r12_wide(k.stage, k.first, src, kTW, r.narrow[p]);
        else r.narrow[p] = r12_narrow(k.stage, p ? &r.out[(p - 1) * kWide] : nullptr, p ? kWide : 0, kNarrowIters);
        tape_publish<HostAtomics>(r.st.get(), k.stage);
    }
}

static void r12_tapes() {
    R12 ref;
    for (uint32_t p = 0; p < kPairs; ++p) {
        ref.narrow[p] = r12_narrow(2 * p, p ? &ref.out[(p - 1) * kWide] : nullptr, p ? kWide : 0, kNarrowIters);
        for (uint32_t j = 0; j < kWide; ++j) ref.out[p * kWide + j] = r12_wide(2 * p + 1, j, ref.slice(2 * p + 1, j), kTW, ref.narrow[p]);
    }
    for (int mode = 0; mode < 3; ++mode) {
        for (uint32_t n : {1u, 2u, 7u, 64u}) {
            R12 r;
            std::vector<uint64_t> sinks(n);
            std::vector<std::thread> th;
            for (uint32_t w = 0; w < n; ++w) th.emplace_back([&r, &sinks, mode, w] { r12_work(r, mode, sinks[w]); });
            for (auto& x : th) x.join();
            uint32_t taken = 0, twice = 0;
            for (uint32_t c : r.load_claims) {
                taken += c;
                if (c > 1) ++twice;
            }
            CHECK(r.narrow == ref.narrow && r.out == ref.out, "R12 tape output equals the straight-line computation");
            CHECK(r.st->abort == 0, "R12 tape never aborts");
            CHECK(twice == 0, "every LOAD claimed at most once");
            CHECK(r.early == 0, "no LOAD claimed before its gate stage is complete");
            CHECK(mode == 2 || taken == 0, "only mode 2 takes LOAD tasks");
            if (mode == 2) std::printf("r12: %u threads took %u of %u loads\n", n, taken, (uint32_t)r.loads.size());
        }
    }
}

static void mbox_checks() {
    static_assert(MBOX_WORDS == 8u * 16u * 72u / 4u, "mailbox reply is 8 tokens x 16 rows x 72 B");
    std::unique_ptr<Mailbox> m(new Mailbox());
    std::unique_ptr<TapeState> s(new TapeState());
    t_mb = m.get();

    script(s.get(), 1, nullptr);
    CHECK(!scripted_mbox_wait(m.get(), s.get(), 1, 10), "no server: the wait fails");
    CHECK(t_pauses == 10 && HostAtomics::load_relaxed(&s->abort) == 1, "abort set when the stall count reaches the limit, not before");

    // A waiter behind outstanding requests: rep_seq moves at ticks 50 and 120, then stops one short.
    m.reset(new Mailbox());
    s.reset(new TapeState());
    t_mb = m.get();
    m->rep_seq = 7;
    script(s.get(), 1, [](uint64_t n) { if (n == 50 || n == 120) host_answers_one(); });
    CHECK(!scripted_mbox_wait(m.get(), s.get(), 10, 100), "a host that stops answering times out");
    CHECK(t_pauses == 220 && HostAtomics::load_relaxed(&s->abort) == 1, "the limit counts from the last rep_seq move");

    // The host serves 20 queued requests, one every 50 ticks; ours is the 20th.
    m.reset(new Mailbox());
    s.reset(new TapeState());
    t_mb = m.get();
    t_served = 0;
    m->req_seq = 20;
    script(s.get(), 1, [](uint64_t n) { if (n % 50 == 0) CHECK(mbox_serve<HostAtomics>(t_mb, &t_served), "serve answers a queued request"); });
    CHECK(scripted_mbox_wait(m.get(), s.get(), 20, 100), "a host that keeps answering never times out");
    CHECK(t_pauses == 1000 && HostAtomics::load_relaxed(&s->abort) == 0, "the wait lasts until the answer");
    CHECK(t_served == 20 && m->rep_seq == 20 && mbox_bad<HostAtomics>(m.get(), 20) == 0, "serve fills the reply of each next sequence");
    CHECK(!mbox_serve<HostAtomics>(m.get(), &t_served) && m->rep_seq == 20, "serve with nothing queued does nothing");

    // A gap of 100 limits between two polls counts as limit / 1024 + 1 = 3 ticks.
    m.reset(new Mailbox());
    s.reset(new TapeState());
    script(s.get(), 1, [](uint64_t n) { if (n == 5) t_clock += 100 * 2048; });
    CHECK(!scripted_mbox_wait(m.get(), s.get(), 1, 2048), "a stall after the gap still times out");
    CHECK(t_pauses == 2046, "the gap counts as one capped step");

    s.reset(new TapeState());
    script(s.get(), 1, [](uint64_t) { other_worker_claims(); });
    CHECK(!scripted_mbox_wait(m.get(), s.get(), 1, 100), "a moving next_task does not keep the wait alive");
    CHECK(t_pauses == 100, "next_task does not reset the count");

    s.reset(new TapeState());
    script(s.get(), 1, [](uint64_t n) { if (n == 30) HostAtomics::store_relaxed(&t_st->abort, 1u); });
    CHECK(!scripted_mbox_wait(m.get(), s.get(), 1, 100) && t_pauses == 30, "abort set by another worker ends the wait at the next poll");

    s.reset(new TapeState());
    script(s.get(), 1, nullptr);
    HostAtomics::store_relaxed(&s->abort, 1u);
    CHECK(!scripted_mbox_wait(m.get(), s.get(), 1, 100) && t_pauses == 0, "abort set beforehand returns at once");

    s.reset(new TapeState());
    script(s.get(), 1, nullptr);
    CHECK(!scripted_mbox_wait(m.get(), s.get(), 1, 0) && t_pauses == 0, "limit 0 fails an unanswered request at once");
    CHECK(HostAtomics::load_relaxed(&s->abort) == 1, "limit 0 timeout sets abort");
    s.reset(new TapeState());
    m->rep_seq = 1;
    script(s.get(), 1, nullptr);
    CHECK(scripted_mbox_wait(m.get(), s.get(), 1, 0) && t_pauses == 0, "limit 0 passes an answered request");
    CHECK(HostAtomics::load_relaxed(&s->abort) == 0, "an answered request leaves abort clear");

    // Reply checks: an old reply differs in every word, a torn one in the words it missed.
    const uint32_t ids[8] = {11, 22, 33, 44, 55, 66, 77, 88};
    mbox_post<HostAtomics>(m.get(), ids);
    CHECK(m->req_seq == 1, "post adds 1 to req_seq");
    mbox_post<HostAtomics>(m.get(), ids);
    CHECK(m->req_seq == 2, "each post adds 1 to req_seq");
    for (uint32_t i = 0; i < MBOX_WORDS; ++i) HostAtomics::store_relaxed(&m->reply[i], mbox_word(4, ids, i));
    CHECK(mbox_bad<HostAtomics>(m.get(), 5) == MBOX_WORDS, "a reply filled for seq - 1 is bad in every word");
    CHECK(mbox_bad<HostAtomics>(m.get(), 4) == 0, "a reply filled for seq is good");
    HostAtomics::store_relaxed(&m->reply[MBOX_WORDS - 1], mbox_word(3, ids, MBOX_WORDS - 1));
    CHECK(mbox_bad<HostAtomics>(m.get(), 4) == 1, "a torn reply is bad in the stale word");
    const uint32_t other[8] = {11, 22, 33, 44, 55, 66, 77, 89};
    CHECK(mbox_word(4, other, MBOX_WORDS - 1) != mbox_word(4, ids, MBOX_WORDS - 1), "the last row's word depends on the last id");
}

// A device-role thread (this one) and a host-role thread run round trips through one mailbox.
static const uint32_t kTrips = 100000;
static void mbox_round_trips() {
    std::unique_ptr<Mailbox> m(new Mailbox());
    std::unique_ptr<TapeState> s(new TapeState());
    std::thread host([&m, &s] {
        uint32_t served = 0;
        while (served < kTrips && !HostAtomics::load_relaxed(&s->abort))
            if (!mbox_serve<HostAtomics>(m.get(), &served)) HostAtomics::pause();
    });
    uint32_t done = 0, bad = 0;
    for (uint32_t seq = 1; seq <= kTrips; ++seq) {
        uint32_t ids[8];
        for (uint32_t t = 0; t < 8; ++t) ids[t] = seq * 8u + t;
        mbox_post<HostAtomics>(m.get(), ids);
        uint64_t wt = 0;
        if (!mbox_wait<HostAtomics>(m.get(), s.get(), seq, kRunStall, &wt)) break;
        if (mbox_bad<HostAtomics>(m.get(), seq) != 0) ++bad;
        ++done;
    }
    host.join();
    CHECK(done == kTrips && s->abort == 0, "100,000 mailbox round trips complete");
    CHECK(bad == 0, "every reply matches its request");
}

int main() {
    unit_checks();
    load_claim_checks();
    r12_unit_checks();
    mbox_checks();
    r12_tapes();
    mbox_round_trips();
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
