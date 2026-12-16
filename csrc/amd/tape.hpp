// Task tape for the one-launch step (spec D1 points 1, 3, 5): claim, bounded acquire wait, release publish.
#pragma once
#include <atomic>
#include <chrono>
#include <cstdint>
#include <thread>
#include <vector>

#include "amd/compat_int.hpp"

namespace q4amd {

constexpr uint32_t MAX_STAGES = 1024;
constexpr uint32_t TAPE_NO_DEP = 0xFFFFFFFFu;

// Tape order: sorted by stage with dep_stage < stage, so the oldest claimed task can always run and one worker finishes alone.
// A task that writes reused scratch must depend, at least transitively, on every stage that reads the old contents.
struct TapeTask { uint32_t stage; uint32_t dep_stage; uint32_t first; uint32_t count; };

// Zeroed and stage_total filled before the workers start; afterwards only the policy touches the other words.
struct TapeState { uint32_t next_task; uint32_t abort; uint32_t stage_done[MAX_STAGES]; uint32_t stage_total[MAX_STAGES]; };

// Host policy; shortcut: the cast view is formally UB before C++20 but works on g++ and MSVC (static_asserts below), use std::atomic_ref once C++20.
struct HostAtomics {
    static std::atomic<uint32_t>* at(uint32_t* p) { return reinterpret_cast<std::atomic<uint32_t>*>(p); }
    static uint32_t load_relaxed(uint32_t* p) { return at(p)->load(std::memory_order_relaxed); }
    static uint32_t fetch_add_relaxed(uint32_t* p, uint32_t v) { return at(p)->fetch_add(v, std::memory_order_relaxed); }
    static void add_release(uint32_t* p, uint32_t v) { at(p)->fetch_add(v, std::memory_order_release); }
    static void store_relaxed(uint32_t* p, uint32_t v) { at(p)->store(v, std::memory_order_relaxed); }
    static void store_release(uint32_t* p, uint32_t v) { at(p)->store(v, std::memory_order_release); }
    static bool cas_relaxed(uint32_t* p, uint32_t expect, uint32_t desired) {
        return at(p)->compare_exchange_strong(expect, desired, std::memory_order_relaxed);
    }
    // Acquire once a relaxed poll has seen the count: an acquire re-read, since ThreadSanitizer ignores fences.
    static void acquire(uint32_t* p) { (void)at(p)->load(std::memory_order_acquire); }
    static void pause() { std::this_thread::yield(); }
    static uint64_t now() { return (uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
};
static_assert(sizeof(std::atomic<uint32_t>) == sizeof(uint32_t) && alignof(std::atomic<uint32_t>) == alignof(uint32_t),
              "std::atomic<uint32_t> must overlay uint32_t");
static_assert(std::atomic<uint32_t>::is_always_lock_free, "std::atomic<uint32_t> must be lock-free");

#if defined(__HIPCC__)
// Device policy: agent-scope atomics with explicit orders; pause is s_sleep 1 (about 64 clocks).
// gfx1100 hand-off: stage data is read with load_relaxed, emitted as global_load glc (GFX11 GLC: L0 and GL1 miss-evict, served by the agent-wide L2; LLVM AMDGPUUsage memory model GFX10-GFX11, SIMemoryLegalizer), so a reused slot is never stale.
struct DeviceAtomics {
    __device__ static uint32_t load_relaxed(uint32_t* p) { return __hip_atomic_load(p, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT); }
    __device__ static uint32_t fetch_add_relaxed(uint32_t* p, uint32_t v) {
        return __hip_atomic_fetch_add(p, v, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    }
    __device__ static void add_release(uint32_t* p, uint32_t v) { (void)__hip_atomic_fetch_add(p, v, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT); }
    __device__ static void store_relaxed(uint32_t* p, uint32_t v) { __hip_atomic_store(p, v, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT); }
    __device__ static void store_release(uint32_t* p, uint32_t v) { __hip_atomic_store(p, v, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT); }
    __device__ static bool cas_relaxed(uint32_t* p, uint32_t expect, uint32_t desired) {
        return __hip_atomic_compare_exchange_strong(p, &expect, desired, __ATOMIC_RELAXED, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    }
    // Acquire fence after the relaxed poll that saw the count: buffer_gl1_inv then buffer_gl0_inv.
    __device__ static void acquire(uint32_t*) { __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent"); }
    __device__ static void pause() { __builtin_amdgcn_s_sleep(1); }
    // Constant-rate device clock (100 MHz on gfx11); the host scales limits by hipDeviceAttributeWallClockRate.
    __device__ static uint64_t now() { return (uint64_t)wall_clock64(); }
};

// DeviceAtomics at system scope, for words the CPU also reads and writes (the Mailbox in mapped host memory); pause and now are inherited.
struct DeviceSysAtomics : DeviceAtomics {
    __device__ static uint32_t load_relaxed(uint32_t* p) { return __hip_atomic_load(p, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM); }
    __device__ static uint32_t fetch_add_relaxed(uint32_t* p, uint32_t v) {
        return __hip_atomic_fetch_add(p, v, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
    }
    __device__ static void add_release(uint32_t* p, uint32_t v) { (void)__hip_atomic_fetch_add(p, v, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM); }
    __device__ static void store_relaxed(uint32_t* p, uint32_t v) { __hip_atomic_store(p, v, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM); }
    __device__ static void store_release(uint32_t* p, uint32_t v) { __hip_atomic_store(p, v, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM); }
    __device__ static bool cas_relaxed(uint32_t* p, uint32_t expect, uint32_t desired) {
        return __hip_atomic_compare_exchange_strong(p, &expect, desired, __ATOMIC_RELAXED, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
    }
    __device__ static void acquire(uint32_t*) { __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, ""); }
};

// Every thread, right after the __syncthreads that follows a one-thread acquire wait: L0 is per CU and a WGP-mode workgroup spans two.
__device__ static inline void wg_acquire_after_barrier() { __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent"); }
#endif

// Next task index in tape order, or -1 when none is left; the index alone is handed out, so relaxed suffices.
template <class A>
Q4AMD_FN int tape_claim(TapeState* s, uint32_t n_tasks) {
    const uint32_t i = A::fetch_add_relaxed(&s->next_task, 1u);
    return i < n_tasks ? (int)i : -1;
}

// True once every task of dep_stage is published; false at once on abort or a stage >= MAX_STAGES, or once next_task (claimed again by each worker right after it publishes) stays still for stall_ticks of A::now() polling; each failure sets abort.
template <class A>
Q4AMD_FN bool tape_wait(TapeState* s, uint32_t dep_stage, uint64_t stall_ticks) {
    if (A::load_relaxed(&s->abort)) return false;
    if (dep_stage == TAPE_NO_DEP) return true;
    if (dep_stage >= MAX_STAGES) { A::store_relaxed(&s->abort, 1u); return false; }
    const uint64_t gap = stall_ticks / 1024 + 1;  // a longer gap between two polls (a preempted queue) counts as this much
    uint32_t seen = A::load_relaxed(&s->next_task);
    uint64_t prev = A::now(), stalled = 0;
    for (;;) {
        // The full count is written by the last publish RMW, which continues every earlier publish's release sequence.
        if (A::load_relaxed(&s->stage_done[dep_stage]) >= s->stage_total[dep_stage]) {
            A::acquire(&s->stage_done[dep_stage]);
            return true;
        }
        if (A::load_relaxed(&s->abort)) return false;
        const uint32_t claims = A::load_relaxed(&s->next_task);
        const uint64_t t = A::now(), dt = t - prev;
        prev = t;
        if (claims != seen) {
            seen = claims;
            stalled = 0;
        } else if ((stalled += dt < gap ? dt : gap) >= stall_ticks) {
            A::store_relaxed(&s->abort, 1u);
            return false;
        }
        A::pause();
    }
}

// Called after the task's last read and write of scratch, so both happen-before any waiter that passes.
template <class A>
Q4AMD_FN void tape_publish(TapeState* s, uint32_t stage) {
    if (stage >= MAX_STAGES) { A::store_relaxed(&s->abort, 1u); return; }
    A::add_release(&s->stage_done[stage], 1u);
}

// LOAD task at *next_load once its gate (dep_stage) is published, skipping loads whose stage is done, else -1; never waits; relaxed, as LOAD bytes are immutable.
template <class A>
Q4AMD_FN int load_claim(TapeState* s, uint32_t* next_load, const TapeTask* loads, uint32_t n_loads) {
    for (;;) {
        const uint32_t i = A::load_relaxed(next_load);
        if (i >= n_loads) return -1;
        const uint32_t own = loads[i].stage, gate = loads[i].dep_stage;
        if (own >= MAX_STAGES || (gate != TAPE_NO_DEP && gate >= MAX_STAGES)) { A::store_relaxed(&s->abort, 1u); return -1; }
        const bool done = A::load_relaxed(&s->stage_done[own]) >= s->stage_total[own];
        if (!done && gate != TAPE_NO_DEP && A::load_relaxed(&s->stage_done[gate]) < s->stage_total[gate]) return -1;
        // A lost CAS means next_load moved past i, so the loop ends within n_loads turns.
        if (A::cas_relaxed(next_load, i, i + 1u) && !done) return (int)i;
    }
}

// FNV-1a over 32-bit words.
Q4AMD_FN uint64_t stage_checksum(const uint32_t* data, uint32_t n) {
    uint64_t h = 0xCBF29CE484222325ull;
    for (uint32_t i = 0; i < n; ++i) h = (h ^ data[i]) * 0x100000001B3ull;
    return h;
}

// Synthetic R1b work: a 32-bit FNV-1a chain over every dep word, seeded by stage and item; each step is a bijection.
Q4AMD_FN uint32_t synth_task(uint32_t stage, uint32_t item, const uint32_t* dep_data, uint32_t dep_n) {
    uint32_t h = 0x811C9DC5u ^ (stage * 0x9E3779B9u) ^ (item * 0x85EBCA6Bu);
    for (uint32_t i = 0; i < dep_n; ++i) h = (h ^ dep_data[i]) * 0x01000193u;
    return h;
}

// R1b tape: stage s runs R1B_TASKS tasks of R1B_ITEMS words into scratch slot s % 2 and depends on stage s - 1.
constexpr uint32_t R1B_STAGES = 580, R1B_TASKS = 16, R1B_ITEMS = 16, R1B_WORDS = R1B_TASKS * R1B_ITEMS;

// Checksum of R1b stage s, computed straight-line with a fresh buffer per stage (no tape, no slot reuse).
inline uint64_t r1b_expected_checksum(uint32_t stage) {
    static const std::vector<uint64_t> table = [] {
        std::vector<uint64_t> cks(R1B_STAGES);
        std::vector<uint32_t> prev(R1B_WORDS), cur(R1B_WORDS);
        for (uint32_t s = 0; s < R1B_STAGES; ++s) {
            for (uint32_t j = 0; j < R1B_WORDS; ++j) cur[j] = synth_task(s, j, s ? prev.data() : nullptr, s ? R1B_WORDS : 0);
            cks[s] = stage_checksum(cur.data(), R1B_WORDS);
            prev.swap(cur);
        }
        return cks;
    }();
    return table[stage];
}

// R12 tape: stage 2p is narrow (one task), stage 2p + 1 wide (R12_WIDE_TASKS tasks on 60 KiB each) depends on it; LOADs of wide stage s gate on s - 2.
constexpr uint32_t R12_PAIRS = 64, R12_WIDE_TASKS = 320, R12_TASK_WORDS = 15360;

// Wide task: sum(w[i] * (2i + 1)) + dep * 0x9E3779B9 + stage * 0x85EBCA6B + item, wrapping; order-free, so any split sums to it.
Q4AMD_FN uint32_t r12_wide(uint32_t stage, uint32_t item, const uint32_t* w, uint32_t n, uint32_t dep) {
    uint32_t h = 0;
    for (uint32_t i = 0; i < n; ++i) h += w[i] * (2u * i + 1u);
    return h + dep * 0x9E3779B9u + stage * 0x85EBCA6Bu + item;
}

// Narrow task: synth_task over the previous wide stage, then iters serial rounds of a xorshift-multiply.
Q4AMD_FN uint32_t r12_narrow(uint32_t stage, const uint32_t* prev, uint32_t n_prev, uint32_t iters) {
    uint32_t h = synth_task(stage, 0, prev, n_prev);
    for (uint32_t r = 0; r < iters; ++r) h = (h ^ (h >> 15)) * 0x2C1B3C6Du;
    return h;
}

// Device-to-host mailbox: the device posts 8 token ids, the host replies with 8 tokens x 16 rows x 72 B.
constexpr uint32_t MBOX_WORDS = 2304;

// Both sides touch every word, so every access to ids and reply goes through the policy: glc loads on the device, checked by ThreadSanitizer on the host.
struct Mailbox { uint32_t req_seq, rep_seq; uint32_t ids[8]; uint32_t reply[MBOX_WORDS]; };

// Reply word i for request seq; a bijection of seq for fixed ids and i, so a reply for any other seq differs in every word.
Q4AMD_FN uint32_t mbox_word(uint32_t seq, const uint32_t* ids8, uint32_t i) {
    return ((seq * 0x9E3779B9u) ^ ids8[i / (MBOX_WORDS / 8)]) * 0x85EBCA6Bu + i;
}

// Device side: the ids, then req_seq + 1 by release store, not an RMW, so mapped host memory needs no PCIe AtomicOps; posts must be serialized.
template <class A>
Q4AMD_FN void mbox_post(Mailbox* m, const uint32_t* ids8) {
    for (uint32_t t = 0; t < 8; ++t) A::store_relaxed(&m->ids[t], ids8[t]);
    A::store_release(&m->req_seq, A::load_relaxed(&m->req_seq) + 1u);
}

// tape_wait's rule with rep_seq as progress: true once rep_seq >= seq, false on abort or (setting abort) after stall_ticks without a move; *wait_ticks is uncapped.
template <class A>
Q4AMD_FN bool mbox_wait(Mailbox* m, TapeState* s, uint32_t seq, uint64_t stall_ticks, uint64_t* wait_ticks) {
    const uint64_t t0 = A::now(), gap = stall_ticks / 1024 + 1;  // a longer gap between two polls (a preempted queue) counts as this much
    uint32_t seen = A::load_relaxed(&m->rep_seq);
    uint64_t prev = t0, stalled = 0;
    bool ok = false;
    for (;;) {
        if (A::load_relaxed(&s->abort)) break;
        // rep_seq changes only by the host's release RMWs: the acquire re-read is in the release sequence of increment seq, so reply seq is visible.
        const uint32_t rep = A::load_relaxed(&m->rep_seq);
        if (rep >= seq) {
            A::acquire(&m->rep_seq);
            ok = true;
            break;
        }
        const uint64_t t = A::now(), dt = t - prev;
        prev = t;
        if (rep != seen) {
            seen = rep;
            stalled = 0;
        } else if ((stalled += dt < gap ? dt : gap) >= stall_ticks) {
            A::store_relaxed(&s->abort, 1u);
            break;
        }
        A::pause();
    }
    *wait_ticks = A::now() - t0;
    return ok;
}

// Reply words that differ from mbox_word for seq; called after mbox_wait passed.
template <class A>
Q4AMD_FN uint32_t mbox_bad(Mailbox* m, uint32_t seq) {
    uint32_t ids[8];
    for (uint32_t t = 0; t < 8; ++t) ids[t] = A::load_relaxed(&m->ids[t]);
    uint32_t bad = 0;
    for (uint32_t i = 0; i < MBOX_WORDS; ++i) bad += A::load_relaxed(&m->reply[i]) != mbox_word(seq, ids, i) ? 1u : 0u;
    return bad;
}

// Host side: answers request *served + 1 once req_seq reaches it, reply before rep_seq + 1 with release; one request is outstanding at a time.
template <class A>
Q4AMD_FN bool mbox_serve(Mailbox* m, uint32_t* served) {
    if (A::load_relaxed(&m->req_seq) <= *served) return false;
    A::acquire(&m->req_seq);
    const uint32_t seq = ++*served;
    uint32_t ids[8];
    for (uint32_t t = 0; t < 8; ++t) ids[t] = A::load_relaxed(&m->ids[t]);
    for (uint32_t i = 0; i < MBOX_WORDS; ++i) A::store_relaxed(&m->reply[i], mbox_word(seq, ids, i));
    A::add_release(&m->rep_seq, 1u);
    return true;
}

}  // namespace q4amd
