// Task tape for the one-launch step (spec D1 points 1, 3, 5): claim, bounded acquire wait, release publish.
#pragma once
#include <atomic>
#include <cstdint>
#include <thread>

namespace q4amd {

constexpr uint32_t MAX_STAGES = 1024;
constexpr uint32_t TAPE_NO_DEP = 0xFFFFFFFFu;

// Tape order: sorted by stage with dep_stage < stage, so the oldest claimed task can always run and one worker finishes alone.
// A task that writes reused scratch must depend, at least transitively, on every stage that reads the old contents.
struct TapeTask { uint32_t stage; uint32_t dep_stage; uint32_t first; uint32_t count; };

// Zeroed and stage_total filled before the workers start; afterwards only the policy touches the other words.
struct TapeState { uint32_t next_task; uint32_t abort; uint32_t stage_done[MAX_STAGES]; uint32_t stage_total[MAX_STAGES]; };

// Host policy; shortcut: a std::atomic view of a plain word is formally UB before C++20, use std::atomic_ref on C++20.
struct HostAtomics {
    static std::atomic<uint32_t>* at(uint32_t* p) { return reinterpret_cast<std::atomic<uint32_t>*>(p); }
    static uint32_t load_acquire(uint32_t* p) { return at(p)->load(std::memory_order_acquire); }
    static uint32_t load_relaxed(uint32_t* p) { return at(p)->load(std::memory_order_relaxed); }
    static uint32_t fetch_add_relaxed(uint32_t* p, uint32_t v) { return at(p)->fetch_add(v, std::memory_order_relaxed); }
    static void add_release(uint32_t* p, uint32_t v) { at(p)->fetch_add(v, std::memory_order_release); }
    static void store_relaxed(uint32_t* p, uint32_t v) { at(p)->store(v, std::memory_order_relaxed); }
    static void pause() { std::this_thread::yield(); }
};
static_assert(sizeof(std::atomic<uint32_t>) == sizeof(uint32_t) && alignof(std::atomic<uint32_t>) == alignof(uint32_t),
              "std::atomic<uint32_t> must overlay uint32_t");
static_assert(std::atomic<uint32_t>::is_always_lock_free, "std::atomic<uint32_t> must be lock-free");

// Next task index in tape order, or -1 when none is left; the index alone is handed out, so relaxed suffices.
template <class A>
inline int tape_claim(TapeState* s, uint32_t n_tasks) {
    const uint32_t i = A::fetch_add_relaxed(&s->next_task, 1u);
    return i < n_tasks ? (int)i : -1;
}

// True once every task of dep_stage is published; false at once on abort, or after max_polls polls, setting abort.
template <class A>
inline bool tape_wait(TapeState* s, uint32_t dep_stage, uint32_t max_polls) {
    if (A::load_relaxed(&s->abort)) return false;
    if (dep_stage == TAPE_NO_DEP) return true;
    for (uint32_t i = 0; i < max_polls; ++i) {
        // The full count is written by the last publish RMW, which continues every earlier publish's release sequence.
        if (A::load_acquire(&s->stage_done[dep_stage]) >= s->stage_total[dep_stage]) return true;
        if (A::load_relaxed(&s->abort)) return false;
        A::pause();
    }
    A::store_relaxed(&s->abort, 1u);
    return false;
}

// Called after the task's last read and write of scratch, so both happen-before any waiter that passes.
template <class A>
inline void tape_publish(TapeState* s, uint32_t stage) {
    A::add_release(&s->stage_done[stage], 1u);
}

// FNV-1a over 32-bit words.
inline uint64_t stage_checksum(const uint32_t* data, uint32_t n) {
    uint64_t h = 0xCBF29CE484222325ull;
    for (uint32_t i = 0; i < n; ++i) h = (h ^ data[i]) * 0x100000001B3ull;
    return h;
}

// Synthetic R1b work: a 32-bit FNV-1a chain over every dep word, seeded by stage and item; each step is a bijection.
inline uint32_t synth_task(uint32_t stage, uint32_t item, const uint32_t* dep_data, uint32_t dep_n) {
    uint32_t h = 0x811C9DC5u ^ (stage * 0x9E3779B9u) ^ (item * 0x85EBCA6Bu);
    for (uint32_t i = 0; i < dep_n; ++i) h = (h ^ dep_data[i]) * 0x01000193u;
    return h;
}

}  // namespace q4amd
