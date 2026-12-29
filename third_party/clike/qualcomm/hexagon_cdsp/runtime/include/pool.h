/* Copyright 2026 FlagOS Contributors
 * SPDX-License-Identifier: MIT
 */
#pragma once
// A row-parallel worker pool for the Hexagon kernels: a job runs as four
// parts, part 0 on the calling thread and parts 1-3 on resident QuRT threads.
// Between jobs a worker spins for a short while (a decode token issues its
// jobs back to back) and then sleeps on a futex; the caller wakes sleepers
// only. If the workers cannot be started, jobs
// run serially on the caller. Global state is trivial and zero-initialized
// (static storage): the DSP library has no C++ runtime for guarded dynamic
// initialization.
#include <qurt.h>
#include <stdint.h>
#include "HAP_perf.h"

// Launch flags of the call (the program word's high 16 bits, set by the
// multi-program entry; generated programs define it weak as 0).
extern "C" int ftt_hexagon_launch_flags;

namespace ftt {
namespace hexagon {

// Shared HAP_power_set client context across DCVS_v3, HVX, and HMX requests so HMX inherits the Q6 core clock vote.
inline unsigned g_power_client = 0;

// The rows of a prefill call of `rows` rows that are prompt tokens: launch
// flags bits 4-13 (0: all). The rows after them are padding; every kernel that
// carries state across calls must leave it as these rows alone leave it.
inline int64_t valid_rows(int64_t rows) {
    const int64_t valid = (ftt_hexagon_launch_flags >> 4) & 0x3ff;
    return valid > 0 && valid < rows ? valid : rows;
}

// ---- worker pool -----------------------------------------------------------
using part_job = void (*)(void *context, unsigned part, unsigned parts);
constexpr unsigned pool_parts = 4;
constexpr unsigned pool_workers = pool_parts - 1;
constexpr unsigned pool_stack_bytes = 64 * 1024;

struct pool_state {
    part_job job;
    void *context;
    alignas(8) unsigned generation;  // futex word, bumped once per job
    unsigned remaining;
    unsigned sleeping;               // workers in (or entering) futex_wait
    int started;                     // 0 not tried, 1 running, -1 failed (serial)
    unsigned created;                // workers created (joined at unload)
    int stop;                        // set at library unload: workers exit
    qurt_thread_t threads[pool_workers];
};
inline pool_state g_pool;
alignas(8) inline unsigned char g_pool_stacks[pool_workers][pool_stack_bytes];

inline void pool_worker(void *argument) {
    const unsigned part = static_cast<unsigned>(reinterpret_cast<uintptr_t>(argument));
    constexpr unsigned long long spin_ticks = 3840;  // 200 us of the 19.2 MHz qtimer
    unsigned seen = 0;
    for (;;) {
        unsigned now = __atomic_load_n(&g_pool.generation, __ATOMIC_ACQUIRE);
        if (now == seen) {
            const unsigned long long start = HAP_perf_get_qtimer_count();
            while ((now = __atomic_load_n(&g_pool.generation, __ATOMIC_ACQUIRE)) == seen
                   && HAP_perf_get_qtimer_count() - start < spin_ticks)
                __asm__ __volatile__("pause(#8)" ::: "memory");
        }
        if (now == seen) {
            // futex_wait returns at once if the job was published meanwhile.
            __atomic_fetch_add(&g_pool.sleeping, 1u, __ATOMIC_SEQ_CST);
            qurt_futex_wait(&g_pool.generation, static_cast<int>(seen));
            __atomic_fetch_sub(&g_pool.sleeping, 1u, __ATOMIC_SEQ_CST);
            continue;
        }
        seen = now;
        if (__atomic_load_n(&g_pool.stop, __ATOMIC_ACQUIRE)) qurt_thread_exit(0);
        g_pool.job(g_pool.context, part, pool_parts);
        __atomic_fetch_sub(&g_pool.remaining, 1u, __ATOMIC_RELEASE);
    }
}

inline bool pool_start() {
    if (g_pool.started) return g_pool.started > 0;
    int priority = qurt_thread_get_priority(qurt_thread_get_id());
    if (priority < 1) priority = 1;
    if (priority > 254) priority = 254;
    for (unsigned i = 0; i < pool_workers; ++i) {
        qurt_thread_attr_t attributes;
        qurt_thread_attr_init(&attributes);
        qurt_thread_attr_set_stack_addr(&attributes, g_pool_stacks[i]);
        qurt_thread_attr_set_stack_size(&attributes, pool_stack_bytes);
        qurt_thread_attr_set_priority(&attributes, static_cast<unsigned short>(priority));
        if (qurt_thread_create(&g_pool.threads[i], &attributes, pool_worker,
                               reinterpret_cast<void *>(static_cast<uintptr_t>(i + 1))) != QURT_EOK) {
            g_pool.started = -1;  // workers already started stay idle; jobs run serially
            return false;
        }
        ++g_pool.created;
    }
    g_pool.started = 1;
    return true;
}

// The workers run this library's code: they must be gone before it is
// unloaded (a worker still spinning or woken after the unmap faults the DSP).
__attribute__((destructor, used)) static void pool_unload() {
    if (!g_pool.created) return;
    __atomic_store_n(&g_pool.stop, 1, __ATOMIC_RELEASE);
    __atomic_fetch_add(&g_pool.generation, 1u, __ATOMIC_SEQ_CST);
    qurt_futex_wake(&g_pool.generation, static_cast<int>(pool_workers));
    for (unsigned i = 0; i < g_pool.created; ++i) {
        int status;
        qurt_thread_join(g_pool.threads[i], &status);
    }
    g_pool.created = 0;
    g_pool.started = 0;
}

// ---- side threads -----------------------------------------------------------
// Two more resident threads for scalar work beside a pool job (the cDSP runs six hardware threads; the
// pool's four run HVX, the side threads must not): side(context, i, 2) on each while the parts run. They
// spin only briefly between jobs (their spin would take issue slots from the HVX threads).
constexpr unsigned pool_side_workers = 2;
struct side_state {
    part_job job;
    void *context;
    alignas(8) unsigned generation;
    unsigned remaining;
    unsigned sleeping;
    int started;
    unsigned created;
    int stop;
    qurt_thread_t threads[pool_side_workers];
};
inline side_state g_side;
alignas(8) inline unsigned char g_side_stacks[pool_side_workers][pool_stack_bytes];

inline void side_worker(void *argument) {
    const unsigned index = static_cast<unsigned>(reinterpret_cast<uintptr_t>(argument));
    constexpr unsigned long long spin_ticks = 384;  // 20 us of the 19.2 MHz qtimer
    unsigned seen = 0;
    for (;;) {
        unsigned now = __atomic_load_n(&g_side.generation, __ATOMIC_ACQUIRE);
        if (now == seen) {
            const unsigned long long start = HAP_perf_get_qtimer_count();
            while ((now = __atomic_load_n(&g_side.generation, __ATOMIC_ACQUIRE)) == seen
                   && HAP_perf_get_qtimer_count() - start < spin_ticks)
                __asm__ __volatile__("pause(#64)" ::: "memory");
        }
        if (now == seen) {
            __atomic_fetch_add(&g_side.sleeping, 1u, __ATOMIC_SEQ_CST);
            qurt_futex_wait(&g_side.generation, static_cast<int>(seen));
            __atomic_fetch_sub(&g_side.sleeping, 1u, __ATOMIC_SEQ_CST);
            continue;
        }
        seen = now;
        if (__atomic_load_n(&g_side.stop, __ATOMIC_ACQUIRE)) qurt_thread_exit(0);
        g_side.job(g_side.context, index, pool_side_workers);
        __atomic_fetch_sub(&g_side.remaining, 1u, __ATOMIC_RELEASE);
    }
}

inline bool side_start() {
    if (g_side.started) return g_side.started > 0;
    int priority = qurt_thread_get_priority(qurt_thread_get_id());
    if (priority < 1) priority = 1;
    if (priority > 254) priority = 254;
    for (unsigned i = 0; i < pool_side_workers; ++i) {
        qurt_thread_attr_t attributes;
        qurt_thread_attr_init(&attributes);
        qurt_thread_attr_set_stack_addr(&attributes, g_side_stacks[i]);
        qurt_thread_attr_set_stack_size(&attributes, pool_stack_bytes);
        qurt_thread_attr_set_priority(&attributes, static_cast<unsigned short>(priority));
        if (qurt_thread_create(&g_side.threads[i], &attributes, side_worker,
                               reinterpret_cast<void *>(static_cast<uintptr_t>(i))) != QURT_EOK) {
            g_side.started = -1;  // jobs run without side threads (callers must not need them)
            return false;
        }
        ++g_side.created;
    }
    g_side.started = 1;
    return true;
}

__attribute__((destructor, used)) static void side_unload() {
    if (!g_side.created) return;
    __atomic_store_n(&g_side.stop, 1, __ATOMIC_RELEASE);
    __atomic_fetch_add(&g_side.generation, 1u, __ATOMIC_SEQ_CST);
    qurt_futex_wake(&g_side.generation, static_cast<int>(pool_side_workers));
    for (unsigned i = 0; i < g_side.created; ++i) {
        int status;
        qurt_thread_join(g_side.threads[i], &status);
    }
    g_side.created = 0;
    g_side.started = 0;
}

// Run job(context, part, parts) for every part; returns when all are done.
inline void parallel_parts(part_job job, void *context) {
    if (!pool_start()) {
        for (unsigned part = 0; part < pool_parts; ++part) job(context, part, pool_parts);
        return;
    }
    g_pool.job = job;
    g_pool.context = context;
    __atomic_store_n(&g_pool.remaining, pool_workers, __ATOMIC_RELAXED);
    __atomic_fetch_add(&g_pool.generation, 1u, __ATOMIC_SEQ_CST);
    if (__atomic_load_n(&g_pool.sleeping, __ATOMIC_SEQ_CST))
        qurt_futex_wake(&g_pool.generation, static_cast<int>(pool_workers));
    job(context, 0, pool_parts);
    while (__atomic_load_n(&g_pool.remaining, __ATOMIC_ACQUIRE)) __asm__ __volatile__("pause(#16)" ::: "memory");
}

// job on the pool's parts and side on the side threads at once; returns when both are done. Without side
// threads only job runs: work given to side must also be reachable from job.
inline void parallel_parts_side(part_job job, void *context, part_job side, void *side_context) {
#if !defined(FTT_HEXAGON_NO_SIDE_THREADS)
    if (pool_start() && side_start()) {
        g_side.job = side;
        g_side.context = side_context;
        __atomic_store_n(&g_side.remaining, pool_side_workers, __ATOMIC_RELAXED);
        __atomic_fetch_add(&g_side.generation, 1u, __ATOMIC_SEQ_CST);
        if (__atomic_load_n(&g_side.sleeping, __ATOMIC_SEQ_CST))
            qurt_futex_wake(&g_side.generation, static_cast<int>(pool_side_workers));
        parallel_parts(job, context);
        while (__atomic_load_n(&g_side.remaining, __ATOMIC_ACQUIRE)) __asm__ __volatile__("pause(#16)" ::: "memory");
        return;
    }
#endif
    (void)side;
    (void)side_context;
    parallel_parts(job, context);
}

// ---- dedicated HMX thread (5th hardware thread, scalar + HMX only, no HVX) ----
using hmx_job_fn = void (*)(void *context);
struct hmx_thread_state {
    hmx_job_fn job;
    void *context;
    alignas(8) unsigned generation;
    unsigned busy;
    unsigned sleeping;
    int started;
    int stop;
    qurt_thread_t thread;
};
inline hmx_thread_state g_hmx_thr;
alignas(8) inline unsigned char g_hmx_thr_stack[pool_stack_bytes];

inline void hmx_thread_worker(void *) {
    constexpr unsigned long long spin_ticks = 3840;  // 200 us
    unsigned seen = 0;
    for (;;) {
        unsigned now = __atomic_load_n(&g_hmx_thr.generation, __ATOMIC_ACQUIRE);
        if (now == seen) {
            const unsigned long long start = HAP_perf_get_qtimer_count();
            while ((now = __atomic_load_n(&g_hmx_thr.generation, __ATOMIC_ACQUIRE)) == seen
                   && HAP_perf_get_qtimer_count() - start < spin_ticks)
                __asm__ __volatile__("pause(#32)" ::: "memory");
        }
        if (now == seen) {
            __atomic_fetch_add(&g_hmx_thr.sleeping, 1u, __ATOMIC_SEQ_CST);
            qurt_futex_wait(&g_hmx_thr.generation, static_cast<int>(seen));
            __atomic_fetch_sub(&g_hmx_thr.sleeping, 1u, __ATOMIC_SEQ_CST);
            continue;
        }
        seen = now;
        if (__atomic_load_n(&g_hmx_thr.stop, __ATOMIC_ACQUIRE)) qurt_thread_exit(0);
        g_hmx_thr.job(g_hmx_thr.context);
        __atomic_store_n(&g_hmx_thr.busy, 0u, __ATOMIC_RELEASE);
    }
}

inline bool hmx_thread_start() {
    if (g_hmx_thr.started) return g_hmx_thr.started > 0;
    int priority = qurt_thread_get_priority(qurt_thread_get_id());
    if (priority < 1) priority = 1;
    if (priority > 254) priority = 254;
    qurt_thread_attr_t attributes;
    qurt_thread_attr_init(&attributes);
    qurt_thread_attr_set_stack_addr(&attributes, g_hmx_thr_stack);
    qurt_thread_attr_set_stack_size(&attributes, pool_stack_bytes);
    qurt_thread_attr_set_priority(&attributes, static_cast<unsigned short>(priority));
    if (qurt_thread_create(&g_hmx_thr.thread, &attributes, hmx_thread_worker, nullptr) != QURT_EOK) {
        g_hmx_thr.started = -1;
        return false;
    }
    g_hmx_thr.started = 1;
    return true;
}

__attribute__((destructor, used)) static void hmx_thread_unload() {
    if (g_hmx_thr.started <= 0) return;
    __atomic_store_n(&g_hmx_thr.stop, 1, __ATOMIC_RELEASE);
    __atomic_fetch_add(&g_hmx_thr.generation, 1u, __ATOMIC_SEQ_CST);
    qurt_futex_wake(&g_hmx_thr.generation, 1);
    int status;
    qurt_thread_join(g_hmx_thr.thread, &status);
    g_hmx_thr.started = 0;
}

// Run a single scalar/HMX job on the dedicated 5th thread and wait for completion.
inline bool hmx_thread_run(hmx_job_fn hmx_job, void *hmx_ctx) {
    if (!hmx_thread_start()) return false;
    g_hmx_thr.job = hmx_job;
    g_hmx_thr.context = hmx_ctx;
    __atomic_store_n(&g_hmx_thr.busy, 1u, __ATOMIC_RELAXED);
    __atomic_fetch_add(&g_hmx_thr.generation, 1u, __ATOMIC_SEQ_CST);
    if (__atomic_load_n(&g_hmx_thr.sleeping, __ATOMIC_SEQ_CST)) qurt_futex_wake(&g_hmx_thr.generation, 1);
    while (__atomic_load_n(&g_hmx_thr.busy, __ATOMIC_ACQUIRE)) __asm__ __volatile__("pause(#16)" ::: "memory");
    return true;
}

// Run hvx_job on all 4 pool threads (parts 0..3) and hmx_job concurrently on the 5th thread.
// Returns false without running either if the 5th thread could not be started.
inline bool parallel_parts_hmx(part_job hvx_job, void *hvx_ctx, hmx_job_fn hmx_job, void *hmx_ctx) {
    if (!pool_start() || !hmx_thread_start()) return false;
    g_hmx_thr.job = hmx_job;
    g_hmx_thr.context = hmx_ctx;
    __atomic_store_n(&g_hmx_thr.busy, 1u, __ATOMIC_RELAXED);
    __atomic_fetch_add(&g_hmx_thr.generation, 1u, __ATOMIC_SEQ_CST);
    if (__atomic_load_n(&g_hmx_thr.sleeping, __ATOMIC_SEQ_CST)) qurt_futex_wake(&g_hmx_thr.generation, 1);
    parallel_parts(hvx_job, hvx_ctx);
    while (__atomic_load_n(&g_hmx_thr.busy, __ATOMIC_ACQUIRE)) __asm__ __volatile__("pause(#16)" ::: "memory");
    return true;
}

// body(begin, end) over [0, n) in pool_parts contiguous ranges, in parallel.
// The body must not itself start pool jobs.
template <class Body>
inline void parallel_for(int64_t n, Body &&body) {
    struct range_job {
        Body *body;
        int64_t n;
    } job{&body, n};
    parallel_parts([](void *opaque, unsigned part, unsigned parts) {
        auto &range = *static_cast<range_job *>(opaque);
        const int64_t begin = range.n * part / parts, end = range.n * (part + 1) / parts;
        if (begin < end) (*range.body)(begin, end);
    }, &job);
}

} // namespace hexagon
} // namespace ftt
