#pragma once
// Resident Hexagon worker threads for clike kernels.
// Thread 0 is the calling thread; threads 1..5 are created on first use.
#include <stdint.h>
#include "HAP_perf.h"
#include "qurt.h"

namespace clike {

constexpr int max_threads = 6;
constexpr unsigned stack_bytes = 64 * 1024;

struct worker {
    void (*run)(void *, int32_t);
    void *context;
    int32_t tid;
    alignas(8) unsigned generation;
    unsigned busy;
    unsigned sleeping;
    int stop;
    bool started;
    qurt_thread_t handle;
};

inline worker workers[max_threads];
alignas(8) inline unsigned char stacks[max_threads][stack_bytes];

inline void worker_main(void *arg) {
    worker &w = *static_cast<worker *>(arg);
    unsigned seen = 0;
    for (;;) {
        unsigned now = __atomic_load_n(&w.generation, __ATOMIC_ACQUIRE);
        if (now == seen) {
            const unsigned long long begin = HAP_perf_get_qtimer_count();
            while ((now = __atomic_load_n(&w.generation, __ATOMIC_ACQUIRE)) == seen &&
                   HAP_perf_get_qtimer_count() - begin < 3840)
                __asm__ __volatile__("pause(#8)" ::: "memory");
        }
        if (now == seen) {
            __atomic_store_n(&w.sleeping, 1u, __ATOMIC_SEQ_CST);
            qurt_futex_wait(&w.generation, static_cast<int>(seen));
            __atomic_store_n(&w.sleeping, 0u, __ATOMIC_SEQ_CST);
            continue;
        }
        seen = now;
        if (__atomic_load_n(&w.stop, __ATOMIC_ACQUIRE)) qurt_thread_exit(0);
        w.run(w.context, w.tid);
        __atomic_store_n(&w.busy, 0u, __ATOMIC_RELEASE);
    }
}

inline void notify(worker &w) {
    __atomic_fetch_add(&w.generation, 1u, __ATOMIC_SEQ_CST);
    if (__atomic_load_n(&w.sleeping, __ATOMIC_SEQ_CST)) qurt_futex_wake(&w.generation, 1);
}

inline void ensure(int index) {
    worker &w = workers[index];
    if (w.started) return;
    int priority = qurt_thread_get_priority(qurt_thread_get_id());
    if (priority < 1) priority = 1;
    if (priority > 254) priority = 254;
    qurt_thread_attr_t attr;
    qurt_thread_attr_init(&attr);
    qurt_thread_attr_set_stack_addr(&attr, stacks[index]);
    qurt_thread_attr_set_stack_size(&attr, stack_bytes);
    qurt_thread_attr_set_priority(&attr, static_cast<unsigned short>(priority));
    if (qurt_thread_create(&w.handle, &attr, worker_main, &w) != QURT_EOK) __builtin_trap();
    w.started = true;
}

// Run body(tid) on threads [first, first + count). Thread 0's share runs at the next join.
template <class Body>
inline void start(int first, int count, Body &body) {
    for (int tid = 0; tid < count; ++tid) {
        const int index = first + tid;
        worker &w = workers[index];
        if (index != 0) ensure(index);
        w.run = [](void *context, int32_t i) { (*static_cast<Body *>(context))(i); };
        w.context = &body;
        w.tid = tid;
        __atomic_store_n(&w.busy, 1u, __ATOMIC_RELAXED);
        if (index != 0) notify(w);
    }
}

inline void join(int first, int count) {
    worker &main = workers[0];
    if (main.busy) {
        main.run(main.context, main.tid);
        main.busy = 0;
    }
    for (int index = first; index < first + count; ++index)
        while (__atomic_load_n(&workers[index].busy, __ATOMIC_ACQUIRE))
            __asm__ __volatile__("pause(#16)" ::: "memory");
}

__attribute__((destructor, used)) static void shutdown_workers() {
    for (int index = 1; index < max_threads; ++index) {
        worker &w = workers[index];
        if (!w.started) continue;
        __atomic_store_n(&w.stop, 1, __ATOMIC_RELEASE);
        notify(w);
        int status;
        qurt_thread_join(w.handle, &status);
        w.started = false;
    }
}

} // namespace clike
