#pragma once
// Heap storage for clike arrays whose length is a runtime scalar.
#include <stdlib.h>

static inline void *clike_alloc(size_t bytes) {
    size_t n = bytes < 128 ? 128 : ((bytes + 127u) & ~(size_t)127u);
    return memalign(128, n);
}

static inline void clike_free(void *ptr) {
    free(ptr);
}
