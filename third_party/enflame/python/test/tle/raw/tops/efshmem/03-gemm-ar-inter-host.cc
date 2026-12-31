// Copyright 2026 Enflame. All Rights Reserved.
// TLE-Raw TOPS Backend: efshmem GEMM all-reduce (inter-node variant) -- host
// side.
//
// Only allocation is needed here: the all-reduce traffic is symmetric-addressed
// device RMA, so no `efshmem_ptr` peer table is involved (that one is
// node-local). `signals` lives right next to `slots` in symmetric memory.

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>

#include <efshmem.h>
#include <efshmemx.h>
#include <tops_runtime.h>

extern "C" int ar_inter_workspace_create(int elements_per_rank,
                                         int element_size, int npes,
                                         void **slots, uint64_t **signals) {
  if (elements_per_rank <= 0 || element_size <= 0 || npes <= 0 ||
      slots == nullptr || signals == nullptr) {
    return -1;
  }

  size_t slots_bytes = static_cast<size_t>(npes) *
                       static_cast<size_t>(elements_per_rank) *
                       static_cast<size_t>(element_size);
  *slots = efshmem_malloc(slots_bytes);
  *signals = static_cast<uint64_t *>(
      efshmem_calloc(static_cast<size_t>(npes), sizeof(uint64_t)));

  if (*slots == nullptr || *signals == nullptr) {
    if (*signals != nullptr) {
      efshmem_free(*signals);
    }
    if (*slots != nullptr) {
      efshmem_free(*slots);
    }
    return -2;
  }

  efshmem_barrier_all();
  return 0;
}

extern "C" int ar_inter_workspace_destroy(void *slots, void *signals) {
  if (topsDeviceSynchronize() != topsSuccess) {
    return -1;
  }
  efshmem_barrier_all();
  efshmem_free(slots);
  efshmem_free(signals);
  return 0;
}

// Stream-ordered wait for one slot's ready signal.
extern "C" void ar_inter_signal_wait_until_on_stream(uint64_t *signal,
                                                     uint64_t value,
                                                     topsStream_t stream) {
  efshmemx_signal_wait_until_on_stream(signal, 5 /* EFSHMEM_CMP_GE */, value,
                                       stream);
}
