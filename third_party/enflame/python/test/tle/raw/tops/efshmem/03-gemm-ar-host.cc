// Copyright 2026 Enflame. All Rights Reserved.
// TLE-Raw TOPS Backend: efshmem GEMM all-reduce -- host side.
//
// Port of tutorials/tle/raw/nvshmem/03-gemm-allreduce/gemm-ar-host.cu.
// efshmem* instead of nvshmem*, tops* runtime instead of cuda*, and no device
// selection from the PE id. The multimem helpers are gone: the device side has
// no multimem path on GCU in this port.

#include <stdint.h>
#include <stdio.h>

#include <efshmem.h>
#include <efshmemx.h>
#include <tops_runtime.h>

#define TOPS_CHECK(stmt)                                                       \
  do {                                                                         \
    topsError_t result = (stmt);                                               \
    if (result != topsSuccess) {                                               \
      fprintf(stderr, "[%s:%d] tops failed: %s\n", __FILE__, __LINE__,         \
              topsGetErrorString(result));                                     \
      return -1;                                                               \
    }                                                                          \
  } while (0)

extern "C" int gemm_ar_workspace_create(int elements_per_rank, int element_size,
                                        void **workspace, uint64_t **ready,
                                        int num_tiles) {
  if (elements_per_rank <= 0 || workspace == nullptr || ready == nullptr) {
    return -1;
  }

  int npes = efshmem_n_pes();
  size_t workspace_bytes = static_cast<size_t>(elements_per_rank) *
                           static_cast<size_t>(element_size);
  *workspace = efshmem_malloc(workspace_bytes);
  *ready = static_cast<uint64_t *>(
      efshmem_calloc(static_cast<size_t>(npes) * num_tiles,
                     sizeof(uint64_t)));

  if (*workspace == nullptr || *ready == nullptr) {
    if (*ready != nullptr) {
      efshmem_free(*ready);
    }
    if (*workspace != nullptr) {
      efshmem_free(*workspace);
    }
    return -2;
  }

  efshmem_barrier_all();
  return 0;
}

extern "C" void *gemm_ar_peer_workspace_ptr(void *workspace, int peer) {
  return efshmem_ptr(workspace, peer);
}

extern "C" int gemm_ar_workspace_destroy(void *workspace, void *ready) {
  if (topsDeviceSynchronize() != topsSuccess) {
    return -1;
  }
  efshmem_barrier_all();
  efshmem_free(workspace);
  efshmem_free(ready);
  return 0;
}

extern "C" int gemm_ar_node_team_size() {
  return efshmem_team_n_pes(EFSHMEMX_TEAM_NODE);
}
