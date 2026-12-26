// Copyright 2026 Enflame. All Rights Reserved.
// TLE-Raw TOPS Backend: efshmem allgather-GEMM -- host side.
//
// Port of tutorials/tle/raw/nvshmem/02-allgather-gemm/ag-gemm-host.cu.
// Differences from the CUDA version:
//   * efshmem* instead of nvshmem*, tops* runtime instead of cuda*.
//   * no device selection from the PE id (efshmem packs several PEs per GCU;
//     the device is chosen by the caller / by efshmemi_common_init).
//   * copy_on_stream / set_signal_on_stream are provided here: the efshmem
//     utils have no Python-side equivalents, topsStreamWriteValue64 is not a
//     public API, and efshmemx_signal_op_on_stream gives a stream-ordered
//     local signal write.

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>

#include <efshmem.h>
#include <efshmemx.h>
#include <tops_runtime.h>

#define EFSHMEM_CMP_GE_CONST 5
#define EFSHMEM_SIGNAL_SET_CONST 9

#define TOPS_CHECK(stmt)                                                       \
  do {                                                                         \
    topsError_t result = (stmt);                                               \
    if (result != topsSuccess) {                                               \
      fprintf(stderr, "[%s:%d] tops failed: %s\n", __FILE__, __LINE__,         \
              topsGetErrorString(result));                                     \
      return -1;                                                               \
    }                                                                          \
  } while (0)

extern "C" int ag_gemm_workspace_create(int elements_per_rank, int element_size,
                                        void **workspace, uint64_t **ready,
                                        int *mype, int *npes, int *mype_in_node,
                                        int *npes_in_node) {
  if (elements_per_rank <= 0 || element_size <= 0 || workspace == nullptr ||
      ready == nullptr) {
    return -1;
  }

  *mype = efshmem_my_pe();
  *npes = efshmem_n_pes();
  *mype_in_node = efshmem_team_my_pe(EFSHMEMX_TEAM_NODE);
  *npes_in_node = efshmem_team_n_pes(EFSHMEMX_TEAM_NODE);

  size_t workspace_bytes =
      static_cast<size_t>(*npes) * elements_per_rank * element_size;
  *workspace = efshmem_malloc(workspace_bytes);
  *ready = static_cast<uint64_t *>(
      efshmem_calloc(static_cast<size_t>(*npes), sizeof(uint64_t)));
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

extern "C" int ag_gemm_workspace_destroy(void *workspace, void *ready) {
  if (topsDeviceSynchronize() != topsSuccess) {
    return -1;
  }
  efshmem_barrier_all();
  efshmem_free(ready);
  efshmem_free(workspace);
  return 0;
}

extern "C" void *ag_gemm_peer_workspace_ptr(void *workspace, int peer) {
  return efshmem_ptr(workspace, peer);
}

extern "C" uint64_t *ag_gemm_peer_ready_ptr(uint64_t *ready, int peer) {
  return static_cast<uint64_t *>(efshmem_ptr(ready, peer));
}

extern "C" void ag_gemm_barrier_all_on_stream(topsStream_t stream) {
  efshmemx_barrier_all_on_stream(stream);
}

extern "C" void ag_gemm_signal_wait_until_on_stream(uint64_t *signal,
                                                    uint64_t value,
                                                    topsStream_t stream) {
  efshmemx_signal_wait_until_on_stream(signal, EFSHMEM_CMP_GE_CONST, value,
                                       stream);
}

// Stream-ordered device-to-device copy (the CUDA example used cudaMemcpyAsync).
extern "C" int ag_gemm_copy_on_stream(void *dst, const void *src, size_t bytes,
                                      topsStream_t stream) {
  return static_cast<int>(
      topsMemcpyAsync(dst, src, bytes, topsMemcpyDefault, stream));
}

// Stream-ordered local signal write. topsStreamWriteValue64 is not a public
// runtime API, so issue an RMA signal to this PE itself instead.
extern "C" int ag_gemm_set_signal_on_stream(uint64_t *signal, uint64_t value,
                                            topsStream_t stream) {
  efshmemx_signal_op_on_stream(signal, value, EFSHMEM_SIGNAL_SET_CONST,
                               efshmem_my_pe(), stream);
  return 0;
}
