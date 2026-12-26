// Copyright 2026 Enflame. All Rights Reserved.
// TLE-Raw TOPS Backend: efshmem simple shift -- host side.
//
// Host half of 04-efshmem-simple-shift.py: symmetric allocation + the
// before/after-launch bookkeeping. Compiled into a shared library by
// `load_host()` and driven from Python through ctypes.
//
// Mirrors tutorials/tle/raw/nvshmem/01-simple-shift/simple-shift-host.cu.

#include <stdio.h>
#include <stdlib.h>

#include <efshmem.h>
#include <efshmemx.h>
#include <tops_runtime.h>

#undef TOPS_CHECK
#define TOPS_CHECK(stmt)                                                       \
  do {                                                                         \
    topsError_t result = (stmt);                                               \
    if (topsSuccess != result) {                                               \
      fprintf(stderr, "[%s:%d] tops failed with %s \n", __FILE__, __LINE__,    \
              topsGetErrorString(result));                                     \
      exit(-1);                                                                \
    }                                                                          \
  } while (0)

extern "C" void simple_shift_before_launch(int *mype, int *npes, int **dst,
                                           int **data_h) {
  *mype = efshmem_my_pe();
  *npes = efshmem_n_pes();

  // Do NOT pick the device from the PE id here. The nvshmem CUDA example can do
  // cudaSetDevice(mype_in_node) because there one PE is one GPU, but efshmem
  // also packs several PEs onto a single GCU, where mype is not a device index
  // (topsSetDevice(1) on a one-GCU box fails with "device index is out of
  // range"). The device is selected by the caller: torch.gcu.set_device() in
  // Python, topsSetDevice() in the efshmem host shim, and
  // efshmemi_common_init() does its own mype_node/npes_per_gpu based selection.

  // Symmetric allocation: the destination has to live in efshmem memory for
  // efshmem_int_p to reach it from the peer.
  *dst = static_cast<int *>(efshmem_malloc(sizeof(int)));
  if (*dst == NULL) {
    fprintf(stderr, "efshmem_malloc failed\n");
    exit(-1);
  }
  *data_h = static_cast<int *>(malloc(sizeof(int)));
}

extern "C" void simple_shift_after_launch(topsStream_t stream, void *dst,
                                          void *data_h, int mype, int npes) {
  efshmemx_barrier_all_on_stream(stream);
  TOPS_CHECK(topsDeviceSynchronize());

  TOPS_CHECK(topsMemcpy(data_h, dst, sizeof(int), topsMemcpyDeviceToHost));

  printf("%d of %d: received message %d\n", mype, npes,
         *static_cast<int *>(data_h));

  efshmem_free(dst);
  free(data_h);
}
