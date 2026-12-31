// Copyright 2025-     FlagOS Contributors
// SPDX-License-Identifier: MIT
// SDK simulation for compiling the production launcher without a device.
// Copies and kernels remain queued until synchronization, including failed
// calls.
// Copy direction and OOM codes are simulation values for host tests.
#pragma once
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <string>
#include <vector>

typedef int evError_t;
typedef void *evModule_t;
typedef void *evFunc;
typedef void *evStream_t;
enum evPri_t { evPriNormal = 0 };
enum evMemcpyKind_t { evMemcpyHostToDevice, evMemcpyDeviceToHost };
enum evKernelFlag_t { evKernelFlagNone = 0, evKernelFlushCache = 3 };
#define INVALID_CLUSTER_NUM -1
#define INVALID_CORE_NUM -1
typedef struct {
  int cluster_num;
  int core_num;
  evStream_t stream;
  evKernelFlag_t flags;
  uint64_t affinitymap;
} evLaunchConfig_t;
static const int evSuccess = 0;
static const int evErrorDeviceOutOfMemory = 2;
static const uint64_t evAffinityMapDefault = 0;
static int test_device = 0, test_mode = 0, test_launch_device = -1;
static int test_allocations = 0, test_frees = 0, test_copies = 0;
static int test_loads = 0, test_unloads = 0, test_launches = 0;
static int test_clusters = 0, test_cores = 0, test_flags = -1;
static uint64_t test_affinity = 0;
static uintptr_t test_stream = 0;
static int test_stream_creates = 0, test_stream_destroys = 0,
           test_stream_syncs = 0;
static int test_device_syncs = 0;
static int test_unsafe_frees = 0, test_fail_count = 0;
static std::string test_failure;
static std::map<void *, size_t> test_live;
static std::map<evStream_t, std::vector<std::function<void()>>>
    test_stream_pending;
static std::vector<std::function<void()>> test_pending;
static std::vector<uint64_t> test_slots;

static bool test_fails(const char *operation) {
  if (test_failure != operation)
    return false;
  if (test_fail_count > 1) {
    --test_fail_count;
    return false;
  }
  if (test_fail_count == 1)
    test_failure.clear();
  return true;
}

static const char *evGetErrorName(evError_t) { return "injected SDK failure"; }
static evError_t evSetDevice(int device) {
  test_device = device;
  return test_fails("device");
}
static evError_t evGetDevice(int *device) {
  *device = test_device;
  return 0;
}
static evError_t evModuleLoadData(evModule_t *module, const void *, size_t) {
  ++test_loads;
  if (test_fails("load"))
    return evErrorDeviceOutOfMemory;
  *module = reinterpret_cast<void *>(1);
  return 0;
}
static evError_t evModuleGetFunction(evFunc *function, evModule_t,
                                     const char *) {
  *function = reinterpret_cast<void *>(1);
  return test_fails("entry");
}
static evError_t evModuleUnload(evModule_t) {
  if (test_fails("unload"))
    return 1;
  ++test_unloads;
  return 0;
}
static evError_t evMalloc(void **buffer, size_t size, uint64_t) {
  if (test_fails("allocate"))
    return evErrorDeviceOutOfMemory;
  *buffer = malloc(size);
  test_live[*buffer] = size;
  ++test_allocations;
  return 0;
}
static bool test_any_pending() {
  if (!test_pending.empty())
    return true;
  for (const auto &entry : test_stream_pending) {
    if (!entry.second.empty())
      return true;
  }
  return false;
}
static evError_t evFree(void *buffer) {
  if (test_any_pending()) {
    ++test_unsafe_frees;
    return 1;
  }
  if (test_fails("free"))
    return 1;
  if (test_live.erase(buffer) != 1)
    return 1;
  free(buffer);
  ++test_frees;
  return 0;
}
static evError_t evMemcpy(void *destination, const void *source, size_t size,
                          evMemcpyKind_t, uint64_t) {
  ++test_copies;
  test_pending.push_back([=]() { memcpy(destination, source, size); });
  return test_fails("copy");
}
static evError_t evConfigureCall(int clusters, int cores, evStream_t stream,
                                 uint64_t affinity, int flags) {
  test_clusters = clusters;
  test_cores = cores;
  test_stream = reinterpret_cast<uintptr_t>(stream);
  test_affinity = affinity;
  test_flags = flags;
  return test_fails("configure");
}
static std::function<void()> test_make_kernel_task(void **arguments) {
  test_slots.clear();
  for (size_t i = 0; arguments[i]; i += 2) {
    uint64_t slot = 0;
    memcpy(&slot, arguments[i], reinterpret_cast<size_t>(arguments[i + 1]));
    test_slots.push_back(slot);
  }
  auto slots = test_slots;
  int mode = test_mode;
  return [=]() {
    if (!mode)
      return;
    float *x = reinterpret_cast<float *>(slots[0]);
    float *out = reinterpret_cast<float *>(slots[1]);
    if (mode == 2) {
      out[0] = 100;
      out[1] = x[1] + 1;
      return;
    }
    int step = mode == 5 ? 2 : 1;
    int count = mode == 5 ? 3 : 4;
    for (int i = 0; i < count; ++i)
      if (mode != 3 || i % 2 == 0)
        out[i * step] = x[(mode == 6 ? -i : i) * step] + 100;
  };
}
static evError_t evLaunchKernel(evModule_t *, const char *, void **arguments) {
  ++test_launches;
  test_launch_device = test_device;
  test_pending.push_back(test_make_kernel_task(arguments));
  return test_fails("launch");
}
static evError_t evLaunchKernelExC(const evLaunchConfig_t *config, evModule_t *,
                                   const char *, void **arguments) {
  if (!config)
    return 1;
  test_clusters = config->cluster_num;
  test_cores = config->core_num;
  test_stream = reinterpret_cast<uintptr_t>(config->stream);
  test_affinity = config->affinitymap;
  test_flags = static_cast<int>(config->flags);
  if (test_fails("configure"))
    return 1;
  ++test_launches;
  test_launch_device = test_device;
  auto task = test_make_kernel_task(arguments);
  if (config->stream) {
    test_stream_pending[config->stream].push_back(std::move(task));
  } else {
    test_pending.push_back(std::move(task));
  }
  return test_fails("launch");
}
static evError_t evStreamCreate(evStream_t *pStream, uint64_t affinity,
                                evPri_t) {
  if (test_fails("stream_create"))
    return 1;
  ++test_stream_creates;
  *pStream = reinterpret_cast<evStream_t>(
      static_cast<uintptr_t>(0x1000 + test_stream_creates * 16 + affinity));
  test_stream_pending[*pStream];
  return 0;
}
static evError_t evStreamSynchronize(evStream_t stream) {
  ++test_stream_syncs;
  if (test_fails("stream_sync"))
    return 1;
  auto it = test_stream_pending.find(stream);
  if (it != test_stream_pending.end()) {
    auto pending = std::move(it->second);
    it->second.clear();
    for (auto &task : pending)
      task();
  }
  return 0;
}
static evError_t evStreamDestroy(evStream_t stream) {
  if (test_fails("stream_destroy"))
    return 1;
  auto it = test_stream_pending.find(stream);
  if (it != test_stream_pending.end()) {
    if (!it->second.empty()) {
      ++test_unsafe_frees;
      return 1;
    }
    test_stream_pending.erase(it);
  }
  ++test_stream_destroys;
  return 0;
}
static evError_t evDeviceSynchronize() {
  ++test_device_syncs;
  if (test_fails("sync"))
    return 1;
  auto pending = std::move(test_pending);
  test_pending.clear();
  for (auto &task : pending)
    task();
  for (auto &entry : test_stream_pending) {
    auto sp = std::move(entry.second);
    entry.second.clear();
    for (auto &task : sp)
      task();
  }
  return 0;
}

static PyObject *test_configure(PyObject *, PyObject *args) {
  const char *failure;
  if (!PyArg_ParseTuple(args, "isi", &test_mode, &failure, &test_fail_count))
    return NULL;
  test_failure = failure;
  Py_RETURN_NONE;
}
static PyObject *test_stats(PyObject *, PyObject *) {
  int total_pending = static_cast<int>(test_pending.size());
  for (const auto &entry : test_stream_pending)
    total_pending += static_cast<int>(entry.second.size());
  return Py_BuildValue(
      "{s:i,s:i,s:i,s:i,s:i,s:i,s:i,s:i,s:i,s:i,s:i,s:i,s:i,s:K,s:K,s:i,s:i,s:"
      "i,"
      "s:i}",
      "allocations", test_allocations, "frees", test_frees, "copies",
      test_copies, "live", (int)test_live.size(), "loads", test_loads,
      "unloads", test_unloads, "launches", test_launches, "pending",
      total_pending, "unsafe_frees", test_unsafe_frees, "clusters",
      test_clusters, "cores", test_cores, "flags", test_flags, "launch_device",
      test_launch_device, "affinity", (unsigned long long)test_affinity,
      "stream", (unsigned long long)test_stream, "stream_creates",
      test_stream_creates, "stream_destroys", test_stream_destroys,
      "stream_syncs", test_stream_syncs, "device_syncs", test_device_syncs);
}
static PyObject *test_arguments(PyObject *, PyObject *) {
  PyObject *result = PyList_New(test_slots.size());
  for (size_t i = 0; i < test_slots.size(); ++i)
    PyList_SET_ITEM(result, i, PyLong_FromUnsignedLongLong(test_slots[i]));
  return result;
}
static PyMethodDef test_methods[] = {
    {"test_configure", test_configure, METH_VARARGS, "Inject SDK behavior"},
    {"test_stats", test_stats, METH_NOARGS, "Inspect SDK resources"},
    {"test_arguments", test_arguments, METH_NOARGS, "Inspect copied SDK slots"},
    {NULL, NULL, 0, NULL}};
