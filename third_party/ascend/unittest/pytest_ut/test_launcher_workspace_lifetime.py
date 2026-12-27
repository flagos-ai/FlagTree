# Copyright 2025-     FlagOS Contributors
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
# THE SOFTWARE.

import importlib.util
from pathlib import Path
import shutil
import subprocess
import sys
from types import ModuleType, SimpleNamespace

import pytest


@pytest.fixture(autouse=True)
def assign_npu():
    # This suite compiles and executes the generated C++ launcher against a
    # faithful host mock runtime; it does not require an NPU.
    pass


def _stub_import(monkeypatch, name, **attributes):
    module = ModuleType(name)
    module.__dict__.update(attributes)
    monkeypatch.setitem(sys.modules, name, module)
    return module


@pytest.fixture
def ascend_driver(monkeypatch):
    backend_dir = Path(__file__).resolve().parents[2] / "backend"
    for name in ("triton", "triton.backends", "triton.backends.ascend", "triton.runtime", "triton.tools", "flagtree"):
        _stub_import(monkeypatch, name)

    _stub_import(monkeypatch, "pybind11")
    _stub_import(monkeypatch, "torch_npu")
    _stub_import(monkeypatch, "torch")
    _stub_import(monkeypatch, "triton.tools.get_ascend_devices", is_compile_on_910_95=False)
    _stub_import(monkeypatch, "triton.backends.driver", DriverBase=object)
    _stub_import(monkeypatch, "triton.backends.compiler", GPUTarget=object)
    _stub_import(monkeypatch, "triton.runtime.cache", get_cache_manager=lambda _k: None,
                 get_dump_manager=lambda _k: None)

    class _DummyDebugAbi:
        launch_declaration = ""
        struct_field = ""
        struct_value = ""
        extracted_declaration = ""
        call_argument = ""
        format_spec = ""
        arg_refs = ""

    class _DummyFlagPrism:

        @staticmethod
        def build_launcher_debug_abi(**_kwargs):
            return _DummyDebugAbi()

    _stub_import(monkeypatch, "flagtree._flagprism", build_launcher_debug_abi=_DummyFlagPrism.build_launcher_debug_abi)

    def _load(mod_name, path):
        spec = importlib.util.spec_from_file_location(mod_name, path)
        mod = importlib.util.module_from_spec(spec)
        monkeypatch.setitem(sys.modules, mod_name, mod)
        spec.loader.exec_module(mod)
        return mod

    _load("triton.backends.ascend.backend_register", backend_dir / "backend_register.py")
    monkeypatch.setenv("TRITON_BACKEND", "torch_npu")
    utils = _load("triton.backends.ascend.utils", backend_dir / "utils.py")
    monkeypatch.setattr(utils, "get_ascend_arch_from_env", lambda: "Ascend910_9362")
    monkeypatch.setattr(utils, "is_ffts_supported", lambda _arch: False)
    monkeypatch.setattr(utils, "force_disable_ffts", lambda: True)

    driver = _load("triton.backends.ascend.driver", backend_dir / "driver.py")

    class _FakeNPUUtils:

        def get_aivector_core_num(self):
            return 40

        def get_aicore_num(self):
            return 20

    monkeypatch.setattr(driver, "NPUUtils", _FakeNPUUtils)
    return driver, utils


MOCK_HEADERS = {
    "Python.h":
    r"""
#pragma once
#include <cstddef>
#include <cstdint>
#include <cstring>

struct PyObject { int dummy; };
using Py_ssize_t = ptrdiff_t;
using PyCFunction = PyObject *(*)(PyObject *, PyObject *);
struct PyMethodDef {
  const char *ml_name;
  PyCFunction ml_meth;
  int ml_flags;
  const char *ml_doc;
};
struct PyModuleDef_Base {};
#define PyModuleDef_HEAD_INIT {}
#define METH_VARARGS 1
#define PyMODINIT_FUNC extern "C" PyObject *
struct PyModuleDef {
  PyModuleDef_Base m_base;
  const char *m_name;
  const char *m_doc;
  Py_ssize_t m_size;
  PyMethodDef *m_methods;
};

static PyObject _g_py_none{0};
static PyObject _g_py_runtime_err{1};
static PyObject _g_py_type_err{2};
static PyObject _g_py_value_err{3};
static PyObject _g_py_overflow_err{4};
static PyObject *const Py_None = &_g_py_none;
static PyObject *const PyExc_RuntimeError = &_g_py_runtime_err;
static PyObject *const PyExc_TypeError = &_g_py_type_err;
static PyObject *const PyExc_ValueError = &_g_py_value_err;
static PyObject *const PyExc_OverflowError = &_g_py_overflow_err;

namespace mock_py {
inline thread_local PyObject *err_type = nullptr;
inline thread_local const char *err_msg = nullptr;
}  // namespace mock_py

inline void Py_Initialize() {}
inline void Py_Finalize() {}
inline void Py_INCREF(PyObject *) {}
inline void Py_DECREF(PyObject *) {}
inline int PyLong_Check(PyObject *) { return 0; }
inline unsigned long long PyLong_AsUnsignedLongLong(PyObject *) { return 0; }
inline long PyLong_AsLong(PyObject *) { return 0; }
inline PyObject *PyObject_GetAttrString(PyObject *, const char *) { return nullptr; }
inline PyObject *PyTuple_New(Py_ssize_t) { return &_g_py_none; }
inline PyObject *PyObject_Call(PyObject *, PyObject *, PyObject *) { return nullptr; }
inline PyObject *PyObject_CallObject(PyObject *, PyObject *) { return nullptr; }
inline PyObject *PyObject_CallMethod(PyObject *, const char *, const char *) { return nullptr; }
inline PyObject *PySequence_Fast(PyObject *, const char *) { return nullptr; }
inline Py_ssize_t PySequence_Fast_GET_SIZE(PyObject *) { return 0; }
inline PyObject **PySequence_Fast_ITEMS(PyObject *) { return nullptr; }
inline PyObject *Py_BuildValue(const char *, ...) { return nullptr; }
inline int PyArg_ParseTuple(PyObject *, const char *, ...) { return 0; }
inline PyObject *PyDict_GetItemString(PyObject *, const char *) { return nullptr; }
inline const char *PyUnicode_AsUTF8(PyObject *) { return ""; }
inline Py_ssize_t PyObject_Size(PyObject *) { return 0; }
inline PyObject *PySequence_GetItem(PyObject *, Py_ssize_t) { return nullptr; }
inline PyObject *PyModule_Create(PyModuleDef *) { return &_g_py_none; }
inline int PyModule_AddFunctions(PyObject *, PyMethodDef *) { return 0; }
inline void PyErr_SetString(PyObject *type, const char *msg) {
  mock_py::err_type = type;
  mock_py::err_msg = msg;
}
inline void PyErr_Format(PyObject *type, const char *fmt, ...) {
  mock_py::err_type = type;
  mock_py::err_msg = fmt;
}
inline PyObject *PyErr_Occurred() { return mock_py::err_type; }
inline void PyErr_Clear() {
  mock_py::err_type = nullptr;
  mock_py::err_msg = nullptr;
}
#define Py_RETURN_NONE return Py_None
""",
    "runtime/runtime/rt.h":
    r"""
#pragma once
#include <cstddef>
#include <cstdint>
using rtStream_t = void *;
using rtError_t = int;
constexpr rtError_t RT_ERROR_NONE = 0;
constexpr int RT_MEMCPY_HOST_TO_DEVICE = 1;
constexpr int RT_MEMORY_HBM = 2;
struct rtPointerAttributes_t { int memoryType; };
inline rtError_t rtPointerGetAttributes(rtPointerAttributes_t *attr, const void *) {
  if (attr) attr->memoryType = RT_MEMORY_HBM;
  return RT_ERROR_NONE;
}
rtError_t rtKernelLaunch(const void *func, uint32_t blockNum, void *args, uint32_t argsSize, void *smDesc, rtStream_t stream);
rtError_t rtStreamSynchronize(rtStream_t stream);
rtError_t rtMemcpy(void *dst, uint64_t dstMax, const void *src, uint64_t count, int kind);
""",
    "acl/acl.h":
    r"""
#pragma once
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <unistd.h>
#ifndef SYS_gettid
#define SYS_gettid 0
#endif
using aclrtStream = void *;
using aclError = int;
constexpr aclError ACL_SUCCESS = 0;
constexpr aclError ACL_ERROR_RT_MEMORY_ALLOCATION = 207001;
constexpr int ACL_MEM_LOCATION_TYPE_DEVICE = 1;
enum aclrtMemMallocPolicy { ACL_MEM_MALLOC_HUGE_FIRST = 0 };
struct aclrtPtrAttributes { struct { int type; } location; };
inline aclError aclrtPointerGetAttributes(const void *, aclrtPtrAttributes *attr) {
  if (attr) attr->location.type = ACL_MEM_LOCATION_TYPE_DEVICE;
  return ACL_SUCCESS;
}
extern "C" {
aclError aclrtMalloc(void **devPtr, size_t size, aclrtMemMallocPolicy policy);
aclError aclrtFree(void *devPtr);
}

constexpr uint16_t MSPROF_REPORT_NODE_LEVEL = 1;
constexpr uint32_t MSPROF_REPORT_NODE_LAUNCH_TYPE = 1;
constexpr uint32_t MSPROF_REPORT_NODE_BASIC_INFO_TYPE = 2;
constexpr uint32_t MSPROF_REPORT_NODE_CONTEXT_ID_INFO_TYPE = 3;
constexpr uint32_t MSPROF_REPORT_NODE_TENSOR_INFO_TYPE = 4;
constexpr uint32_t MSPROF_GE_TASK_TYPE_AIV = 1;
constexpr uint32_t MSPROF_GE_TASK_TYPE_AI_CORE = 0;
constexpr uint32_t MSPROF_GE_TASK_TYPE_MIX_AIV = 2;
constexpr uint32_t MSPROF_GE_TASK_TYPE_MIX_AIC = 3;
constexpr size_t MSPROF_ADDTIONAL_INFO_DATA_LENGTH = 232;
constexpr int MSPROF_GE_TENSOR_DATA_NUM = 5;
constexpr int MSPROF_GE_TENSOR_DATA_SHAPE_LEN = 8;
constexpr int MSPROF_GE_TENSOR_TYPE_INPUT = 0;
constexpr int MSPROF_GE_TENSOR_TYPE_OUTPUT = 1;
struct MsprofCommandHandle { uint32_t type; uint64_t profSwitch; };
struct MsprofApi {
  uint16_t level;
  uint16_t magicNumber;
  uint32_t type;
  uint32_t threadId;
  uint32_t reserve;
  uint64_t beginTime;
  uint64_t endTime;
  uint64_t itemId;
};
struct MsprofNodeBasicInfo {
  uint64_t opName;
  uint64_t opType;
  uint32_t taskType;
  uint32_t blockDim;
};
struct MsprofCompactInfo {
  uint16_t level;
  uint16_t magicNumber;
  uint32_t type;
  uint32_t threadId;
  uint64_t timeStamp;
  struct { MsprofNodeBasicInfo nodeBasicInfo; } data;
};
struct MsprofAdditionalInfo {
  uint16_t level;
  uint32_t type;
  uint32_t threadId;
  uint64_t timeStamp;
  uint8_t data[MSPROF_ADDTIONAL_INFO_DATA_LENGTH];
};
struct MsprofContextIdInfo {
  uint64_t opName;
  uint32_t ctxIdNum;
  uint32_t ctxIds[8];
};
struct MsprofTensorData {
  int tensorType;
  int format;
  int dataType;
  int64_t shape[MSPROF_GE_TENSOR_DATA_SHAPE_LEN];
};
struct MsprofTensorInfo {
  uint64_t opName;
  int tensorNum;
  MsprofTensorData tensorData[MSPROF_GE_TENSOR_DATA_NUM];
};
extern "C" {
inline int MsprofReportApi(unsigned int, const MsprofApi *) { return 0; }
inline unsigned long int MsprofSysCycleTime() { return 0; }
inline unsigned long int MsprofGetHashId(const char *, size_t) { return 0; }
inline int MsprofReportCompactInfo(unsigned int, void *, size_t) { return 0; }
inline int MsprofReportAdditionalInfo(unsigned int, void *, size_t) { return 0; }
inline int MsprofRegisterCallback(unsigned int, int (*)(unsigned int, void *, unsigned int)) { return 0; }
}
""",
    "ATen/ATen.h":
    r"""
#pragma once
#include <cstdint>
#include <memory>
#include <stdexcept>

namespace at {
enum class DeviceType { kPrivateUse1 };
enum class ScalarType { kByte };
constexpr DeviceType kPrivateUse1 = DeviceType::kPrivateUse1;
constexpr ScalarType kByte = ScalarType::kByte;

struct TensorOptions {
  TensorOptions device(DeviceType) const { return *this; }
  TensorOptions dtype(ScalarType) const { return *this; }
};

struct StorageView {
  void *ptr = nullptr;
  const void *data() const { return ptr; }
};

class Tensor {
 public:
  Tensor() = default;
  explicit Tensor(std::shared_ptr<void> owner) : owner_(std::move(owner)) {}
  void *data_ptr() const { return owner_.get(); }
  StorageView storage() const { return StorageView{owner_.get()}; }
  void reset() noexcept { owner_.reset(); }
  bool defined() const noexcept { return owner_ != nullptr; }

 private:
  std::shared_ptr<void> owner_;
};

Tensor empty(int64_t size, TensorOptions opts);
}  // namespace at
""",
    "torch_npu/csrc/core/npu/NPUCachingAllocator.h":
    r"""
#pragma once
#include <cstddef>
#include <acl/acl.h>

namespace c10_npu {
namespace NPUCachingAllocator {
struct Allocator {
  virtual ~Allocator() = default;
  virtual bool initialized() = 0;
};
Allocator *get();
void *raw_alloc_with_stream(size_t nbytes, aclrtStream stream);
void raw_delete(void *ptr);
}  // namespace NPUCachingAllocator
}  // namespace c10_npu
""",
    "torch_npu/csrc/core/npu/NPUWorkspaceAllocator.h":
    r"""
#pragma once
#include <ATen/ATen.h>
#include <acl/acl.h>
#include <torch_npu/csrc/core/npu/NPUCachingAllocator.h>
namespace at_npu {
namespace native {
inline at::Tensor allocate_workspace(uint64_t size, aclrtStream) {
  return at::empty(static_cast<int64_t>(size), at::TensorOptions().device(at::kPrivateUse1).dtype(at::kByte));
}
}  // namespace native
}  // namespace at_npu
""",
    "torch_npu/csrc/framework/OpCommand.h":
    r"""
#pragma once
#include <functional>
#include <string>
#include <runtime/runtime/rt.h>

namespace at_npu {
namespace native {
class OpCommand {
 public:
  OpCommand &Name(const char *name) {
    name_ = name ? name : "";
    return *this;
  }
  OpCommand &SetCustomHandler(std::function<rtError_t()> fn) {
    fn_ = std::move(fn);
    return *this;
  }
  void Run();

 private:
  std::string name_;
  std::function<rtError_t()> fn_;
};
}  // namespace native
}  // namespace at_npu
""",
}

MOCK_RUNTIME_HARNESS = r"""
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <functional>
#include <map>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

// Include generated launcher translation unit directly so _launch is in-TU.
#include "launcher_under_test.cxx"

namespace mock_rt {

enum class AllocKind { kCached, kRawAcl, kAtenEmpty };

struct AllocRecord {
  size_t size = 0;
  void *stream = nullptr;
  AllocKind kind = AllocKind::kCached;
  bool live = false;
  uint64_t alloc_seq = 0;
  uint64_t free_seq = 0;
  std::thread::id free_tid{};
};

struct LaunchRecord {
  void *workspace_ptr = nullptr;
  void *stream = nullptr;
  bool workspace_was_live = false;
  AllocKind kind = AllocKind::kCached;
  void *alloc_stream = nullptr;
  size_t alloc_size = 0;
  uint64_t launch_seq = 0;
};

struct State {
  std::mutex mu;
  std::condition_variable cv;
  bool caching_initialized = true;
  bool fail_alloc_oom = false;
  bool defer_op_command = false;
  bool use_bg_consumer = false;
  void *capturing_stream = nullptr;
  uint64_t seq = 0;
  uint64_t next_addr = 0x100000;
  std::thread::id consumer_tid{};
  bool consumer_tid_set = false;
  std::map<void *, AllocRecord> allocs;
  std::vector<LaunchRecord> launches;
  std::vector<std::pair<void *, uint64_t>> sync_events;
  std::vector<std::function<rtError_t()>> queued_handlers;
  std::deque<std::function<rtError_t()>> bg_queue;
  int bg_inflight = 0;
  int live_alloc_count = 0;
  int total_alloc_count = 0;
  int total_free_count = 0;
  int aten_empty_calls = 0;

  void reset() {
    std::lock_guard<std::mutex> lock(mu);
    caching_initialized = true;
    fail_alloc_oom = false;
    defer_op_command = false;
    use_bg_consumer = false;
    capturing_stream = nullptr;
    seq = 0;
    next_addr = 0x100000;
    allocs.clear();
    launches.clear();
    sync_events.clear();
    queued_handlers.clear();
    bg_queue.clear();
    bg_inflight = 0;
    live_alloc_count = 0;
    total_alloc_count = 0;
    total_free_count = 0;
    aten_empty_calls = 0;
  }
};

State g_state;

void assert_not_consumer_thread(const char *op_name) {
  std::lock_guard<std::mutex> lock(g_state.mu);
  if (g_state.consumer_tid_set && std::this_thread::get_id() == g_state.consumer_tid) {
    std::fprintf(stderr, "SELF_DEADLOCK_FORBIDDEN_ON_CONSUMER_THREAD: %s\n", op_name);
    std::abort();
  }
}

void *alloc_impl(size_t size, void *stream, AllocKind kind) {
  std::lock_guard<std::mutex> lock(g_state.mu);
  if (g_state.fail_alloc_oom) {
    throw std::runtime_error("simulated NPU OOM");
  }
  if (size == 0) {
    return nullptr;
  }
  void *p = reinterpret_cast<void *>(g_state.next_addr);
  g_state.next_addr += 0x10000;
  g_state.allocs[p] = AllocRecord{size, stream, kind, true, ++g_state.seq, 0, {}};
  g_state.live_alloc_count++;
  g_state.total_alloc_count++;
  return p;
}

void free_impl(void *p, AllocKind expected_kind) {
  if (!p) {
    return;
  }
  std::lock_guard<std::mutex> lock(g_state.mu);
  auto it = g_state.allocs.find(p);
  if (it == g_state.allocs.end() || !it->second.live || it->second.kind != expected_kind) {
    std::fprintf(stderr, "DOUBLE_OR_MISMATCHED_FREE %p\n", p);
    std::abort();
  }
  it->second.live = false;
  it->second.free_seq = ++g_state.seq;
  it->second.free_tid = std::this_thread::get_id();
  g_state.live_alloc_count--;
  g_state.total_free_count++;
}

}  // namespace mock_rt

extern "C" __attribute__((visibility("default"))) aclError aclmdlRICaptureGetInfo(
    aclrtStream stream, int *status, void **modelRI) {
  std::lock_guard<std::mutex> lock(mock_rt::g_state.mu);
  if (status) {
    *status = (stream != nullptr && stream == mock_rt::g_state.capturing_stream) ? 1 : 0;
  }
  if (modelRI) {
    *modelRI = nullptr;
  }
  return ACL_SUCCESS;
}

extern "C" aclError aclrtMalloc(void **devPtr, size_t size, aclrtMemMallocPolicy) {
  if (!devPtr) {
    return ACL_ERROR_RT_MEMORY_ALLOCATION;
  }
  try {
    *devPtr = mock_rt::alloc_impl(size, nullptr, mock_rt::AllocKind::kRawAcl);
    return (*devPtr != nullptr) ? ACL_SUCCESS : ACL_ERROR_RT_MEMORY_ALLOCATION;
  } catch (const std::exception &) {
    *devPtr = nullptr;
    return ACL_ERROR_RT_MEMORY_ALLOCATION;
  }
}

extern "C" aclError aclrtFree(void *devPtr) {
  mock_rt::free_impl(devPtr, mock_rt::AllocKind::kRawAcl);
  return ACL_SUCCESS;
}

namespace c10_npu {
namespace NPUCachingAllocator {
struct MockAllocator final : public Allocator {
  bool initialized() override {
    std::lock_guard<std::mutex> lock(mock_rt::g_state.mu);
    return mock_rt::g_state.caching_initialized;
  }
};
static MockAllocator g_alloc;
Allocator *get() { return &g_alloc; }
void *raw_alloc_with_stream(size_t nbytes, aclrtStream stream) {
  // Calling caching allocator from the TaskQueue consumer thread can trigger
  // GC/OOM -> npuSynchronizeDevice -> MakeSureQueueEmpty self-deadlock!
  mock_rt::assert_not_consumer_thread("NPUCachingAllocator::raw_alloc_with_stream");
  return mock_rt::alloc_impl(nbytes, stream, mock_rt::AllocKind::kCached);
}
void raw_delete(void *ptr) { mock_rt::free_impl(ptr, mock_rt::AllocKind::kCached); }
}  // namespace NPUCachingAllocator
}  // namespace c10_npu

namespace at {
Tensor empty(int64_t size, TensorOptions) {
  mock_rt::assert_not_consumer_thread("at::empty");
  {
    std::lock_guard<std::mutex> lock(mock_rt::g_state.mu);
    mock_rt::g_state.aten_empty_calls++;
  }
  void *p = mock_rt::alloc_impl(static_cast<size_t>(size), nullptr, mock_rt::AllocKind::kAtenEmpty);
  if (!p) {
    return Tensor();
  }
  std::shared_ptr<void> owner(p, [](void *ptr) {
    // Models torch_npu's uncached_delete -> npuSynchronizeDevice -> MakeSureQueueEmpty!
    mock_rt::assert_not_consumer_thread("at::empty uncached_delete (MakeSureQueueEmpty)");
    mock_rt::free_impl(ptr, mock_rt::AllocKind::kAtenEmpty);
  });
  return Tensor(std::move(owner));
}
}  // namespace at

#if ENABLE_TASKQUEUE
namespace at_npu {
namespace native {
void OpCommand::Run() {
  std::function<rtError_t()> fn = std::move(fn_);
  {
    std::lock_guard<std::mutex> lock(mock_rt::g_state.mu);
    if (mock_rt::g_state.use_bg_consumer) {
      mock_rt::g_state.bg_queue.push_back(std::move(fn));
      mock_rt::g_state.bg_inflight++;
      mock_rt::g_state.cv.notify_one();
      return;
    }
    if (mock_rt::g_state.defer_op_command) {
      mock_rt::g_state.queued_handlers.push_back(std::move(fn));
      return;
    }
  }
  fn();
}
}  // namespace native
}  // namespace at_npu
#endif

rtError_t rtKernelLaunch(const void *, uint32_t, void *args, uint32_t, void *, rtStream_t stream) {
  void **slots = static_cast<void **>(args);
  void *ws = slots[1];
  std::lock_guard<std::mutex> lock(mock_rt::g_state.mu);
  mock_rt::LaunchRecord rec;
  rec.workspace_ptr = ws;
  rec.stream = stream;
  rec.launch_seq = ++mock_rt::g_state.seq;
  auto it = mock_rt::g_state.allocs.find(ws);
  if (it != mock_rt::g_state.allocs.end()) {
    rec.workspace_was_live = it->second.live;
    rec.kind = it->second.kind;
    rec.alloc_stream = it->second.stream;
    rec.alloc_size = it->second.size;
  }
  mock_rt::g_state.launches.push_back(rec);
  return RT_ERROR_NONE;
}

rtError_t rtStreamSynchronize(rtStream_t stream) {
  std::lock_guard<std::mutex> lock(mock_rt::g_state.mu);
  if (stream != nullptr && stream == mock_rt::g_state.capturing_stream) {
    std::fprintf(stderr, "ILLEGAL_STREAM_SYNC_DURING_NPUGRAPH_CAPTURE\n");
    std::abort();
  }
  mock_rt::g_state.sync_events.push_back({stream, ++mock_rt::g_state.seq});
  return RT_ERROR_NONE;
}

rtError_t rtMemcpy(void *, uint64_t, const void *, uint64_t, int) { return RT_ERROR_NONE; }

static void require(bool cond, const char *msg) {
  if (!cond) {
    std::fprintf(stderr, "ASSERTION_FAILED: %s\n", msg);
    std::exit(1);
  }
}

int main() {
  Py_Initialize();
  std::vector<std::vector<int64_t>> shapes;
  std::vector<int> kinds;
  void *stream_non_current = reinterpret_cast<void *>(0xCAFEBABE);
  void *dummy_func = reinterpret_cast<void *>(0x1234);
  void *dummy_arg = reinterpret_cast<void *>(0x5678);

#if ENABLE_TASKQUEUE
  // Start a REAL background TaskQueue consumer thread to prove zero self-deadlock
  // (MakeSureQueueEmpty / caching-allocator GC never invoked on consumer thread).
  std::atomic<bool> stop_bg{false};
  std::thread bg_worker([&]() {
    {
      std::lock_guard<std::mutex> lock(mock_rt::g_state.mu);
      mock_rt::g_state.consumer_tid = std::this_thread::get_id();
      mock_rt::g_state.consumer_tid_set = true;
    }
    while (true) {
      std::function<rtError_t()> task;
      {
        std::unique_lock<std::mutex> lock(mock_rt::g_state.mu);
        mock_rt::g_state.cv.wait(lock, [&]() { return stop_bg.load() || !mock_rt::g_state.bg_queue.empty(); });
        if (stop_bg.load() && mock_rt::g_state.bg_queue.empty()) {
          break;
        }
        task = std::move(mock_rt::g_state.bg_queue.front());
        mock_rt::g_state.bg_queue.pop_front();
      }
      task();
      {
        std::lock_guard<std::mutex> lock(mock_rt::g_state.mu);
        mock_rt::g_state.bg_inflight--;
        mock_rt::g_state.cv.notify_all();
      }
    }
  });
  auto drain_bg = [&]() {
    std::unique_lock<std::mutex> lock(mock_rt::g_state.mu);
    mock_rt::g_state.cv.wait(lock, [&]() { return mock_rt::g_state.bg_inflight == 0; });
  };

  // 1. Uncached mode (PYTORCH_NO_NPU_MEMORY_CACHING=1) on REAL background consumer thread:
  //    Must use raw aclrtMalloc(+32) -> rtKernelLaunch -> rtStreamSynchronize(stream) -> aclrtFree,
  //    and NEVER invoke at::empty / uncached_delete (which would deadlock MakeSureQueueEmpty).
  setenv("PYTORCH_NO_NPU_MEMORY_CACHING", "1", 1);
  mock_rt::g_state.reset();
  mock_rt::g_state.use_bg_consumer = true;
  _launch("test_kernel", dummy_func, stream_non_current, 5, 1, 1, shapes, kinds, dummy_arg);
  require(!PyErr_Occurred(), "uncached async launch must not set PyErr");
  drain_bg();
  require(mock_rt::g_state.aten_empty_calls == 0, "uncached mode must not call at::empty");
  require(mock_rt::g_state.launches.size() == 1, "one uncached kernel launch expected");
  require(mock_rt::g_state.launches[0].workspace_was_live, "uncached workspace must be LIVE during rtKernelLaunch");
  require(mock_rt::g_state.launches[0].kind == mock_rt::AllocKind::kRawAcl, "uncached mode must use raw aclrtMalloc");
  require(mock_rt::g_state.launches[0].alloc_size == 81920ULL * 5ULL + 32ULL,
          "raw ACL allocation must include 32-byte MTE tail padding");
  require(mock_rt::g_state.sync_events.size() == 1 && mock_rt::g_state.sync_events[0].first == stream_non_current,
          "uncached release must synchronize the exact launch stream via pure CANN rtStreamSynchronize");
  {
    void *ws = mock_rt::g_state.launches[0].workspace_ptr;
    auto rec = mock_rt::g_state.allocs[ws];
    uint64_t launch_seq = mock_rt::g_state.launches[0].launch_seq;
    uint64_t sync_seq = mock_rt::g_state.sync_events[0].second;
    require(launch_seq < sync_seq && sync_seq < rec.free_seq,
            "strict ordering required: rtKernelLaunch < rtStreamSynchronize < aclrtFree");
  }
  require(mock_rt::g_state.live_alloc_count == 0, "uncached workspace must be freed after stream sync");

  // 2. Cached mode + deferred queue + non-current stream + retained handler + consumer-thread retry
  setenv("PYTORCH_NO_NPU_MEMORY_CACHING", "0", 1);
  mock_rt::g_state.reset();
  mock_rt::g_state.defer_op_command = true;
  _launch("test_kernel", dummy_func, stream_non_current, 5, 1, 1, shapes, kinds, dummy_arg);
  require(!PyErr_Occurred(), "cached enqueue must not set PyErr");
  require(mock_rt::g_state.live_alloc_count == 1, "workspace must stay LIVE while queued in TaskQueue");
  auto handler = std::move(mock_rt::g_state.queued_handlers[0]);
  mock_rt::g_state.queued_handlers.clear();
  // Run first invocation AND retry invocation on the real background consumer thread!
  mock_rt::g_state.use_bg_consumer = true;
  {
    std::lock_guard<std::mutex> lock(mock_rt::g_state.mu);
    mock_rt::g_state.bg_queue.push_back(handler);
    mock_rt::g_state.bg_inflight++;
    mock_rt::g_state.cv.notify_one();
  }
  drain_bg();
  require(mock_rt::g_state.launches.size() == 1, "first queued launch must execute");
  require(mock_rt::g_state.launches[0].workspace_was_live, "cached workspace must be LIVE during rtKernelLaunch");
  require(mock_rt::g_state.launches[0].kind == mock_rt::AllocKind::kCached,
          "cached mode must use raw_alloc_with_stream");
  require(mock_rt::g_state.launches[0].alloc_stream == stream_non_current,
          "cached workspace must bind to explicit non-current launch stream");
  require(mock_rt::g_state.sync_events.empty(), "cached async launch must not call rtStreamSynchronize");
  require(mock_rt::g_state.live_alloc_count == 0,
          "workspace must be released immediately even while handler copy stays retained");

  // Retry retained handler on consumer thread: must allocate via raw ACL (no caching allocator GC deadlock!)
  {
    std::lock_guard<std::mutex> lock(mock_rt::g_state.mu);
    mock_rt::g_state.bg_queue.push_back(handler);
    mock_rt::g_state.bg_inflight++;
    mock_rt::g_state.cv.notify_one();
  }
  drain_bg();
  require(mock_rt::g_state.launches.size() == 2, "retried launch must execute");
  require(mock_rt::g_state.launches[1].workspace_was_live, "retried launch must get LIVE workspace");
  require(mock_rt::g_state.launches[1].kind == mock_rt::AllocKind::kRawAcl,
          "consumer-thread retry must use raw ACL to avoid MakeSureQueueEmpty deadlock");
  require(mock_rt::g_state.launches[1].workspace_ptr != mock_rt::g_state.launches[0].workspace_ptr,
          "retried launch must not reuse freed pointer");
  require(mock_rt::g_state.live_alloc_count == 0, "retried workspace must release cleanly");

  // 3. NPUGraph capture + PYTORCH_NO_NPU_MEMORY_CACHING=1:
  //    During capture, OpCommand::Run() executes inline on the submitting host thread
  //    (use_bg_consumer=false); workspace must route to raw_alloc_with_stream (PrivatePool),
  //    NEVER call rtStreamSynchronize or aclrtMalloc, and release on the host thread.
  setenv("PYTORCH_NO_NPU_MEMORY_CACHING", "1", 1);
  mock_rt::g_state.reset();
  mock_rt::g_state.capturing_stream = stream_non_current;
  const auto host_tid = std::this_thread::get_id();
  _launch("test_kernel", dummy_func, stream_non_current, 5, 1, 1, shapes, kinds, dummy_arg);
  require(!PyErr_Occurred(), "NPUGraph capture launch must not set PyErr");
  require(mock_rt::g_state.launches.size() == 1, "captured launch must execute");
  require(mock_rt::g_state.launches[0].workspace_was_live, "captured workspace must be LIVE during rtKernelLaunch");
  require(mock_rt::g_state.launches[0].kind == mock_rt::AllocKind::kCached,
          "NPUGraph capture must route to NPUCachingAllocator PrivatePool even when NO_CACHING=1");
  require(mock_rt::g_state.sync_events.empty(), "NPUGraph capture must never call rtStreamSynchronize");
  require(mock_rt::g_state.allocs[mock_rt::g_state.launches[0].workspace_ptr].free_tid == host_tid,
          "captured workspace must release on submitting host thread");
  require(mock_rt::g_state.live_alloc_count == 0, "captured workspace handle must release after capture call");

  // 4. Uninitialized caching allocator fallback -> raw ACL (zero at::empty)
  setenv("PYTORCH_NO_NPU_MEMORY_CACHING", "0", 1);
  mock_rt::g_state.reset();
  mock_rt::g_state.caching_initialized = false;
  mock_rt::g_state.use_bg_consumer = true;
  _launch("test_kernel", dummy_func, stream_non_current, 5, 1, 1, shapes, kinds, dummy_arg);
  drain_bg();
  require(mock_rt::g_state.launches.size() == 1 && mock_rt::g_state.launches[0].workspace_was_live,
          "uninitialized fallback must keep workspace LIVE");
  require(mock_rt::g_state.launches[0].kind == mock_rt::AllocKind::kRawAcl, "fallback must use raw ACL");
  require(mock_rt::g_state.live_alloc_count == 0, "fallback must free cleanly");

  // 4b. Default stream (stream == nullptr) on raw ACL path:
  //     Must still synchronize the default stream via rtStreamSynchronize(nullptr) before aclrtFree.
  setenv("PYTORCH_NO_NPU_MEMORY_CACHING", "0", 1);
  mock_rt::g_state.reset();
  mock_rt::g_state.use_bg_consumer = true;
  _launch("test_kernel", dummy_func, nullptr, 5, 1, 1, shapes, kinds, dummy_arg);
  drain_bg();
  require(mock_rt::g_state.launches.size() == 1 && mock_rt::g_state.launches[0].workspace_was_live,
          "default-stream (nullptr) workspace must be LIVE during rtKernelLaunch");
  require(mock_rt::g_state.launches[0].kind == mock_rt::AllocKind::kRawAcl,
          "default-stream (nullptr) falls back to raw ACL");
  require(mock_rt::g_state.sync_events.size() == 1 && mock_rt::g_state.sync_events[0].first == nullptr,
          "default-stream (nullptr) release must synchronize default stream before aclrtFree");
  {
    void *ws = mock_rt::g_state.launches[0].workspace_ptr;
    auto rec = mock_rt::g_state.allocs[ws];
    uint64_t launch_seq = mock_rt::g_state.launches[0].launch_seq;
    uint64_t sync_seq = mock_rt::g_state.sync_events[0].second;
    require(launch_seq < sync_seq && sync_seq < rec.free_seq,
            "default-stream ordering required: rtKernelLaunch < rtStreamSynchronize(nullptr) < aclrtFree");
  }
  require(mock_rt::g_state.live_alloc_count == 0, "default-stream workspace must free cleanly");

  // 5. Concurrent host callers (8 threads x 40 launches on background consumer thread)
  setenv("PYTORCH_NO_NPU_MEMORY_CACHING", "0", 1);
  mock_rt::g_state.reset();
  mock_rt::g_state.use_bg_consumer = true;
  std::vector<std::thread> threads;
  for (int t = 0; t < 8; ++t) {
    threads.emplace_back([&, t]() {
      void *t_stream = reinterpret_cast<void *>(0x2000 + t * 16);
      for (int i = 0; i < 40; ++i) {
        _launch("test_kernel", dummy_func, t_stream, 2, 1, 1, shapes, kinds, dummy_arg);
      }
    });
  }
  for (auto &th : threads) th.join();
  drain_bg();
  require(mock_rt::g_state.launches.size() == 320, "all 320 concurrent launches expected");
  for (const auto &rec : mock_rt::g_state.launches) {
    require(rec.workspace_was_live, "every concurrent launch must observe LIVE workspace");
    require(rec.alloc_stream == rec.stream, "every concurrent workspace must match its thread stream");
  }
  require(mock_rt::g_state.live_alloc_count == 0, "no leaked workspaces after concurrent stress");

  // 6. Zero grid, negative grid, uint64_t overflow, and OOM exception safety
  mock_rt::g_state.reset();
  _launch("test_kernel", dummy_func, stream_non_current, 0, 1, 1, shapes, kinds, dummy_arg);
  require(!PyErr_Occurred() && mock_rt::g_state.total_alloc_count == 0 && mock_rt::g_state.launches.empty(),
          "zero-size grid must be a clean no-op");

  _launch("test_kernel", dummy_func, stream_non_current, -1, 1, 1, shapes, kinds, dummy_arg);
  require(PyErr_Occurred() == PyExc_ValueError, "negative grid must raise ValueError");
  PyErr_Clear();

  _launch("test_kernel", dummy_func, stream_non_current, 65536, 65536, 1, shapes, kinds, dummy_arg);
  require(PyErr_Occurred() == PyExc_OverflowError, "grid exceeding uint32_t must raise OverflowError");
  PyErr_Clear();

  _launch("test_kernel", dummy_func, stream_non_current, 0x7fffffff, 0x7fffffff, 100, shapes, kinds, dummy_arg);
  require(PyErr_Occurred() == PyExc_OverflowError, "overflowing workspace size must raise OverflowError");
  PyErr_Clear();

  mock_rt::g_state.fail_alloc_oom = true;
  _launch("test_kernel", dummy_func, stream_non_current, 5, 1, 1, shapes, kinds, dummy_arg);
  require(PyErr_Occurred() == PyExc_RuntimeError, "OOM must set Python RuntimeError");
  PyErr_Clear();
  require(mock_rt::g_state.launches.empty(), "OOM must abort before kernel launch");

  stop_bg.store(true);
  mock_rt::g_state.cv.notify_all();
  bg_worker.join();
#else
  // Direct launch (TRITON_ENABLE_TASKQUEUE=0):
  // 1. Cached & Uncached non-capture: workspace must stay LIVE through BOTH
  //    rtKernelLaunch AND rtStreamSynchronize, with ZERO double-sync on uncached.
  for (const char *uncached : {"0", "1"}) {
    setenv("PYTORCH_NO_NPU_MEMORY_CACHING", uncached, 1);
    mock_rt::g_state.reset();
    _launch("test_kernel", dummy_func, stream_non_current, 5, 1, 1, shapes, kinds, dummy_arg);
    require(!PyErr_Occurred(), "direct launch must not raise");
    require(mock_rt::g_state.launches.size() == 1, "direct launch must invoke rtKernelLaunch");
    require(mock_rt::g_state.launches[0].workspace_was_live, "direct workspace must be LIVE during launch");
    require(mock_rt::g_state.sync_events.size() == 1,
            "direct launch must sync stream exactly once (no double sync)");
    void *ws = mock_rt::g_state.launches[0].workspace_ptr;
    auto rec = mock_rt::g_state.allocs[ws];
    uint64_t launch_seq = mock_rt::g_state.launches[0].launch_seq;
    uint64_t sync_seq = mock_rt::g_state.sync_events[0].second;
    require(launch_seq < sync_seq && sync_seq < rec.free_seq,
            "direct launch must keep workspace LIVE across rtStreamSynchronize");
    require(mock_rt::g_state.live_alloc_count == 0, "direct workspace must free after sync");
    if (std::string(uncached) == "0") {
      require(rec.kind == mock_rt::AllocKind::kCached && rec.stream == stream_non_current,
              "cached direct launch uses raw_alloc_with_stream on explicit stream");
    } else {
      require(rec.kind == mock_rt::AllocKind::kRawAcl, "uncached direct launch uses raw aclrtMalloc");
    }
  }

  // 2. Direct launch during NPUGraph capture (even with NO_CACHING=1):
  //    Must NOT call rtStreamSynchronize and must route to NPUCachingAllocator PrivatePool.
  setenv("PYTORCH_NO_NPU_MEMORY_CACHING", "1", 1);
  mock_rt::g_state.reset();
  mock_rt::g_state.capturing_stream = stream_non_current;
  _launch("test_kernel", dummy_func, stream_non_current, 5, 1, 1, shapes, kinds, dummy_arg);
  require(!PyErr_Occurred(), "direct NPUGraph capture must not raise");
  require(mock_rt::g_state.launches.size() == 1 && mock_rt::g_state.launches[0].workspace_was_live,
          "direct NPUGraph capture workspace must be LIVE");
  require(mock_rt::g_state.launches[0].kind == mock_rt::AllocKind::kCached,
          "direct NPUGraph capture must route to NPUCachingAllocator PrivatePool");
  require(mock_rt::g_state.sync_events.empty(), "direct NPUGraph capture must skip rtStreamSynchronize");
  require(mock_rt::g_state.live_alloc_count == 0, "direct NPUGraph capture workspace must release cleanly");
#endif

  Py_Finalize();
  std::puts("WORKSPACE_LIFETIME_HOST_PASS");
  return 0;
}
"""


def _compile_and_run_launcher_test(driver, tmp_path, enable_taskqueue, monkeypatch):
    cxx = shutil.which("c++") or shutil.which("g++") or shutil.which("clang++")
    if cxx is None:
        pytest.skip("a C++17 compiler is required for the launcher workspace lifetime test")

    monkeypatch.setenv("TRITON_ENABLE_TASKQUEUE", "1" if enable_taskqueue else "0")
    header_src = driver.generate_npu_header_src()
    metadata = SimpleNamespace(
        workspace_size=81920,
        lock_init_value=0,
        lock_num=-1,
        bs_task_type=0,
        mix_mode="aiv",
        compile_on_910_95=False,
        parallel_mode="",
        force_simt_only=False,
        shared_mem_dynamic_size=0,
        enable_auto_blockify=False,
    )
    launcher_src = driver.make_launcher(constants={}, signature={0: "*fp16"}, metadata=metadata)

    # Confirm no bare temporary at::empty(...).storage().data() remains.
    assert "at::empty(totalWorkSpaceSize" not in launcher_src

    inc_dir = tmp_path / "include"
    for rel_path, content in MOCK_HEADERS.items():
        target = inc_dir / rel_path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")

    (tmp_path / "precompiled.h").write_text(header_src, encoding="utf-8")
    (tmp_path / "launcher_under_test.cxx").write_text(launcher_src, encoding="utf-8")
    harness_cpp = tmp_path / "harness.cpp"
    harness_cpp.write_text(MOCK_RUNTIME_HARNESS, encoding="utf-8")
    binary = tmp_path / f"test_ws_tq{int(enable_taskqueue)}"

    cmd = [
        cxx,
        "-std=c++17",
        "-O1",
        "-Wall",
        "-Wextra",
        "-Wno-unused-parameter",
        "-Wno-unused-function",
        "-Wno-unused-variable",
        f"-DENABLE_TASKQUEUE={int(enable_taskqueue)}",
        f"-I{tmp_path}",
        f"-I{inc_dir}",
        str(harness_cpp),
        "-o",
        str(binary),
        "-pthread",
    ]
    if sys.platform.startswith("linux"):
        cmd += ["-rdynamic", "-ldl"]

    build = subprocess.run(cmd, capture_output=True, text=True)
    assert build.returncode == 0, f"C++ compile failed:\nSTDOUT:\n{build.stdout}\nSTDERR:\n{build.stderr}"

    run = subprocess.run([str(binary)], capture_output=True, text=True, timeout=30)
    assert run.returncode == 0, f"Runtime check failed:\nSTDOUT:\n{run.stdout}\nSTDERR:\n{run.stderr}"
    assert "WORKSPACE_LIFETIME_HOST_PASS" in run.stdout


@pytest.mark.parametrize("enable_taskqueue", [False, True])
def test_torch_npu_workspace_ownership_survives_launch_and_async_queue(ascend_driver, tmp_path, monkeypatch,
                                                                       enable_taskqueue):
    driver, _utils = ascend_driver
    _compile_and_run_launcher_test(driver, tmp_path, enable_taskqueue, monkeypatch)


def test_zero_workspace_kernel_emits_no_workspace_allocation(ascend_driver, monkeypatch):
    driver, _utils = ascend_driver
    monkeypatch.setenv("TRITON_ENABLE_TASKQUEUE", "1")
    metadata = SimpleNamespace(
        workspace_size=-1,
        lock_init_value=0,
        lock_num=-1,
        bs_task_type=0,
        mix_mode="aiv",
        compile_on_910_95=False,
        parallel_mode="",
        force_simt_only=False,
        shared_mem_dynamic_size=0,
        enable_auto_blockify=False,
    )
    launcher_src = driver.make_launcher(constants={}, signature={0: "*fp16"}, metadata=metadata)
    assert "workspace_owner" not in launcher_src
    assert "workspace_exec" not in launcher_src
    assert "WorkspaceAllocation::allocate" not in launcher_src


def test_torch_npu_header_file_gates_op_command_include(ascend_driver):
    _driver, utils = ascend_driver
    direct_headers = utils.get_backend_func("header_file", False)
    async_headers = utils.get_backend_func("header_file", True)
    assert "NPUCachingAllocator.h" in direct_headers
    assert "OpCommand.h" not in direct_headers
    assert "OpCommand.h" in async_headers


def test_torch_npu_sync_block_lock_survives_async_uncached_queue(ascend_driver, tmp_path, monkeypatch):
    cxx = shutil.which("c++") or shutil.which("g++") or shutil.which("clang++")
    if cxx is None:
        pytest.skip("a C++17 compiler is required for the syncBlockLock lifetime test")

    driver, _utils = ascend_driver
    monkeypatch.setenv("TRITON_ENABLE_TASKQUEUE", "1")
    header_src = driver.generate_npu_header_src()
    metadata = SimpleNamespace(
        workspace_size=-1,
        lock_init_value=7,
        lock_num=4,
        bs_task_type=0,
        mix_mode="aiv",
        compile_on_910_95=False,
        parallel_mode="",
        force_simt_only=False,
        shared_mem_dynamic_size=0,
        enable_auto_blockify=False,
    )
    launcher_src = driver.make_launcher(constants={}, signature={0: "*fp16"}, metadata=metadata)
    assert "allocate_workspace" not in launcher_src
    assert "sync_lock_owner" in launcher_src
    assert "sync_lock_exec" in launcher_src

    inc_dir = tmp_path / "include"
    for rel_path, content in MOCK_HEADERS.items():
        target = inc_dir / rel_path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")

    (tmp_path / "precompiled.h").write_text(header_src, encoding="utf-8")
    (tmp_path / "launcher_under_test.cxx").write_text(launcher_src, encoding="utf-8")
    lock_harness = r"""
#include <atomic>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <functional>
#include <map>
#include <mutex>
#include <thread>
#include <vector>
#include "launcher_under_test.cxx"

namespace {
struct Rec { size_t size = 0; bool live = false; uint64_t alloc_seq = 0; uint64_t free_seq = 0; };
std::mutex g_mu;
std::condition_variable g_cv;
std::deque<std::function<rtError_t()>> g_q;
std::map<void *, Rec> g_allocs;
std::thread::id g_consumer_tid{};
bool g_consumer_set = false;
int g_inflight = 0;
uint64_t g_seq = 0, g_addr = 0x200000, g_memcpy_seq = 0, g_launch_seq = 0, g_sync_seq = 0;
void *g_launched_lock = nullptr;
bool g_memcpy_live = false, g_launch_live = false;
}  // namespace

extern "C" aclError aclrtMalloc(void **devPtr, size_t size, aclrtMemMallocPolicy) {
  std::lock_guard<std::mutex> lk(g_mu);
  void *p = reinterpret_cast<void *>(g_addr);
  g_addr += 0x10000;
  g_allocs[p] = Rec{size, true, ++g_seq, 0};
  *devPtr = p;
  return ACL_SUCCESS;
}
extern "C" aclError aclrtFree(void *devPtr) {
  std::lock_guard<std::mutex> lk(g_mu);
  g_allocs[devPtr].live = false;
  g_allocs[devPtr].free_seq = ++g_seq;
  return ACL_SUCCESS;
}
namespace c10_npu { namespace NPUCachingAllocator {
struct M final : Allocator { bool initialized() override { return true; } };
static M g_m;
Allocator *get() { return &g_m; }
void *raw_alloc_with_stream(size_t, aclrtStream) { std::abort(); }
void raw_delete(void *) { std::abort(); }
}}
namespace at { Tensor empty(int64_t, TensorOptions) { std::abort(); } }
namespace at_npu { namespace native {
void OpCommand::Run() {
  std::lock_guard<std::mutex> lk(g_mu);
  g_q.push_back(std::move(fn_));
  g_inflight++;
  g_cv.notify_one();
}
}}
rtError_t rtMemcpy(void *dst, uint64_t, const void *, uint64_t, int) {
  std::lock_guard<std::mutex> lk(g_mu);
  g_memcpy_seq = ++g_seq;
  g_memcpy_live = g_allocs[dst].live;
  return RT_ERROR_NONE;
}
rtError_t rtKernelLaunch(const void *, uint32_t, void *args, uint32_t, void *, rtStream_t) {
  void **slots = static_cast<void **>(args);
  std::lock_guard<std::mutex> lk(g_mu);
  g_launched_lock = slots[0];
  g_launch_seq = ++g_seq;
  g_launch_live = g_allocs[g_launched_lock].live;
  return RT_ERROR_NONE;
}
rtError_t rtStreamSynchronize(rtStream_t) {
  std::lock_guard<std::mutex> lk(g_mu);
  g_sync_seq = ++g_seq;
  return RT_ERROR_NONE;
}

int main() {
  setenv("PYTORCH_NO_NPU_MEMORY_CACHING", "1", 1);
  std::atomic<bool> stop{false};
  std::thread worker([&]() {
    { std::lock_guard<std::mutex> lk(g_mu); g_consumer_tid = std::this_thread::get_id(); g_consumer_set = true; }
    while (true) {
      std::function<rtError_t()> fn;
      {
        std::unique_lock<std::mutex> lk(g_mu);
        g_cv.wait(lk, [&]() { return stop.load() || !g_q.empty(); });
        if (stop.load() && g_q.empty()) break;
        fn = std::move(g_q.front());
        g_q.pop_front();
      }
      fn();
      { std::lock_guard<std::mutex> lk(g_mu); g_inflight--; g_cv.notify_all(); }
    }
  });
  std::vector<std::vector<int64_t>> shapes;
  std::vector<int> kinds;
  _launch("lock_kernel", reinterpret_cast<void *>(0x1234), reinterpret_cast<void *>(0xCAFE), 2, 1, 1, shapes, kinds,
          reinterpret_cast<void *>(0x5678));
  {
    std::unique_lock<std::mutex> lk(g_mu);
    g_cv.wait(lk, [&]() { return g_inflight == 0; });
  }
  stop.store(true);
  g_cv.notify_all();
  worker.join();
  auto rec = g_allocs[g_launched_lock];
  if (!g_memcpy_live || !g_launch_live || !(g_memcpy_seq < g_launch_seq && g_launch_seq < g_sync_seq && g_sync_seq < rec.free_seq)) {
    std::fprintf(stderr, "SYNC_BLOCK_LOCK_ORDER_FAIL\n");
    return 1;
  }
  std::puts("SYNC_LOCK_PASS");
  return 0;
}
"""
    harness_cpp = tmp_path / "lock_harness.cpp"
    harness_cpp.write_text(lock_harness, encoding="utf-8")
    binary = tmp_path / "test_sync_lock"
    cmd = [
        cxx,
        "-std=c++17",
        "-O1",
        "-Wall",
        "-Wextra",
        "-Wno-unused-parameter",
        "-Wno-unused-function",
        "-Wno-unused-variable",
        f"-I{tmp_path}",
        f"-I{inc_dir}",
        str(harness_cpp),
        "-o",
        str(binary),
        "-pthread",
    ]
    if sys.platform.startswith("linux"):
        cmd += ["-rdynamic", "-ldl"]
    bld = subprocess.run(cmd, capture_output=True, text=True)
    assert bld.returncode == 0, f"compile failed:\n{bld.stderr}"
    run = subprocess.run([str(binary)], capture_output=True, text=True, timeout=30)
    assert run.returncode == 0 and "SYNC_LOCK_PASS" in run.stdout, f"run failed:\n{run.stdout}\n{run.stderr}"


def test_torch_npu_get_current_stream_drains_queue_when_direct_launch(ascend_driver, monkeypatch):
    _driver, utils = ascend_driver
    calls = []
    c_mod = ModuleType("torch_npu._C")
    c_mod._npu_getCurrentRawStream = lambda dev: (calls.append(("drain", dev)) or 100 + dev)
    c_mod._npu_getCurrentRawStreamNoWait = lambda dev: (calls.append(("nowait", dev)) or 200 + dev)
    monkeypatch.setitem(sys.modules, "torch_npu._C", c_mod)
    sys.modules["torch_npu"]._C = c_mod

    monkeypatch.setenv("TRITON_ENABLE_TASKQUEUE", "0")
    assert utils.get_backend_func("get_current_stream", 0) == 100
    monkeypatch.setenv("TRITON_ENABLE_TASKQUEUE", "1")
    assert utils.get_backend_func("get_current_stream", 0) == 200
    assert calls == [("drain", 0), ("nowait", 0)]
