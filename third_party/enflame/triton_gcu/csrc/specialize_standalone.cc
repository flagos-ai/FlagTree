// Copyright 2024-2026 Enflame. All Rights Reserved.
#include <Python.h>

#include <pybind11/pybind11.h>

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace {

namespace py = pybind11;

using DTypePtrKey = std::pair<Py_hash_t, bool>;
using DTypeKey = Py_hash_t;

struct DTypePtrKeyHash {
  std::size_t operator()(const DTypePtrKey &k) const {
    return std::hash<Py_hash_t>()(k.first) ^ (std::hash<bool>()(k.second) << 1);
  }
};

using DtypePtr2Str =
    std::unordered_map<DTypePtrKey, PyObject *, DTypePtrKeyHash>;
using Dtype2Str = std::unordered_map<DTypeKey, PyObject *>;

using TypeHandler = std::pair<py::object, py::object> (*)(PyObject *,
                                                          PyObject *, bool,
                                                          bool, bool);
using TypeHandlerCache = std::unordered_map<PyTypeObject *, TypeHandler>;

static std::pair<py::object, py::object>
specialize_arg(PyObject *backend, PyObject *arg, bool is_const,
               bool specialize_value, bool align);

static bool init_called = false;

// Lightweight dispatch statistics for tests/CI (exposed through
// native_jit_cache_stats / native_jit_cache_reset_stats).
static unsigned long long g_exact_hits = 0;
static unsigned long long g_structural_hits = 0;
static unsigned long long g_miss_packs = 0;
static unsigned long long g_fallback_calls = 0;
// Maximum number of extra keyword launch options tracked per fingerprint.
constexpr Py_ssize_t LTJ_OPT_MAX = 16;

static PyObject *constexpr_cls = nullptr;
static PyObject *jit_callable_cls = nullptr;
static PyObject *tensor_descriptor_cls = nullptr;
static PyObject *canonicalize_dtype_fn = nullptr;
static PyObject *canonicalize_ptr_dtype_fn = nullptr;
static PyObject *torch_tensor_cls = nullptr;

static PyObject *i32_str = nullptr;
static PyObject *i64_str = nullptr;
static PyObject *u64_str = nullptr;
static PyObject *fp32_str = nullptr;
static PyObject *u1_str = nullptr;
static PyObject *D_str = nullptr;
static PyObject *constexpr_str = nullptr;
static PyObject *empty_str = nullptr;

static PyObject *base_attr = nullptr;
static PyObject *data_ptr_attr = nullptr;
static PyObject *dtype_attr = nullptr;
static PyObject *cache_key_attr = nullptr;
static PyObject *_fields_attr = nullptr;
static PyObject *block_shape_attr = nullptr;
static PyObject *has_native_tensor_spec_attr = nullptr;
static PyObject *get_tensor_spec_attr = nullptr;
static PyObject *align_kwarg = nullptr;
static PyObject *debug_str = nullptr;
static PyObject *instrumentation_mode_str = nullptr;

static DtypePtr2Str dtype_ptr2str;
static Dtype2Str dtype2str;
static TypeHandlerCache type_handler_cache;

struct JITParamMeta {
  bool is_constexpr;
  bool is_const;
  bool specialize;
  bool align;
  PyObject *annotation_type;
};

// Cache-hit launcher for the common JIT path. It deliberately reuses the
// Python-owned cache dictionaries and falls back for unsupported calls.
//
// ABI note: this struct is also emitted by triton_gcu/python/triton/backend.py
// (the `_nb_tpl` launcher template). Keep both layouts in sync and bump
// LTJ_NATIVE_PREBOUND_ABI_VERSION / the capsule name together with any change.
#define LTJ_NATIVE_PREBOUND_ABI_VERSION 1u
static const char LTJ_NATIVE_PREBOUND_CAPSULE[] = "ltj.native_prebound.v3";

typedef struct {
  uint32_t abi_version;
  int (*pack)(void *, PyObject *const *, Py_ssize_t, int, int, int, uint64_t,
              PyObject *);
  void (*fast_launch)(void *, uint64_t);
  void (*destroy)(void *);
  int (*repack)(void *, const uint64_t *, const unsigned char *, Py_ssize_t);
} LtjNativePreboundOps;

typedef struct {
  PyObject_HEAD vectorcallfunc vectorcall;
  PyObject *jit_fn;
  PyObject *fallback;
  PyObject *backend;
  PyObject *kernel_cache;
  PyObject *kernel_key_cache;
  PyObject *options_str;
  PyObject *grid[3];
  PyObject *stream_getter;
  PyObject *device_getter;
  PyObject *device;
  PyObject *used_global_vals;
  PyObject *pre_run_hooks;
  PyObject *launch_enter_hooks;
  PyObject *launch_exit_hooks;
  PyObject *param_name_to_idx;
  PyObject *default_options[3];
  JITParamMeta *params;
  Py_ssize_t num_params;
  int native_tensor_spec;
  PyObject *fp_kernel;
  uint64_t *fp_vals;
  PyTypeObject **fp_types;
  PyObject **fp_dtypes;
  uint64_t *fp_class;
  Py_ssize_t fp_n;
  int fp_had_opts;
  Py_ssize_t fp_opt_n;
  PyObject **fp_opt_names;
  uint64_t *fp_opt_vals;
  PyTypeObject **fp_opt_types;
  void *fp_native_ops;
  void *fp_native_ctx;
  PyObject *fp_native_capsule;
  // Snapshot of jit_fn.used_global_vals for per-call stability checks.
  PyObject *ugv_src;
  Py_ssize_t ugv_src_n;
  Py_ssize_t ugv_n;
  PyObject **ugv_names;
  PyObject **ugv_dicts;
  PyObject **ugv_vals;
} JITCacheProxy;

static PyTypeObject JITCacheProxyType = {PyVarObject_HEAD_INIT(nullptr, 0)};

// Wrappers to make steal and borrow slightly simpler. We use raw CPython API
// with py::object to handle decref, as using the pybind11 APIs adds exception
// handling overhead which is quite significant here.
py::object from_new_ref(py::handle val) {
  return py::reinterpret_steal<py::object>(val);
}
py::object from_borrowed_ref(py::handle val) {
  return py::reinterpret_borrow<py::object>(val);
}

PyObject *intern_from_string(const char *str) {
  PyObject *obj = PyUnicode_InternFromString(str);
  if (!obj)
    throw py::error_already_set();
  return obj;
}

PyObject *import_from(const char *module_name, const char *var_name) {
  py::object var = py::module_::import(module_name).attr(var_name);
  return var.release().ptr();
}

void init_interned_strings() {
  i32_str = intern_from_string("i32");
  i64_str = intern_from_string("i64");
  u64_str = intern_from_string("u64");
  fp32_str = intern_from_string("fp32");
  u1_str = intern_from_string("u1");
  D_str = intern_from_string("D");
  constexpr_str = intern_from_string("constexpr");
  empty_str = intern_from_string("");

  base_attr = intern_from_string("base");
  data_ptr_attr = intern_from_string("data_ptr");
  dtype_attr = intern_from_string("dtype");
  cache_key_attr = intern_from_string("cache_key");
  _fields_attr = intern_from_string("_fields");
  block_shape_attr = intern_from_string("block_shape");
  has_native_tensor_spec_attr =
      intern_from_string("supports_native_tensor_specialization");
  get_tensor_spec_attr = intern_from_string("get_tensor_specialization");

  align_kwarg = py::make_tuple("align").release().ptr();
  debug_str = intern_from_string("debug");
  instrumentation_mode_str = intern_from_string("instrumentation_mode");
}

void init_type_handler_cache();

bool init_globals() noexcept try {
  // Import relevant symbols
  jit_callable_cls = import_from("triton.runtime.jit", "JITCallable");
  tensor_descriptor_cls =
      import_from("triton.tools.tensor_descriptor", "TensorDescriptor");
  canonicalize_dtype_fn = import_from("triton._utils", "canonicalize_dtype");
  canonicalize_ptr_dtype_fn =
      import_from("triton._utils", "canonicalize_ptr_dtype");
  constexpr_cls = import_from("triton.language", "constexpr");

  PyObject *loaded_modules = PyImport_GetModuleDict();
  PyObject *torch_module = PyDict_GetItemString(loaded_modules, "torch");
  if (torch_module) {
    auto tensor_cls =
        from_new_ref(PyObject_GetAttrString(torch_module, "Tensor"));
    if (!tensor_cls)
      return false;
    torch_tensor_cls = tensor_cls.release().ptr();
  } else {
    try {
      torch_tensor_cls = import_from("torch", "Tensor");
    } catch (py::error_already_set &e) {
      PyErr_Clear();
    }
  }

  init_interned_strings();
  init_type_handler_cache();

  init_called = true;
  return true;
} catch (py::error_already_set &e) {
  e.restore();
  return false;
}

std::pair<py::object, py::object> specialize_tensordesc(PyObject *arg) {
  auto base = from_new_ref(PyObject_GetAttr(arg, base_attr));
  if (!base)
    return {};

  auto dtype = from_new_ref(PyObject_GetAttr(base.ptr(), dtype_attr));
  if (!dtype)
    return {};

  PyObject *type_str;
  Py_hash_t dtype_hash = PyObject_Hash(dtype.ptr());
  if (dtype_hash == -1)
    return {};
  DTypeKey dsk{dtype_hash};
  auto it = dtype2str.find(dsk);
  if (it != dtype2str.end()) {
    type_str = it->second;
  } else {
    auto res = from_new_ref(PyObject_CallFunctionObjArgs(canonicalize_dtype_fn,
                                                         dtype.ptr(), nullptr));
    if (!res)
      return {};
    dtype2str[dsk] = res.ptr();
    type_str = res.release().ptr();
  }

  std::string desc_cstr;
  desc_cstr.reserve(128);

  desc_cstr = "tensordesc<";
  auto dtype_str = from_new_ref(PyObject_Str(type_str));
  if (!dtype_str)
    return {};

  const char *dtype_cstr = PyUnicode_AsUTF8(dtype_str.ptr());
  if (!dtype_cstr)
    return {};
  desc_cstr += dtype_cstr;

  auto block_shape_obj = from_new_ref(PyObject_GetAttr(arg, block_shape_attr));
  if (!block_shape_obj)
    return {};
  auto block_shape_list = from_new_ref(PySequence_List(block_shape_obj.ptr()));
  if (!block_shape_list)
    return {};
  auto block_shape_str = from_new_ref(PyObject_Str(block_shape_list.ptr()));
  if (!block_shape_str)
    return {};
  const char *block_shape_cstr = PyUnicode_AsUTF8(block_shape_str.ptr());
  if (!block_shape_cstr)
    return {};
  desc_cstr += block_shape_cstr;

  desc_cstr += ">";
  auto type_str_result = from_new_ref(PyUnicode_FromString(desc_cstr.c_str()));
  if (!type_str_result)
    return {};

  return {std::move(type_str_result), py::none()};
}

std::pair<py::object, py::object> handle_long_type(PyObject *backend,
                                                   PyObject *arg, bool is_const,
                                                   bool specialize_value,
                                                   bool align) {
  int overflow;
  long long val = PyLong_AsLongLongAndOverflow(arg, &overflow);
  if (PyErr_Occurred()) {
    return {};
  }

  if (specialize_value && (val == 1)) {
    return {from_borrowed_ref(constexpr_str), from_borrowed_ref(arg)};
  }

  py::handle type_str;
  py::handle key_obj;
  if (overflow == 0) {
    type_str = (val >= INT32_MIN && val <= INT32_MAX) ? i32_str : i64_str;
    if (specialize_value) {
      key_obj = (align && ((val & 15) == 0)) ? D_str : empty_str;
    }
  } else {
    unsigned long long val_64 = PyLong_AsUnsignedLongLong(arg);
    if (PyErr_Occurred()) {
      // this runs into an edge-case where the Python reference
      // returns i64 as type and alignment of the value despite
      // not being representable as such which at kernel launch later
      // will throw an OverflowError nevertheless, here we throw
      // OverflowError immediately
      PyErr_SetString(PyExc_OverflowError,
                      "integer to be specialized too large to represent");
      return {};
    }
    type_str = u64_str;
    if (specialize_value) {
      key_obj = (align && ((val_64 & 15) == 0)) ? D_str : empty_str;
    }
  }
  if (!key_obj) {
    return {from_borrowed_ref(type_str), py::none()};
  }
  return {from_borrowed_ref(type_str), from_borrowed_ref(key_obj)};
}

// Shared tensor specialization helpers: keep handle_tensor() and the fast
// tensor path in build_specialization() in sync.
// Returns a borrowed cached canonical pointer-type string, or nullptr on error.
static inline PyObject *tensor_type_str(PyObject *dtype, bool is_const) {
  Py_hash_t dtype_hash = PyObject_Hash(dtype);
  if (dtype_hash == -1)
    return nullptr;
  DTypePtrKey dsk{dtype_hash, is_const};
  auto it = dtype_ptr2str.find(dsk);
  if (it != dtype_ptr2str.end())
    return it->second;
  auto canon_res = from_new_ref(
      PyObject_CallFunctionObjArgs(canonicalize_ptr_dtype_fn, dtype,
                                   is_const ? Py_True : Py_False, nullptr));
  if (!canon_res)
    return nullptr;
  PyObject *raw = canon_res.release().ptr();
  dtype_ptr2str[dsk] = raw;
  return raw;
}

static inline PyObject *tensor_alignment_key(unsigned long long ptr,
                                             bool align) {
  return (align && ((ptr & 15) == 0)) ? D_str : empty_str;
}

std::pair<py::object, py::object> handle_tensor(PyObject *backend,
                                                PyObject *arg, bool is_const,
                                                bool specialize_value,
                                                bool align) {
  // handle type_str specialization of a tensor
  auto dtype = from_new_ref(PyObject_GetAttr(arg, dtype_attr));
  if (!dtype)
    return {};

  PyObject *type_str = tensor_type_str(dtype.ptr(), is_const);
  if (!type_str)
    return {};

  // handle alignment specialization of a tensor
  if (!specialize_value) {
    return {from_borrowed_ref(type_str), py::none()};
  }

  bool native_impl_available = false;
  auto native_spec_obj =
      from_new_ref(PyObject_GetAttr(backend, has_native_tensor_spec_attr));
  if (native_spec_obj) {
    native_impl_available = PyObject_IsTrue(native_spec_obj.ptr());
  } else {
    PyErr_Clear();
    // on error we fall back to native_impl_available = false gracefully
  }

  py::object key;
  if (native_impl_available) {
    auto data_ptr_result =
        from_new_ref(PyObject_CallMethodNoArgs(arg, data_ptr_attr));
    if (!data_ptr_result)
      return {};

    auto data_ptr = PyLong_AsUnsignedLongLong(data_ptr_result.ptr());
    if (PyErr_Occurred())
      return {};

    key = from_borrowed_ref(tensor_alignment_key(data_ptr, align));
  } else {
    PyObject *args[3] = {backend, arg, align ? Py_True : Py_False};
    PyObject *kwnames = align_kwarg;
    key = from_new_ref(
        PyObject_VectorcallMethod(get_tensor_spec_attr, args, 2, kwnames));
    if (!key)
      return {};
  }

  return {from_borrowed_ref(type_str), std::move(key)};
}

std::pair<py::object, py::object> handle_bool_type(PyObject *backend,
                                                   PyObject *arg, bool is_const,
                                                   bool specialize_value,
                                                   bool align) {
  return {from_borrowed_ref(u1_str), py::none()};
}

std::pair<py::object, py::object>
handle_float_type(PyObject *backend, PyObject *arg, bool is_const,
                  bool specialize_value, bool align) {
  return {from_borrowed_ref(fp32_str), py::none()};
}

std::pair<py::object, py::object>
handle_tensor_descriptor(PyObject *backend, PyObject *arg, bool is_const,
                         bool specialize_value, bool align) {
  return specialize_tensordesc(arg);
}

std::pair<py::object, py::object>
handle_constexpr_type(PyObject *backend, PyObject *arg, bool is_const,
                      bool specialize_value, bool align) {
  return {from_borrowed_ref(constexpr_str), from_borrowed_ref(arg)};
}

std::pair<py::object, py::object>
handle_jit_callable(PyObject *backend, PyObject *arg, bool is_const,
                    bool specialize_value, bool align) {
  auto cache_key = from_new_ref(PyObject_GetAttr(arg, cache_key_attr));
  if (!cache_key)
    return {};
  return {from_borrowed_ref(constexpr_str), std::move(cache_key)};
}

std::pair<py::object, py::object> handle_tuple(PyObject *backend, PyObject *arg,
                                               bool is_const,
                                               bool specialize_value,
                                               bool align) {
  Py_ssize_t size = PyTuple_GET_SIZE(arg);
  if (size == 0) {
    // return tuple of empty tuples as in python reference
    return {from_borrowed_ref(arg), from_borrowed_ref(arg)};
  }

  bool is_namedtuple = PyObject_HasAttr(arg, _fields_attr);
  auto tuple_type = Py_TYPE(arg);

  // Create tuples directly instead of lists
  auto tys_tuple = from_new_ref(PyTuple_New(size));
  if (!tys_tuple)
    return {};

  auto keys_tuple = from_new_ref(PyTuple_New(size));
  if (!keys_tuple)
    return {};

  for (Py_ssize_t i = 0; i < size; ++i) {
    PyObject *item = PyTuple_GET_ITEM(arg, i); // Borrowed reference
    // python reference calls specialize recursively with default arguments set
    // currently this is is_const=False, specialize_value=True, align=True
    auto [type, key] = specialize_arg(backend, item, false, true, true);
    if (!type || !key)
      return {};
    // Steals reference
    PyTuple_SET_ITEM(tys_tuple.ptr(), i, type.release().ptr());
    PyTuple_SET_ITEM(keys_tuple.ptr(), i, key.release().ptr());
  }

  if (is_namedtuple) {
    tys_tuple = from_new_ref(PyObject_CallObject(
        reinterpret_cast<PyObject *>(tuple_type), tys_tuple.ptr()));
    if (!tys_tuple)
      return {};
    keys_tuple = from_new_ref(PyObject_CallObject(
        reinterpret_cast<PyObject *>(tuple_type), keys_tuple.ptr()));
    if (!keys_tuple)
      return {};
  }

  return {std::move(tys_tuple), std::move(keys_tuple)};
}

// initialize type handler which returns specialize implementations based on
// type(arg)
void init_type_handler_cache() {
  // Python Types (int, bool, float, tuple)
  type_handler_cache[&PyLong_Type] = handle_long_type;
  type_handler_cache[&PyBool_Type] = handle_bool_type;
  type_handler_cache[&PyFloat_Type] = handle_float_type;
  type_handler_cache[&PyTuple_Type] = handle_tuple;

  // torch.Tensor
  if (torch_tensor_cls && PyType_Check(torch_tensor_cls)) {
    type_handler_cache[reinterpret_cast<PyTypeObject *>(torch_tensor_cls)] =
        handle_tensor;
  }
  // TensorDescriptor
  if (tensor_descriptor_cls && PyType_Check(tensor_descriptor_cls)) {
    type_handler_cache[reinterpret_cast<PyTypeObject *>(
        tensor_descriptor_cls)] = handle_tensor_descriptor;
  }
  // constexpr
  if (constexpr_cls && PyType_Check(constexpr_cls)) {
    type_handler_cache[reinterpret_cast<PyTypeObject *>(constexpr_cls)] =
        handle_constexpr_type;
  }
  // JITCallable
  if (jit_callable_cls && PyType_Check(jit_callable_cls)) {
    type_handler_cache[reinterpret_cast<PyTypeObject *>(jit_callable_cls)] =
        handle_jit_callable;
  }
}

// specialization logic without passing of objects from Python (to be called in
// specialize_impl only)
std::pair<py::object, py::object> specialize_arg(PyObject *backend,
                                                 PyObject *arg, bool is_const,
                                                 bool specialize_value,
                                                 bool align) {
  // fast-path for default types
  PyTypeObject *arg_type = Py_TYPE(arg);
  auto it = type_handler_cache.find(arg_type);
  if (it != type_handler_cache.end()) {
    return it->second(backend, arg, is_const, specialize_value, align);
  }

  // separate handling of None
  if ((arg == Py_None)) {
    return {from_borrowed_ref(constexpr_str), py::none()};
  }

  // handling of subclasses of tuples
  if (PyTuple_Check(arg)) {
    return handle_tuple(backend, arg, is_const, specialize_value, align);
  }

  // fallback paths checking full inheritance
  if (PyObject_IsInstance(arg, constexpr_cls)) {
    return handle_constexpr_type(backend, arg, is_const, specialize_value,
                                 align);
  }

  if (PyObject_IsInstance(arg, tensor_descriptor_cls)) {
    return handle_tensor_descriptor(backend, arg, is_const, specialize_value,
                                    align);
  }

  if (PyObject_IsInstance(arg, jit_callable_cls)) {
    return handle_jit_callable(backend, arg, is_const, specialize_value, align);
  }

  // fallback paths checking attributes directly
  if (PyObject_HasAttr(arg, data_ptr_attr)) {
    return handle_tensor(backend, arg, is_const, specialize_value, align);
  }

  // fallback for default types
  if (PyLong_Check(arg)) {
    return handle_long_type(backend, arg, is_const, specialize_value, align);
  }
  if (PyFloat_Check(arg)) {
    return handle_float_type(backend, arg, is_const, specialize_value, align);
  }

  return {};
}

// main entry-point from Python implementing specialization logic natively
PyObject *specialize_impl(PyObject *self, PyObject *const *args,
                          Py_ssize_t nargs) {
  if (!init_called) {
    if (!init_globals()) {
      return nullptr;
    }
  }

  if (nargs != 5) {
    PyErr_SetString(PyExc_TypeError,
                    "native_specialize_impl expected 5 arguments");
    return nullptr;
  }

  PyObject *backend = args[0];
  PyObject *arg = args[1];
  int is_const = PyObject_IsTrue(args[2]);
  int specialize_value = PyObject_IsTrue(args[3]);
  int align = PyObject_IsTrue(args[4]);

  if (is_const == -1 || specialize_value == -1 || align == -1) {
    PyErr_SetString(PyExc_TypeError, "native_specialize_impl expected boolean "
                                     "arguments for args2, args3, args4");
    return nullptr;
  }

  auto [type, key] =
      specialize_arg(backend, arg, is_const, specialize_value, align);

  // check if specialization failed
  if (!type || !key) {
    if (!PyErr_Occurred()) {
      PyErr_Format(PyExc_TypeError, "failed to specialize argument of type: %s",
                   Py_TYPE(arg)->tp_name);
    }
    return nullptr;
  }

  return PyTuple_Pack(2, type.ptr(), key.ptr());
}

py::object build_specialization(JITCacheProxy *proxy, PyObject *const *args) {
  auto specialization = from_new_ref(PyTuple_New(proxy->num_params));
  if (!specialization)
    return {};

  for (Py_ssize_t i = 0; i < proxy->num_params; ++i) {
    JITParamMeta &meta = proxy->params[i];
    PyObject *arg = args[i];
    py::object item;

    if (meta.is_constexpr) {
      item = from_new_ref(PyTuple_Pack(2, constexpr_str, arg));
    } else if (meta.annotation_type && !meta.specialize) {
      item = from_new_ref(PyTuple_Pack(2, meta.annotation_type, Py_None));
    } else if (Py_TYPE(arg) ==
                   reinterpret_cast<PyTypeObject *>(torch_tensor_cls) &&
               (!meta.specialize || proxy->native_tensor_spec)) {
      // Fast tensor path: replicates handle_tensor() via the shared
      // tensor_type_str()/tensor_alignment_key() helpers, while skipping the
      // generic specialize_arg dispatch and the per-call backend attribute
      // lookup (native flag cached on the proxy).  do_not_specialize tensors
      // -> (canonical ptr dtype, None); native alignment -> ("D" | "").
      py::object dtype = from_new_ref(PyObject_GetAttr(arg, dtype_attr));
      if (!dtype)
        return {};
      PyObject *type_str = tensor_type_str(dtype.ptr(), meta.is_const);
      if (!type_str)
        return {};
      PyObject *key_obj = Py_None;
      if (meta.specialize) {
        auto dp = from_new_ref(PyObject_CallMethodNoArgs(arg, data_ptr_attr));
        if (!dp)
          return {};
        unsigned long long ptr = PyLong_AsUnsignedLongLong(dp.ptr());
        if (PyErr_Occurred())
          return {};
        key_obj = tensor_alignment_key(ptr, meta.align);
      }
      item = from_new_ref(PyTuple_Pack(
          2, meta.annotation_type ? meta.annotation_type : type_str, key_obj));
    } else {
      py::object type, key;
      try {
        auto spec = specialize_arg(proxy->backend, arg, meta.is_const,
                                   meta.specialize, meta.align);
        type = std::move(spec.first);
        key = std::move(spec.second);
      } catch (...) {
        PyErr_Clear();
        return {};
      }
      if (!type || !key)
        return {};
      item = from_new_ref(PyTuple_Pack(
          2, meta.annotation_type ? meta.annotation_type : type.ptr(),
          key.ptr()));
    }

    if (!item)
      return {};
    PyTuple_SET_ITEM(specialization.ptr(), i, item.release().ptr());
  }
  return specialization;
}

static inline bool fp_extract(PyObject *arg, PyTypeObject *expect_type,
                              uint64_t *out) {
  PyTypeObject *tp = Py_TYPE(arg);
  if (expect_type != nullptr && tp != expect_type)
    return false;
  if (tp == reinterpret_cast<PyTypeObject *>(torch_tensor_cls)) {
    auto dp = from_new_ref(PyObject_CallMethodNoArgs(arg, data_ptr_attr));
    if (!dp) {
      PyErr_Clear();
      return false;
    }
    unsigned long long v = PyLong_AsUnsignedLongLong(dp.ptr());
    if (PyErr_Occurred()) {
      PyErr_Clear();
      return false;
    }
    *out = static_cast<uint64_t>(v);
    return true;
  }
  if (tp == &PyLong_Type) {
    int overflow = 0;
    long long v = PyLong_AsLongLongAndOverflow(arg, &overflow);
    if (PyErr_Occurred()) {
      PyErr_Clear();
      return false;
    }
    if (overflow == 0) {
      *out = static_cast<uint64_t>(v);
      return true;
    }
    if (overflow > 0) {
      unsigned long long uv = PyLong_AsUnsignedLongLong(arg);
      if (!PyErr_Occurred()) {
        *out = static_cast<uint64_t>(uv);
        return true;
      }
      PyErr_Clear();
    }
    // Cannot represent this integer exactly in 64 bits.  Do NOT fall back to
    // the object address: values do not chain a strong reference here, so a
    // freed object's address could be reused (ABA) and falsely match.  Force a
    // cache miss instead.
    return false;
  }
  if (tp == &PyFloat_Type) {
    double d = PyFloat_AS_DOUBLE(arg);
    uint64_t b;
    std::memcpy(&b, &d, sizeof(b));
    *out = b;
    return true;
  }
  if (tp == &PyBool_Type) {
    *out = (arg == Py_True) ? 1u : 0u;
    return true;
  }
  if ((arg == Py_None)) {
    *out = 0;
    return true;
  }
  return false;
}

// ---- Phase C: structural (specialization-equivalence) fingerprint ----
//
// Two calls with the same arg Python types can still map to the same kernel
// even when runtime values differ (new output tensor, same-class scalar).
// fp_arg_class() returns a digest of exactly the dimensions that feed
// build_specialization(); values that do not affect the specialization key
// carry FP_CLS_IGNORE_VAL and may be refreshed by the native repack op.
#define FP_CLS_IGNORE_VAL (1ULL << 63)
enum {
  FP_CLS_OPAQUE = 0,    // value/identity sensitive (constexpr-like)
  FP_CLS_CONSTEXPR = 1, // meta.is_constexpr: exact value/identity required
  FP_CLS_ANNOT = 2,     // annotation_type && !specialize: value-insensitive
  FP_CLS_TENSOR = 3,    // dtype + (specialize && align ? div16 : 0)
  FP_CLS_LONG = 4,      // type width + (specialize ? div16 : 0) + meta flags
  FP_CLS_FLOAT = 5,     // always (fp32, None)
  FP_CLS_BOOL = 6,      // always (u1, None)
  FP_CLS_NONE = 7,      // always (constexpr, None)
};

// Extract the value written into the native arg buffer. Consistent with
// fp_extract() for ints/floats/tensors; also maps None -> 0 and bool -> 0/1.
static inline bool fp_arg_value(PyObject *arg, uint64_t *out) {
  PyTypeObject *tp = Py_TYPE(arg);
  if (tp == reinterpret_cast<PyTypeObject *>(torch_tensor_cls)) {
    auto dp = from_new_ref(PyObject_CallMethodNoArgs(arg, data_ptr_attr));
    if (!dp) {
      PyErr_Clear();
      return false;
    }
    unsigned long long v = PyLong_AsUnsignedLongLong(dp.ptr());
    if (PyErr_Occurred()) {
      PyErr_Clear();
      return false;
    }
    *out = static_cast<uint64_t>(v);
    return true;
  }
  if (tp == &PyLong_Type) {
    int overflow = 0;
    long long v = PyLong_AsLongLongAndOverflow(arg, &overflow);
    if (PyErr_Occurred()) {
      PyErr_Clear();
      return false;
    }
    if (overflow == 0) {
      *out = static_cast<uint64_t>(v);
      return true;
    }
    if (overflow > 0) {
      unsigned long long uv = PyLong_AsUnsignedLongLong(arg);
      if (!PyErr_Occurred()) {
        *out = static_cast<uint64_t>(uv);
        return true;
      }
      PyErr_Clear();
    }
    // No object-address fallback: a freed object's address may be reused and
    // falsely exact-match a previous call (ABA).  Force a miss instead.
    return false;
  }
  if (tp == &PyFloat_Type) {
    double d = PyFloat_AS_DOUBLE(arg);
    uint64_t b;
    std::memcpy(&b, &d, sizeof(b));
    *out = b;
    return true;
  }
  if (tp == &PyBool_Type) {
    *out = (arg == Py_True) ? 1u : 0u;
    return true;
  }
  if ((arg == Py_None)) {
    *out = 0;
    return true;
  }
  // Unsupported object (e.g. constexpr string/tuple or duck-typed pointer):
  // its value cannot be fingerprinted without a strong reference; fall back
  // to a miss rather than storing a reusable object address.
  return false;
}

// New reference to arg.dtype for torch tensors, nullptr otherwise (errors
// cleared). Caller owns the returned reference.
static inline PyObject *fp_get_dtype(PyObject *arg) {
  if (Py_TYPE(arg) != reinterpret_cast<PyTypeObject *>(torch_tensor_cls))
    return nullptr;
  auto dt = from_new_ref(PyObject_GetAttr(arg, dtype_attr));
  if (!dt) {
    PyErr_Clear();
    return nullptr;
  }
  return dt.release().ptr();
}

static inline bool fp_dtype_equal(PyObject *cur, PyObject *cached) {
  if (cur == cached)
    return true;
  if (!cur || !cached)
    return false;
  int eq = PyObject_RichCompareBool(cur, cached, Py_EQ);
  if (eq < 0) {
    PyErr_Clear();
    return false;
  }
  return eq == 1;
}

static inline uint64_t fp_arg_class(const JITParamMeta &m, PyObject *arg,
                                    uint64_t rv, int native_tensor_spec) {
  PyTypeObject *tp = Py_TYPE(arg);
  if (m.is_constexpr)
    return FP_CLS_CONSTEXPR;
  if (m.annotation_type != nullptr && !m.specialize)
    return FP_CLS_ANNOT;
  if (tp == reinterpret_cast<PyTypeObject *>(torch_tensor_cls)) {
    if (!native_tensor_spec)
      return FP_CLS_OPAQUE;
    uint64_t cls = FP_CLS_TENSOR | FP_CLS_IGNORE_VAL;
    if (m.specialize && m.align && ((rv & 15) == 0))
      cls |= (1ULL << 8);
    return cls;
  }
  if (tp == &PyLong_Type) {
    int overflow = 0;
    long long v = PyLong_AsLongLongAndOverflow(arg, &overflow);
    if (PyErr_Occurred()) {
      PyErr_Clear();
      return FP_CLS_OPAQUE;
    }
    if (overflow == 0) {
      // handle_long_type(): value 1 is specialized as ("constexpr", 1)
      if (m.specialize && v == 1)
        return FP_CLS_LONG | (3ULL << 8);
      uint64_t width =
          (v >= INT32_MIN && v <= INT32_MAX) ? 0ULL : 1ULL; // i32 or i64
      uint64_t div = (m.specialize && m.align && ((v & 15) == 0)) ? 1ULL : 0ULL;
      uint64_t sp = m.specialize ? 1ULL : 0ULL;
      return FP_CLS_LONG | (width << 8) | (div << 12) | (sp << 13);
    }
    if (overflow > 0) {
      unsigned long long uv = PyLong_AsUnsignedLongLong(arg);
      if (PyErr_Occurred()) {
        PyErr_Clear();
        return FP_CLS_OPAQUE;
      }
      uint64_t div =
          (m.specialize && m.align && ((uv & 15) == 0)) ? 1ULL : 0ULL;
      uint64_t sp = m.specialize ? 1ULL : 0ULL;
      return FP_CLS_LONG | (2ULL << 8) | (div << 12) | (sp << 13);
    }
    return FP_CLS_OPAQUE;
  }
  if (tp == &PyFloat_Type)
    return FP_CLS_FLOAT;
  if (tp == &PyBool_Type)
    return FP_CLS_BOOL;
  if ((arg == Py_None))
    return FP_CLS_NONE;
  return FP_CLS_OPAQUE;
}

// Release the cached snapshot of jit_fn.used_global_vals.
static void JITCacheProxy_release_ugv(JITCacheProxy *proxy) {
  if (proxy->ugv_names) {
    for (Py_ssize_t i = 0; i < proxy->ugv_n; ++i) {
      Py_CLEAR(proxy->ugv_names[i]);
      Py_CLEAR(proxy->ugv_dicts[i]);
      Py_CLEAR(proxy->ugv_vals[i]);
    }
  }
  PyMem_Free(proxy->ugv_names);
  PyMem_Free(proxy->ugv_dicts);
  PyMem_Free(proxy->ugv_vals);
  proxy->ugv_names = nullptr;
  proxy->ugv_dicts = nullptr;
  proxy->ugv_vals = nullptr;
  Py_CLEAR(proxy->ugv_src);
  proxy->ugv_src_n = 0;
  proxy->ugv_n = 0;
}

// Snapshot proxy->used_global_vals: each entry maps (name, id(var_dict)) ->
// (deepcopy snapshot value, var_dict).  Returns false with an exception set on
// allocation failure; structurally unsupported entries mark ugv_n = -1 (the
// proxy then keeps falling back for this kernel).
static bool JITCacheProxy_build_ugv(JITCacheProxy *proxy) {
  JITCacheProxy_release_ugv(proxy);
  PyObject *src = proxy->used_global_vals;
  Py_ssize_t src_n = PyDict_GET_SIZE(src);
  proxy->ugv_src_n = src_n;
  if (src_n == 0) {
    Py_INCREF(src);
    proxy->ugv_src = src;
    proxy->ugv_n = 0;
    return true;
  }
  PyObject **names =
      static_cast<PyObject **>(PyMem_Calloc(src_n, sizeof(PyObject *)));
  PyObject **dicts =
      static_cast<PyObject **>(PyMem_Calloc(src_n, sizeof(PyObject *)));
  PyObject **vals =
      static_cast<PyObject **>(PyMem_Calloc(src_n, sizeof(PyObject *)));
  if (!names || !dicts || !vals) {
    PyMem_Free(names);
    PyMem_Free(dicts);
    PyMem_Free(vals);
    PyErr_NoMemory();
    return false;
  }
  Py_ssize_t i = 0;
  bool ok = true;
  PyObject *key = nullptr;
  PyObject *value = nullptr;
  Py_ssize_t pos = 0;
  while (PyDict_Next(src, &pos, &key, &value)) {
    if (!PyTuple_Check(key) || PyTuple_GET_SIZE(key) != 2 ||
        !PyTuple_Check(value) || PyTuple_GET_SIZE(value) != 2) {
      ok = false;
      break;
    }
    PyObject *name = PyTuple_GET_ITEM(key, 0);
    PyObject *val = PyTuple_GET_ITEM(value, 0);
    PyObject *gdict = PyTuple_GET_ITEM(value, 1);
    if (!PyUnicode_Check(name) || !PyDict_Check(gdict)) {
      ok = false;
      break;
    }
    Py_INCREF(name);
    Py_INCREF(val);
    Py_INCREF(gdict);
    names[i] = name;
    vals[i] = val;
    dicts[i] = gdict;
    ++i;
  }
  if (!ok || i != src_n) {
    for (Py_ssize_t j = 0; j < i; ++j) {
      Py_DECREF(names[j]);
      Py_DECREF(dicts[j]);
      Py_DECREF(vals[j]);
    }
    PyMem_Free(names);
    PyMem_Free(dicts);
    PyMem_Free(vals);
    Py_INCREF(src);
    proxy->ugv_src = src;
    proxy->ugv_n = -1;
    return true;
  }
  Py_INCREF(src);
  proxy->ugv_src = src;
  proxy->ugv_n = src_n;
  proxy->ugv_names = names;
  proxy->ugv_dicts = dicts;
  proxy->ugv_vals = vals;
  return true;
}

// Mirror JITFunction.run's used_global_vals guard: every recorded global must
// still resolve in its globals dict to a value that compares equal (!=) to the
// compile-time snapshot.  Any mismatch, missing global, unsupported structure
// or comparison error returns false so the Python fallback path runs and
// reproduces Triton's exact behavior (including its RuntimeError).
static bool JITCacheProxy_check_used_globals(JITCacheProxy *proxy) {
  PyObject *src = proxy->used_global_vals;
  Py_ssize_t src_n = PyDict_GET_SIZE(src);
  if (src_n == 0)
    return true;
  if (proxy->ugv_src != src || proxy->ugv_src_n != src_n) {
    if (!JITCacheProxy_build_ugv(proxy)) {
      PyErr_Clear();
      return false;
    }
  }
  if (proxy->ugv_n < 0)
    return false;
  for (Py_ssize_t i = 0; i < proxy->ugv_n; ++i) {
    PyObject *cur =
        PyDict_GetItemWithError(proxy->ugv_dicts[i], proxy->ugv_names[i]);
    if (!cur) {
      if (PyErr_Occurred())
        PyErr_Clear();
      return false;
    }
    int ne = PyObject_RichCompareBool(cur, proxy->ugv_vals[i], Py_NE);
    if (ne < 0) {
      PyErr_Clear();
      return false;
    }
    if (ne)
      return false;
  }
  return true;
}

PyObject *JITCacheProxy_vectorcall(PyObject *callable, PyObject *const *args,
                                   size_t nargsf, PyObject *kwnames) {
  JITCacheProxy *proxy = reinterpret_cast<JITCacheProxy *>(callable);
  Py_ssize_t nargs = PyVectorcall_NARGS(nargsf);
  PyObject *const *effective_args = args;
  Py_ssize_t effective_nargs = nargs;

  constexpr Py_ssize_t ARG_STACK_MAX = 32;
  PyObject *stack_merged[ARG_STACK_MAX];
  unsigned char stack_filled[ARG_STACK_MAX];
  std::vector<PyObject *> heap_merged;
  std::vector<unsigned char> heap_filled;
  PyObject **merged = stack_merged;
  unsigned char *filled = stack_filled;
  PyObject *opt_names[LTJ_OPT_MAX];
  PyObject *opt_vals[LTJ_OPT_MAX];
  Py_ssize_t opt_n = 0;
  bool extra_opts = false;

  if (nargs > proxy->num_params)
    goto fallback;
  if (kwnames && PyTuple_GET_SIZE(kwnames) > 0) {
    if (proxy->num_params > ARG_STACK_MAX) {
      heap_merged.resize(proxy->num_params);
      heap_filled.resize(proxy->num_params);
      merged = heap_merged.data();
      filled = heap_filled.data();
    }
    for (Py_ssize_t i = 0; i < proxy->num_params; ++i) {
      merged[i] = nullptr;
      filled[i] = false;
    }
    for (Py_ssize_t i = 0; i < nargs; ++i) {
      merged[i] = args[i];
      filled[i] = true;
    }
    Py_ssize_t num_kwargs = PyTuple_GET_SIZE(kwnames);
    for (Py_ssize_t i = 0; i < num_kwargs; ++i) {
      PyObject *name = PyTuple_GET_ITEM(kwnames, i);
      PyObject *value = args[nargs + i];
      PyObject *idx_obj =
          PyDict_GetItemWithError(proxy->param_name_to_idx, name);
      if (idx_obj) {
        Py_ssize_t idx = PyLong_AsSsize_t(idx_obj);
        if (idx < 0 || idx >= proxy->num_params || filled[idx]) {
          PyErr_Clear();
          goto fallback;
        }
        merged[idx] = value;
        filled[idx] = true;
      } else {
        if (PyErr_Occurred())
          return nullptr;
        if (opt_n >= LTJ_OPT_MAX)
          goto fallback;
        opt_names[opt_n] = name;
        opt_vals[opt_n] = value;
        ++opt_n;
        extra_opts = true;
      }
    }
    for (Py_ssize_t i = 0; i < proxy->num_params; ++i) {
      if (!filled[i])
        goto fallback;
    }
    effective_args = merged;
    effective_nargs = proxy->num_params;
  } else if (nargs != proxy->num_params) {
    goto fallback;
  }

  if (PyList_GET_SIZE(proxy->pre_run_hooks) != 0 ||
      PyList_GET_SIZE(proxy->launch_enter_hooks) != 0 ||
      PyList_GET_SIZE(proxy->launch_exit_hooks) != 0)
    goto fallback;
  if (PyDict_GET_SIZE(proxy->used_global_vals) != 0 &&
      !JITCacheProxy_check_used_globals(proxy))
    goto fallback;

  {
    auto current_device =
        from_new_ref(PyObject_CallNoArgs(proxy->device_getter));
    if (!current_device)
      return nullptr;
    int same_device =
        PyObject_RichCompareBool(current_device.ptr(), proxy->device, Py_EQ);
    if (same_device < 0)
      return nullptr;
    if (!same_device)
      goto fallback;

    // ---- fingerprint fast path (no tuple/dict/str work) ----
    // Level 1: exact values -> fast_launch (no repack).
    // Level 2: same specialization class, runtime values changed -> native
    //          repack into the already-bound arg slots + fast_launch.
    bool fp_base =
        (proxy->fp_kernel != nullptr && proxy->fp_n == effective_nargs &&
         proxy->fp_had_opts == (extra_opts ? 1 : 0) &&
         proxy->fp_opt_n == opt_n);
    bool exact_match = fp_base;
    bool struct_match =
        fp_base && proxy->fp_dtypes != nullptr && proxy->fp_class != nullptr &&
        proxy->native_tensor_spec && proxy->fp_native_ops != nullptr &&
        proxy->fp_native_ctx != nullptr;
    if (fp_base && opt_n > 0) {
      for (Py_ssize_t j = 0; j < opt_n; ++j) {
        PyObject *cn = proxy->fp_opt_names[j];
        if (opt_names[j] != cn &&
            PyObject_RichCompareBool(opt_names[j], cn, Py_EQ) != 1) {
          if (PyErr_Occurred())
            PyErr_Clear();
          exact_match = struct_match = false;
          break;
        }
        uint64_t ov = 0;
        if (!fp_extract(opt_vals[j], proxy->fp_opt_types[j], &ov) ||
            ov != proxy->fp_opt_vals[j]) {
          exact_match = struct_match = false;
          break;
        }
      }
    }
    constexpr Py_ssize_t VAL_STACK_MAX = 32;
    uint64_t val_stack[VAL_STACK_MAX];
    unsigned char tag_stack[VAL_STACK_MAX];
    std::vector<uint64_t> val_heap;
    std::vector<unsigned char> tag_heap;
    uint64_t *repack_vals = val_stack;
    unsigned char *repack_tags = tag_stack;
    if (proxy->num_params > VAL_STACK_MAX) {
      val_heap.resize(proxy->num_params);
      tag_heap.resize(proxy->num_params);
      repack_vals = val_heap.data();
      repack_tags = tag_heap.data();
    }
    if (exact_match || struct_match) {
      for (Py_ssize_t i = 0; i < effective_nargs; ++i) {
        PyObject *arg = effective_args[i];
        PyTypeObject *tp = Py_TYPE(arg);
        if (tp != proxy->fp_types[i]) {
          exact_match = struct_match = false;
          break;
        }
        uint64_t rv = 0;
        if (!fp_arg_value(arg, &rv)) {
          exact_match = struct_match = false;
          break;
        }
        repack_vals[i] = rv;
        unsigned char tag = 2;
        if (tp == reinterpret_cast<PyTypeObject *>(torch_tensor_cls)) {
          tag = 1;
        } else if ((arg == Py_None)) {
          tag = 0;
        } else if (tp == &PyLong_Type) {
          int ovf = 0;
          long long lv = PyLong_AsLongLongAndOverflow(arg, &ovf);
          if (!PyErr_Occurred() && ovf == 0 && lv >= 0)
            tag = 0;
          if (PyErr_Occurred())
            PyErr_Clear();
        }
        repack_tags[i] = tag;
        PyObject *dtype = nullptr;
        bool dtype_ok = true;
        if (tp == reinterpret_cast<PyTypeObject *>(torch_tensor_cls)) {
          dtype = fp_get_dtype(arg);
          if (!dtype) {
            dtype_ok = false;
          } else {
            dtype_ok = fp_dtype_equal(dtype, proxy->fp_dtypes[i]);
            Py_DECREF(dtype);
          }
        } else if (proxy->fp_dtypes[i] != nullptr) {
          dtype_ok = false;
        }
        if (!dtype_ok) {
          exact_match = struct_match = false;
          break;
        }
        if (rv != proxy->fp_vals[i])
          exact_match = false;
        if (struct_match) {
          uint64_t cls = fp_arg_class(proxy->params[i], arg, rv,
                                      proxy->native_tensor_spec);
          if (cls != proxy->fp_class[i] ||
              (!(cls & FP_CLS_IGNORE_VAL) && rv != proxy->fp_vals[i])) {
            struct_match = false;
          }
        }
        if (!exact_match && !struct_match)
          break;
      }
    }
    if (exact_match || struct_match) {
      // structural hit with changed runtime values: refresh the native slots
      // in-place, then launch (skips key build / dict lookups / Python parse).
      if (!exact_match && struct_match) {
        const LtjNativePreboundOps *ops =
            reinterpret_cast<const LtjNativePreboundOps *>(
                proxy->fp_native_ops);
        int rc = (ops && ops->repack)
                     ? ops->repack(proxy->fp_native_ctx, repack_vals,
                                   repack_tags, effective_nargs)
                     : -1;
        if (rc == 0) {
          // Slots are now refreshed; keep the fingerprint in sync immediately
          // so a failure while fetching/launching cannot leave old fp_vals
          // paired with new native slots.
          for (Py_ssize_t i = 0; i < effective_nargs; ++i)
            proxy->fp_vals[i] = repack_vals[i];
          auto stream = from_new_ref(
              PyObject_CallOneArg(proxy->stream_getter, current_device.ptr()));
          if (!stream)
            return nullptr;
          unsigned long long sv = PyLong_AsUnsignedLongLong(stream.ptr());
          if (PyErr_Occurred()) {
            PyErr_Clear();
          } else {
            ops->fast_launch(proxy->fp_native_ctx, static_cast<uint64_t>(sv));
            if (PyErr_Occurred())
              return nullptr;
            g_structural_hits++;
            Py_INCREF(proxy->fp_kernel);
            return proxy->fp_kernel;
          }
        } else {
          if (PyErr_Occurred()) {
            PyErr_Clear();
          }
          // repack may have partially updated pointer slots before failing:
          // invalidate the fingerprint so the next call rebuilds via _nb_pack.
          Py_CLEAR(proxy->fp_kernel);
          proxy->fp_native_ops = nullptr;
          proxy->fp_native_ctx = nullptr;
          proxy->fp_n = 0;
        }
      } else if (exact_match) {
        auto stream = from_new_ref(
            PyObject_CallOneArg(proxy->stream_getter, current_device.ptr()));
        if (!stream)
          return nullptr;
        if (proxy->fp_native_ops == nullptr || proxy->fp_native_ctx == nullptr)
          goto fallback;
        {
          unsigned long long sv = PyLong_AsUnsignedLongLong(stream.ptr());
          if (PyErr_Occurred()) {
            PyErr_Clear();
            goto fallback;
          }
          const LtjNativePreboundOps *ops =
              reinterpret_cast<const LtjNativePreboundOps *>(
                  proxy->fp_native_ops);
          ops->fast_launch(proxy->fp_native_ctx, static_cast<uint64_t>(sv));
          if (PyErr_Occurred()) {
            return nullptr;
          }
          g_exact_hits++;
          Py_INCREF(proxy->fp_kernel);
          return proxy->fp_kernel;
        }
      }
    }

    // ---- miss path: build options only here ----
    py::object dynamic_options_str;
    PyObject *effective_options_str = proxy->options_str;
    if (extra_opts) {
      auto options = from_new_ref(PyDict_New());
      if (!options)
        return nullptr;
      for (Py_ssize_t j = 0; j < opt_n; ++j) {
        if (PyDict_SetItem(options.ptr(), opt_names[j], opt_vals[j]) < 0)
          return nullptr;
      }
      PyObject *debug = PyDict_GetItemWithError(options.ptr(), debug_str);
      if (!debug && PyErr_Occurred())
        return nullptr;
      PyObject *effective_debug = proxy->default_options[0];
      if (debug) {
        int truth = PyObject_IsTrue(debug);
        if (truth < 0)
          return nullptr;
        if (truth)
          effective_debug = debug;
      }
      if (PyDict_SetItem(options.ptr(), debug_str, effective_debug) < 0 ||
          PyDict_SetItem(options.ptr(), instrumentation_mode_str,
                         proxy->default_options[1]) < 0)
        return nullptr;
      dynamic_options_str = from_new_ref(PyObject_Str(options.ptr()));
      if (!dynamic_options_str)
        return nullptr;
      effective_options_str = dynamic_options_str.ptr();
    }

    auto specialization = build_specialization(proxy, effective_args);
    if (!specialization) {
      PyErr_Clear();
      goto fallback;
    }
    auto key = from_new_ref(
        PyTuple_Pack(2, specialization.ptr(), effective_options_str));
    if (!key)
      return nullptr;

    PyObject *cache_key =
        PyDict_GetItemWithError(proxy->kernel_key_cache, key.ptr());
    if (!cache_key) {
      if (PyErr_Occurred())
        PyErr_Clear();
      goto fallback;
    }
    PyObject *kernel = PyDict_GetItemWithError(proxy->kernel_cache, cache_key);
    if (!kernel) {
      if (PyErr_Occurred())
        PyErr_Clear();
      goto fallback;
    }
    // Standalone build: no compiler.py prebound attrs on the kernel; the
    // native capsule factory is reached through CompiledKernel.run.

    // Per-proxy native prebound context: a capsule is owned by one proxy (one
    // grid), so switch to a fresh one via the factory when the kernel changes;
    // reuse it across misses for the same kernel. This prevents two proxies
    // that share a CompiledKernel from clobbering each other's grid/args.
    void *nb_ops = nullptr;
    void *nb_ctx = nullptr;
    PyObject *nb_cap_new = nullptr; // owned; installed into proxy on success
    bool nb_cap_reused = false;
    PyObject *cap = nullptr;
    if (proxy->fp_kernel == kernel && proxy->fp_native_capsule != nullptr &&
        PyCapsule_CheckExact(proxy->fp_native_capsule)) {
      cap = proxy->fp_native_capsule;
      nb_cap_reused = true;
    } else {
      auto run_obj = from_new_ref(PyObject_GetAttrString(kernel, "run"));
      if (run_obj.ptr() && run_obj.ptr() != Py_None) {
        auto fac = from_new_ref(
            PyObject_GetAttrString(run_obj.ptr(), "make_native_prebound"));
        if (fac.ptr() && PyCallable_Check(fac.ptr())) {
          auto c = from_new_ref(PyObject_CallNoArgs(fac.ptr()));
          if (c.ptr() && c.ptr() != Py_None && PyCapsule_CheckExact(c.ptr())) {
            nb_cap_new = c.release().ptr();
            cap = nb_cap_new;
          }
        }
      }
      if (!cap && PyErr_Occurred())
        PyErr_Clear();
    }
    if (cap) {
      void *ctx = PyCapsule_GetPointer(cap, LTJ_NATIVE_PREBOUND_CAPSULE);
      if (!ctx) {
        PyErr_Clear();
      } else {
        void *ops_p = *reinterpret_cast<void **>(ctx);
        const LtjNativePreboundOps *nops =
            ops_p ? reinterpret_cast<const LtjNativePreboundOps *>(ops_p)
                  : nullptr;
        if (nops && nops->abi_version == LTJ_NATIVE_PREBOUND_ABI_VERSION) {
          auto fnobj = from_new_ref(PyObject_GetAttrString(kernel, "function"));
          auto kmobj =
              from_new_ref(PyObject_GetAttrString(kernel, "packed_metadata"));
          if (fnobj.ptr() && kmobj.ptr()) {
            unsigned long long fnv = PyLong_AsUnsignedLongLong(fnobj.ptr());
            long g0 = PyLong_AsLong(proxy->grid[0]);
            long g1 = PyLong_AsLong(proxy->grid[1]);
            long g2 = PyLong_AsLong(proxy->grid[2]);
            if (!PyErr_Occurred()) {
              int rc = nops->pack(ctx, effective_args, effective_nargs,
                                  static_cast<int>(g0), static_cast<int>(g1),
                                  static_cast<int>(g2),
                                  static_cast<uint64_t>(fnv), kmobj.ptr());
              if (rc == 0) {
                nb_ops = ops_p;
                nb_ctx = ctx;
                g_miss_packs++;
              } else {
                PyErr_Clear();
              }
            } else {
              PyErr_Clear();
            }
          } else {
            PyErr_Clear();
          }
        } else if (nops) {
          // ABI mismatch between the standalone extension and the launcher
          // module: leave native prebound disabled and use the Python path.
          PyErr_Clear();
        }
      }
    }
    if (nb_ops) {
      if (nb_cap_new) {
        Py_XSETREF(proxy->fp_native_capsule, nb_cap_new);
        nb_cap_new = nullptr;
      }
    } else {
      Py_XDECREF(nb_cap_new);
      nb_cap_new = nullptr;
      if (!nb_cap_reused)
        Py_CLEAR(proxy->fp_native_capsule);
    }
    proxy->fp_native_ops = nb_ops;
    proxy->fp_native_ctx = nb_ctx;
    if (nb_ops == nullptr || nb_ctx == nullptr)
      goto fallback;

    // ---- store fingerprint arrays ----
    if (proxy->fp_kernel != nullptr ||
        (proxy->fp_vals && proxy->fp_types && proxy->fp_dtypes &&
         proxy->fp_class && proxy->fp_opt_names && proxy->fp_opt_vals &&
         proxy->fp_opt_types)) {
      bool fp_store_ok = true;
      for (Py_ssize_t j = 0; j < opt_n; ++j) {
        uint64_t ov = 0;
        if (!fp_extract(opt_vals[j], nullptr, &ov)) {
          // Value cannot be represented without an object address (which
          // could be reused after free).  Disable the fingerprint instead of
          // risking a false exact match.
          fp_store_ok = false;
          break;
        }
        Py_XDECREF(proxy->fp_opt_names[j]);
        proxy->fp_opt_names[j] = opt_names[j];
        Py_INCREF(opt_names[j]);
        proxy->fp_opt_types[j] = Py_TYPE(opt_vals[j]);
        proxy->fp_opt_vals[j] = ov;
      }
      if (fp_store_ok) {
        proxy->fp_opt_n = opt_n;
        proxy->fp_had_opts = extra_opts ? 1 : 0;
        proxy->fp_n = effective_nargs;
        for (Py_ssize_t i = 0; i < effective_nargs; ++i) {
          PyObject *arg = effective_args[i];
          PyTypeObject *tp = Py_TYPE(arg);
          proxy->fp_types[i] = tp;
          uint64_t v = 0;
          if (!fp_arg_value(arg, &v)) {
            fp_store_ok = false;
            break;
          }
          proxy->fp_vals[i] = v;
          PyObject *dt = nullptr;
          if (tp == reinterpret_cast<PyTypeObject *>(torch_tensor_cls)) {
            dt = fp_get_dtype(arg);
            if (!dt) {
              fp_store_ok = false;
              break;
            }
          }
          Py_XDECREF(proxy->fp_dtypes[i]);
          proxy->fp_dtypes[i] = dt; // steals the new reference (or nullptr)
          proxy->fp_class[i] =
              fp_arg_class(proxy->params[i], arg, v, proxy->native_tensor_spec);
        }
      }
      if (fp_store_ok) {
        Py_INCREF(kernel);
        Py_XSETREF(proxy->fp_kernel, kernel);
      } else {
        // Never leave a partially-updated fingerprint active.  Clearing the
        // capsule may free nb_ctx, so do NOT continue with the native launch
        // below; fall back to the Python path instead.
        Py_CLEAR(proxy->fp_kernel);
        proxy->fp_native_ops = nullptr;
        proxy->fp_native_ctx = nullptr;
        Py_CLEAR(proxy->fp_native_capsule);
        proxy->fp_n = 0;
        proxy->fp_opt_n = 0;
        proxy->fp_had_opts = 0;
        goto fallback;
      }
    }

    auto stream = from_new_ref(
        PyObject_CallOneArg(proxy->stream_getter, current_device.ptr()));
    if (!stream)
      return nullptr;

    {
      unsigned long long sv = PyLong_AsUnsignedLongLong(stream.ptr());
      if (PyErr_Occurred()) {
        PyErr_Clear();
        goto fallback;
      }
      const LtjNativePreboundOps *nops =
          reinterpret_cast<const LtjNativePreboundOps *>(nb_ops);
      nops->fast_launch(nb_ctx, static_cast<uint64_t>(sv));
      if (PyErr_Occurred()) {
        return nullptr;
      }
    }
    Py_INCREF(kernel);
    return kernel;
  }

fallback: {
  g_fallback_calls++;
  PyObject *result =
      PyObject_Vectorcall(proxy->fallback, args, nargsf, kwnames);
  if (!result)
    return nullptr;
  auto used_global_vals =
      from_new_ref(PyObject_GetAttrString(proxy->jit_fn, "used_global_vals"));
  if (!used_global_vals) {
    Py_DECREF(result);
    return nullptr;
  }
  Py_SETREF(proxy->used_global_vals, used_global_vals.release().ptr());
  return result;
}
}

static void JITCacheProxy_release_fp(JITCacheProxy *proxy) {
  if (proxy->fp_opt_names) {
    for (Py_ssize_t j = 0; j < LTJ_OPT_MAX; ++j)
      Py_CLEAR(proxy->fp_opt_names[j]);
  }
  if (proxy->fp_dtypes) {
    for (Py_ssize_t i = 0; i < proxy->num_params; ++i)
      Py_CLEAR(proxy->fp_dtypes[i]);
  }
  PyMem_Free(proxy->fp_opt_names);
  proxy->fp_opt_names = nullptr;
  PyMem_Free(proxy->fp_opt_vals);
  proxy->fp_opt_vals = nullptr;
  PyMem_Free(proxy->fp_opt_types);
  proxy->fp_opt_types = nullptr;
  PyMem_Free(proxy->fp_dtypes);
  proxy->fp_dtypes = nullptr;
  PyMem_Free(proxy->fp_class);
  proxy->fp_class = nullptr;
  PyMem_Free(proxy->fp_vals);
  proxy->fp_vals = nullptr;
  PyMem_Free(proxy->fp_types);
  proxy->fp_types = nullptr;
  proxy->fp_n = 0;
  proxy->fp_opt_n = 0;
  proxy->fp_had_opts = 0;
}

void JITCacheProxy_dealloc(PyObject *obj) {
  PyObject_GC_UnTrack(obj);
  JITCacheProxy *proxy = reinterpret_cast<JITCacheProxy *>(obj);
  Py_CLEAR(proxy->jit_fn);
  Py_CLEAR(proxy->fallback);
  Py_CLEAR(proxy->backend);
  Py_CLEAR(proxy->kernel_cache);
  Py_CLEAR(proxy->kernel_key_cache);
  Py_CLEAR(proxy->options_str);
  for (PyObject *&value : proxy->grid)
    Py_CLEAR(value);
  Py_CLEAR(proxy->stream_getter);
  Py_CLEAR(proxy->device_getter);
  Py_CLEAR(proxy->device);
  Py_CLEAR(proxy->used_global_vals);
  Py_CLEAR(proxy->pre_run_hooks);
  Py_CLEAR(proxy->launch_enter_hooks);
  Py_CLEAR(proxy->launch_exit_hooks);
  Py_CLEAR(proxy->param_name_to_idx);
  Py_CLEAR(proxy->fp_kernel);
  Py_CLEAR(proxy->fp_native_capsule);
  proxy->fp_native_ops = nullptr;
  proxy->fp_native_ctx = nullptr;
  JITCacheProxy_release_fp(proxy);
  JITCacheProxy_release_ugv(proxy);
  for (PyObject *&value : proxy->default_options)
    Py_CLEAR(value);
  if (proxy->params) {
    for (Py_ssize_t i = 0; i < proxy->num_params; ++i)
      Py_XDECREF(proxy->params[i].annotation_type);
    PyMem_Free(proxy->params);
  }
  Py_TYPE(obj)->tp_free(obj);
}

int JITCacheProxy_traverse(PyObject *obj, visitproc visit, void *arg) {
  JITCacheProxy *proxy = reinterpret_cast<JITCacheProxy *>(obj);
  Py_VISIT(proxy->jit_fn);
  Py_VISIT(proxy->fallback);
  Py_VISIT(proxy->backend);
  Py_VISIT(proxy->kernel_cache);
  Py_VISIT(proxy->kernel_key_cache);
  Py_VISIT(proxy->options_str);
  for (PyObject *value : proxy->grid)
    Py_VISIT(value);
  Py_VISIT(proxy->stream_getter);
  Py_VISIT(proxy->device_getter);
  Py_VISIT(proxy->device);
  Py_VISIT(proxy->used_global_vals);
  Py_VISIT(proxy->pre_run_hooks);
  Py_VISIT(proxy->launch_enter_hooks);
  Py_VISIT(proxy->launch_exit_hooks);
  Py_VISIT(proxy->param_name_to_idx);
  Py_VISIT(proxy->fp_kernel);
  Py_VISIT(proxy->fp_native_capsule);
  if (proxy->fp_opt_names) {
    for (Py_ssize_t j = 0; j < LTJ_OPT_MAX; ++j)
      Py_VISIT(proxy->fp_opt_names[j]);
  }
  if (proxy->fp_dtypes) {
    for (Py_ssize_t i = 0; i < proxy->num_params; ++i)
      Py_VISIT(proxy->fp_dtypes[i]);
  }
  Py_VISIT(proxy->ugv_src);
  if (proxy->ugv_names) {
    for (Py_ssize_t i = 0; i < proxy->ugv_n; ++i) {
      Py_VISIT(proxy->ugv_names[i]);
      Py_VISIT(proxy->ugv_dicts[i]);
      Py_VISIT(proxy->ugv_vals[i]);
    }
  }
  for (PyObject *value : proxy->default_options)
    Py_VISIT(value);
  for (Py_ssize_t i = 0; i < proxy->num_params; ++i)
    Py_VISIT(proxy->params[i].annotation_type);
  return 0;
}

int JITCacheProxy_clear(PyObject *obj) {
  JITCacheProxy *proxy = reinterpret_cast<JITCacheProxy *>(obj);
  Py_CLEAR(proxy->jit_fn);
  Py_CLEAR(proxy->fallback);
  Py_CLEAR(proxy->backend);
  Py_CLEAR(proxy->kernel_cache);
  Py_CLEAR(proxy->kernel_key_cache);
  Py_CLEAR(proxy->options_str);
  for (PyObject *&value : proxy->grid)
    Py_CLEAR(value);
  Py_CLEAR(proxy->stream_getter);
  Py_CLEAR(proxy->device_getter);
  Py_CLEAR(proxy->device);
  Py_CLEAR(proxy->used_global_vals);
  Py_CLEAR(proxy->pre_run_hooks);
  Py_CLEAR(proxy->launch_enter_hooks);
  Py_CLEAR(proxy->launch_exit_hooks);
  Py_CLEAR(proxy->param_name_to_idx);
  Py_CLEAR(proxy->fp_kernel);
  Py_CLEAR(proxy->fp_native_capsule);
  proxy->fp_native_ops = nullptr;
  proxy->fp_native_ctx = nullptr;
  JITCacheProxy_release_fp(proxy);
  JITCacheProxy_release_ugv(proxy);
  for (PyObject *&value : proxy->default_options)
    Py_CLEAR(value);
  for (Py_ssize_t i = 0; i < proxy->num_params; ++i)
    Py_CLEAR(proxy->params[i].annotation_type);
  return 0;
}

bool get_bool_attr(PyObject *obj, const char *name, bool *value) {
  auto attr = from_new_ref(PyObject_GetAttrString(obj, name));
  if (!attr)
    return false;
  int truth = PyObject_IsTrue(attr.ptr());
  if (truth < 0)
    return false;
  *value = truth != 0;
  return true;
}

PyObject *create_jit_cache_proxy(PyObject *, PyObject *const *args,
                                 Py_ssize_t nargs) {
  constexpr Py_ssize_t expected_nargs = 16;
  if (nargs != expected_nargs) {
    PyErr_Format(PyExc_TypeError,
                 "native_create_jit_cache_proxy expected %zd arguments",
                 expected_nargs);
    return nullptr;
  }
  if (!init_called && !init_globals())
    return nullptr;

  PyObject *params = args[10];
  if (!PyList_CheckExact(params) || !PyDict_CheckExact(args[2]) ||
      !PyDict_CheckExact(args[3]) || !PyUnicode_CheckExact(args[4]) ||
      !PyTuple_CheckExact(args[5]) || !PyDict_CheckExact(args[9]) ||
      !PyList_CheckExact(args[11]) || !PyList_CheckExact(args[12]) ||
      !PyList_CheckExact(args[13]) || !PyTuple_CheckExact(args[15]) ||
      PyTuple_GET_SIZE(args[15]) != 2) {
    PyErr_SetString(PyExc_TypeError,
                    "invalid native JIT cache proxy arguments");
    return nullptr;
  }

  Py_ssize_t num_params = PyList_GET_SIZE(params);
  JITParamMeta *param_meta = static_cast<JITParamMeta *>(
      PyMem_Calloc(num_params, sizeof(JITParamMeta)));
  if (num_params && !param_meta)
    return PyErr_NoMemory();
  auto param_name_to_idx = from_new_ref(PyDict_New());
  if (!param_name_to_idx)
    goto error;

  for (Py_ssize_t i = 0; i < num_params; ++i) {
    PyObject *param = PyList_GET_ITEM(params, i);
    auto name = from_new_ref(PyObject_GetAttrString(param, "name"));
    auto idx = from_new_ref(PyLong_FromSsize_t(i));
    if (!name || !idx ||
        PyDict_SetItem(param_name_to_idx.ptr(), name.ptr(), idx.ptr()) < 0)
      goto error;
    bool do_not_specialize = false;
    bool do_not_specialize_on_alignment = false;
    if (!get_bool_attr(param, "is_constexpr", &param_meta[i].is_constexpr) ||
        !get_bool_attr(param, "is_const", &param_meta[i].is_const) ||
        !get_bool_attr(param, "do_not_specialize", &do_not_specialize) ||
        !get_bool_attr(param, "do_not_specialize_on_alignment",
                       &do_not_specialize_on_alignment)) {
      goto error;
    }
    param_meta[i].specialize = !do_not_specialize;
    param_meta[i].align = !do_not_specialize_on_alignment;

    auto annotation =
        from_new_ref(PyObject_GetAttrString(param, "annotation_type"));
    if (!annotation)
      goto error;
    if (PyUnicode_GET_LENGTH(annotation.ptr()) != 0) {
      const char *value = PyUnicode_AsUTF8(annotation.ptr());
      if (!value)
        goto error;
      if (std::strcmp(value, "u1") == 0 || std::strncmp(value, "fp", 2) == 0 ||
          std::strncmp(value, "bf", 2) == 0)
        param_meta[i].specialize = false;
      param_meta[i].annotation_type = annotation.release().ptr();
    }
  }

  {
    auto one = from_new_ref(PyLong_FromLong(1));
    if (!one)
      goto error;

    JITCacheProxy *proxy = reinterpret_cast<JITCacheProxy *>(
        PyObject_GC_New(JITCacheProxy, &JITCacheProxyType));
    if (!proxy)
      goto error;
    proxy->vectorcall = JITCacheProxy_vectorcall;
    {
      auto nts =
          from_new_ref(PyObject_GetAttr(args[1], has_native_tensor_spec_attr));
      if (nts) {
        proxy->native_tensor_spec = PyObject_IsTrue(nts.ptr());
        if (proxy->native_tensor_spec < 0) {
          PyErr_Clear();
          proxy->native_tensor_spec = 0;
        }
      } else {
        PyErr_Clear();
        proxy->native_tensor_spec = 0;
      }
    }
    proxy->fp_kernel = nullptr;
    proxy->num_params = num_params;
    proxy->fp_vals = reinterpret_cast<uint64_t *>(
        PyMem_Calloc(num_params ? num_params : 1, sizeof(uint64_t)));
    proxy->fp_types = reinterpret_cast<PyTypeObject **>(
        PyMem_Calloc(num_params ? num_params : 1, sizeof(PyTypeObject *)));
    proxy->fp_dtypes = reinterpret_cast<PyObject **>(
        PyMem_Calloc(num_params ? num_params : 1, sizeof(PyObject *)));
    proxy->fp_class = reinterpret_cast<uint64_t *>(
        PyMem_Calloc(num_params ? num_params : 1, sizeof(uint64_t)));
    proxy->fp_opt_names = reinterpret_cast<PyObject **>(
        PyMem_Calloc(LTJ_OPT_MAX, sizeof(PyObject *)));
    proxy->fp_opt_vals = reinterpret_cast<uint64_t *>(
        PyMem_Calloc(LTJ_OPT_MAX, sizeof(uint64_t)));
    proxy->fp_opt_types = reinterpret_cast<PyTypeObject **>(
        PyMem_Calloc(LTJ_OPT_MAX, sizeof(PyTypeObject *)));
    proxy->fp_n = 0;
    proxy->fp_opt_n = 0;
    proxy->fp_had_opts = 0;
    proxy->fp_native_ops = nullptr;
    proxy->fp_native_ctx = nullptr;
    proxy->fp_native_capsule = nullptr;
    proxy->ugv_src = nullptr;
    proxy->ugv_src_n = 0;
    proxy->ugv_n = 0;
    proxy->ugv_names = nullptr;
    proxy->ugv_dicts = nullptr;
    proxy->ugv_vals = nullptr;
    if (!proxy->fp_vals || !proxy->fp_types || !proxy->fp_dtypes ||
        !proxy->fp_class || !proxy->fp_opt_names || !proxy->fp_opt_vals ||
        !proxy->fp_opt_types) {
      JITCacheProxy_release_fp(proxy);
      PyObject_GC_Del(reinterpret_cast<PyObject *>(proxy));
      goto error;
    }
    proxy->params = param_meta;
    proxy->param_name_to_idx = param_name_to_idx.release().ptr();
    for (Py_ssize_t i = 0; i < 2; ++i) {
      proxy->default_options[i] = PyTuple_GET_ITEM(args[15], i);
      Py_INCREF(proxy->default_options[i]);
    }
    // default_options has 3 slots but this fork uses only 2 (no fpsan); the
    // third must be NULL because traverse/clear iterate the whole array.
    proxy->default_options[2] = nullptr;

    PyObject **fields[] = {
        &proxy->jit_fn,
        &proxy->fallback,
        &proxy->backend,
        &proxy->kernel_cache,
        &proxy->kernel_key_cache,
        &proxy->options_str,
        &proxy->stream_getter,
        &proxy->device_getter,
        &proxy->device,
        &proxy->used_global_vals,
        &proxy->pre_run_hooks,
        &proxy->launch_enter_hooks,
        &proxy->launch_exit_hooks,
    };
    int arg_indices[] = {14, 0, 1, 2, 3, 4, 6, 7, 8, 9, 11, 12, 13};
    for (size_t i = 0; i < sizeof(fields) / sizeof(fields[0]); ++i) {
      *fields[i] = args[arg_indices[i]];
      Py_INCREF(*fields[i]);
    }
    Py_ssize_t grid_size = PyTuple_GET_SIZE(args[5]);
    for (Py_ssize_t i = 0; i < 3; ++i) {
      proxy->grid[i] = i < grid_size ? PyTuple_GET_ITEM(args[5], i) : one.ptr();
      Py_INCREF(proxy->grid[i]);
    }
    PyObject_GC_Track(proxy);
    return reinterpret_cast<PyObject *>(proxy);
  }

error:
  for (Py_ssize_t i = 0; i < num_params; ++i)
    Py_XDECREF(param_meta[i].annotation_type);
  PyMem_Free(param_meta);
  return nullptr;
}

void init_jit_cache_proxy_type() {
  JITCacheProxyType.tp_name = "triton._C.libtriton._JITCacheProxy";
  JITCacheProxyType.tp_basicsize = sizeof(JITCacheProxy);
  JITCacheProxyType.tp_flags =
      Py_TPFLAGS_DEFAULT | Py_TPFLAGS_HAVE_VECTORCALL | Py_TPFLAGS_HAVE_GC;
  JITCacheProxyType.tp_vectorcall_offset = offsetof(JITCacheProxy, vectorcall);
  JITCacheProxyType.tp_call = PyVectorcall_Call;
  JITCacheProxyType.tp_dealloc = JITCacheProxy_dealloc;
  JITCacheProxyType.tp_traverse = JITCacheProxy_traverse;
  JITCacheProxyType.tp_clear = JITCacheProxy_clear;
}

PyObject *native_jit_cache_stats(PyObject *, PyObject *) {
  return Py_BuildValue("{s:K,s:K,s:K,s:K}", "exact_hits", g_exact_hits,
                       "structural_hits", g_structural_hits, "miss_packs",
                       g_miss_packs, "fallback_calls", g_fallback_calls);
}

PyObject *native_jit_cache_reset_stats(PyObject *, PyObject *) {
  g_exact_hits = 0;
  g_structural_hits = 0;
  g_miss_packs = 0;
  g_fallback_calls = 0;
  Py_RETURN_NONE;
}

static PyMethodDef module_methods[] = {
    {"native_specialize_impl", (PyCFunction)specialize_impl, METH_FASTCALL,
     nullptr},
    {"native_create_jit_cache_proxy", (PyCFunction)create_jit_cache_proxy,
     METH_FASTCALL, nullptr},
    {"native_jit_cache_stats", (PyCFunction)native_jit_cache_stats, METH_NOARGS,
     "Return native JIT-cache dispatch hit counters"},
    {"native_jit_cache_reset_stats", (PyCFunction)native_jit_cache_reset_stats,
     METH_NOARGS, "Reset native JIT-cache dispatch hit counters"},
    {nullptr, nullptr, 0, nullptr} // sentinel
};

} // anonymous namespace

void init_native_specialize(pybind11::module &m) {
  init_jit_cache_proxy_type();
  if (PyType_Ready(&JITCacheProxyType) < 0)
    throw py::error_already_set();
  // add functions to module
  PyModule_AddFunctions(m.ptr(), module_methods);
}
