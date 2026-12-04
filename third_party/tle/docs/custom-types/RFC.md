# TLE Custom Struct/Array Types

Status: implemented in `triton.experimental.tle.language`.

## 1. Motivation

Kernels often need a small bundle of related arguments: a data pointer plus its
shape/stride metadata, a descriptor, a workspace, or a set of counters. Passing
them as a long argument list is noisy; passing them by reference keeps the
kernel signature stable and lets the device update state in place.

`ctypes` already describes C layouts exactly. This feature reuses that
description on the host and gives the kernel typed field/element access over the
same bytes.

## 2. Host API

```python
import ctypes
import triton
import triton.language as tl
import triton.experimental.tle.language as tle


@tle.struct_type
class Params(ctypes.Structure):
    _fields_ = [
        ("n", ctypes.c_int32),
        ("data", ctypes.POINTER(ctypes.c_float)),
        ("stats", ctypes.c_int32 * 4),
    ]
```

`@tle.struct_type` records the ctypes layout (field names, Triton field types,
byte offsets, size, alignment) and adds:

- `Params._triton_struct_type` — the `_struct_type` object
- `Params.tle_signature` — a stable string for the kernel argument
- `Params.to_device(device=None, buffer=None)` — upload helper

`tle.to_device(instance, device)` returns a `tle.StructView`:

- `.buffer` — a device `uint8` tensor holding the bytes
- `.signature` — the same signature string
- `.to_host()` / `tle.from_device(view)` — copy back to a ctypes instance

## 3. Kernel API

The kernel receives the byte buffer and the signature as a `tl.constexpr`:

```python
@triton.jit
def kernel(buf, S: tl.constexpr, out, BLOCK: tl.constexpr):
    view = tle.struct_ptr(buf, S)

    n = view.n                       # scalar field
    x = tl.load(view.data + offs)    # pointer field
    view.n = n + 1                   # scalar field store
    view.stats[pid] = n              # array element store
```

`tle.struct_ptr(buf, S)` reinterprets the byte pointer as a typed view. Field and
element access then uses ordinary Python attribute/subscript syntax.

Supported field types:

- fixed-width C scalars (`int8`..`int64`, `uint8`..`uint64`, `fp16`/`bf16`/
  `fp32`/`fp64`, `bool`)
- pointers (`ctypes.POINTER(T)`, `ctypes.c_void_p`)
- fixed-size arrays
- nested structs (by value)

Aggregate values are never SSA values: a struct/array is always accessed through
the byte buffer. Assigning to an aggregate field or element is rejected.

## 4. Lowering

The feature has no IR dialect and no backend pass. The TLE Python frontend
lowers access directly to ordinary Triton operations:

| Access | Lowering |
| --- | --- |
| `view.field` (scalar) | `tt.addptr` to `offsetof(field)`, `tt.cast` to `*field_ty`, `tt.load` |
| `view.field = v` | same address, `tt.cast`, `tt.store` |
| `view.arr[i]` | `base + i * sizeof(element)`, `tt.cast`, `tt.load` |
| pointer field | load/store the pointer-sized integer, `tt.cast` between `i64` and pointer |

Because everything is ordinary pointer arithmetic, the feature works on any
backend that can compile `tt.addptr`/`tt.cast`/`tt.load`/`tt.store`. There is no
`!tile.struct` type, no `tile-lower-structs` pass, and no FLIR dependency.

The only frontend integration is a small patch installed when the TLE language
package is imported: Triton's AST code generator rejects `x.attr = v` and
`x[i] = v` before consulting the object, so TLE wraps those two methods to
handle its pointer views and delegates everything else to the original code.
Loads need no patch: `visit_Attribute`/`visit_Subscript_Load` already dispatch to
the object's `__getattr__`/`__getitem__`.

## 5. Layout and signatures

The host layout is authoritative. `_struct_layout` reads `_fields_` and
`ctypes.sizeof`/`ctypes.alignment`; field offsets come from the ctypes
descriptors. The signature format is self-contained and comma-free (some
launchers split argument signatures on commas):

```text
struct<Params>{n:i32@0;data:*fp32@8;stats:array<i32[4]>@16};size=32;align=8
```

`tle.parse_signature` reconstructs the type. `tle.struct_signature(Params)` is
the stable string to pass as a `tl.constexpr`.

Safety checks:

- host and target pointer sizes must match (64-bit);
- both must be little-endian;
- bitfields are rejected;
- only fixed-width ctypes scalars, pointers, arrays, and nested structs are
  accepted.

## 6. Files

- `python/triton/experimental/tle/language/custom_types.py` — implementation
- `python/test/tle/unit/test_custom_types.py` — frontend, compile, and runtime tests
- `python/tutorials/tle/11-struct-types.py` — end-to-end tutorial
- this document

The workflows for the supported backends run the pytest module and the tutorial.

## 7. Limitations and future work

- Aggregate assignment (`view.inner = ...`, `view.arr = ...`) is rejected; write
  scalar fields or elements instead.
- Passing a pointer-sized field is supported as an integer round-trip, so a
  pointer field must be pointer-sized on the target (64-bit here).
- Dynamic indices are cast to `i64` before scaling. Vector indices work for
  scalar/pointer elements; aggregate element access with a vector index is not a
  meaningful single value and is not special-cased.
- The host-side `StructView` is a convenience wrapper; kernels take the raw
  byte buffer plus the signature, so no native argument-specialization hook is
  needed.
