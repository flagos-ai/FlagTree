from types import SimpleNamespace

import numpy as np
import pytest
import torch

import triton
import triton.language as tl
from triton import CompilationError
from triton.tools.tensor_descriptor import TensorDescriptor


@triton.jit
def _metax_descriptor_transfer(A, B, X, Y, I, M, N, STRIDE, HOST: tl.constexpr, OP: tl.constexpr,
                               PADDING: tl.constexpr):
    height: tl.constexpr = 1 if OP == "gather" or OP == "scatter" else 16
    if HOST:
        a, b = A, B
    else:
        a = tl.make_tensor_descriptor(X, [M, N], [STRIDE, 1], [height, 64], padding_option=PADDING)
        b = tl.make_tensor_descriptor(Y, [M, N], [STRIDE, 1], [height, 64], padding_option=PADDING)
    rows, cols = tl.arange(0, 16), tl.arange(0, 64)
    if OP == "load":
        value = a.load([-8, 32])
        tl.store(Y + rows[:, None] * 64 + cols[None, :], value)
    elif OP == "store":
        value = tl.load(X + rows[:, None] * 64 + cols[None, :])
        b.store([-8, 32], value)
    elif OP == "gather":
        indices = tl.load(I + rows)
        value = a.gather(indices, 32)
        tl.store(Y + rows[:, None] * 64 + cols[None, :], value)
    elif OP == "scatter":
        indices = tl.load(I + rows)
        value = tl.load(X + rows[:, None] * 64 + cols[None, :])
        b.scatter(value, indices, 32)
    else:
        offsets = [tl.program_id(0) * 16, tl.program_id(1) * 64]
        b.store(offsets, a.load(offsets))


@pytest.mark.parametrize("dtype,operation,padding", [
    pytest.param(dtype, op, pad, id=f"{name}-{op}-{pad}")
    for dtype, name in ((tl.float8e4nv, "fp8_e4m3fn"), (tl.float8e5, "fp8_e5m2"), (tl.uint8, "packed_fp4_uint8"),
                        (tl.int32, "packed_fp4_int32"))
    for op, pad in ([(op, pad)
                     for op in ("load", "gather", "roundtrip")
                     for pad in ("zero", "nan")] + [("store", "zero"), ("scatter", "zero")])
    if not dtype.is_int() or pad == "zero"
])
@pytest.mark.parametrize("host", [False, True])
def test_tensor_descriptor_transfer(dtype, host, operation, padding, metax_device):
    from triton.runtime.interpreter import _decode_float_to_fp64

    m, n, stride, guard = 37, 80, 96, 32
    rng = np.random.default_rng(20261025)
    elem_bytes = dtype.primitive_bitwidth // 8
    bits = np.resize(np.arange(256, dtype=np.uint8), m * stride * elem_bytes)
    rng.shuffle(bits)
    torch_dtype = {
        tl.float8e4nv: torch.float8_e4m3fn, tl.float8e5: torch.float8_e5m2, tl.uint8: torch.uint8, tl.int32: torch.int32
    }[dtype]
    x = torch.from_numpy(bits).to(metax_device).view(torch_dtype)
    raw = torch.full(((m * stride + 2 * guard) * elem_bytes, ), 165, dtype=torch.uint8, device=metax_device)
    y = raw[guard * elem_bytes:-guard * elem_bytes].view(torch_dtype)
    indices = np.array([-2, 0, 2, 5, 7, 9, 11, 13, 15, 17, 23, 29, 34, 36, 37, 41], dtype=np.int32)
    index_tensor = torch.from_numpy(indices).to(metax_device)
    height = 1 if operation in ("gather", "scatter") else 16
    a = TensorDescriptor(x, [m, n], [stride, 1], [height, 64], padding) if host else None
    b = TensorDescriptor(y, [m, n], [stride, 1], [height, 64], padding) if host else None
    grid = (triton.cdiv(m, 16), triton.cdiv(n, 64)) if operation == "roundtrip" else (1, )
    kernel = _metax_descriptor_transfer[grid](a, b, x, y, index_tensor, m, n, stride, host, operation, padding,
                                              num_warps=4)
    expected = np.full(raw.numel(), 165, dtype=np.uint8)
    nan_mask = np.zeros(raw.numel(), dtype=bool)
    for row in range(16 if operation != "roundtrip" else m):
        for col in range(64 if operation != "roundtrip" else n):
            if operation in ("load", "gather"):
                src_row = row - 8 if operation == "load" else int(indices[row])
                dst = (guard + row * 64 + col) * elem_bytes
                if 0 <= src_row < m and col + 32 < n:
                    src = (src_row * stride + col + 32) * elem_bytes
                    expected[dst:dst + elem_bytes] = bits[src:src + elem_bytes]
                else:
                    expected[dst:dst + elem_bytes] = 0
                    nan_mask[dst:dst + elem_bytes] = padding == "nan"
            elif operation in ("store", "scatter"):
                dst_row = row - 8 if operation == "store" else int(indices[row])
                if 0 <= dst_row < m and col + 32 < n:
                    dst = (guard + dst_row * stride + col + 32) * elem_bytes
                    src = (row * 64 + col) * elem_bytes
                    expected[dst:dst + elem_bytes] = bits[src:src + elem_bytes]
            else:
                src = (row * stride + col) * elem_bytes
                dst = guard * elem_bytes + src
                expected[dst:dst + elem_bytes] = bits[src:src + elem_bytes]
    actual = raw.cpu().numpy()
    np.testing.assert_array_equal(actual[~nan_mask], expected[~nan_mask])
    if padding == "nan":
        assert np.isnan(_decode_float_to_fp64(actual[nan_mask], dtype)).all()
    assert "tt.make_tensor_descriptor" not in kernel.asm["ttir"]
    assert "tt.descriptor_" not in kernel.asm["ttir"]
    assert "tt.fp_to_fp" not in kernel.asm["ttir"]


@pytest.mark.parametrize("dtype", [tl.float8e4nv, tl.float8e5])
def test_tensor_descriptor_diagnostic(dtype, metax_device, fresh_triton_cache):
    raw = torch.empty((4096, ), dtype=torch.uint8, device=metax_device)
    tensor = triton.reinterpret(raw, dtype)
    output = triton.reinterpret(torch.empty_like(raw), dtype)
    with pytest.warns(UserWarning, match="non-native synchronous pointer"):
        _metax_descriptor_transfer[(1, )](None, None, tensor, output, raw, 64, 64, 64, False, "load", "zero",
                                          num_warps=4)


@triton.jit
def _metax_descriptor_rank(A, B, X, Y, HOST: tl.constexpr, SHAPE: tl.constexpr, STRIDES: tl.constexpr,
                           BLOCK: tl.constexpr, RANK: tl.constexpr):
    if HOST:
        a, b = A, B
    else:
        a = tl.make_tensor_descriptor(X, SHAPE, STRIDES, BLOCK)
        b = tl.make_tensor_descriptor(Y, SHAPE, STRIDES, BLOCK)
    if RANK == 1:
        offsets = [0]
    elif RANK == 3:
        offsets = [0, 0, 0]
    else:
        offsets = [0, 0, 0, 0, 0]
    b.store(offsets, a.load(offsets))


@pytest.mark.parametrize("dtype", [tl.float8e4nv, tl.float8e5])
@pytest.mark.parametrize("host", [False, True])
@pytest.mark.parametrize("shape,strides,block", [
    ((47, ), (1, ), (64, )),
    ((3, 5, 19), (160, 32, 1), (4, 8, 32)),
    ((2, 3, 2, 3, 17), (576, 192, 96, 32, 1), (2, 4, 2, 4, 32)),
])
def test_fp8_descriptor_rank(dtype, host, shape, strides, block, metax_device):
    count = shape[0] * strides[0]
    bits = (np.arange(count, dtype=np.uint32) * 73 + 41).astype(np.uint8)
    torch_dtype = torch.float8_e4m3fn if dtype == tl.float8e4nv else torch.float8_e5m2
    source = torch.full((count + 64, ), 165, dtype=torch.uint8, device=metax_device)
    source[32:-32] = torch.from_numpy(bits).to(metax_device)
    raw = torch.full_like(source, 165)
    x, y = source[32:-32].view(torch_dtype), raw[32:-32].view(torch_dtype)
    a = TensorDescriptor(x, list(shape), list(strides), list(block)) if host else None
    b = TensorDescriptor(y, list(shape), list(strides), list(block)) if host else None
    _metax_descriptor_rank[(1, )](a, b, x, y, host, shape, strides, block, len(shape), num_warps=4)
    expected = np.full(raw.numel(), 165, dtype=np.uint8)
    indices = np.indices(shape).reshape(len(shape), -1)
    offsets = (indices * np.array(strides)[:, None]).sum(axis=0)
    expected[32 + offsets] = bits[offsets]
    np.testing.assert_array_equal(raw.cpu().numpy(), expected)


@pytest.mark.parametrize("dtype", [tl.float8e4nv, tl.float8e5])
def test_fp8_descriptor_runtime_shape(dtype, metax_device):
    torch_dtype = torch.float8_e4m3fn if dtype == tl.float8e4nv else torch.float8_e5m2
    kernels = []
    for m, n, stride in ((37, 80, 96), (31, 64, 112)):
        bits = (np.arange(m * stride, dtype=np.uint32) * 73 + 41).astype(np.uint8)
        x = torch.from_numpy(bits).to(metax_device).view(torch_dtype)
        raw = torch.full((m * stride + 64, ), 165, dtype=torch.uint8, device=metax_device)
        y = raw[32:-32].view(torch_dtype)
        a = TensorDescriptor(x, [m, n], [stride, 1], [16, 64])
        b = TensorDescriptor(y, [m, n], [stride, 1], [16, 64])
        index = torch.empty((16, ), dtype=torch.int32, device=metax_device)
        k = _metax_descriptor_transfer[(triton.cdiv(m, 16), triton.cdiv(n, 64))](a, b, x, y, index, m, n, stride, True,
                                                                                 "roundtrip", "zero", num_warps=4)
        kernels.append(k.hash)
        expected = np.full(raw.numel(), 165, dtype=np.uint8)
        view = expected[32:-32].reshape(m, stride)
        view[:, :n] = bits.reshape(m, stride)[:, :n]
        np.testing.assert_array_equal(raw.cpu().numpy(), expected)
    assert kernels[0] == kernels[1]


@triton.jit
def _metax_descriptor_invalid(X, KIND: tl.constexpr):
    rows: tl.constexpr = 16 if KIND == "block" else 1
    desc = tl.make_tensor_descriptor(X, [64, 64], [64, 1], [rows, 64])
    if KIND == "block":
        desc.gather(tl.arange(0, 16), 0)
    else:
        indices = tl.full((2, 8), 0, tl.int32)
        value = tl.full((16, 64), 0, X.dtype.element_ty)
        desc.scatter(value, indices, 0)


@pytest.mark.parametrize("dtype", [tl.float8e4nv, tl.float8e5])
@pytest.mark.parametrize("kind,error", [("block", "descriptor block must have 1 row"),
                                        ("indices", "x offsets must be 1D")])
def test_fp8_descriptor_invalid(dtype, kind, error):
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource

    source = ASTSource(_metax_descriptor_invalid, {"X": f"*{dtype}"}, constexprs={"KIND": kind})
    with pytest.raises(CompilationError, match=error):
        triton.compile(source, target=GPUTarget("maca", 80, 64), options={"num_warps": 4})


@pytest.mark.parametrize("nested", [False, True])
def test_tensor_descriptor_launcher(nested):
    from triton.backends.metax import driver
    from triton.runtime.build import compile_module_from_src

    a = SimpleNamespace(base=0, shape=[37, 64], strides=[80, 1], padding="nan")
    b = SimpleNamespace(base=0, shape=[259], strides=[1], padding="zero")
    a_type = "tensordesc<fp8e5[16,64]>"
    signature = {0: (a_type, "i32") if nested else a_type, 1: "constexpr", 2: "fp32", 3: "tensordesc<fp8e4nv[64]>"}
    metadata = (0, 1, 1, 0, 0, None, None, (4, 1, 0, 1, 1, 1), None, None, None)
    args = ((a, 7) if nested else a, "constant", 1.25, b)
    packed_a = [0, 37, 64, 80, 1, True, 37, 64, 80, 1]
    packed_b = [0, 259, 1, False, 259, 1]
    expected = [tuple([*packed_a, 7])] if nested else packed_a
    capture = driver._wrap_tensor_descriptors(lambda *values: values, signature)
    assert capture(*metadata, *args) == (*metadata, *expected, "constant", 1.25, *packed_b)
    with pytest.raises(TypeError, match="MetaX launcher expected"):
        capture(*metadata, *args[:-1])

    # Exercise the generated C parser without a GPU: null bases and a zero grid.
    source = driver.make_launcher({}, signature, {})
    module = compile_module_from_src(source, "__triton_launcher", include_dirs=driver.hdrmaca_dirs(),
                                     library_dirs=driver.library_dirs(), libraries=["mcruntime"])
    launch = driver._wrap_tensor_descriptors(module.launch, signature)
    assert launch(*metadata, *args) is None
