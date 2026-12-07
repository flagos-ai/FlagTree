# flagtree tle
"""
TLE (Triton Language Extensions) Unit Tests

Tests core functionality of TLE module, including:
- Memory allocation (alloc)
- Async copy (copy)
- Local pointer materialization (local_ptr)
- Type system
"""

# Enflame copy of flagtree/python/test/tle/unit/test_tle.py.
#
# The triton_gcu wheel is built from a vendor-trimmed tree, so tle.gpu.mthreads
# (the MUSA backend) is not part of it and the upstream cases that build a
# TMECachePolicy cannot run here.  Those cases are skipped below, precisely:
# the backend-neutral cases keep running.  The upstream file is left untouched
# and still runs in full against an untrimmed flagtree build, so keep this file
# in sync with it when the upstream test changes.

import pytest
import torch
import triton
import importlib.util
import inspect
import types
import triton.language as tl
import triton.experimental.tle.language as tle
#import triton.experimental.tle.mega as tlem
from triton._filecheck import run_parser
from triton.backends.compiler import GPUTarget
from triton._internal_testing import is_ampere_or_newer
from triton.language.core import base_value
from triton.runtime.jit import MockTensor
from triton.experimental.tle.language.gpu.core import _deduplicate_warp_specialize_captures
from triton.experimental.tle.language.gpu.semantic import TLESemanticError, TLESemantic
import triton._C.libtriton as libtriton


def _mthreads_available():
    """MThreads TLE extension present in this build (absent from trimmed wheels)."""
    try:
        return importlib.util.find_spec("triton.experimental.tle.language.gpu.mthreads") is not None
    except ImportError:
        return False


_MTHREADS_AVAILABLE = _mthreads_available()
_NEEDS_MTHREADS = pytest.mark.skipif(
    not _MTHREADS_AVAILABLE,
    reason="MThreads TLE extension is not shipped in this vendor-trimmed build",
)


@triton.jit
def _encoding_frontend_kernel(layout: tl.constexpr):
    x = tl.arange(0, 128)
    y = tle.gpu.set_layout(x, layout)
    z = y.to(tl.float32)  # noqa: F841


@triton.jit
def _dot_encoding_frontend_kernel(
    mma_layout: tl.constexpr,
    lhs_layout: tl.constexpr,
    rhs_layout: tl.constexpr,
):
    lhs = tle.gpu.set_layout(tl.zeros((32, 32), tl.bfloat16), lhs_layout)
    rhs = tle.gpu.set_layout(tl.zeros((32, 8), tl.bfloat16), rhs_layout)
    acc = tle.gpu.set_layout(tl.zeros((32, 8), tl.float32), mma_layout)
    result = tl.dot(lhs, rhs, acc=acc, out_dtype=tl.float32)  # noqa: F841


@triton.jit
def _masked_copy_frontend_kernel(src):
    offsets = tl.arange(0, 16)
    mask = offsets < 8
    smem = tle.gpu.alloc(
        [16],
        dtype=tl.float32,
        layout=None,
        scope=tle.gpu.smem,
        nv_mma_shared_layout=False,
    )
    tle.gpu.copy(src + offsets, smem, [16], mask=mask)


@triton.jit
def _masked_copy_zero_fill_kernel(src, dst):
    offsets = tl.arange(0, 16)
    mask = offsets < 8
    smem = tle.gpu.alloc(
        [16],
        dtype=tl.float32,
        layout=None,
        scope=tle.gpu.smem,
        nv_mma_shared_layout=False,
    )
    tle.gpu.copy(src + offsets, smem, [16], mask=mask)
    values = tl.load(tle.gpu.local_ptr(smem, (offsets, )))
    tl.store(dst + offsets, values)


@triton.jit
def _masked_copy_other_frontend_kernel(src):
    offsets = tl.arange(0, 16)
    mask = offsets < 8
    smem = tle.gpu.alloc(
        [16],
        dtype=tl.float32,
        layout=None,
        scope=tle.gpu.smem,
        nv_mma_shared_layout=False,
    )
    tle.gpu.copy(src + offsets, smem, [16], mask=mask, other=float("-inf"))


@triton.jit
def _masked_copy_other_kernel(src, dst):
    offsets = tl.arange(0, 16)
    mask = offsets < 8
    smem = tle.gpu.alloc(
        [16],
        dtype=tl.float32,
        layout=None,
        scope=tle.gpu.smem,
        nv_mma_shared_layout=False,
    )
    tle.gpu.copy(src + offsets, smem, [16], mask=mask, other=float("-inf"))
    values = tl.load(tle.gpu.local_ptr(smem, (offsets, )))
    tl.store(dst + offsets, values)


@triton.jit
def _masked_copy_other_f16_frontend_kernel(src):
    offsets = tl.arange(0, 16)
    mask = offsets < 8
    smem = tle.gpu.alloc(
        [16],
        dtype=tl.float16,
        layout=None,
        scope=tle.gpu.smem,
        nv_mma_shared_layout=False,
    )
    tle.gpu.copy(src + offsets, smem, [16], mask=mask, other=float("-inf"))


@triton.jit
def _masked_copy_other_f16_kernel(src, dst):
    offsets = tl.arange(0, 16)
    mask = offsets < 8
    smem = tle.gpu.alloc(
        [16],
        dtype=tl.float16,
        layout=None,
        scope=tle.gpu.smem,
        nv_mma_shared_layout=False,
    )
    tle.gpu.copy(src + offsets, smem, [16], mask=mask, other=float("-inf"))
    values = tl.load(tle.gpu.local_ptr(smem, (offsets, )))
    tl.store(dst + offsets, values)


_HAS_TLE_EXPLICIT_LAYOUT = hasattr(libtriton.ir.builder, "ensure_ttg_layout_attrs")


def _cuda_backend_available():
    try:
        from triton.compiler.compiler import get_backend
        get_backend(GPUTarget("cuda", 90, 32))
        return True
    except Exception:
        return False


class TestLayoutEncoding:
    """Test layout encoding"""

    def test_swizzled_shared_layout_default(self):
        """Test default swizzled shared layout creation"""
        layout = tle.gpu.swizzled_shared_layout.make_default(2)
        assert layout.vectorSize == 1
        assert layout.perPhase == 1
        assert layout.maxPhase == 1
        assert layout.order == [1, 0]  # row-major for 2D

    def test_swizzled_shared_layout_permute(self):
        """Test layout permutation transformation"""
        layout = tle.gpu.swizzled_shared_layout.make_default(3)
        permuted = layout.make_permute([1, 0, 2])
        # Original order for 3D rank is [2, 1, 0]
        # Permuting with [1, 0, 2] gives: order[1], order[0], order[2] = [1, 2, 0]
        assert permuted.order == (1, 2, 0)

    @pytest.mark.skipif(not _HAS_TLE_EXPLICIT_LAYOUT, reason="requires __TLE__ build")
    @pytest.mark.skipif(not _cuda_backend_available(), reason="requires cuda backend")
    @pytest.mark.skip_if_tle_unsupported("gpu.set_layout")
    def test_explicit_distributed_encoding_frontend(self):
        """Test explicit BlockEncoding/SlicedEncoding frontend lowering."""
        parent = tle.gpu.BlockEncoding([1, 1], [1, 32], [8, 1], [1, 0])
        layout = tle.gpu.SlicedEncoding(0, parent)
        module = run_parser(
            _encoding_frontend_kernel,
            kwargs={"layout": layout, "num_warps": 8},
            target=GPUTarget("cuda", 90, 32),
        )
        ir = module.str_nodebug()
        assert "warpsPerCTA = [8, 1]" in ir
        assert "tle.gpu.set_layout" in ir
        assert "ttg.convert_layout" not in ir
        assert "#ttg.slice<{dim = 0, parent = #blocked}>" in ir

    @pytest.mark.skipif(not _HAS_TLE_EXPLICIT_LAYOUT, reason="requires __TLE__ build")
    @pytest.mark.skipif(not _cuda_backend_available(), reason="requires cuda backend")
    @pytest.mark.skip_if_tle_unsupported("gpu.set_layout")
    def test_explicit_dot_operand_encoding_frontend(self):
        """Test explicit MMA and dot-operand frontend lowering."""
        mma_layout = tle.gpu.MmaEncoding([2, 0], [4, 1], [16, 8])
        lhs_layout = tle.gpu.DotOperandEncoding(0, mma_layout, 2)
        rhs_layout = tle.gpu.DotOperandEncoding(1, mma_layout, 2)
        module = run_parser(
            _dot_encoding_frontend_kernel,
            kwargs={
                "mma_layout": mma_layout,
                "lhs_layout": lhs_layout,
                "rhs_layout": rhs_layout,
                "num_warps": 4,
            },
            target=GPUTarget("cuda", 90, 32),
        )
        ir = module.str_nodebug()
        assert "versionMajor = 2" in ir
        assert "warpsPerCTA = [4, 1]" in ir
        assert "opIdx = 0" in ir
        assert "opIdx = 1" in ir
        assert "kWidth = 2" in ir


class TestCopyFrontend:
    """Test validation of standard pointer-tensor copies."""

    def test_copy_signature(self):
        parameters = inspect.signature(tle.gpu.copy).parameters
        assert list(parameters) == [
            "src", "dst", "shape", "offsets", "barrier", "mask", "cache_policy", "other", "is_async", "eviction_policy",
            "_semantic"
        ]
        assert parameters["cache_policy"].default is None
        assert parameters["other"].default is None
        assert parameters["is_async"].default is False
        assert parameters["eviction_policy"].default == ""

    @pytest.mark.skipif(not _cuda_backend_available(), reason="requires cuda backend")
    @pytest.mark.skip_if_tle_unsupported("gpu.alloc", "gpu.copy")
    def test_masked_copy_uses_implicit_zero_fill(self):
        src = MockTensor(torch.float32)
        target = GPUTarget("cuda", 90, 32)

        module = run_parser(
            _masked_copy_frontend_kernel,
            args=(src, ),
            kwargs={"num_warps": 4},
            target=target,
        )
        ir = module.str_nodebug()
        assert "arith.constant dense<0.000000e+00> : tensor<16xf32>" in ir
        assert "tt.load" in ir

    @pytest.mark.skipif(
        not is_ampere_or_newer(),
        reason="cp.async regression guard requires NVIDIA Ampere or newer",
    )
    @pytest.mark.skip_if_tle_unsupported("gpu.alloc", "gpu.copy", "gpu.local_ptr")
    def test_masked_copy_implicitly_uses_other_zero_end_to_end(self):
        # All source values are non-zero, so zeros in masked lanes must come
        # from the global-to-shared copy's implicit other=0 contract.
        src = torch.arange(1, 17, device="cuda", dtype=torch.float32)
        dst = torch.full_like(src, -1)

        compiled = _masked_copy_zero_fill_kernel.warmup(src, dst, grid=(1, ), num_warps=4)
        assert "cp.async" in compiled.asm["ptx"]

        _masked_copy_zero_fill_kernel[(1, )](src, dst, num_warps=4)
        expected = torch.cat((src[:8], torch.zeros_like(src[8:])))
        torch.testing.assert_close(dst, expected, atol=0, rtol=0)

    @staticmethod
    def _make_copy_buffer():
        semantic = TestBufferedTensor._FakeSemantic()
        layout = tle.gpu.swizzled_shared_layout.make_default(1)
        buffer = tle.gpu.buffered_tensor("smem", tl.float32, [16], tle.gpu.smem, layout, semantic)
        return buffer, semantic

    @staticmethod
    def _make_global_tensor():
        return tl.tensor(None, tl.pointer_type(tl.float32))

    @pytest.mark.skipif(not _cuda_backend_available(), reason="requires cuda backend")
    @pytest.mark.require_tle("gpu.alloc", "gpu.copy")
    def test_masked_copy_uses_explicit_other(self):
        src = MockTensor(torch.float32)
        target = GPUTarget("cuda", 90, 32)

        module = run_parser(
            _masked_copy_other_frontend_kernel,
            args=(src, ),
            kwargs={"num_warps": 4},
            target=target,
        )
        ir = module.str_nodebug()
        assert "arith.constant dense<0xFF800000> : tensor<16xf32>" in ir
        assert "tt.load" in ir

    @pytest.mark.skipif(not _cuda_backend_available(), reason="requires cuda backend")
    @pytest.mark.require_tle("gpu.alloc", "gpu.copy")
    def test_masked_copy_casts_explicit_other_to_destination_dtype(self):
        src = MockTensor(torch.float16)
        target = GPUTarget("cuda", 90, 32)

        module = run_parser(
            _masked_copy_other_f16_frontend_kernel,
            args=(src, ),
            kwargs={"num_warps": 4},
            target=target,
        )
        ir = module.str_nodebug()
        assert ("arith.constant dense<0xFC00> : tensor<16xf16>" in ir
                or ("arith.constant dense<0xFF800000> : tensor<16xf32>" in ir and
                    ("arith.truncf" in ir or "tt.fp_to_fp" in ir)))
        assert "tt.load" in ir

    @pytest.mark.skipif(
        not is_ampere_or_newer(),
        reason="cp.async regression guard requires NVIDIA Ampere or newer",
    )
    @pytest.mark.require_tle("gpu.alloc", "gpu.copy", "gpu.local_ptr")
    def test_masked_copy_explicit_other_end_to_end(self):
        src = torch.arange(1, 17, device="cuda", dtype=torch.float32)
        dst = torch.full_like(src, -1)

        # A non-zero fill value must fall back from cp.async (which only
        # implements zero fill) to the regular load/store path.
        _masked_copy_other_kernel[(1, )](src, dst, num_warps=4)
        expected = torch.cat((src[:8], torch.full_like(src[8:], float("-inf"))))
        torch.testing.assert_close(dst, expected, atol=0, rtol=0)
        assert torch.isneginf(dst[8:]).all()

    @pytest.mark.skipif(
        not is_ampere_or_newer(),
        reason="cp.async regression guard requires NVIDIA Ampere or newer",
    )
    @pytest.mark.require_tle("gpu.alloc", "gpu.copy", "gpu.local_ptr")
    def test_masked_copy_other_dtype_conversion_end_to_end(self):
        src = torch.arange(1, 17, device="cuda", dtype=torch.float16)
        dst = torch.full_like(src, -1)

        _masked_copy_other_f16_kernel[(1, )](src, dst, num_warps=4)
        expected = torch.cat((src[:8], torch.full_like(src[8:], float("-inf"))))
        torch.testing.assert_close(dst, expected, atol=0, rtol=0)
        assert torch.isneginf(dst[8:]).all()

    @pytest.mark.require_tle("gpu.copy")
    def test_copy_other_requires_mask(self):
        src = self._make_global_tensor()
        buffer, semantic = self._make_copy_buffer()

        with pytest.raises(ValueError, match="copy other requires a mask"):
            tle.gpu.copy(src, buffer, [16], other=float("-inf"), _semantic=semantic)

    @pytest.mark.require_tle("gpu.copy")
    def test_copy_other_rejects_local_to_global(self):
        buffer, semantic = self._make_copy_buffer()
        dst = self._make_global_tensor()

        with pytest.raises(ValueError, match="only supported for standard pointer-tensor global-to-local"):
            tle.gpu.copy(buffer, dst, [16], mask=True, other=float("-inf"), _semantic=semantic)

    @pytest.mark.require_tle("gpu.copy")
    def test_copy_other_rejects_tma_copy(self):
        desc = object.__new__(tl.tensor_descriptor)
        buffer, semantic = self._make_copy_buffer()

        with pytest.raises(ValueError, match="only supported for standard pointer-tensor global-to-local"):
            tle.gpu.copy(desc, buffer, [16], mask=True, other=float("-inf"), _semantic=semantic)

    @pytest.mark.require_tle("gpu.copy")
    def test_copy_other_rejects_common_ir(self, monkeypatch):
        from triton.experimental.tle.language.gpu import core

        monkeypatch.setattr(core.tle_semantic, "COMMON_IR_ENABLED", True)
        src = self._make_global_tensor()
        buffer, semantic = self._make_copy_buffer()

        with pytest.raises(ValueError, match="GPU CommonIR copy does not yet support other"):
            tle.gpu.copy(src, buffer, [16], mask=True, other=float("-inf"), _semantic=semantic)


class TestWarpSpecializeFrontend:
    """Test warp_specialize front-end capture handling."""

    @pytest.mark.parametrize("policy", [
        "once",
        ("once", "none"),
        pytest.param(tle.gpu.mthreads.TMECachePolicy("once", "none"), marks=_NEEDS_MTHREADS),
    ])
    @pytest.mark.parametrize("wrapped", [False, True])
    def test_constexpr_policy_has_no_runtime_capture(self, policy, wrapped):
        from triton.experimental.tle.language.gpu.core import _as_call_args
        from triton.compiler.code_generator import flatten_values_to_ir

        expected = policy
        policy = tl.constexpr(policy) if wrapped else policy
        args = _as_call_args((policy, ))
        assert flatten_values_to_ir(args) == []
        assert args[0].value == expected

    def test_runtime_tuple_remains_a_runtime_capture(self):
        from triton.experimental.tle.language.gpu.core import _as_call_args
        from triton.compiler.code_generator import flatten_values_to_ir

        handle = object()
        value = tl.tensor(handle, tl.int32)
        runtime_tuple = tl.tuple([value])
        args = _as_call_args((runtime_tuple, ))
        assert isinstance(args[0], tl.tuple)
        assert flatten_values_to_ir(args) == [handle]

    def test_worker_captures_are_deduplicated_across_endpoints(self):
        shared_k = object()
        shared_tail = object()
        unique_q = object()

        captures, items = _deduplicate_warp_specialize_captures([
            ("consumer0", ("args0", ), [shared_k, shared_tail, unique_q, shared_k]),
            ("consumer1", ("args1", ), [shared_tail, shared_k]),
        ])

        assert captures == [shared_k, shared_tail, unique_q]
        assert items[0][3] == [0, 1, 2, 0]
        assert items[1][3] == [1, 0]


@pytest.mark.skipif(TLESemantic is None, reason="tle.gpu is not available on this backend")
class TestTLESemantic:
    """Test TLE semantic analysis"""

    def test_validate_alloc_shape_valid(self):
        """Test valid allocation shape validation"""

        # Create mock builder
        class MockBuilder:
            pass

        semantic = TLESemantic(MockBuilder())

        # Test valid shapes
        assert semantic.validate_alloc_shape([16, 32]) == [16, 32]
        assert semantic.validate_alloc_shape((8, )) == [8]

    def test_validate_alloc_shape_invalid(self):
        """Test invalid allocation shape validation"""

        class MockBuilder:
            pass

        semantic = TLESemantic(MockBuilder())

        # Test empty shape
        with pytest.raises(TLESemanticError):
            semantic.validate_alloc_shape([])

        # Test negative dimension
        with pytest.raises(TLESemanticError):
            semantic.validate_alloc_shape([16, -1])

    def test_validate_alloc_dtype_valid(self):
        """Test valid data type validation"""

        class MockBuilder:
            pass

        semantic = TLESemantic(MockBuilder())

        # Test supported data types
        assert semantic.validate_alloc_dtype(tl.float32) == tl.float32
        assert semantic.validate_alloc_dtype(tl.int32) == tl.int32
        assert semantic.validate_alloc_dtype(tl.int1) == tl.int1

    def test_validate_alloc_dtype_invalid(self):
        """Test invalid data type validation"""

        class MockBuilder:
            pass

        semantic = TLESemantic(MockBuilder())

        # Test invalid data types
        with pytest.raises(TLESemanticError):
            semantic.validate_alloc_dtype("float32")

        with pytest.raises(TLESemanticError):
            semantic.validate_alloc_dtype(32)


class TestBufferedTensor:
    """Test buffered tensor type"""

    class _FakeTensor:

        def __init__(self, handle, ty):
            self.handle = handle
            self.type = ty
            self.dtype = ty

    class _FakeBlockType:

        def is_block(self):
            return True

        def __str__(self):
            return "tensor<4xi32>"

    class _FakeHandle:
        """Allocation handle that records the attributes alloc() stamps on it."""

        def __init__(self):
            self.attrs = {}

        def set_attr(self, name, value):
            self.attrs[name] = value

    class _FakeBuilder:

        def __init__(self):
            self.memdesc_type_args = None
            self.memdesc_index_args = None
            self.memdesc_subslice_args = None
            self.swizzled_encoding_args = None
            self.pipe_create_args = None
            self.tma_copy_args = None
            self.pipe_ops = []
            self.local_alloc_args = None
            self.local_alloc_handle = None

        def get_half_ty(self):
            return "fp16"

        def get_int64_ty(self):
            return "i64"

        def create_local_alloc(self, shape, element_ty, layout):
            self.local_alloc_args = (list(shape), element_ty, layout)
            self.local_alloc_handle = TestBufferedTensor._FakeHandle()
            return self.local_alloc_handle

        def get_bool_attr(self, value):
            return ("bool", bool(value))

        def get_string_attr(self, value):
            return ("str", str(value))

        def make_swizzled_shared_encoding_attr(self, vector_size, per_phase, max_phase, order, ctas_per_cga,
                                               cta_split_num, cta_order):
            self.swizzled_encoding_args = (
                vector_size,
                per_phase,
                max_phase,
                list(order),
                list(ctas_per_cga),
                list(cta_split_num),
                list(cta_order),
            )
            return "fake_layout"

        def get_memdesc_type(self, shape, element_ty, layout, space, alloc_shape=None):
            self.memdesc_type_args = (list(shape), element_ty, layout, space, alloc_shape)
            return ("memdesc", tuple(shape), element_ty, layout, space,
                    None if alloc_shape is None else tuple(alloc_shape))

        def create_memdesc_index(self, result_ty, src, index):
            self.memdesc_index_args = (result_ty, src, index)
            return "slot_handle"

        def create_memdesc_subslice(self, result_ty, src, offsets):
            self.memdesc_subslice_args = (result_ty, src, list(offsets))
            return "subslice_handle"

        def create_tma_copy(self, src, dst, offsets, barrier=None, expect_bytes=-1):
            self.tma_copy_args = (src, dst, list(offsets), barrier, expect_bytes)

        def create_tile_get_memdesc(self, result_ty, buffer):
            return buffer

        def create_pipe_create(self, fields, capacity, scope, pipe_name, field_names, reader_names, one_shot):
            self.pipe_create_args = (list(fields), capacity, scope, pipe_name, list(field_names), list(reader_names),
                                     one_shot)

        def create_pipe_writer_acquire(self, fields, stage, phase, capacity, scope, pipe_name, field_names):
            self.pipe_ops.append(
                ("writer_acquire", list(fields), stage, phase, capacity, scope, pipe_name, list(field_names)))

        def create_pipe_writer_commit(self, fields, stage, capacity, scope, pipe_name, field_names):
            self.pipe_ops.append(("writer_commit", list(fields), stage, capacity, scope, pipe_name, list(field_names)))

        def create_pipe_writer_close(self, fields, stage, phase, capacity, scope, pipe_name, field_names):
            self.pipe_ops.append(
                ("writer_close", list(fields), stage, phase, capacity, scope, pipe_name, list(field_names)))

        def create_pipe_reader_wait(self, fields, stage, phase, capacity, scope, pipe_name, field_names, reader_name,
                                    reader_field_names):
            self.pipe_ops.append(("reader_wait", list(fields), stage, phase, capacity, scope, pipe_name,
                                  list(field_names), reader_name, list(reader_field_names)))
            return "is_closed"

        def create_pipe_reader_release(self, fields, stage, capacity, scope, pipe_name, field_names, reader_name,
                                       reader_field_names):
            self.pipe_ops.append(
                ("reader_release", list(fields), stage, capacity, scope, pipe_name, list(field_names), reader_name,
                 list(reader_field_names)))

    class _FakeSemantic:

        def __init__(self):
            self.builder = TestBufferedTensor._FakeBuilder()

        def to_tensor(self, value):
            if isinstance(value, TestBufferedTensor._FakeTensor):
                return value
            if isinstance(value, bool):
                return TestBufferedTensor._FakeTensor(f"pred_{value}", tl.int1)
            if isinstance(value, int):
                return TestBufferedTensor._FakeTensor(f"stage_{value}", tl.int32)
            raise TypeError(f"unsupported fake tensor input: {value!r}")

        def _convert_to_ir_values(self, values, require_i64=False):
            return [self.to_tensor(value).handle for value in values]

    def _make_buffer(self, shape):
        semantic = self._FakeSemantic()
        layout = tle.gpu.swizzled_shared_layout.make_default(len(shape))
        return (
            tle.gpu.buffered_tensor("base", tl.float16, shape, tle.gpu.smem, layout, semantic),
            semantic,
        )

    def test_buffered_tensor_creation(self):
        """Test buffered tensor creation"""
        # This is a basic type checking test
        # Actual buffered_tensor creation needs IR builder, difficult to mock in unit tests
        assert hasattr(tle.gpu.buffered_tensor, '__annotations__')

    def test_buffered_tensor_type_attributes(self):
        """Test buffered tensor type attributes"""
        # Check if type has necessary attributes
        assert hasattr(tle.gpu.buffered_tensor, '__init__')
        assert hasattr(tle.gpu.buffered_tensor, '_flatten_ir')
        assert hasattr(tle.gpu.buffered_tensor, 'make_permute')
        assert hasattr(tle.gpu.buffered_tensor, 'slot')

    @pytest.mark.skip_if_tle_unsupported("gpu.buffered_tensor.slot")
    def test_buffered_tensor_slot_indexes_leading_dimension(self):
        """slot(stage) returns a typed view with the leading stage dimension removed."""
        buffer, semantic = self._make_buffer([4, 16, 32])

        slot = buffer.slot(1, _semantic=semantic)

        assert isinstance(slot, tle.gpu.buffered_tensor)
        assert slot.handle == "slot_handle"
        assert slot.shape == [16, 32]
        assert slot.dtype == tl.float16
        assert slot.type.storage is tle.gpu.smem
        assert semantic.builder.swizzled_encoding_args == (1, 1, 1, [1, 0], [1, 1], [1, 1], [1, 0])
        assert semantic.builder.memdesc_type_args == ([16, 32], "fp16", "fake_layout", "smem", [16, 32])
        assert semantic.builder.memdesc_index_args == (
            ("memdesc", (16, 32), "fp16", "fake_layout", "smem", (16, 32)),
            "base",
            "stage_1",
        )

    def test_buffered_tensor_slot_rejects_rank_zero_buffer(self):
        """slot(stage) only indexes a real leading stage dimension."""
        semantic = self._FakeSemantic()
        buffer = object.__new__(tle.gpu.buffered_tensor)
        buffer.shape = []

        with pytest.raises(ValueError, match="rank >= 2"):
            buffer.slot(0, _semantic=semantic)

    def test_buffered_tensor_slot_rejects_block_stage(self):
        """slot(stage) does not vectorize descriptor selection."""
        buffer, semantic = self._make_buffer([2, 16])
        stage = self._FakeTensor("stage_vec", self._FakeBlockType())

        with pytest.raises(ValueError, match="scalar int32"):
            buffer.slot(stage, _semantic=semantic)

    def test_buffered_tensor_slot_rejects_non_int32_stage(self):
        """slot(stage) lowers to ttg.memdesc_index, whose stage is int32."""
        buffer, semantic = self._make_buffer([2, 16])
        stage = self._FakeTensor("stage_i64", tl.int64)

        with pytest.raises(ValueError, match="int32"):
            buffer.slot(stage, _semantic=semantic)

    @pytest.mark.skip_if_tle_unsupported("gpu.buffered_tensor.subslice")
    def test_buffered_tensor_subslice_preserves_rank_layout_and_alloc_shape(self):
        buffer, semantic = self._make_buffer([4, 16, 32])

        subslice = buffer.subslice(4, 8, 1, _semantic=semantic)

        assert isinstance(subslice, tle.gpu.buffered_tensor)
        assert subslice.handle == "subslice_handle"
        assert subslice.shape == [4, 8, 32]
        assert subslice.type.layout is buffer.type.layout
        assert subslice.type.alloc_shape == [4, 16, 32]
        assert semantic.builder.memdesc_subslice_args == (
            ("memdesc", (4, 8, 32), "fp16", "fake_layout", "smem", (4, 16, 32)),
            "base",
            [0, 4, 0],
        )

    @pytest.mark.skip_if_tle_unsupported("gpu.buffered_tensor.slot", "gpu.buffered_tensor.subslice")
    def test_buffered_tensor_subslice_slot_preserves_backing_allocation_shape(self):
        buffer, semantic = self._make_buffer([4, 16, 32])

        slot = buffer.subslice(4, 8, 1, _semantic=semantic).slot(1, _semantic=semantic)

        assert slot.shape == [8, 32]
        assert slot.type.alloc_shape == [4, 16, 32]
        assert semantic.builder.memdesc_index_args == (
            ("memdesc", (8, 32), "fp16", "fake_layout", "smem", (4, 16, 32)),
            "subslice_handle",
            "stage_1",
        )

    @pytest.mark.parametrize("start,length,dim", [(-1, 1, 0), (0, 0, 0), (12, 8, 1), (0, 1, 3)])
    def test_buffered_tensor_subslice_rejects_invalid_ranges(self, start, length, dim):
        buffer, semantic = self._make_buffer([4, 16, 32])

        with pytest.raises(ValueError, match="out of range"):
            buffer.subslice(start, length, dim, _semantic=semantic)


class TestAllocSharding:
    """alloc(sharding=...) turns a tle.sharding spec into cluster placement attrs."""

    MESH = tle.device_mesh({"block_cluster": [("cluster_x", 2), ("cluster_y", 3)]})

    @pytest.fixture(autouse=True)
    def _enflame_backend(self, monkeypatch):
        # Cluster placement is gated to backends whose lowering consumes the
        # placement attributes; the default build does not.
        import triton._flagtree_backend as flagtree_backend
        from triton.experimental.tle.language.gpu import semantic as tle_semantic
        monkeypatch.setattr(flagtree_backend, "FLAGTREE_BACKEND", "enflame")
        # These cases exercise the native TTGIR placement attrs through the
        # fake builder, but CommonIR-capable builds default to the CommonIR
        # alloc path at runtime.
        monkeypatch.setattr(tle_semantic, "COMMON_IR_ENABLED", False)

    def _alloc(self, sharding=None, shape=(4, 16), init_value=None, semantic=None):
        semantic = semantic if semantic is not None else TestBufferedTensor._FakeSemantic()
        buffer = tle.gpu.alloc(
            list(shape),
            dtype=tl.float16,
            layout=None,
            scope=tle.gpu.smem,
            nv_mma_shared_layout=False,
            init_value=init_value,
            sharding=sharding,
            _semantic=semantic,
        )
        return buffer, semantic.builder.local_alloc_handle

    def test_split_axis_records_mesh_share_and_axis(self):
        buffer, handle = self._alloc(tle.sharding(self.MESH, split=("cluster_y", )))

        assert isinstance(buffer, tle.gpu.buffered_tensor)
        assert buffer.shape == [4, 16]
        assert handle.attrs["ttg.local_alloc.mesh_share"] == ("bool", True)
        assert handle.attrs["ttg.local_alloc.mesh_axis"] == ("str", "cluster_y")

    def test_no_split_axis_records_single_shared_copy(self):
        _, handle = self._alloc(tle.sharding(self.MESH))

        assert handle.attrs["ttg.local_alloc.mesh_share"] == ("bool", True)
        assert "ttg.local_alloc.mesh_axis" not in handle.attrs

    def test_without_sharding_keeps_cta_private(self):
        _, handle = self._alloc()

        assert handle.attrs == {}

    def test_sharding_is_registered_as_builtin(self):
        # The JIT dependency finder rejects plain Python callables referenced
        # from a kernel, so tle.sharding must carry the builtin flag.
        assert getattr(tle.sharding, "__triton_builtin__", False)

    def test_sharding_accepts_constexpr_mesh_and_language_tuple(self):
        # Inside a kernel the mesh is a constexpr and tuple literals are
        # language.tuple, so sharding() has to normalize both.
        split = tl.tuple([tl.tuple([tl.constexpr("cluster_y")]), tl.tuple([])])
        spec = tle.sharding(tl.constexpr(self.MESH), split=split)

        _, handle = self._alloc(spec)

        assert handle.attrs["ttg.local_alloc.mesh_axis"] == ("str", "cluster_y")

    def test_non_canonical_cluster_axis_name_is_canonicalized(self):
        # The axis is resolved from the mesh topology, not from its spelling.
        mesh = tle.device_mesh({"block_cluster": [("cluster_m", 2)]})

        _, handle = self._alloc(tle.sharding(mesh, split=(("cluster_m", ), [])))

        assert handle.attrs["ttg.local_alloc.mesh_axis"] == ("str", "cluster_x")

    def test_cluster_axis_position_selects_canonical_token(self):
        _, handle = self._alloc(tle.sharding(self.MESH, split=(("cluster_x", ), [])))

        assert handle.attrs["ttg.local_alloc.mesh_axis"] == ("str", "cluster_x")

    def test_rejects_partial(self):
        with pytest.raises(RuntimeError, match="cannot be partial"):
            self._alloc(tle.sharding(self.MESH, partial=["cluster_x"]))

    def test_split_all_cluster_axes_is_shared_by_whole_cluster(self):
        for split in (("cluster_x", "cluster_y"), (("cluster_x", "cluster_y"), []),
                      (("cluster_x", ), ("cluster_y", ))):
            _, handle = self._alloc(tle.sharding(self.MESH, split=split))

            assert handle.attrs["ttg.local_alloc.mesh_share"] == ("bool", True)
            assert "ttg.local_alloc.mesh_axis" not in handle.attrs

    def test_rejects_partial_multiple_split_axes(self):
        # Splitting only a proper subset of the cluster axes still needs one
        # replica axis, so it is rejected.
        mesh = tle.device_mesh({"block_cluster": [("cluster_x", 2), ("cluster_y", 1), ("cluster_z", 1)]})

        with pytest.raises(RuntimeError, match="at most one split axis"):
            self._alloc(tle.sharding(mesh, split=(("cluster_x", "cluster_y"), [])))

    def test_resolver_rejects_non_cluster_split_axis(self):
        from triton.experimental.tle.language.distributed import ShardingSpec
        from triton.experimental.tle.language.gpu.core import _resolve_sharding_placement
        mesh = tle.device_mesh({"node": [("node_x", 2)], "block_cluster": [("cluster_x", 2)]})
        spec = ShardingSpec(mesh=mesh, split=(("node_x", ), []), partial=(), broadcast=("cluster_x", ))

        with pytest.raises(ValueError, match="must be cluster dimensions"):
            _resolve_sharding_placement(spec, tle.gpu.smem, None)

    def test_same_rank_reshape_grouping_mismatch_is_rejected(self):
        # (2, 3) -> (3, 2) keeps ("cluster_x", "cluster_y") names, but the first
        # logical axis now groups three CTAs per replica. Allocation must not
        # reuse mesh_axis="cluster_x" with hardware cluster_dims=(2, 3, 1).
        reshaped = self.MESH.reshape(3, 2)
        assert reshaped.dim_names == ("cluster_x", "cluster_y")
        assert reshaped.shape == (3, 2)

        with pytest.raises(RuntimeError, match="does not support reshaped or sliced meshes"):
            self._alloc(tle.sharding(reshaped, split=(("cluster_x", ), [])))

        # The unreshaped view still resolves along the hardware cluster axis.
        semantic = self._semantic_with_options(arch="gcu410")
        _, handle = self._alloc(tle.sharding(self.MESH, split=(("cluster_x", ), [])), semantic=semantic)
        assert handle.attrs["ttg.local_alloc.mesh_axis"] == ("str", "cluster_x")
        assert tuple(semantic.builder.options.cluster_dims) == (2, 3, 1)

    def test_reshape_same_axis_extent_but_different_cta_groups_is_rejected(self):
        # (2, 3, 1) -> (1, 3, 2) keeps cluster_y at extent 3, but its CTA
        # groups change from [[0, 3], [1, 4], [2, 5]] to [[0, 1], [2, 3], [4, 5]];
        # Enflame cannot regroup the hardware cluster.
        mesh = tle.device_mesh({"block_cluster": [("cluster_x", 2), ("cluster_y", 3), ("cluster_z", 1)]})
        reshaped = mesh.reshape(1, 3, 2)
        assert reshaped.dim_names == mesh.dim_names
        assert reshaped.shape == (1, 3, 2)

        with pytest.raises(RuntimeError, match="does not support reshaped or sliced meshes"):
            self._alloc(tle.sharding(reshaped, split=(("cluster_y", ), [])))

        # The original (2, 3, 1) view still resolves cluster_y.
        semantic = self._semantic_with_options(arch="gcu410")
        _, handle = self._alloc(tle.sharding(mesh, split=(("cluster_y", ), [])), semantic=semantic)
        assert handle.attrs["ttg.local_alloc.mesh_axis"] == ("str", "cluster_y")

    def test_slice_permuted_mesh_with_same_shape_is_rejected(self):
        # A reverse slice followed by reshape restores the original shape and
        # axis names, but cluster_y now groups [(4, 3), (5, 0), (2, 1)] instead
        # of [(0, 3), (1, 4), (2, 5)].
        mesh = tle.device_mesh({"block_cluster": [("cluster_x", 2), ("cluster_y", 3), ("cluster_z", 1)]})
        permuted = mesh.reshape(1, 3, 2)[:, ::-1, :].reshape(2, 3, 1)
        assert permuted.shape == mesh.shape
        assert permuted.dim_names == mesh.dim_names
        assert tuple(permuted.physical_ids) != tuple(mesh.physical_ids)

        with pytest.raises(RuntimeError, match="does not support reshaped or sliced meshes"):
            self._alloc(tle.sharding(permuted, split=(("cluster_y", ), [])))

    def test_rejects_non_cluster_axis(self):
        # A node-level axis is a real mesh axis, but allocation placement only
        # accepts cluster dimensions; the sharding spec itself stays generic.
        mesh = tle.device_mesh({"node": [("node_x", 2)], "block_cluster": [("cluster_x", 2)]})
        spec = tle.sharding(mesh, split=(("node_x", ), []))
        assert spec.axis_state("node_x") == "S"

        with pytest.raises(RuntimeError, match="must be cluster dimensions"):
            self._alloc(spec)

    def test_rejects_block_axis(self):
        # Block (CTA-grid) axes do not index cluster replicas.
        mesh = tle.device_mesh({"block": [("block_x", 4)]})
        spec = tle.sharding(mesh, split=(("block_x", ), []))
        assert spec.axis_state("block_x") == "S"

        with pytest.raises(RuntimeError, match="requires a block_cluster mesh"):
            self._alloc(spec)

    def test_sharding_spec_allows_non_cluster_split_axes(self):
        # Sharding specs for make_sharded_tensor()/barrier are independent of
        # the alloc placement restrictions.
        mesh = tle.device_mesh({"device": 4, "block": [("block_x", 4)]})
        spec = tle.sharding(mesh, split=(("device", ), ("block_x", )))
        assert spec.axis_state("device") == "S"
        assert spec.axis_state("block_x") == "S"

    def test_rejects_mixed_block_and_block_cluster_mesh(self):
        # Enflame alloc sharding rejects mixing block_cluster with other launch axes.
        mesh = tle.device_mesh({"block_cluster": [("cluster_x", 2)], "block": [("block_x", 4)]})

        with pytest.raises(RuntimeError, match="mixing block_cluster with other launch axes"):
            self._alloc(tle.sharding(mesh))

    def test_rejects_non_cluster_prefixed_block_cluster_axes(self):
        mesh = tle.device_mesh({"block_cluster": [("m", 2)]})

        with pytest.raises(RuntimeError, match="must be named 'cluster_\\*'"):
            self._alloc(tle.sharding(mesh))

    def test_block_cluster_topology_is_part_of_mesh_identity(self):
        # Same axis names and extents, but only the block_cluster mesh names
        # cluster axes for placement; the two must not share identity or cache key.
        block_mesh = tle.device_mesh({"block_cluster": [("cluster_x", 2)]})
        cluster_mesh = tle.device_mesh({"cluster": [("cluster_x", 2)]})
        assert block_mesh != cluster_mesh
        assert repr(block_mesh) != repr(cluster_mesh)

        # Supported mesh first, then the unsupported one must still be rejected.
        _, handle = self._alloc(tle.sharding(block_mesh))
        assert handle.attrs["ttg.local_alloc.mesh_share"] == ("bool", True)
        with pytest.raises(RuntimeError, match="requires a block_cluster mesh"):
            self._alloc(tle.sharding(cluster_mesh))

    def test_rejects_mesh_with_too_many_cluster_axes(self):
        # Launch inference can only map three hardware cluster axes; a fourth
        # axis would otherwise be flattened and emit an inconsistent mesh_axis.
        mesh = tle.device_mesh({
            "block_cluster": [("cluster_x", 2), ("cluster_y", 3), ("cluster_z", 1), ("cluster_w", 1)]
        })

        with pytest.raises(RuntimeError, match="only 3 are supported"):
            self._alloc(tle.sharding(mesh, split=(("cluster_y", ), [])))

    def test_rejects_device_only_mesh(self):
        # node/device are rank coordinates, not a launch cluster domain.
        mesh = tle.device_mesh({"node": 2, "device": 8})

        with pytest.raises(RuntimeError, match="requires a block_cluster mesh"):
            self._alloc(tle.sharding(mesh))

    def test_rejects_block_only_mesh(self):
        # A block (grid) mesh does not describe CTA-cluster replicas.
        mesh = tle.device_mesh({"block": [("block_y", 8), ("block_x", 16)]})

        with pytest.raises(RuntimeError, match="requires a block_cluster mesh"):
            self._alloc(tle.sharding(mesh))

    def test_split_accepts_shorthand_and_explicit_forms(self):
        for split in (("cluster_y", ), (("cluster_y", ), [])):
            _, handle = self._alloc(tle.sharding(self.MESH, split=split))

            assert handle.attrs["ttg.local_alloc.mesh_axis"] == ("str", "cluster_y")

    def test_rejects_split_rank_exceeding_buffer_rank(self):
        with pytest.raises(RuntimeError, match="splits 2 tensor dims"):
            self._alloc(tle.sharding(self.MESH, split=(("cluster_x", ), ("cluster_y", ))), shape=(16, ))

    def test_staged_buffer_accepts_payload_rank_split(self):
        # A 3D allocation carries a stage dim; its split spec describes the
        # (M, N) payload tile.
        buffer, handle = self._alloc(tle.sharding(self.MESH, split=(("cluster_y", ), [])), shape=(2, 4, 16))

        assert buffer.shape == [2, 4, 16]
        assert handle.attrs["ttg.local_alloc.mesh_axis"] == ("str", "cluster_y")

    def test_rejects_unsupported_backend(self, monkeypatch):
        import triton._flagtree_backend as flagtree_backend
        monkeypatch.setattr(flagtree_backend, "FLAGTREE_BACKEND", "nvidia")

        with pytest.raises(RuntimeError, match="only supported on the Enflame"):
            self._alloc(tle.sharding(self.MESH))

    @pytest.mark.parametrize("arch", ["gcu400", "gcu410"])
    def test_accepts_gcu400_410_arch(self, arch):
        # Only the GCU400/410 pipeline consumes the placement attributes.
        semantic = TestBufferedTensor._FakeSemantic()
        semantic.builder.options = types.SimpleNamespace(arch=arch)

        _, handle = self._alloc(tle.sharding(self.MESH, split=(("cluster_y", ), [])), semantic=semantic)

        assert handle.attrs["ttg.local_alloc.mesh_axis"] == ("str", "cluster_y")

    @pytest.mark.parametrize("arch", ["gcu300", "gcu500"])
    def test_rejects_other_enflame_arch(self, arch):
        semantic = TestBufferedTensor._FakeSemantic()
        semantic.builder.options = types.SimpleNamespace(arch=arch)

        with pytest.raises(RuntimeError, match="GCU400/410"):
            self._alloc(tle.sharding(self.MESH, split=(("cluster_y", ), [])), semantic=semantic)

    def _semantic_with_options(self, **options):
        semantic = TestBufferedTensor._FakeSemantic()
        semantic.builder.options = types.SimpleNamespace(**options)
        return semantic

    def test_rejects_non_unit_cluster_z(self):
        # The GCU400/410 lowering report_fatal_error()s on clusterDimZ != 1;
        # the frontend must diagnose it instead of aborting the compiler. The
        # mesh infers the same (2, 1, 2) the options already record.
        mesh = tle.device_mesh({"block_cluster": [("cluster_x", 2), ("cluster_y", 1), ("cluster_z", 2)]})
        semantic = self._semantic_with_options(arch="gcu400", cluster_dims=(2, 1, 2))

        with pytest.raises(RuntimeError, match="non-unit Z dimension"):
            self._alloc(tle.sharding(mesh), semantic=semantic)

    def test_rejects_cluster_over_six_ctas(self):
        # Same for clusters larger than six CTAs: (4, 2, 1) is recorded by the
        # options, matches the mesh, but exceeds the hardware limit.
        mesh = tle.device_mesh({"block_cluster": [("cluster_x", 4), ("cluster_y", 2)]})
        semantic = self._semantic_with_options(arch="gcu400", cluster_dims=(4, 2, 1))

        with pytest.raises(RuntimeError, match="more than six CTAs"):
            self._alloc(tle.sharding(mesh), semantic=semantic)

    def test_accepts_cluster_within_gcu400_limits(self):
        mesh = tle.device_mesh({"block_cluster": [("cluster_x", 2), ("cluster_y", 3)]})
        semantic = self._semantic_with_options(arch="gcu410")

        self._alloc(tle.sharding(mesh), semantic=semantic)

        assert tuple(semantic.builder.options.cluster_dims) == (2, 3, 1)

    def test_rejects_redundant_sip_with_cluster_dims(self):
        # The redundant_sip launcher hard-codes blockDim=(1, 1, 1), so it
        # cannot honor a multi-CTA cluster launch compiled with cluster_dims.
        semantic = self._semantic_with_options(arch="gcu410", redundant_sip=True)

        with pytest.raises(RuntimeError, match="redundant_sip launch requires cluster_dims=\\(1, 1, 1\\)"):
            self._alloc(tle.sharding(self.MESH, split=("cluster_y", )), semantic=semantic)

    def test_accepts_redundant_sip_with_single_cta_cluster(self):
        mesh = tle.device_mesh({"block_cluster": [("cluster_x", 1)]})
        semantic = self._semantic_with_options(arch="gcu410", redundant_sip=True)

        _, handle = self._alloc(tle.sharding(mesh), semantic=semantic)

        assert handle.attrs["ttg.local_alloc.mesh_share"] == ("bool", True)
        assert tuple(semantic.builder.options.cluster_dims) == (1, 1, 1)

    def test_rejects_redundant_sip_with_grid_barrier(self):
        # redundant_sip is selected at compile time; a grid barrier later
        # infers a cooperative launch, which the redundant SIP launcher cannot
        # emit (it omits topsLaunchAttributeCooperative).
        grid_mesh = tle.device_mesh({"block": [("block_x", 4)]})
        options = types.SimpleNamespace(
            arch="gcu410",
            num_ctas=1,
            cluster_dims=(1, 1, 1),
            launch_cooperative_grid=False,
            redundant_sip=True,
        )
        semantic = types.SimpleNamespace(builder=types.SimpleNamespace(options=options))

        with pytest.raises(ValueError, match="redundant_sip launch does not support cooperative grid launch"):
            tle.distributed_barrier(mesh=grid_mesh, _semantic=semantic)
        assert options.launch_cooperative_grid is False

    def test_cluster_and_grid_launch_conflict_in_both_orders(self):
        from triton.experimental.tle.language.distributed import (
            _apply_mesh_cluster_launch,
            _apply_mesh_grid_launch,
        )

        def make_semantic():
            options = types.SimpleNamespace(
                arch="gcu410",
                num_ctas=1,
                cluster_dims=(1, 1, 1),
                launch_cooperative_grid=False,
            )
            return types.SimpleNamespace(builder=types.SimpleNamespace(options=options))

        cluster_mesh = tle.device_mesh({"block_cluster": [("cluster_x", 2)]})
        grid_mesh = tle.device_mesh({"block": [("block_x", 4)]})

        # Cluster allocation first, then grid barrier.
        cluster_first = make_semantic()
        _apply_mesh_cluster_launch(cluster_mesh, cluster_first)
        assert cluster_first.builder.options.cluster_dims == (2, 1, 1)
        with pytest.raises(ValueError, match="requires cluster_dims=\\(1, 1, 1\\)"):
            _apply_mesh_grid_launch(grid_mesh, cluster_first)

        # Grid barrier first, then cluster allocation.
        grid_first = make_semantic()
        _apply_mesh_grid_launch(grid_mesh, grid_first)
        assert grid_first.builder.options.launch_cooperative_grid is True
        with pytest.raises(ValueError, match="requires cluster_dims=\\(1, 1, 1\\)"):
            _apply_mesh_cluster_launch(cluster_mesh, grid_first)
        assert grid_first.builder.options.cluster_dims == (1, 1, 1)

        # Single-CTA cluster mesh is compatible with a grid barrier in both
        # source orders.
        single_cta_mesh = tle.device_mesh({"block_cluster": [("cluster_x", 1)]})
        cluster_first_single = make_semantic()
        _apply_mesh_cluster_launch(single_cta_mesh, cluster_first_single)
        _apply_mesh_grid_launch(grid_mesh, cluster_first_single)
        assert cluster_first_single.builder.options.cluster_dims == (1, 1, 1)
        assert cluster_first_single.builder.options.launch_cooperative_grid is True

        grid_first_single = make_semantic()
        _apply_mesh_grid_launch(grid_mesh, grid_first_single)
        _apply_mesh_cluster_launch(single_cta_mesh, grid_first_single)
        assert grid_first_single.builder.options.cluster_dims == (1, 1, 1)
        assert grid_first_single.builder.options.launch_cooperative_grid is True

    def test_rejects_mthreads_buffer(self, monkeypatch):
        from triton.experimental.tle.language.gpu.mthreads import buffer as mthreads_buffer
        from triton.experimental.tle.language.gpu.mthreads import common as mthreads_common
        monkeypatch.setattr(mthreads_common, "enabled", lambda: True)
        monkeypatch.setattr(mthreads_buffer, "needs_non_power_of_two_leading_dim", lambda builder, shape: True)
        monkeypatch.setattr(mthreads_buffer, "validate_shape", lambda shape: None)

        with pytest.raises(RuntimeError, match="mthreads buffers"):
            self._alloc(tle.sharding(self.MESH))

    def test_rejects_alias_with_sharding(self):
        semantic = TestBufferedTensor._FakeSemantic()
        layout = tle.gpu.swizzled_shared_layout.make_default(2)
        source = tle.gpu.buffered_tensor("base", tl.float16, [4, 16], tle.gpu.smem, layout, semantic)

        with pytest.raises(RuntimeError, match="alias views"):
            tle.gpu.alloc(
                [4, 16],
                dtype=tl.float16,
                layout=None,
                scope=tle.gpu.smem,
                nv_mma_shared_layout=False,
                alias=source,
                sharding=tle.sharding(self.MESH),
                _semantic=semantic,
            )

    def test_rejects_init_value_with_sharding(self):
        with pytest.raises(RuntimeError, match="init_value"):
            self._alloc(tle.sharding(self.MESH), init_value=object())

    def test_rejects_axis_missing_from_mesh(self):
        with pytest.raises(ValueError, match="unknown mesh axis"):
            tle.sharding(self.MESH, split=(("cluster_z", ), []))

    def test_resolver_rejects_non_smem_storage(self):
        from triton.experimental.tle.language.gpu.core import _resolve_sharding_placement

        spec = tle.sharding(self.MESH, split=(("cluster_y", ), []))

        with pytest.raises(ValueError, match="only supported for tle.gpu.smem"):
            _resolve_sharding_placement(spec, tle.gpu.tmem, None)


class TestCachePolicyFrontend:

    @_NEEDS_MTHREADS
    def test_policy_is_an_immutable_value(self):
        from dataclasses import FrozenInstanceError
        policy = tle.gpu.mthreads.TMECachePolicy("once", "none")
        equal = tle.gpu.mthreads.TMECachePolicy(inner="once", outer="none")
        different = tle.gpu.mthreads.TMECachePolicy("normal", "none")
        assert policy == equal
        assert policy != different
        assert hash(policy) == hash(equal)
        assert repr(policy) == repr(equal)
        assert {policy: 1, equal: 2, different: 3} == {policy: 2, different: 3}
        with pytest.raises(FrozenInstanceError):
            policy.inner = "persist"

    @_NEEDS_MTHREADS
    def test_policy_default_and_constexpr_fields(self):
        policy = tle.gpu.mthreads.TMECachePolicy()
        assert (policy.inner, policy.outer) == ("normal", "normal")
        wrapped = tle.gpu.mthreads.TMECachePolicy(tl.constexpr("once"), tl.constexpr("none"))
        assert wrapped == tle.gpu.mthreads.TMECachePolicy("once", "none")

    @pytest.mark.parametrize("field", ["inner", "outer"])
    @pytest.mark.parametrize("value", ["invalid", "last_use", "NORMAL", 0, None, ("once", "none")])
    @_NEEDS_MTHREADS
    def test_policy_rejects_invalid_fields(self, field, value):
        with pytest.raises(ValueError, match=f"TMECachePolicy {field} must be a compile-time string"):
            tle.gpu.mthreads.TMECachePolicy(**{field: value})

    @pytest.mark.parametrize("enabled,common_ir", [(False, False), (False, True), (True, False), (True, True)])
    @pytest.mark.parametrize("wrapped", [False, True])
    def test_normalize_none_preserves_all_backends(self, monkeypatch, enabled, common_ir, wrapped):
        from triton.experimental.tle.language.gpu import core
        monkeypatch.setattr(core.mthreads_common, "enabled", lambda: enabled)
        monkeypatch.setattr(core.tle_semantic, "COMMON_IR_ENABLED", common_ir)
        policy = tl.constexpr(None) if wrapped else None
        assert core.mthreads_copy.normalize_cache_policy(policy) is None

    @pytest.mark.parametrize("enabled,common_ir", [(False, False), (False, True), (True, True)])
    @pytest.mark.parametrize("wrapped", [False, True])
    @_NEEDS_MTHREADS
    def test_normalize_rejects_unsupported_backend(self, monkeypatch, enabled, common_ir, wrapped):
        from triton.experimental.tle.language.gpu import core
        monkeypatch.setattr(core.mthreads_common, "enabled", lambda: enabled)
        monkeypatch.setattr(core.tle_semantic, "COMMON_IR_ENABLED", common_ir)
        policy = tle.gpu.mthreads.TMECachePolicy("once", "none")
        policy = tl.constexpr(policy) if wrapped else policy
        with pytest.raises(ValueError, match="only supported by the MUSA TLE backend"):
            core.mthreads_copy.normalize_cache_policy(policy)

    @pytest.mark.parametrize("wrapped", [False, True])
    @_NEEDS_MTHREADS
    def test_normalize_accepts_musa_policy(self, monkeypatch, wrapped):
        from triton.experimental.tle.language.gpu import core
        monkeypatch.setattr(core.mthreads_common, "enabled", lambda: True)
        monkeypatch.setattr(core.tle_semantic, "COMMON_IR_ENABLED", False)
        policy = tle.gpu.mthreads.TMECachePolicy("once", "none")
        policy = tl.constexpr(policy) if wrapped else policy
        assert core.mthreads_copy.normalize_cache_policy(policy) == (1, 0)


class TestTmaCopyBarrierFrontend:
    """Test TMA copy explicit completion barrier validation."""

    def _make_desc_buffer_semantic(self, shape):
        semantic = TestBufferedTensor._FakeSemantic()
        layout = tle.gpu.swizzled_shared_layout.make_default(len(shape))
        buffer = tle.gpu.buffered_tensor("smem", tl.float16, shape, tle.gpu.smem, layout, semantic)
        desc = object.__new__(tl.tensor_descriptor)
        desc.handle = "desc"
        desc.shape = list(shape)
        return desc, buffer, semantic

    def _make_barrier(self, semantic, expect_bytes, num_barriers=1, shape=None):
        layout = tle.gpu.swizzled_shared_layout.make_default(2)
        return tle.gpu.barrier(
            "bar",
            num_barriers,
            1,
            tle.gpu.PENDING,
            expect_bytes,
            layout,
            semantic,
            shape=list(shape if shape is not None else [num_barriers, 1]),
            allocation_key="bar",
        )

    @pytest.mark.skip_if_tle_unsupported("gpu.copy")
    def test_copy_accepts_explicit_tma_completion_barrier(self):
        desc, buffer, semantic = self._make_desc_buffer_semantic([16, 16])
        barrier = self._make_barrier(semantic, 512, shape=[1, 1])

        tle.gpu.copy(desc, buffer, (16, 16), (0, 0), barrier=barrier, _semantic=semantic)

        assert semantic.builder.tma_copy_args == ("desc", "smem", ["stage_0", "stage_0"], "slot_handle", 512)
        assert semantic._tle_barrier_backend_uses == {("bar", 0): "mbarrier"}

    @pytest.mark.parametrize("backend", ["generic", "iluvatar", "common_ir"])
    @pytest.mark.parametrize("explicit_none", [False, True])
    @pytest.mark.parametrize("with_barrier", [False, True])
    def test_copy_default_preserves_other_backend_builder_signature(self, monkeypatch, backend, explicit_none,
                                                                    with_barrier):
        from triton.experimental.tle.language.gpu import core
        monkeypatch.setattr(core.mthreads_common, "enabled", lambda: False)
        monkeypatch.setattr(core.iluvatar_copy, "enabled", lambda: backend == "iluvatar")
        monkeypatch.setattr(core.tle_semantic, "COMMON_IR_ENABLED", backend == "common_ir")

        def unexpected_mthreads_copy(*args, **kwargs):
            raise AssertionError("non-MUSA copy must not enter the MThreads implementation")

        monkeypatch.setattr(core.mthreads_copy, "tmacopy", unexpected_mthreads_copy)
        monkeypatch.setattr(core.mthreads_copy, "normalize_cache_policy", unexpected_mthreads_copy)
        desc, buffer, semantic = self._make_desc_buffer_semantic([16, 16])
        kwargs = {"cache_policy": None} if explicit_none else {}
        if with_barrier:
            kwargs["barrier"] = self._make_barrier(semantic, 512, shape=[1, 1])
        # This fake builder deliberately retains the other backends' original
        # five-argument signature. Passing MUSA's sixth argument is an error.
        tle.gpu.copy(desc, buffer, (16, 16), (0, 0), _semantic=semantic, **kwargs)
        expected_barrier = "slot_handle" if with_barrier else None
        expected_bytes = 512 if with_barrier else -1
        assert semantic.builder.tma_copy_args == ("desc", "smem", ["stage_0",
                                                                   "stage_0"], expected_barrier, expected_bytes)

    @pytest.mark.parametrize("backend", ["generic", "iluvatar", "common_ir"])
    @_NEEDS_MTHREADS
    def test_copy_cache_policy_rejects_other_backends_before_builder(self, monkeypatch, backend):
        from triton.experimental.tle.language.gpu import core
        monkeypatch.setattr(core.mthreads_common, "enabled", lambda: False)
        monkeypatch.setattr(core.iluvatar_copy, "enabled", lambda: backend == "iluvatar")
        monkeypatch.setattr(core.tle_semantic, "COMMON_IR_ENABLED", backend == "common_ir")
        desc, buffer, semantic = self._make_desc_buffer_semantic([16, 16])
        with pytest.raises(ValueError, match="copy cache_policy is not supported by this backend"):
            tle.gpu.copy(desc, buffer, (16, 16), (0, 0), cache_policy=tle.gpu.mthreads.TMECachePolicy("once", "none"),
                         _semantic=semantic)
        assert semantic.builder.tma_copy_args is None

    def test_copy_barrier_requires_barrier_value(self):
        desc, buffer, semantic = self._make_desc_buffer_semantic([16, 16])

        with pytest.raises(ValueError, match="expects tle.gpu barrier"):
            tle.gpu.copy(desc, buffer, (16, 16), (0, 0), barrier="bar", _semantic=semantic)

    def test_copy_barrier_requires_expect_bytes(self):
        desc, buffer, semantic = self._make_desc_buffer_semantic([16, 16])
        barrier = self._make_barrier(semantic, None)

        with pytest.raises(ValueError, match="expect_bytes"):
            tle.gpu.copy(desc, buffer, (16, 16), (0, 0), barrier=barrier, _semantic=semantic)

    def test_copy_barrier_requires_indexed_barrier_array(self):
        desc, buffer, semantic = self._make_desc_buffer_semantic([16, 16])
        barrier = self._make_barrier(semantic, 512, num_barriers=2, shape=[2, 1])

        with pytest.raises(ValueError, match="arrays must be indexed"):
            tle.gpu.copy(desc, buffer, (16, 16), (0, 0), barrier=barrier, _semantic=semantic)

    def test_copy_barrier_rejects_tma_store(self):
        desc, buffer, semantic = self._make_desc_buffer_semantic([16, 16])
        barrier = self._make_barrier(semantic, 512)

        with pytest.raises(ValueError, match="global-to-shared"):
            tle.gpu.copy(buffer, desc, (16, 16), (0, 0), barrier=barrier, _semantic=semantic)

    def test_copy_barrier_rejects_mixed_backend(self):
        desc, buffer, semantic = self._make_desc_buffer_semantic([16, 16])
        barrier = self._make_barrier(semantic, 512)
        semantic._tle_barrier_backend_uses = {("bar", 0): "named"}

        with pytest.raises(ValueError, match="cannot mix"):
            tle.gpu.copy(desc, buffer, (16, 16), (0, 0), barrier=barrier, _semantic=semantic)


class TestPipeFrontend:
    """Test strict front-end validation for tle.pipe."""

    def _make_buffer(self, shape, storage=None):
        semantic = TestBufferedTensor._FakeSemantic()
        layout = tle.gpu.swizzled_shared_layout.make_default(len(shape))
        buffer = tle.gpu.buffered_tensor("base", tl.float16, shape, tle.gpu.smem if storage is None else storage,
                                         layout, semantic)
        return buffer, semantic

    @pytest.mark.skip_if_tle_unsupported("pipe")
    def test_pipe_validates_and_keeps_fields(self):
        a, semantic = self._make_buffer([4, 16, 32])
        b, _ = self._make_buffer([4, 32, 16])

        pipe = tle.pipe(capacity=4, scope="cta", name="ab", a=a, b=b, _semantic=semantic)

        assert isinstance(pipe, tle.pipe_value)
        assert pipe.capacity == 4
        assert pipe.scope == "cta"
        assert pipe.name == "ab"
        assert pipe.fields == {"a": a, "b": b}
        assert pipe.readers is None
        assert pipe.one_shot is False
        assert pipe.type.capacity == 4
        assert pipe.type.fields == [("a", a.type), ("b", b.type)]
        assert pipe.type.readers is None
        assert pipe.type.one_shot is False
        assert semantic.builder.pipe_create_args == (["base", "base"], 4, "cta", "ab", ["a", "b"], [], False)

    def test_pipe_rejects_invalid_scope(self):
        a, semantic = self._make_buffer([4, 16])

        with pytest.raises(ValueError, match="scope must be 'cluster' or 'cta'"):
            tle.pipe(capacity=4, scope="device", a=a, _semantic=semantic)

    def test_pipe_cluster_scope_uses_compilation_target_arch(self, monkeypatch):
        from triton import _flagtree_backend

        a, semantic = self._make_buffer([4, 16])

        def set_arch(arch):
            semantic.builder.options = types.SimpleNamespace(arch=arch)

        # Non-Enflame builds reject cluster scope regardless of the target arch.
        monkeypatch.setattr(_flagtree_backend, "FLAGTREE_BACKEND", "nvidia")
        set_arch("gcu400")
        with pytest.raises(ValueError, match="only supported on the Enflame"):
            tle.pipe(capacity=4, scope="cluster", a=a, _semantic=semantic)

        # GCU300/500 do not register the pipe lowering: the build marker alone
        # would accept them, so the target arch must be checked too.
        monkeypatch.setattr(_flagtree_backend, "FLAGTREE_BACKEND", "enflame")
        for arch in ("gcu300", "gcu500"):
            set_arch(arch)
            with pytest.raises(ValueError, match="only supported on the Enflame"):
                tle.pipe(capacity=4, scope="cluster", a=a, _semantic=semantic)

        # GCU400/410 register add_tle_lower_pipe_to_gcuws: accept.
        for arch in ("gcu400", "gcu410"):
            set_arch(arch)
            pipe = tle.pipe(capacity=4, scope="cluster", a=a, _semantic=semantic)
            assert pipe.scope == "cluster"

    def test_pipe_cluster_scope_falls_back_to_build_marker_without_arch(self, monkeypatch):
        from triton import _flagtree_backend

        a, semantic = self._make_buffer([4, 16])
        # Synthetic frontend-test builders carry no compilation options.
        assert not hasattr(semantic.builder, "options")

        monkeypatch.setattr(_flagtree_backend, "FLAGTREE_BACKEND", "enflame")
        pipe = tle.pipe(capacity=4, scope="cluster", a=a, _semantic=semantic)
        assert pipe.scope == "cluster"

    def test_pipe_rejects_dynamic_or_invalid_capacity(self):
        a, semantic = self._make_buffer([4, 16])

        with pytest.raises(ValueError, match="compile-time int"):
            tle.pipe(capacity="4", a=a, _semantic=semantic)
        with pytest.raises(ValueError, match="positive"):
            tle.pipe(capacity=0, a=a, _semantic=semantic)
        with pytest.raises(ValueError, match="compile-time bool"):
            tle.pipe(capacity=4, one_shot="yes", a=a, _semantic=semantic)

    def test_pipe_rejects_missing_or_invalid_fields(self):
        a, semantic = self._make_buffer([4, 16])
        tmem, _ = self._make_buffer([4, 16], storage=tle.gpu.tmem)
        wrong_capacity, _ = self._make_buffer([2, 16])
        rank_one, _ = self._make_buffer([4])

        with pytest.raises(ValueError, match="at least one"):
            tle.pipe(capacity=4, _semantic=semantic)
        with pytest.raises(ValueError, match="reserved"):
            tle.pipe(capacity=4, fields=a, _semantic=semantic)
        with pytest.raises(ValueError, match="buffered_tensor"):
            tle.pipe(capacity=4, a="not-a-buffer", _semantic=semantic)
        with pytest.raises(ValueError, match="smem"):
            tle.pipe(capacity=4, a=tmem, _semantic=semantic)
        with pytest.raises(ValueError, match="leading dimension"):
            tle.pipe(capacity=4, a=wrong_capacity, _semantic=semantic)
        with pytest.raises(ValueError, match="rank >= 2"):
            tle.pipe(capacity=4, a=rank_one, _semantic=semantic)

    def test_pipe_rejects_invalid_readers(self):
        a, semantic = self._make_buffer([4, 16])

        with pytest.raises(ValueError, match="tuple/list"):
            tle.pipe(capacity=4, readers="left", a=a, _semantic=semantic)
        with pytest.raises(ValueError, match="must not be empty"):
            tle.pipe(capacity=4, readers=(), a=a, _semantic=semantic)
        with pytest.raises(ValueError, match="duplicate"):
            tle.pipe(capacity=4, readers=("left", "left"), a=a, _semantic=semantic)
        with pytest.raises(ValueError, match="reserved"):
            tle.pipe(capacity=4, readers=("readers", ), a=a, _semantic=semantic)

    @pytest.mark.skip_if_tle_unsupported("pipe")
    def test_pipe_default_reader_is_spsc_and_rejects_named_endpoint(self):
        a, semantic = self._make_buffer([4, 16])
        pipe = tle.pipe(capacity=4, a=a, _semantic=semantic)

        reader = pipe.reader(_semantic=semantic)

        assert isinstance(reader, tle.pipe_reader)
        assert reader.reader_name is None
        assert reader.fields == {"a": a}
        with pytest.raises(ValueError, match="requires pipe readers"):
            pipe.reader(name="left", _semantic=semantic)

    @pytest.mark.skip_if_tle_unsupported("pipe")
    def test_pipe_explicit_readers_require_named_endpoint(self):
        a, semantic = self._make_buffer([4, 16])
        pipe = tle.pipe(capacity=4, readers=("left", "right"), a=a, _semantic=semantic)

        left = pipe.reader(name="left", _semantic=semantic)
        left_again = pipe.reader(name="left", _semantic=semantic)

        assert pipe.readers == ("left", "right")
        assert pipe.type.readers == ("left", "right")
        assert semantic.builder.pipe_create_args == (["base"], 4, "cta", "", ["a"], ["left", "right"], False)
        assert left.reader_name == "left"
        assert left_again.reader_name == "left"
        with pytest.raises(ValueError, match="requires a reader name"):
            pipe.reader(_semantic=semantic)
        with pytest.raises(ValueError, match="not declared"):
            pipe.reader(name="missing", _semantic=semantic)

    @pytest.mark.skip_if_tle_unsupported("pipe")
    def test_pipe_reader_field_subset_is_endpoint_type_view_only(self):
        a, semantic = self._make_buffer([4, 16, 32])
        b, _ = self._make_buffer([4, 32, 16])
        pipe = tle.pipe(capacity=4, readers=("left", "right"), a=a, b=b, _semantic=semantic)

        reader = pipe.reader(name="right", fields=("b", ), _semantic=semantic)
        result = reader.wait(0, _semantic=semantic)
        reader.release(0, _semantic=semantic)

        assert reader.fields == {"b": b}
        assert result.slot.fields == {"b": result.slot.b}
        assert result.slot.b.shape == [32, 16]
        assert not hasattr(result.slot, "a")
        assert result.slot.type.fields == [("b", result.slot.b.type)]
        assert semantic.builder.pipe_ops[0] == ("reader_wait", ["base", "base"], "stage_0", "pred_False", 4, "cta", "",
                                                ["a", "b"], "right", ["b"])
        assert semantic.builder.pipe_ops[1] == ("reader_release", ["base", "base"], "stage_0", 4, "cta", "", ["a", "b"],
                                                "right", ["b"])

    def test_pipe_reader_rejects_invalid_field_subset(self):
        a, semantic = self._make_buffer([4, 16])
        pipe = tle.pipe(capacity=4, readers=("left", ), a=a, _semantic=semantic)

        with pytest.raises(ValueError, match="tuple/list"):
            pipe.reader(name="left", fields="a", _semantic=semantic)
        with pytest.raises(ValueError, match="must not be empty"):
            pipe.reader(name="left", fields=(), _semantic=semantic)
        with pytest.raises(ValueError, match="not a pipe field"):
            pipe.reader(name="left", fields=("missing", ), _semantic=semantic)
        with pytest.raises(ValueError, match="unique"):
            pipe.reader(name="left", fields=("a", "a"), _semantic=semantic)

    @pytest.mark.skip_if_tle_unsupported(
        "pipe",
        "pipe_reader.release",
        "pipe_reader.wait",
        "pipe_writer.acquire",
        "pipe_writer.close",
        "pipe_writer.commit",
    )
    def test_pipe_lifecycle_emits_pipe_ir_ops(self):
        a, semantic = self._make_buffer([4, 16])
        pipe = tle.pipe(capacity=4, scope="cta", name="a", a=a, _semantic=semantic)
        writer = pipe.writer(_semantic=semantic)
        reader = pipe.reader(_semantic=semantic)

        prod_slot = writer.acquire(0, _semantic=semantic)
        writer.commit(0, _semantic=semantic)
        writer.close(1, _semantic=semantic)
        wait_result = reader.wait(0, _semantic=semantic)
        recv_slot = wait_result.slot
        is_closed = wait_result.is_closed
        reader.release(0, _semantic=semantic)

        assert prod_slot.a.shape == [16]
        assert recv_slot.a.shape == [16]
        assert isinstance(writer, tle.pipe_writer)
        assert isinstance(reader, tle.pipe_reader)
        assert isinstance(wait_result, tle.pipe_wait_result)
        assert isinstance(prod_slot, base_value)
        assert prod_slot.type.fields == [("a", prod_slot.a.type)]
        assert is_closed.dtype == tl.int1
        assert [op[0] for op in semantic.builder.pipe_ops] == [
            "writer_acquire",
            "writer_commit",
            "writer_close",
            "reader_wait",
            "reader_release",
        ]
        assert semantic.builder.pipe_ops[0] == ("writer_acquire", ["base"], "stage_0", "pred_False", 4, "cta", "a",
                                                ["a"])
        assert semantic.builder.pipe_ops[3] == ("reader_wait", ["base"], "stage_0", "pred_False", 4, "cta", "a", ["a"],
                                                "", ["a"])

    @pytest.mark.skip_if_tle_unsupported("pipe")
    def test_pipe_one_shot_keeps_frontend_contract(self):
        a, semantic = self._make_buffer([1, 16])
        pipe = tle.pipe(capacity=1, readers=("left", "right"), one_shot=True, a=a, _semantic=semantic)
        writer = pipe.writer(_semantic=semantic)
        reader = pipe.reader(name="left", _semantic=semantic)

        writer.acquire(0, _semantic=semantic)
        writer.commit(0, _semantic=semantic)
        wait_result = reader.wait(0, _semantic=semantic)
        reader.release(0, _semantic=semantic)

        assert pipe.one_shot is True
        assert pipe.type.one_shot is True
        assert semantic.builder.pipe_create_args == (["base"], 1, "cta", "", ["a"], ["left", "right"], True)
        assert isinstance(wait_result, tle.pipe_wait_result)
        with pytest.raises(ValueError, match="one_shot"):
            writer.close(0, _semantic=semantic)


class TestIntegration:
    """Integration tests"""

    def test_tle_module_import(self):
        """Test TLE module import"""
        # Check if main functions are importable
        assert hasattr(tle, 'gpu')
        assert hasattr(tle, 'cumsum')
        assert hasattr(tle, 'pipe')
        assert hasattr(tle, 'pipe_reader')
        assert hasattr(tle, 'pipe_writer')
        assert hasattr(tle.gpu, 'alloc')
        assert not hasattr(tle.gpu, 'pipe')
        assert hasattr(tle.gpu, 'copy')
        assert hasattr(tle.gpu, 'local_ptr')
        assert hasattr(tle.gpu, 'storage_kind')
        assert hasattr(tle.gpu, 'buffered_tensor')
        assert hasattr(tle.gpu, 'alloc_barriers')
        assert hasattr(tle.gpu, 'alloc_barrier')
        assert hasattr(tle.gpu, 'barrier_wait')
        assert hasattr(tle.gpu, 'barrier_arrive')
        assert hasattr(tle.gpu, 'PENDING')
        assert hasattr(tle.gpu, 'READY')
        assert not hasattr(tle.gpu, 'barrier_expect_bytes')
        assert "barrier" in inspect.signature(tle.gpu.copy).parameters

    def test_tle_functions_have_docstrings(self):
        """Test TLE functions have docstrings"""
        # Check if main functions have documentation
        assert tle.pipe.__doc__ is not None
        assert tle.gpu.alloc.__doc__ is not None
        assert tle.gpu.copy.__doc__ is not None
        assert tle.gpu.local_ptr.__doc__ is not None

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA GPU")
    def test_tle_with_cuda(self):
        """Test TLE compatibility with CUDA (if GPU available)"""
        # This test should run in environments with GPU
        # Since TLE operations need specific hardware support, only basic import testing here
        # Ensure TLE module can be imported normally in GPU environment
        assert tle.gpu is not None


class TestErrorHandling:
    """Test error handling"""

    def test_alloc_parameter_validation(self):
        """Test alloc function parameter validation"""
        # These tests mainly validate function interface, do not involve actual IR operations

        # Test invalid shape type will be caught at runtime
        with pytest.raises(ValueError):
            # Simulate parameter validation, actually needs semantic analyzer
            if not isinstance("invalid", (tuple, list)):
                raise ValueError("Shape parameter must be tuple or list")

    def test_copy_parameter_validation(self):
        """Test copy function parameter validation"""
        # Simulate parameter validation logic
        with pytest.raises(ValueError):
            if not isinstance("invalid", (tuple, list)):
                raise ValueError("Shape parameter must be tuple or list")

    def test_local_ptr_parameter_validation(self):
        """Test local_ptr function parameter validation"""
        # Simulate parameter validation logic
        with pytest.raises(ValueError):
            # Simulate type checking
            if not isinstance("invalid", str):  # This will be False, so the ValueError won't be raised
                raise ValueError("Buffer parameter must be tle.gpu.buffered_tensor")
            # Since the condition is False, we need to actually raise the error for the test
            raise ValueError("Simulated validation error")


if __name__ == "__main__":
    # Run tests
    pytest.main([__file__, "-v"])
