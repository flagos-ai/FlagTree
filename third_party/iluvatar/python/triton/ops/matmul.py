import torch

from .. import Config, autotune, cdiv, heuristics, jit
from .. import language as tl
from .matmul_perf_model import early_config_prune, estimate_matmul_time
from .._utils import canonicalize_dtype

_ordered_datatypes = [torch.int8, torch.float16, torch.bfloat16, torch.float32]


def upcast_if_fp8(a):
    if canonicalize_dtype(a).startswith("fp8"):
        return torch.float16
    return a


def get_higher_dtype(a, b):
    a = upcast_if_fp8(a)
    b = upcast_if_fp8(b)
    if a is b:
        return a

    assert a in _ordered_datatypes
    assert b in _ordered_datatypes

    for d in _ordered_datatypes:
        if a is d:
            return b
        if b is d:
            return a


def init_to_zero(name):
    return lambda nargs: nargs[name].zero_()


def get_configs_io_bound():
    configs = []
    if hasattr(torch, "corex"):
        return configs
    for num_stages in [2, 3, 4, 5, 6]:
        for block_m in [16, 32]:
            for block_k in [32, 64]:
                for block_n in [32, 64, 128, 256]:
                    num_warps = 2 if block_n <= 64 else 4
                    configs.append(
                        Config({'BLOCK_M': block_m, 'BLOCK_N': block_n, 'BLOCK_K': block_k, 'SPLIT_K': 1},
                               num_stages=num_stages, num_warps=num_warps))
                    # split_k
                    for split_k in [2, 4, 8, 16]:
                        configs.append(
                            Config({'BLOCK_M': block_m, 'BLOCK_N': block_n, 'BLOCK_K': block_k, 'SPLIT_K': split_k},
                                   num_stages=num_stages, num_warps=num_warps, pre_hook=init_to_zero('C')))
    return configs


def get_configs_compute_bound():
    configs = []
    if hasattr(torch, "corex"):
        for block_m in [32, 64, 128, 256]:
            for block_n in [32, 64, 128, 256]:
                for block_k in [32, 64, 128]:
                    for num_stages in [1, 2, 3]:
                        num_warps = 16 if block_m >= 128 or block_n >= 128 or block_k >= 128 else 8
                        configs.append(
                            Config({'BLOCK_M': block_m, 'BLOCK_N': block_n, 'BLOCK_K': block_k, 'SPLIT_K': 1},
                                   num_stages=num_stages, num_warps=num_warps))
    return configs


def get_nv_configs():
    configs = []
    if hasattr(torch, "corex"):
        return configs
    configs = [
        # basic configs for compute-bound matmuls
        Config({'BLOCK_M': 128, 'BLOCK_N': 256, 'BLOCK_K': 32, 'SPLIT_K': 1}, num_stages=3, num_warps=8),
        Config({'BLOCK_M': 256, 'BLOCK_N': 128, 'BLOCK_K': 32, 'SPLIT_K': 1}, num_stages=3, num_warps=8),
        Config({'BLOCK_M': 256, 'BLOCK_N': 64, 'BLOCK_K': 32, 'SPLIT_K': 1}, num_stages=4, num_warps=4),
        Config({'BLOCK_M': 64, 'BLOCK_N': 256, 'BLOCK_K': 32, 'SPLIT_K': 1}, num_stages=4, num_warps=4),
        Config({'BLOCK_M': 128, 'BLOCK_N': 128, 'BLOCK_K': 32, 'SPLIT_K': 1}, num_stages=4, num_warps=4),
        Config({'BLOCK_M': 128, 'BLOCK_N': 64, 'BLOCK_K': 32, 'SPLIT_K': 1}, num_stages=4, num_warps=4),
        Config({'BLOCK_M': 64, 'BLOCK_N': 128, 'BLOCK_K': 32, 'SPLIT_K': 1}, num_stages=4, num_warps=4),
        Config({'BLOCK_M': 128, 'BLOCK_N': 32, 'BLOCK_K': 32, 'SPLIT_K': 1}, num_stages=4, num_warps=4),
        Config({'BLOCK_M': 64, 'BLOCK_N': 32, 'BLOCK_K': 32, 'SPLIT_K': 1}, num_stages=5, num_warps=2),
        # good for int8
        Config({'BLOCK_M': 128, 'BLOCK_N': 256, 'BLOCK_K': 128, 'SPLIT_K': 1}, num_stages=3, num_warps=8),
        Config({'BLOCK_M': 256, 'BLOCK_N': 128, 'BLOCK_K': 128, 'SPLIT_K': 1}, num_stages=3, num_warps=8),
        Config({'BLOCK_M': 256, 'BLOCK_N': 64, 'BLOCK_K': 128, 'SPLIT_K': 1}, num_stages=4, num_warps=4),
        Config({'BLOCK_M': 64, 'BLOCK_N': 256, 'BLOCK_K': 128, 'SPLIT_K': 1}, num_stages=4, num_warps=4),
        Config({'BLOCK_M': 128, 'BLOCK_N': 128, 'BLOCK_K': 128, 'SPLIT_K': 1}, num_stages=4, num_warps=4),
        Config({'BLOCK_M': 128, 'BLOCK_N': 64, 'BLOCK_K': 64, 'SPLIT_K': 1}, num_stages=4, num_warps=4),
        Config({'BLOCK_M': 64, 'BLOCK_N': 128, 'BLOCK_K': 64, 'SPLIT_K': 1}, num_stages=4, num_warps=4),
        Config({'BLOCK_M': 128, 'BLOCK_N': 32, 'BLOCK_K': 64, 'SPLIT_K': 1}, num_stages=4, num_warps=4),
        Config({'BLOCK_M': 64, 'BLOCK_N': 32, 'BLOCK_K': 64, 'SPLIT_K': 1}, num_stages=5, num_warps=2),
    ]
    return configs


_MATMUL_HEURISTICS = {
    'EVEN_K': lambda args: args['K'] % (args['BLOCK_K'] * args['SPLIT_K']) == 0,
    'EVEN_M': lambda args: args['M'] % args['BLOCK_M'] == 0,
    'EVEN_N': lambda args: args['N'] % args['BLOCK_N'] == 0,
}


@jit
def _sme_pad_2d_kernel(src, dst, src_rows, src_cols, dst_rows, dst_cols,  #
                       stride_src_row, stride_src_col, stride_dst_row, stride_dst_col,  #
                       ROW_CONTIGUOUS: tl.constexpr,  #
                       BLOCK_SIZE: tl.constexpr):
    program = tl.program_id(0)
    program_count = tl.num_programs(0)
    inner_offsets = tl.arange(0, BLOCK_SIZE)
    outer_size = dst_cols if ROW_CONTIGUOUS else dst_rows
    inner_size = dst_rows if ROW_CONTIGUOUS else dst_cols

    for outer in tl.range(program, outer_size, program_count):
        for inner_block in range(0, tl.cdiv(inner_size, BLOCK_SIZE)):
            inner = inner_block * BLOCK_SIZE + inner_offsets
            if ROW_CONTIGUOUS:
                # Column-major: one program walks a contiguous column.
                dst_row = inner
                dst_col = outer
            else:
                # Row-major: one program walks a contiguous row.
                dst_row = outer
                dst_col = inner
            dst_mask = inner < inner_size
            src_mask = dst_mask & (dst_row < src_rows) & (dst_col < src_cols)
            value = tl.load(src + dst_row * stride_src_row + dst_col * stride_src_col, mask=src_mask, other=0.0)
            tl.store(dst + dst_row * stride_dst_row + dst_col * stride_dst_col, value, mask=dst_mask)


def _pad_operand_for_sme(x):
    """Pack a 2-D operand to an SME-compatible physical layout when needed."""
    if not hasattr(torch, "corex") or x.ndim != 2:
        return x

    element_size = x.element_size()
    if element_size not in (1, 2, 4) or 64 % element_size != 0:
        return x

    alignment = 64 // element_size
    max_stride_bytes = 1 << 20
    rows, cols = x.shape
    stride_row, stride_col = x.stride()

    if stride_row == 1:
        leading_dim = stride_col
        if (leading_dim % alignment == 0 and leading_dim * element_size < max_stride_bytes and x.data_ptr() % 64 == 0):
            return x

        # Padding cannot reduce a stride that already exceeds the descriptor
        # limit. Leave it unchanged so the compiler selects the non-SME path.
        if leading_dim * element_size >= max_stride_bytes:
            return x
        pad_rows = (rows + alignment - 1) // alignment * alignment
        backing = torch.empty((cols, pad_rows), device=x.device, dtype=x.dtype)
        padded = backing.T
        dst_rows, dst_cols = pad_rows, cols
    elif stride_col == 1:
        leading_dim = stride_row
        if (leading_dim % alignment == 0 and leading_dim * element_size < max_stride_bytes and x.data_ptr() % 64 == 0):
            return x

        if leading_dim * element_size >= max_stride_bytes:
            return x
        pad_cols = (cols + alignment - 1) // alignment * alignment
        backing = torch.empty((rows, pad_cols), device=x.device, dtype=x.dtype)
        padded = backing
        dst_rows, dst_cols = rows, pad_cols
    else:
        return x

    row_contiguous = padded.stride(0) == 1
    outer_size = dst_cols if row_contiguous else dst_rows
    grid = (min(outer_size, 1024), )
    _sme_pad_2d_kernel[grid](
        x,
        padded,
        rows,
        cols,
        dst_rows,
        dst_cols,
        stride_row,
        stride_col,
        padded.stride(0),
        padded.stride(1),
        ROW_CONTIGUOUS=row_contiguous,
        BLOCK_SIZE=256,
    )
    return padded[:rows, :cols]


@autotune(
    configs=get_nv_configs() + get_configs_io_bound() + get_configs_compute_bound(),
    key=['M', 'N', 'K'],
    prune_configs_by={
        'early_config_prune': early_config_prune,
        'perf_model': estimate_matmul_time,
        'top_k': 15,
    },
)
@heuristics(_MATMUL_HEURISTICS)
@jit
def _kernel(A, B, C, M, N, K,  #
            stride_am, stride_ak,  #
            stride_bk, stride_bn,  #
            stride_cm, stride_cn,  #
            acc_dtype: tl.constexpr,  #
            input_precision: tl.constexpr,  #
            fp8_fast_accum: tl.constexpr,  #
            BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,  #
            GROUP_M: tl.constexpr, SPLIT_K: tl.constexpr, EVEN_K: tl.constexpr, EVEN_M: tl.constexpr,
            EVEN_N: tl.constexpr, AB_DTYPE: tl.constexpr  #
            ):
    # matrix multiplication
    pid = tl.program_id(0)
    pid_z = tl.program_id(1)
    grid_m = tl.cdiv(M, BLOCK_M)
    grid_n = tl.cdiv(N, BLOCK_N)
    # # re-order program ID for better L2 performance
    # width = GROUP_M * grid_n
    # group_id = pid // width
    # group_size = min(grid_m - group_id * GROUP_M, GROUP_M)
    # pid_m = group_id * GROUP_M + (pid % group_size)
    # pid_n = (pid % width) // (group_size)
    pid_m = pid // grid_n
    pid_n = pid % grid_n
    # do matrix multiplication
    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    ram = tl.max_contiguous(tl.multiple_of(rm % M, BLOCK_M), BLOCK_M)
    rbn = tl.max_contiguous(tl.multiple_of(rn % N, BLOCK_N), BLOCK_N)
    rk = pid_z * BLOCK_K + tl.arange(0, BLOCK_K)
    # pointers
    A = A + (ram[:, None] * stride_am + rk[None, :] * stride_ak)
    B = B + (rk[:, None] * stride_bk + rbn[None, :] * stride_bn)
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=acc_dtype)
    if EVEN_K:
        for k in range(0, tl.cdiv(K, BLOCK_K * SPLIT_K)):
            a = tl.load(A)
            b = tl.load(B)
            if AB_DTYPE is not None:
                a = a.to(AB_DTYPE)
                b = b.to(AB_DTYPE)
            if fp8_fast_accum:
                acc = tl.dot(a, b, acc, out_dtype=acc_dtype, input_precision=input_precision)
            else:
                acc += tl.dot(a, b, out_dtype=acc_dtype, input_precision=input_precision)
            A += BLOCK_K * SPLIT_K * stride_ak
            B += BLOCK_K * SPLIT_K * stride_bk
    else:
        loop_num = tl.cdiv(K, BLOCK_K * SPLIT_K) - 1
        for k in range(0, loop_num):
            a = tl.load(A)
            b = tl.load(B)
            if AB_DTYPE is not None:
                a = a.to(AB_DTYPE)
                b = b.to(AB_DTYPE)
            if fp8_fast_accum:
                acc = tl.dot(a, b, acc, out_dtype=acc_dtype, input_precision=input_precision)
            else:
                acc += tl.dot(a, b, out_dtype=acc_dtype, input_precision=input_precision)
            A += BLOCK_K * SPLIT_K * stride_ak
            B += BLOCK_K * SPLIT_K * stride_bk

        _0 = tl.zeros((1, 1), dtype=C.dtype.element_ty)
        k_remaining = K - loop_num * (BLOCK_K * SPLIT_K)
        if SPLIT_K == 1:
            a = tl.load(A, mask=rk[None, :] < k_remaining, other=_0)
            b = tl.load(B, mask=rk[:, None] < k_remaining, other=_0)
            if fp8_fast_accum:
                acc = tl.dot(a, b, acc, out_dtype=acc_dtype, input_precision=input_precision)
            else:
                acc += tl.dot(a, b, out_dtype=acc_dtype, input_precision=input_precision)
        else:
            # The final split-K group can contain complete and partial slices.
            # This predicate is CTA-uniform, so complete slices retain the
            # unmasked SME path and only the true tail pays mask correction.
            if k_remaining >= (pid_z + 1) * BLOCK_K:
                a = tl.load(A)
                b = tl.load(B)
                if fp8_fast_accum:
                    acc = tl.dot(a, b, acc, out_dtype=acc_dtype, input_precision=input_precision)
                else:
                    acc += tl.dot(a, b, out_dtype=acc_dtype, input_precision=input_precision)
            else:
                a = tl.load(A, mask=rk[None, :] < k_remaining, other=_0)
                b = tl.load(B, mask=rk[:, None] < k_remaining, other=_0)
                if fp8_fast_accum:
                    acc = tl.dot(a, b, acc, out_dtype=acc_dtype, input_precision=input_precision)
                else:
                    acc += tl.dot(a, b, out_dtype=acc_dtype, input_precision=input_precision)

    acc = acc.to(C.dtype.element_ty)
    # rematerialize rm and rn to save registers
    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    C = C + (rm[:, None] * stride_cm + rn[None, :] * stride_cn)
    # handles write-back with reduction-splitting
    if EVEN_M and EVEN_N:
        if SPLIT_K == 1:
            tl.store(C, acc)
        else:
            tl.atomic_add(C, acc)
    else:
        mask = (rm < M)[:, None] & (rn < N)[None, :]
        if SPLIT_K == 1:
            tl.store(C, acc, mask=mask)
        else:
            tl.atomic_add(C, acc, mask=mask)


class _matmul(torch.autograd.Function):
    kernel = _kernel

    _locks = {}

    @staticmethod
    def _call(a, b, acc_dtype, input_precision, fp8_fast_accum, output_dtype):
        device = a.device
        # handle non-contiguous inputs if necessary
        if a.stride(0) > 1 and a.stride(1) > 1:
            a = a.contiguous()
        if b.stride(0) > 1 and b.stride(1) > 1:
            b = b.contiguous()
        # checks constraints
        assert a.shape[1] == b.shape[0], "incompatible dimensions"
        M, K = a.shape
        _, N = b.shape

        # SME requires 64-byte aligned bases and leading dimensions.  Pack
        # misaligned operands before GEMM while preserving their logical shape.
        if K > 128 and (K * a.element_size()) % 64 == 0 and (K * b.element_size()) % 64 == 0:
            a = _pad_operand_for_sme(a)
            b = _pad_operand_for_sme(b)

        if isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor) and \
                a.dtype == torch.float8_e4m3fn and b.dtype == torch.float8_e4m3fn:
            from .fp8_matmul import gluon_fp8_mm
            out = gluon_fp8_mm(a, b, acc_dtype, input_precision, fp8_fast_accum, output_dtype)
            if out is not None:
                return out

        # common type between a and b
        ab_dtype = get_higher_dtype(a.dtype, b.dtype)

        # allocates output
        if (output_dtype is None):
            output_dtype = ab_dtype

        c = torch.empty((M, N), device=device, dtype=output_dtype)

        # Allowed types for acc_type given the types of a and b.
        supported_acc_dtypes = {
            torch.float16: (torch.float32, torch.float16), torch.bfloat16: (torch.float32, torch.bfloat16),
            torch.float32: (torch.float32, ), torch.int8: (torch.int32, )
        }

        if acc_dtype is None:
            acc_dtype = supported_acc_dtypes[ab_dtype][0]
        else:
            assert isinstance(acc_dtype, torch.dtype), "acc_dtype must be a torch.dtype"
            assert acc_dtype in supported_acc_dtypes[a.dtype], "acc_dtype not compatible with the type of a"
            assert acc_dtype in supported_acc_dtypes[b.dtype], "acc_dtype not compatible with the type of b"

        def to_tl_type(ty):
            return getattr(tl, str(ty).split(".")[-1])

        acc_dtype = to_tl_type(acc_dtype)
        ab_dtype = to_tl_type(ab_dtype)
        output_dtype = to_tl_type(output_dtype)

        # Tensor cores support input with mixed float8 types.
        if a.dtype in [tl.float8e4nv, tl.float8e5] and b.dtype in [tl.float8e4nv, tl.float8e5]:
            ab_dtype = None
        # launch kernel
        grid = lambda META: (cdiv(M, META['BLOCK_M']) * cdiv(N, META['BLOCK_N']), META['SPLIT_K'])
        _kernel[grid](
            a, b, c, M, N, K,  #
            a.stride(0), a.stride(1),  #
            b.stride(0), b.stride(1),  #
            c.stride(0), c.stride(1),  #
            acc_dtype=acc_dtype,  #
            input_precision=input_precision,  #
            fp8_fast_accum=fp8_fast_accum,  #
            GROUP_M=8, AB_DTYPE=ab_dtype)
        return c

    @staticmethod
    def forward(ctx, a, b, acc_dtype=None, input_precision=None, fp8_fast_accum=True, output_dtype=None):
        return _matmul._call(a, b, acc_dtype=acc_dtype, input_precision=input_precision, fp8_fast_accum=fp8_fast_accum,
                             output_dtype=output_dtype)


matmul = _matmul.apply
