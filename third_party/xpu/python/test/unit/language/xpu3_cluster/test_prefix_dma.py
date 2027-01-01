"""XPU3 regression tests for the shape of a mask and the addresses it selects."""
import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import triton
import triton.language as tl
from triton.compiler.compiler import _xpu_stack_limit


class TestStackPressure(unittest.TestCase):

    def _plan(self, hint, limit=4096, **kw):
        module = SimpleNamespace(get_int_attr=lambda name: hint if name == "xpu.dma_stack_bytes" else None)
        meta = dict(buffer_size_limit=limit, **kw)
        result = _xpu_stack_limit(module, meta)
        self.assertEqual(meta["buffer_size_limit"], limit)
        return result, meta.get("xpu_stack_estimates", [])

    @patch.dict(os.environ, TRITON_TUNE_BUFFER_LM_SIZE="8000")
    def test_skip_only_estimated_overflow(self):
        self.assertEqual(self._plan(None)[0], None)
        self.assertEqual(self._plan(8000)[0], None)
        self.assertEqual(self._plan(8001)[0], 2048)
        self.assertEqual(self._plan(32001)[0], 512)
        self.assertEqual(self._plan(8192, 2048), (1024, [dict(limit=2048, estimate_bytes=8192, next_limit=1024)]))
        self.assertEqual(self._plan(16384, 16)[0], None)
        self.assertEqual(self._plan(16384, 1280), (None, []))

    def test_unrelated_lowering(self):
        for option in ["is_tle", "is_sdnn"]:
            self.assertEqual(self._plan(16384, **{option: True}), (None, []))

    @patch.dict(os.environ, TRITON_TUNE_BUFFER_LM_SIZE="4096")
    def test_tighter_budget(self):
        self.assertEqual(self._plan(7000)[0], 2048)


@triton.jit(do_not_specialize=["n"])
def _masked_copy(x, filled, masked, n, KIND: tl.constexpr, B: tl.constexpr):
    i = tl.program_id(0) * B + tl.arange(0, B)
    pos = i
    keep = i < n
    if KIND == 1:
        keep = 12 * B - 1 - i < n
    elif KIND == 2:
        keep = (i < n) & (i % 5 != 2)
    elif KIND == 3:
        keep = 2 * i < n
    elif KIND == 4:
        keep = i < (i % 7) * 469 + n
    elif KIND == 5:
        keep = (i + 1) % B < n // 3
    elif KIND == 6:
        pos = 12 * B - 1 - i
    elif KIND == 7:
        pos = i // 43 * 47 + i % 43
    elif KIND == 8:
        pos = i % 43
    elif KIND == 9:
        keep = i % 32 < 11
    val = tl.load(x + pos, mask=keep, other=-31.)
    tl.store(filled + i, val)
    tl.store(masked + i, val + 1., mask=keep)


@triton.jit
def _rows(x, dst, N: tl.constexpr, B: tl.constexpr, PERIOD: tl.constexpr, PITCH: tl.constexpr):
    k = tl.program_id(0).to(tl.int64) * B + tl.arange(0, B)
    src = k // PERIOD * PITCH + k % PERIOD
    val = tl.load(x + src, k < N, other=-13.)
    tl.store(dst + k, val + 1., k < N)


class TestPrefixDma(unittest.TestCase):

    def setUp(self):
        import torch
        if triton.runtime.driver.active.get_current_target().arch != 3:
            self.skipTest("requires XPU3")
        self.torch = torch

    def test_mask_shape_and_padding(self):
        torch = self.torch
        i = torch.arange(3072)
        x = torch.arange(4096).remainder(251).to(torch.bfloat16)
        device_x = x.cuda()
        modes = [(0, n) for n in (0, 1, 127, 128, 129, 256, 257, 3059, 3072)]
        modes += [(1, 513), (2, 3059), (3, 513), (4, 128), (5, 513), (6, 3059), (7, 3059), (8, 3059), (9, 11)]
        for mode, n in modes:
            with self.subTest(mode=mode, n=n):
                filled, written = [torch.full((3200, ), -39, dtype=x.dtype, device="cuda") for _ in range(2)]
                _masked_copy[(12, )](device_x, filled[64:-64], written[64:-64], n, mode, 256, num_warps=16,
                                     buffer_size_limit=256)
                active = {
                    1: 3071 - i < n, 2: (i < n) & (i % 5 != 2), 3: 2 * i < n, 4: i < (i % 7) * 469 + n, 5: (i + 1) % 256
                    < n // 3, 9: i % 32 < 11
                }.get(mode, i < n)
                pos = {6: 3071 - i, 7: i // 43 * 47 + i % 43, 8: i % 43}.get(mode, i)
                for buf, other, delta in [(filled, -31., 0), (written, -39., 1)]:
                    expected = torch.full((3200, ), -39, dtype=x.dtype)
                    expected[64:-64] = torch.where(active, x[pos].float() + delta, other)
                    self.assertTrue(torch.equal(buf.cpu(), expected))
        self.assertTrue(torch.equal(device_x.cpu(), x))

    def test_crossing_and_short_last_row(self):
        torch = self.torch
        for n, period, pitch in [(7901, 137, 0), (7953, 197, 491), (8055, 128, 128)]:
            with self.subTest(period=period, pitch=pitch):
                x = torch.arange(32768).remainder(107).to(torch.bfloat16)
                out = torch.full((8320, ), -39., dtype=x.dtype, device="cuda")
                _rows[(2, )](x.cuda(), out[64:-64], n, 4096, period, pitch, num_warps=16, buffer_size_limit=256)
                i = torch.arange(n)
                expected = torch.full((8320, ), -39., dtype=x.dtype)
                expected[64:64 + n] = x[i // period * pitch + i % period] + 1
                self.assertTrue(torch.equal(out.cpu(), expected))
