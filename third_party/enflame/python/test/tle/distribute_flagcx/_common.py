"""Shared helpers for the enflame FlagCX TLE test ports.

torch_gcu does not alias torch.cuda.* to torch.gcu.*; every test picks the
device module explicitly. IR assertions search every text stage the GCU
backend produces (there is no "ptx" stage; symbols show up in llir/ttgir).
"""

import torch

HAS_GCU = hasattr(torch, "gcu")
DEVICE = "gcu" if HAS_GCU else "cuda"
DEVICE_MODULE = torch.gcu if HAS_GCU else torch.cuda


def synchronize():
    DEVICE_MODULE.synchronize()


def asm_text(compiled):
    asm = compiled.asm
    parts = []
    for key in ("ttir", "ttgir", "llir", "gcuir", "ptx"):
        value = asm.get(key) if hasattr(asm, "get") else None
        if value is not None:
            parts.append(str(value))
    return "\n".join(parts)


def assert_asm(compiled, needle):
    text = asm_text(compiled)
    assert needle in text, f"{needle!r} not found in any compiled asm stage"


def assert_ttir(compiled, needle):
    assert needle in compiled.asm["ttir"], f"{needle!r} not found in ttir"
