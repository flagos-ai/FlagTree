# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: MIT
"""Built-in FlagMega op definitions.

Definitions are imported explicitly so registration is deterministic and
reviewable. This intentionally avoids source generation, an IoC container,
entry points and filesystem scanning.
"""

from __future__ import annotations

_REGISTERED = False


def ensure_registered() -> None:
    global _REGISTERED
    if _REGISTERED:
        return
    # Set the guard before importing children because decorators call back into
    # the registry while this package is being initialized.
    _REGISTERED = True
    from flagtree.flagmega.ir.ops import builtin as _builtin
    from flagtree.flagmega.ir.ops import control as _control
    from flagtree.flagmega.ir.ops import distributed as _distributed
    from flagtree.flagmega.ir.ops import math as _math
    from flagtree.flagmega.ir.ops import nn as _nn
    from flagtree.flagmega.ir.ops import shapes as _shapes
    from flagtree.flagmega.ir.ops import ftt as _ftt
    from flagtree.flagmega.ir.ops import tensors as _tensors
    from flagtree.flagmega.ir.ops import tir as _tir

    # Keep explicit references so static analyzers see these as intentional
    # side-effect imports rather than removable discovery machinery.
    assert (_builtin and _control and _distributed and _math and _nn and _shapes and _ftt and _tensors and _tir)


ensure_registered()

__all__ = ["ensure_registered"]
