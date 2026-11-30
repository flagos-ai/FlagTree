# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: MIT
"""Distribution preservation for shape changes on broadcast axes."""

from flagtree.flagmega.errors import IRSchemaError
from flagtree.flagmega.ir.model import DistributedType, SBP
from dataclasses import replace


def preserve_unchanged_axes(source, output):
    if not isinstance(source, DistributedType):
        return output
    for axis, (before, after) in enumerate(zip(source.tensor.shape, output.shape, strict=True)):
        if before != after and source.axis_policies[axis] != SBP.broadcast():
            raise IRSchemaError("Shape transforms on split axes require explicit resharding.")
    return replace(source, tensor=output)
