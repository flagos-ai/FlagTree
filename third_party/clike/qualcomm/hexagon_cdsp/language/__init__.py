"""Hexagon-specific C-like language types and constants."""
from triton.experimental.clike.ir.types import f32, i32
from triton.experimental.clike.language import *  # noqa: F401,F403
from triton.experimental.clike.language import __all__ as _shared
from triton.experimental.clike.language import native, primitive

vector = native("HVX_Vector")
vector_pair = native("HVX_VectorPair")
vector_pred = native("HVX_VectorPred")

# Registered tlec.call targets. The parser infers the result type from this table.
calls = {
    "sqrtf": primitive(f32, f32),
    "fabsf": primitive(f32, f32),
    "Q6_V_vzero": primitive(vector),
    "Q6_V_vsplat_R": primitive(vector, i32),
    "Q6_Vqf32_vmpy_VsfVsf": primitive(vector, vector, vector),
    "Q6_Vqf32_vadd_VsfVsf": primitive(vector, vector, vector),
    "Q6_Vqf32_vmpy_Vqf32Vqf32": primitive(vector, vector, vector),
    "Q6_Vqf32_vadd_Vqf32Vsf": primitive(vector, vector, vector),
    "Q6_Vsf_equals_Vqf32": primitive(vector, vector),
}

__all__ = [*_shared, "vector", "vector_pair", "vector_pred", "calls"]
