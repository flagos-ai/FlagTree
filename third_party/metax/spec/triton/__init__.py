def layout_tune():
    """Tune layout candidates for the wrapped @triton.jit kernel (MetaX CommonIR)."""
    from triton.runtime._commonir_layout_tune import LayoutTuner
    return LayoutTuner


def triton_extend_globals(globals_dict):
    globals_dict["layout_tune"] = layout_tune


def language_extend_globals(globals_dict):
    from triton.language.core import fp_to_fp4, fp4_to_fp_scaled

    globals_dict["fp_to_fp4"] = fp_to_fp4
    globals_dict["fp4_to_fp_scaled"] = fp4_to_fp_scaled
