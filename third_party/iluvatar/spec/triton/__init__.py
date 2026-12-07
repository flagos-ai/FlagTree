from ._filecheck import filecheck_anonymize_ir, filecheck_default_kwargs, filecheck_make_ir, spec_get_stub_target
from .testing import get_max_tensorcore_tflops, nvsmi


def language_extend_globals(globals_dict):
    # NOTE: Must use absolute path import.
    from triton.language.core import corex_sme
    globals_dict["corex_sme"] = corex_sme


def gluon_extend_language():
    # NOTE: Must use absolute path import.
    from triton.experimental.gluon import language, iluvatar
    language.BlockedLayout = iluvatar.IluvatarBlockedLayout
    language.DotOperandLayout = iluvatar.IluvatarDotOperandLayout
    language.SwizzledSharedLayout = iluvatar.IluvatarSwizzledSharedLayout
    language.iluvatar = iluvatar


__all__ = [
    "filecheck_make_ir",
    "get_max_tensorcore_tflops",
    "nvsmi",
    "spec_get_stub_target",
    "filecheck_anonymize_ir",
    "filecheck_default_kwargs",
    "gluon_extend_language",
    "language_extend_globals",
]
