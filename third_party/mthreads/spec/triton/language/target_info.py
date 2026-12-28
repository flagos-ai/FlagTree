from triton.runtime import driver
from triton.runtime.jit import constexpr_function
from triton.backends.mthreads._musa_arch import musa_capability_from_arch

__all__ = ["current_target"]


def current_target():
    try:
        active_driver = driver.active
    except RuntimeError:
        # If there is no active driver, return None
        return None
    return active_driver.get_current_target()


current_target.__triton_builtin__ = True


@constexpr_function
def is_cuda():
    target = current_target()
    return target is not None and target.backend == "cuda"


@constexpr_function
def cuda_capability_geq(major, minor=0):
    """
    Determines whether we have compute capability >= (major, minor) and
    returns this as a constexpr boolean. This can be used for guarding
    inline asm implementations that require a certain compute capability.
    """
    target = current_target()
    if target is None or target.backend != "cuda":
        return False
    assert isinstance(target.arch, int)
    return target.arch >= major * 10 + minor


@constexpr_function
def is_musa():
    target = current_target()
    return target is not None and target.backend == "musa"


@constexpr_function
def musa_capability_geq(major, minor=0):
    """
    Determines whether we have MUSA capability >= (major, minor) and
    returns this as a constexpr boolean. This can be used for guarding
    inline asm implementations that require a certain MUSA capability.
    """
    target = current_target()
    if target is None or target.backend != "musa":
        return False
    capability = musa_capability_from_arch(target.arch)
    return capability is not None and capability >= major * 10 + minor


@constexpr_function
def is_hip():
    target = current_target()
    return target is not None and target.backend == "hip"


@constexpr_function
def is_hip_cdna3():
    target = current_target()
    return target is not None and target.arch == "gfx942"


@constexpr_function
def is_hip_cdna4():
    target = current_target()
    return target is not None and target.arch == "gfx950"


@constexpr_function
def is_hip_gfx1250():
    # Triton 3.8/3.9 API parity (triton-lang/triton#9651, #11945) for
    # packages written against it, such as vLLM's triton_kernels. An
    # architecture check only: FlagTree does not support gfx1250, so it is
    # False on every device FlagTree supports.
    target = current_target()
    return target is not None and target.backend == "hip" and target.arch.startswith("gfx1250")


# Upstream main renamed the predicate is_hip_cdna5 (triton-lang/triton#12279);
# both names are the same constexpr function.
is_hip_cdna5 = is_hip_gfx1250
