"""Gate Iluvatar tle.pipe and tle.gpu.warp_specialize.

Default off. The two entry points raise immediately with the reason support
is still incomplete. Set ILU_ENABLE_TLE_PIPE_WS=1 to run the
experimental lowering and its tests.
"""

import os

ENV = "ILU_ENABLE_TLE_PIPE_WS"

_ON = {"1", "true", "yes", "on"}

# (defining module, function name) -> public API name
_GATED = {
    ("triton.experimental.tle.language.pipe", "pipe"): "tle.pipe",
    ("triton.experimental.tle.language.gpu.core", "warp_specialize"): "tle.gpu.warp_specialize",
}

# ivcore11：没有硬件 mbarrier，也没有硬件 named barrier，也没有 setmaxnreg。
_DETAILS = {
    "tle.pipe": "当前架构不支持硬件mbarrier，当前实现是共享内存软件模拟。",
    "tle.gpu.warp_specialize": ("当前架构不支持硬件named barrier，当前实现是共享内存软件模拟；"
                                "不支持setmaxnreg，分区寄存器不能按请求重分配。"),
}

SKIP_REASON = ("Iluvatar tle.pipe / tle.gpu.warp_specialize 默认关闭（支持不完善）。"
               f"设置 {ENV}=1 后才会编译并运行这些测试。")


def pipe_ws_enabled() -> bool:
    return os.environ.get(ENV, "").strip().lower() in _ON


def _origin(fn):
    seen = set()
    cur = fn
    while True:
        marker = id(cur)
        if marker in seen:
            return cur
        seen.add(marker)
        nxt = getattr(cur, "__wrapped__", None)
        if nxt is None:
            return cur
        cur = nxt


def _reason(kind: str) -> str:
    return (f"Iluvatar 上 {kind} 支持不完善，调用后直接返回。"
            f"{_DETAILS[kind]}"
            f"\n当前仅实验, 性能未达到可用标准，设置 {ENV}=1 才会编译并运行。")


def reject_if_disabled(fn) -> None:
    """Stop tle.pipe / warp_specialize before their bodies run.

    No-op when ILU_ENABLE_TLE_PIPE_WS is enabled, and for every
    other builtin.
    """
    if pipe_ws_enabled() or fn is None:
        return
    origin = _origin(fn)
    kind = _GATED.get((getattr(origin, "__module__", ""), getattr(origin, "__name__", "")))
    if kind is None:
        return
    raise NotImplementedError(_reason(kind))
