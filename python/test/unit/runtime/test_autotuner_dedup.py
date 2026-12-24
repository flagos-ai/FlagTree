import ast
import functools
import torch

from triton import knobs
from triton.runtime.adjust_kernel_param import clear_analysis_cache
from triton.runtime.autotuner import Autotuner, Config
from triton.runtime.jit import JITFunction


class _StubKernel:

    def __init__(self, arg_names=("x", "N")):
        self.arg_names = list(arg_names)
        self.fn = lambda *args, **kwargs: None
        self.calls = []

    def run(self, *args, **kwargs):
        self.calls.append((args, dict(kwargs)))
        return kwargs


class _StubJITKernel(JITFunction):
    """Minimal JITFunction subclass for CPU-only AABS + Autotuner tests."""

    def __init__(self, source, arg_names=("x", "N", "BLOCK")):
        self.source = source
        self.__globals__ = {}
        self.arg_names = list(arg_names)
        self.fn = lambda *args, **kwargs: None
        self.calls = []

    def parse(self):
        return ast.parse(self.source)

    def run(self, *args, **kwargs):
        self.calls.append((args, dict(kwargs)))
        return kwargs


def _make_tuner(configs, do_bench, *, key=("N", ), arg_names=("x", "N"), kernel=None):
    stub = _StubKernel(arg_names=arg_names) if kernel is None else kernel
    return stub, Autotuner(
        stub,
        arg_names=list(arg_names),
        configs=configs,
        key=list(key),
        reset_to_zero=None,
        restore_value=None,
        do_bench=do_bench,
    )


def test_autotuner_allows_unhashable_launch_kwargs_and_non_bool_eq():
    latencies = {32: [2.0, 2.0, 2.0], 64: [0.5, 0.5, 0.5]}
    bench_calls = []

    def fake_bench(kernel_call, quantiles):
        kernel_call()
        block = stub.calls[-1][1]["BLOCK"]
        bench_calls.append(block)
        return latencies[block]

    with knobs.autotuning.scope():
        knobs.autotuning.cache = False
        knobs.autotuning.adjust_block_size = False
        configs = [Config({"BLOCK": 32}), Config({"BLOCK": 64})]
        stub, tuner = _make_tuner(configs, fake_bench)

        # Dict and list launch kwargs (e.g., extern_libs) must not raise TypeError.
        tuner.run("x_val", 128, extern_libs={"math": "/tmp/libmath.bc"}, extra_list=[1, 2])
        assert bench_calls == [32, 64]
        assert tuner.best_config.kwargs["BLOCK"] == 64
        assert tuner.seen_tuned_metas == {}

        # Unhashable pre_hook in _bench skips deduplication cleanly without crashing.
        class _UnhashableHook:

            def __eq__(self, other):
                return isinstance(other, _UnhashableHook)

            __hash__ = None

            def __call__(self, nargs):
                pass

        tuner.nargs = {"x": "x_val", "N": 128}
        tuner.seen_tuned_metas = {}
        assert tuner._bench("x_val", 128, config=Config({"BLOCK": 32}, pre_hook=_UnhashableHook())) == [2.0, 2.0, 2.0]
        assert tuner._bench("x_val", 128, config=Config({"BLOCK": 32}, pre_hook=_UnhashableHook())) == [2.0, 2.0, 2.0]
        assert tuner.seen_tuned_metas == {}
        assert bench_calls == [32, 64, 32, 32]

        # Hashable wrapper whose __eq__ returns a multi-element Tensor must not raise RuntimeError on lookup.
        class _TensorBox:

            def __init__(self, tensor):
                self.tensor = tensor

            def __hash__(self):
                return hash(tuple(self.tensor.shape))

            def __eq__(self, other):
                return self.tensor == other.tensor

        tuner.seen_tuned_metas = {}
        assert tuner._bench("x_val", 128, config=Config({"BLOCK": 32, "BOX":
                                                         _TensorBox(torch.tensor([1, 2]))})) == [2.0, 2.0, 2.0]
        assert tuner._bench("x_val", 128, config=Config({"BLOCK": 32, "BOX":
                                                         _TensorBox(torch.tensor([1, 3]))})) == [2.0, 2.0, 2.0]


def test_autotuner_does_not_deduplicate_configs_with_distinct_pre_hooks():
    hook_log = []

    def hook_slow(nargs):
        hook_log.append("slow")

    def hook_fast(nargs):
        hook_log.append("fast")

    def fake_bench(kernel_call, quantiles):
        kernel_call()
        return [1.0, 1.0, 1.0] if hook_log[-1] == "slow" else [0.1, 0.1, 0.1]

    with knobs.autotuning.scope():
        knobs.autotuning.cache = False
        knobs.autotuning.adjust_block_size = False
        configs = [
            Config({"BLOCK": 64}, pre_hook=hook_slow),
            Config({"BLOCK": 64}, pre_hook=hook_fast),
        ]
        _, tuner = _make_tuner(configs, fake_bench)
        tuner.run("x_val", 128)

    assert hook_log == ["slow", "fast", "fast"]
    assert tuner.best_config.pre_hook is hook_fast


def test_autotuner_bench_distinguishes_equal_values_of_different_types_nested_and_signed_zero():

    class _FakeConstexpr:

        def __init__(self, value):
            self.value = value

        def __hash__(self):
            return hash(self.value)

        def __eq__(self, other):
            return isinstance(other, _FakeConstexpr) and self.value == other.value

    _FakeConstexpr.__name__ = "constexpr"

    bench_count = 0

    def fake_bench(kernel_call, quantiles):
        nonlocal bench_count
        bench_count += 1
        kernel_call()
        return [0.5, 0.5, 0.5]

    with knobs.autotuning.scope():
        knobs.autotuning.cache = False
        knobs.autotuning.adjust_block_size = False
        _, tuner = _make_tuner([Config({"V": 1})], fake_bench)
        tuner.nargs = {"x": "x_val", "N": 128}
        tuner.seen_tuned_metas = {}

        distinct_values = [
            1,
            1.0,
            True,
            (1, 16),
            (True, 16),
            (1.0, 16),
            frozenset({1}),
            frozenset({True}),
            0.0,
            -0.0,
            _FakeConstexpr(1),
            _FakeConstexpr(True),
        ]
        for val in distinct_values:
            tuner._bench("x_val", 128, config=Config({"V": val}))

        assert bench_count == len(distinct_values)

        # Repeating an identical value with the same type still deduplicates.
        tuner._bench("x_val", 128, config=Config({"V": -0.0}))
        tuner._bench("x_val", 128, config=Config({"V": (True, 16)}))
        assert bench_count == len(distinct_values)


def test_autotuner_aabs_dedup_respects_pre_hook_and_releases_tensor_kwargs():
    source = """
def masked_kernel(x, N, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    val = tl.load(x + offsets, mask=offsets < N)
"""
    src = torch.zeros(33)

    # 1) Shared pre_hook (partial): AABS shrinks BLOCK=128 and BLOCK=256 both to 64 -> dedup to 1 bench.
    bench_count = 0

    def _tag_hook(label, nargs):
        pass

    shared_hook = functools.partial(_tag_hook, "shared")

    def fake_bench_shared(kernel_call, quantiles):
        nonlocal bench_count
        bench_count += 1
        kernel_call()
        return [0.5, 0.5, 0.5]

    with knobs.autotuning.scope():
        knobs.autotuning.cache = False
        knobs.autotuning.adjust_block_size = True
        clear_analysis_cache()
        kernel = _StubJITKernel(source)
        _, tuner = _make_tuner(
            [Config({"BLOCK": 128}, pre_hook=shared_hook),
             Config({"BLOCK": 256}, pre_hook=shared_hook)],
            fake_bench_shared,
            arg_names=("x", "N"),
            kernel=kernel,
        )
        tuner.run(src, 33, extra_tensor=src)

    assert bench_count == 1
    assert tuner.best_config.kwargs["BLOCK"] == 64
    assert tuner.seen_tuned_metas == {}

    # 2) Distinct pre_hooks: AABS shrinks both to BLOCK=64, yet both hooks must be benchmarked.
    hook_log = []

    def _rec_hook(label, nargs):
        hook_log.append((label, nargs["BLOCK"]))

    hook_a = functools.partial(_rec_hook, "a")
    hook_b = functools.partial(_rec_hook, "b")

    def fake_bench_distinct(kernel_call, quantiles):
        kernel_call()
        return [1.0, 1.0, 1.0] if hook_log[-1][0] == "a" else [0.1, 0.1, 0.1]

    with knobs.autotuning.scope():
        knobs.autotuning.cache = False
        knobs.autotuning.adjust_block_size = True
        clear_analysis_cache()
        kernel2 = _StubJITKernel(source)
        _, tuner2 = _make_tuner(
            [Config({"BLOCK": 128}, pre_hook=hook_a),
             Config({"BLOCK": 256}, pre_hook=hook_b)],
            fake_bench_distinct,
            arg_names=("x", "N"),
            kernel=kernel2,
        )
        tuner2.run(src, 33, extra_tensor=src)

    assert hook_log == [("a", 64), ("b", 64), ("b", 64)]
    assert tuner2.best_config.kwargs["BLOCK"] == 64
    assert tuner2.seen_tuned_metas == {}
