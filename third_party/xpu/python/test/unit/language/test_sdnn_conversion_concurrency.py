"""Check the boundary around the prebuilt SDNN allocation state."""
import threading
from concurrent.futures import ThreadPoolExecutor

import pytest

from triton.backends.xpu import compiler


def test_sdnn_conversion_scope():
    entered = threading.Event()
    release = threading.Event()
    attempted = threading.Event()
    order = []

    class Passes:

        def run(self, module, stage):
            assert stage == "make_llir"
            if module == "first":
                entered.set()
                assert release.wait(10)
                order.append("first")
            else:
                order.append(module)

    def second():
        attempted.set()
        compiler._run_llvm_conversion(Passes(), "second", True)

    with ThreadPoolExecutor(max_workers=3) as workers:
        first = workers.submit(compiler._run_llvm_conversion, Passes(), "first", True)
        try:
            assert entered.wait(10)
            other = workers.submit(second)
            assert attempted.wait(10)
            workers.submit(compiler._run_llvm_conversion, Passes(), "cluster", False).result(timeout=10)
            assert order == ["cluster"]
        finally:
            release.set()
        first.result()
        other.result()
    assert order == ["cluster", "first", "second"]


def test_sdnn_failure_releases_lock():

    class Failure:

        def run(self, module, stage):
            raise RuntimeError("conversion error")

    with pytest.raises(RuntimeError, match="conversion error"):
        compiler._run_llvm_conversion(Failure(), None, True)
    assert not compiler._sdnn_conversion_lock.locked()
