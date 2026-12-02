"""Temporary paired GPU probes for the NVIDIA CommonIR acceptance matrix."""
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile

spec = json.loads(Path(__file__).with_suffix(".json").read_text())


def cache_kernel():
    import torch
    sys.path.insert(0, str(Path.cwd() / "python/test"))
    from tle.integration.test_tle_ws_tma_gemm import ws_pipe_multi_tma_writer_gemm
    torch.manual_seed(2031)
    a = torch.randn(64, 64, device="cuda", dtype=torch.float16)
    b = torch.randn(64, 16, device="cuda", dtype=torch.float16)
    c = torch.empty(64, 16, device="cuda", dtype=torch.float32)
    kernel = ws_pipe_multi_tma_writer_gemm(a, b, c, 4, 16, 2)
    torch.testing.assert_close(c, a.float() @ b.float(), atol=.05, rtol=.05)
    ir = kernel.asm["ttgir"]
    print("TTGIR", ir.count("tt.call"), hashlib.sha256(ir.encode()).hexdigest(), flush=True)


def environment(mode, cache):
    env = dict(os.environ, TRITON_CACHE_DIR=str(cache))
    env.pop("FLAGTREE_COMMON_IR", None)
    if mode == "off":
        env["FLAGTREE_COMMON_IR"] = "0"
    return env


def cache_check(root):
    values = {}
    for label, mode, cache in [
        ("cold-off","off","off-on"), ("warm-on","on","off-on"),
        ("cold-on","on","on-off"), ("warm-off","off","on-off"),
    ]:
        p = subprocess.run([sys.executable, __file__, "cache-kernel"], env=environment(mode, root/cache),
                           stdout=subprocess.PIPE, text=True)
        print(label, p.returncode, p.stdout, flush=True)
        if p.returncode:
            return 2
        values[label] = next(line for line in p.stdout.splitlines() if line.startswith("TTGIR "))
    if values["cold-on"] == values["cold-off"]:
        print("CACHE inconclusive: the cold controls have identical IR")
        return 2
    mismatch = [m for m in ("off","on") if values["cold-"+m] != values["warm-"+m]]
    print("CACHE shared-cache mismatches:", mismatch, flush=True)
    return int(bool(mismatch))


def run_task(task, root):
    if task == "E1":
        return cache_check(root)
    nodes = spec[task]
    if nodes[0].startswith("python3 "):
        commands = [[sys.executable, *shlex.split(nodes[0])[1:]]]
    else:
        batches = [[item] for item in nodes] if task in ("B1","C3") else [nodes]
        commands = [[sys.executable, "-m", "pytest", "-q", "--tb=short", "-s", *batch] for batch in batches]
    failed = False
    extra = {}
    if task == "C6":
        binding_probe = "from mlir.dialects import nvvm; import inspect; print(inspect.signature(nvvm.barrier)); assert 'barrier_id' in inspect.signature(nvvm.barrier).parameters"
        if subprocess.run([sys.executable,"-c",binding_probe]).returncode:
            deps = root/"mlir21"
            # The tutorial uses the MLIR 21 nvvm.barrier signature. Isolate the matching bindings.
            p = subprocess.run([sys.executable,"-m","pip","install","--only-binary=:all:","--no-deps","--retries","1","--timeout","20","--target",str(deps),
                                "xtc-mlir-python-bindings==21.1.2.8","xtc-llvm-tools==21.1.2.6"])
            if p.returncode == 0:
                extra = {"PYTHONPATH": str(deps)+os.pathsep+os.getenv("PYTHONPATH",""),
                         "LD_LIBRARY_PATH": str(deps/"llvm/lib")+os.pathsep+os.getenv("LD_LIBRARY_PATH","")}
    for mode in ("off","on"):
        env = {**environment(mode,root/mode), **extra}
        subprocess.run([sys.executable,"-c","import os;from triton._common_ir import AVAILABLE,ENABLED;print('CommonIR capability/effective:',AVAILABLE,ENABLED);assert AVAILABLE and ENABLED==(os.getenv('FLAGTREE_COMMON_IR')!='0')"],env=env,check=True)
        for command in commands:
            print("BEGIN", task, mode, shlex.join(command), flush=True)
            code = subprocess.run(command, env=env).returncode
            print("EVIDENCE", task, mode, code, flush=True)
            failed |= code != 0
    return int(failed)


if __name__ == "__main__":
    if sys.argv[1] == "cache-kernel":
        cache_kernel()
    else:
        with tempfile.TemporaryDirectory(dir=os.getenv("RUNNER_TEMP")) as temp:
            sys.exit(run_task(sys.argv[1], Path(temp)))
