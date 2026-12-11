"""Compiler coverage for the MUSA node-transfer fusion pass."""

import pytest
from triton._C import libtriton


def _fuse(tmp_path, src):
    mthreads = getattr(libtriton, "mthreads", None)
    tle = getattr(mthreads, "tle", None)
    fuse = getattr(getattr(tle, "passes", None), "add_fuse_node_remote_transfers", None)
    if fuse is None:
        pytest.skip("requires the MUSA TLE node-transfer pass")

    ctx = libtriton.ir.context()
    libtriton.ir.load_dialects(ctx)
    mthreads.load_dialects(ctx)
    ttir = tmp_path / "node_copy.mlir"
    ttir.write_text(src)
    module = libtriton.ir.parse_mlir_module(str(ttir), ctx)
    pm = libtriton.ir.pass_manager(ctx)
    fuse(pm)
    pm.run(module, "fuse_node_remote_transfers")
    return str(module)


def test_put_signal_separate_windows(tmp_path):
    module = _fuse(
        tmp_path, """
tt.func @put_signal(%buf: !tt.ptr<i64>, %local: i64, %remote: i64, %comm: i64, %peer: i32, %slot: i32) {
  %dst = "tle.remote_pointers"(%remote, %comm, %peer, %slot, %local)
    <{operandSegmentSizes = array<i32: 1, 1, 1, 0, 1, 1>, space = "node", context_id = 0 : i32, coop_kind = 0 : i32}>
    : (i64, i64, i32, i32, i64) -> !tt.ptr<i64>
  %value = tt.load %buf : !tt.ptr<i64>
  tt.store %dst, %value : !tt.ptr<i64>
  tt.return
}
""")
    put = next(line for line in module.splitlines() if '"tle.node_put"' in line)
    assert '"tle.node_put"(%arg1, %arg2, %arg3, %arg4,' in put
    assert "%arg5)" in put
    assert "tt.load" not in module
    assert "tt.store" not in module


def test_put_without_signal(tmp_path):
    module = _fuse(
        tmp_path, """
tt.func @put_plain(%buf: !tt.ptr<i64>, %mem: i64, %comm: i64, %peer: i32) {
  %dst = "tle.remote_pointers"(%mem, %comm, %peer)
    <{operandSegmentSizes = array<i32: 1, 1, 1, 0, 0, 0>, space = "node", context_id = 0 : i32, coop_kind = 0 : i32}>
    : (i64, i64, i32) -> !tt.ptr<i64>
  %value = tt.load %buf : !tt.ptr<i64>
  tt.store %dst, %value : !tt.ptr<i64>
  tt.return
}
""")
    put = next(line for line in module.splitlines() if '"tle.node_put"' in line)
    assert '"tle.node_put"(%arg1, %arg1, %arg2, %arg3,' in put
    assert put.partition(")")[0].count(",") == 6
    assert "tt.load" not in module
    assert "tt.store" not in module


def test_get_with_signal_is_rejected(tmp_path, capfd):
    with pytest.raises(RuntimeError, match="PassManager::run failed"):
        _fuse(
            tmp_path, """
tt.func @invalid_get(%buf: !tt.ptr<i64>, %mem: i64, %comm: i64, %peer: i32, %slot: i32) {
  %src = "tle.remote_pointers"(%mem, %comm, %peer, %slot)
    <{operandSegmentSizes = array<i32: 1, 1, 1, 0, 1, 0>, space = "node", context_id = 0 : i32, coop_kind = 0 : i32}>
    : (i64, i64, i32, i32) -> !tt.ptr<i64>
  %value = tt.load %src : !tt.ptr<i64>
  tt.store %buf, %value : !tt.ptr<i64>
  tt.return
}
""")
    assert "signal_slot is only supported on node puts" in capfd.readouterr().err
