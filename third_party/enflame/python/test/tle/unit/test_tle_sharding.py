"""Enflame-specific TLE sharding validation.

On Enflame a ``tle.sharding`` split axis has to be a launch axis: only
``mesh._launch_dim_names`` map onto per-program coordinates the device can
address.  ``node`` / ``device`` coordinates come from FlagCX and are never part
of the Triton launch grid, so splitting a tensor along them cannot be lowered.
"""
import pytest

import triton.experimental.tle.language as tle
import triton.experimental.tle.language.distributed as tle_distributed


@pytest.fixture(autouse=True)
def _enflame_backend(monkeypatch):
    monkeypatch.setattr(tle_distributed, "FLAGTREE_BACKEND", "enflame")


class TestShardingLaunchAxes:

    def test_split_axes_must_be_launch_axes(self):
        mesh = tle.device_mesh({
            "node": 2,
            "device": 4,
            "cluster": [("cluster_x", 2), ("cluster_y", 2)],
            "block": 4,
        })
        # node/device levels are not launch axes; the cluster/block levels are,
        # so a grouped split over them stays valid.
        spec = tle.sharding(mesh, split=[["cluster_x", "cluster_y"], "block"])
        assert spec.axis_state("cluster_x") == "S"
        assert spec.axis_state("block") == "S"

    def test_split_on_runtime_rank_axis_is_rejected(self):
        mesh = tle.device_mesh({
            "node": 2,
            "device": 4,
            "cluster": [("cluster_x", 2), ("cluster_y", 2)],
        })
        for axis in ("node", "device"):
            with pytest.raises(ValueError, match="enflame split axes must be launch axes"):
                tle.sharding(mesh, split=[axis])
