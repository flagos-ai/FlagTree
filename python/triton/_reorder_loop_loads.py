from triton._C import libtriton

# Whether this build compiles the LoopUnroll step that consumes ``tt.reorder``
# (tle.range(..., reorder=...)). The step sits behind __FLAGTREE_REORDER_LOOP_LOADS__,
# which only the default build defines, so a build without it must not emit the hint.
# Vendor builds may omit the shared TLE plugin or the query; both read as off.
_query = getattr(getattr(libtriton, "tle", None), "is_reorder_loop_loads_enabled", None)
ENABLED = _query is not None and _query()
