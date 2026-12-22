import pytest

import triton.experimental.tle as tle

if tle.backends.BACKEND != "ascend":
    pytest.skip("requires the Ascend backend", allow_module_level=True)


@pytest.mark.parametrize("name", sorted(tle.get_supported_primitives()))
def test_ascend_primitive_callable(name):
    if name.startswith("pipe."):
        _, endpoint, *methods = name.split(".")
        owner = getattr(tle.dsa.ascend, f"pipe_{endpoint}") if methods else tle.dsa.ascend.pipe_value
        primitive = getattr(owner, methods[0] if methods else endpoint)
    else:
        primitive = tle.language if name in ("load", "range") else tle
        for attr in name.split("."):
            primitive = getattr(primitive, attr)
    assert callable(primitive)
    assert tle.primitive_name(primitive) == name
    assert tle.is_tle_supported(primitive)
    tle.require_tle(f"tle.{name}")
