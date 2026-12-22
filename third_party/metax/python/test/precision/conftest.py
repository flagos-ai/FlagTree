import pytest


@pytest.fixture
def metax_device(device):
    import triton

    if triton.runtime.driver.active.get_current_target().backend != "maca":
        pytest.skip("requires the MetaX backend")
    return device
