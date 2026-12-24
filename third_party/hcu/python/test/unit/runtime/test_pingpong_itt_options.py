import pytest

from triton import knobs
from triton._C.libtriton import get_cache_invalidating_env_vars
from triton.backends.compiler import GPUTarget
from triton.backends.hcu.compiler_hcu import (
    HIPBackend,
    HIPOptions,
    is_in_thread_transpose_enabled,
    is_pingpong_schedule_enabled,
)


def _make_backend(arch: str = "gfx936") -> HIPBackend:
    return HIPBackend(GPUTarget("hip", arch, 64))


def test_arch_defaults(monkeypatch):
    monkeypatch.delenv("TRITON_HIP_USE_BLOCK_PINGPONG", raising=False)
    monkeypatch.delenv("TRITON_HIP_USE_IN_THREAD_TRANSPOSE", raising=False)
    monkeypatch.delenv("TRITON_HIP_USE_ASYNC_COPY", raising=False)
    with knobs.hcu.scope():
        knobs.hcu.use_block_pingpong = knobs.env
        knobs.hcu.use_in_thread_transpose = knobs.env
        knobs.hcu.use_async_copy = knobs.env

        assert is_pingpong_schedule_enabled("gfx936", False) is True
        assert is_pingpong_schedule_enabled("gfx936", True) is False
        assert is_in_thread_transpose_enabled("gfx936") is True
        assert is_pingpong_schedule_enabled("gfx936:xnack-", False) is True
        assert is_pingpong_schedule_enabled("gfx936:xnack-", True) is False
        assert is_in_thread_transpose_enabled("gfx936:xnack-") is True

        assert is_pingpong_schedule_enabled("gfx942", False) is True
        assert is_pingpong_schedule_enabled("gfx942", True) is True
        assert is_in_thread_transpose_enabled("gfx942") is True

        assert is_pingpong_schedule_enabled("gfx950", False) is False
        assert is_pingpong_schedule_enabled("gfx950", True) is True
        assert is_in_thread_transpose_enabled("gfx950") is False

        assert is_pingpong_schedule_enabled("gfx928", False) is False
        assert is_in_thread_transpose_enabled("gfx928") is False
        assert is_in_thread_transpose_enabled("gfx938") is False
        assert is_in_thread_transpose_enabled("gfx938", in_thread_transpose=True) is True
        assert is_in_thread_transpose_enabled("gfx938", option=False, in_thread_transpose=True) is False


def test_gfx938_in_thread_transpose_compatibility(monkeypatch):
    monkeypatch.delenv("TRITON_HIP_USE_IN_THREAD_TRANSPOSE", raising=False)
    backend = _make_backend("gfx938")
    with knobs.hcu.scope():
        knobs.hcu.use_in_thread_transpose = None
        assert backend.parse_options({}).use_in_thread_transpose is False
        opt_in = backend.parse_options({"in_thread_transpose": True})
        assert opt_in.in_thread_transpose is True
        assert opt_in.use_in_thread_transpose is True
        explicit_off = backend.parse_options({"in_thread_transpose": True, "use_in_thread_transpose": False})
        assert explicit_off.use_in_thread_transpose is False
        knobs.hcu.use_in_thread_transpose = False
        assert backend.parse_options({"in_thread_transpose": True}).use_in_thread_transpose is False


def test_per_kernel_options_and_env_override_precedence(monkeypatch):
    monkeypatch.delenv("TRITON_HIP_USE_BLOCK_PINGPONG", raising=False)
    monkeypatch.delenv("TRITON_HIP_USE_IN_THREAD_TRANSPOSE", raising=False)
    monkeypatch.delenv("TRITON_HIP_USE_ASYNC_COPY", raising=False)
    backend = _make_backend("gfx936")

    with knobs.hcu.scope():
        knobs.hcu.use_block_pingpong = knobs.env
        knobs.hcu.use_in_thread_transpose = knobs.env
        knobs.hcu.use_async_copy = knobs.env

        # Default on gfx936 (ac=0): both enabled.
        default_opts = backend.parse_options({})
        assert default_opts.use_block_pingpong is True
        assert default_opts.use_in_thread_transpose is True

        # Per-kernel opt-out works when env knobs are unset.
        off_opts = backend.parse_options({
            "use_block_pingpong": False,
            "use_in_thread_transpose": False,
        })
        assert off_opts.use_block_pingpong is False
        assert off_opts.use_in_thread_transpose is False
        assert off_opts.hash() != default_opts.hash()

        # Distinct hashes for each toggle independently.
        pp_only_off = backend.parse_options({"use_block_pingpong": False})
        itt_only_off = backend.parse_options({"use_in_thread_transpose": False})
        assert len({default_opts.hash(), off_opts.hash(), pp_only_off.hash(), itt_only_off.hash()}) == 4

        # Env knobs take precedence over per-kernel options.
        monkeypatch.setenv("TRITON_HIP_USE_BLOCK_PINGPONG", "0")
        monkeypatch.setenv("TRITON_HIP_USE_IN_THREAD_TRANSPOSE", "0")
        env_off = backend.parse_options({
            "use_block_pingpong": True,
            "use_in_thread_transpose": True,
        })
        assert env_off.use_block_pingpong is False
        assert env_off.use_in_thread_transpose is False

        monkeypatch.setenv("TRITON_HIP_USE_BLOCK_PINGPONG", "1")
        monkeypatch.setenv("TRITON_HIP_USE_IN_THREAD_TRANSPOSE", "1")
        env_on = backend.parse_options({
            "use_block_pingpong": False,
            "use_in_thread_transpose": False,
        })
        assert env_on.use_block_pingpong is True
        assert env_on.use_in_thread_transpose is True


def test_set_env_option_defaults_and_direct_hip_options(monkeypatch):
    monkeypatch.delenv("TRITON_HIP_USE_BLOCK_PINGPONG", raising=False)
    monkeypatch.delenv("TRITON_HIP_USE_IN_THREAD_TRANSPOSE", raising=False)
    monkeypatch.delenv("TRITON_HIP_USE_ASYNC_COPY", raising=False)
    backend = _make_backend("gfx936")

    with knobs.hcu.scope():
        knobs.hcu.use_block_pingpong = knobs.env
        knobs.hcu.use_in_thread_transpose = knobs.env
        knobs.hcu.use_async_copy = knobs.env

        # jit.py invokes set_env_option_defaults before parse_options, without "arch".
        raw = {}
        backend.set_env_option_defaults(raw)
        assert raw["use_async_copy"] is False
        assert raw["use_block_pingpong"] is True
        assert raw["use_in_thread_transpose"] is True

        # Programmatic knob change updates JIT cache-key options immediately.
        with knobs.hcu.scope():
            knobs.hcu.use_block_pingpong = False
            knobs.hcu.use_in_thread_transpose = False
            raw_overridden = {"use_block_pingpong": True, "use_in_thread_transpose": True}
            backend.set_env_option_defaults(raw_overridden)
            assert raw_overridden["use_block_pingpong"] is False
            assert raw_overridden["use_in_thread_transpose"] is False

        # Direct HIPOptions construction leaves None and resolves identically via helpers.
        direct = HIPOptions(arch="gfx936")
        assert direct.use_block_pingpong is None
        assert direct.use_in_thread_transpose is None
        assert is_pingpong_schedule_enabled(direct.arch, False, direct.use_block_pingpong) is True
        assert is_in_thread_transpose_enabled(direct.arch, direct.use_in_thread_transpose) is True


@pytest.mark.parametrize("arch", ["gfx936", "gfx942", "gfx928"])
@pytest.mark.parametrize("pingpong", [False, True])
def test_async_copy_cache_key(monkeypatch, arch, pingpong):
    monkeypatch.delenv("TRITON_HIP_USE_BLOCK_PINGPONG", raising=False)
    backend = _make_backend(arch)
    with knobs.hcu.scope():
        knobs.hcu.use_block_pingpong = knobs.env
        hashes = set()
        for enabled in (False, True):
            knobs.hcu.use_async_copy = enabled
            raw = {"use_block_pingpong": pingpong}
            backend.set_env_option_defaults(raw)
            assert raw["use_async_copy"] is enabled
            assert raw["use_block_pingpong"] is pingpong
            opts = backend.parse_options(raw)
            assert opts.use_async_copy is enabled
            hashes.add(opts.hash())
            explicit = backend.parse_options({"use_async_copy": not enabled})
            assert explicit.use_async_copy is (not enabled)
        assert len(hashes) == 2


def test_invalid_option_types_raise_value_error(monkeypatch):
    backend = _make_backend("gfx936")
    # Invalid caller option must fail even when env knobs are set.
    monkeypatch.setenv("TRITON_HIP_USE_BLOCK_PINGPONG", "1")
    monkeypatch.setenv("TRITON_HIP_USE_IN_THREAD_TRANSPOSE", "1")
    with pytest.raises(ValueError, match="use_block_pingpong"):
        backend.set_env_option_defaults({"use_block_pingpong": "yes"})
    with pytest.raises(ValueError, match="use_in_thread_transpose"):
        backend.set_env_option_defaults({"use_in_thread_transpose": 1})
    with pytest.raises(ValueError, match="use_block_pingpong"):
        HIPOptions(arch="gfx936", use_block_pingpong=0)
    with pytest.raises(ValueError, match="use_in_thread_transpose"):
        HIPOptions(arch="gfx936", use_in_thread_transpose="off")
    with pytest.raises(ValueError, match="use_async_copy"):
        backend.set_env_option_defaults({"use_async_copy": 1})
    with pytest.raises(ValueError, match="use_async_copy"):
        HIPOptions(arch="gfx936", use_async_copy="off")


def test_cache_invalidating_env_vars(monkeypatch):
    monkeypatch.setenv("TRITON_HIP_USE_BLOCK_PINGPONG", "0")
    monkeypatch.setenv("TRITON_HIP_USE_IN_THREAD_TRANSPOSE", "1")
    env_vars = get_cache_invalidating_env_vars()
    assert env_vars.get("TRITON_HIP_USE_BLOCK_PINGPONG") == "false"
    assert env_vars.get("TRITON_HIP_USE_IN_THREAD_TRANSPOSE") == "true"

    monkeypatch.setenv("TRITON_HIP_USE_BLOCK_PINGPONG", "1")
    monkeypatch.setenv("TRITON_HIP_USE_IN_THREAD_TRANSPOSE", "0")
    env_vars2 = get_cache_invalidating_env_vars()
    assert env_vars2.get("TRITON_HIP_USE_BLOCK_PINGPONG") == "true"
    assert env_vars2.get("TRITON_HIP_USE_IN_THREAD_TRANSPOSE") == "false"


def test_pipeline_enhance_interaction_with_pingpong_itt(monkeypatch):
    monkeypatch.delenv("TRITON_HIP_USE_BLOCK_PINGPONG", raising=False)
    monkeypatch.delenv("TRITON_HIP_USE_IN_THREAD_TRANSPOSE", raising=False)
    monkeypatch.delenv("TRITON_HIP_USE_ASYNC_COPY", raising=False)
    monkeypatch.delenv("FLAGTREE_PIPELINE_ENHANCE", raising=False)
    backend = _make_backend("gfx936")

    with knobs.hcu.scope():
        knobs.hcu.use_block_pingpong = knobs.env
        knobs.hcu.use_in_thread_transpose = knobs.env
        knobs.hcu.use_async_copy = knobs.env
        knobs.hcu.pipeline_enhance = knobs.env

        default_opts = backend.parse_options({})
        assert default_opts.pipeline_index_prefetch is True
        assert default_opts.pipeline_merge_loads == "off"
        assert default_opts.use_block_pingpong is True
        assert default_opts.use_in_thread_transpose is True

        combo_opts = backend.parse_options({
            "pipeline_index_prefetch": False,
            "pipeline_merge_loads": "any",
            "use_block_pingpong": True,
            "use_in_thread_transpose": False,
        })
        if HIPBackend._has_pipeline_enhance_passes():
            assert combo_opts.pipeline_index_prefetch is False
            assert combo_opts.pipeline_merge_loads == "any"
        else:
            assert combo_opts.pipeline_index_prefetch is True
            assert combo_opts.pipeline_merge_loads == "off"
        assert combo_opts.use_block_pingpong is True
        assert combo_opts.use_in_thread_transpose is False
        assert combo_opts.hash() != default_opts.hash()

        with knobs.hcu.scope():
            knobs.hcu.pipeline_enhance = False
            raw = {
                "pipeline_index_prefetch": False,
                "pipeline_merge_loads": "any",
                "use_block_pingpong": False,
            }
            backend.set_env_option_defaults(raw)
            assert raw["pipeline_index_prefetch"] is True
            assert raw["pipeline_merge_loads"] == "off"
            assert raw["use_block_pingpong"] is False
            assert raw["use_in_thread_transpose"] is True

            with pytest.raises(ValueError, match="pipeline_index_prefetch"):
                backend.set_env_option_defaults({"pipeline_index_prefetch": "no"})
            with pytest.raises(ValueError, match="pipeline_merge_loads"):
                backend.set_env_option_defaults({"pipeline_merge_loads": "invalid"})

        monkeypatch.setenv("FLAGTREE_PIPELINE_ENHANCE", "0")
        env_vars = get_cache_invalidating_env_vars()
        if HIPBackend._has_pipeline_enhance_passes():
            assert env_vars.get("FLAGTREE_PIPELINE_ENHANCE") == "false"
        else:
            assert "FLAGTREE_PIPELINE_ENHANCE" not in env_vars


def test_pipeline_enhance_macro_off_cache_normalization(monkeypatch):
    backend = _make_backend("gfx936")
    monkeypatch.setattr(HIPBackend, "_has_pipeline_enhance_passes", staticmethod(lambda: False))
    with knobs.hcu.scope():
        knobs.hcu.pipeline_enhance = True
        raw_default = {"num_warps": 4}
        raw_custom = {
            "pipeline_merge_loads": "any",
            "num_warps": 4,
            "pipeline_index_prefetch": False,
        }
        backend.set_env_option_defaults(raw_default)
        backend.set_env_option_defaults(raw_custom)
        assert raw_custom == raw_default
        # Canonical key order guarantees identical str(options) JIT cache keys.
        assert list(raw_custom.keys()) == list(raw_default.keys())
        assert str(raw_custom) == str(raw_default)
        default_opts = backend.parse_options(raw_default)
        custom_opts = backend.parse_options(raw_custom)
        assert custom_opts.pipeline_index_prefetch is True
        assert custom_opts.pipeline_merge_loads == "off"
        assert custom_opts.hash() == default_opts.hash()


def test_frozen_options_survive_knob_mutation_during_async_compile(monkeypatch):
    monkeypatch.delenv("TRITON_HIP_USE_BLOCK_PINGPONG", raising=False)
    monkeypatch.delenv("TRITON_HIP_USE_IN_THREAD_TRANSPOSE", raising=False)
    monkeypatch.delenv("FLAGTREE_PIPELINE_ENHANCE", raising=False)
    backend = _make_backend("gfx936")
    with knobs.hcu.scope():
        for extra in ({}, {"descriptor_dtypes": ()}):
            knobs.hcu.use_block_pingpong = True
            knobs.hcu.use_in_thread_transpose = True
            knobs.hcu.pipeline_enhance = True
            submitted = backend.parse_options({
                "pipeline_index_prefetch": False,
                "pipeline_merge_loads": "all",
                **extra,
            })
            submitted_hash = submitted.hash()

            # Simulate knobs changing before an async worker calls parse_options(submitted.__dict__)
            # and _add_schedule_loops(pm, reparsed).
            knobs.hcu.use_block_pingpong = False
            knobs.hcu.use_in_thread_transpose = False
            knobs.hcu.pipeline_enhance = False
            reparsed = backend.parse_options(dict(submitted.__dict__))
            assert reparsed.use_block_pingpong is True
            assert reparsed.use_in_thread_transpose is True
            assert reparsed.pipeline_index_prefetch == submitted.pipeline_index_prefetch
            assert reparsed.pipeline_merge_loads == submitted.pipeline_merge_loads
            assert reparsed.hash() == submitted_hash

            if HIPBackend._has_pipeline_enhance_passes():
                calls = []
                monkeypatch.setattr(
                    "triton._C.libtriton.hcu.passes.ttgpuir.add_schedule_loops",
                    lambda pm, ns, pip=True: calls.append(("sched", ns, pip)),
                )
                monkeypatch.setattr(
                    "triton._C.libtriton.hcu.passes.ttgpuir.add_merge_duplicate_loads",
                    lambda pm, mode: calls.append(("merge", mode)),
                )
                HIPBackend._add_schedule_loops(None, reparsed)
                assert calls == [("sched", reparsed.num_stages, False), ("merge", "all")]
