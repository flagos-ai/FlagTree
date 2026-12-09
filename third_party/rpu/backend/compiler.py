from dataclasses import dataclass
import hashlib
import json
import os
import subprocess
import tempfile
from pathlib import Path

_ir_import_error = None
_passes_import_error = None
_rpu_import_error = None
try:
    from triton._C.libtriton import ir
except ImportError as error:
    ir = None
    _ir_import_error = error
try:
    from triton._C.libtriton import passes
except ImportError as error:
    passes = None
    _passes_import_error = error
try:
    from triton._C.libtriton import rpu
except ImportError as error:
    rpu = None
    _rpu_import_error = error

from typing import Dict
from types import ModuleType

from triton.backends.compiler import BaseBackend, GPUTarget, Language

# The JIT's per-process cache looks up a kernel before parse_options runs.
# Read the environment default once so the selected route cannot change behind
# an existing cache entry. An explicit launch option participates in that key.
RPU_NATIVE_TLE_ENABLED = os.getenv("TRITON_RPU_NATIVE_TLE") == "1"


def _native_tle_enabled(option):
    return option is True or (option is None and RPU_NATIVE_TLE_ENABLED)


@dataclass(frozen=True)
class RPUOptions:
    num_warps: int = 1
    num_ctas: int = 1
    num_stages: int = 1
    cluster_dims: tuple = (1, 1, 1)
    debug: bool = False
    instrumentation_mode: str = ""
    native_tle: bool | None = None
    native_tle_identity: str = ""
    llvm_root: str = "/opt/rpu/llvm"
    compiler_path: str = ""
    compiler_identity: str = ""
    rpu_board: bool = False
    allow_fp8e4nv: bool = False
    allow_fp8e4b15: bool = False
    default_dot_input_precision: str = "ieee"
    allowed_dot_input_precisions: tuple = ("ieee", )
    max_num_imprecise_acc_default: int = 0
    sanitize_overflow: bool = True
    arch: str = "rpu-v1"
    pl_contract: tuple = ()
    block_split: int = 1
    launch_grid: tuple = ()
    launch_cores: int = 0

    def hash(self):
        key = "_".join(f"{name}-{value}" for name, value in sorted(self.__dict__.items()))
        return hashlib.sha256(key.encode("utf-8")).hexdigest()


# The compile pipeline (triton.compiler.compiler) serializes a stage's return
# value with str() for cache/dump artifacts and passes the same value to the
# next stage. RPU's rpuplan/rpuexec stages pass a rich bundle to the next stage
# but want a different on-disk artifact (the recognized rpu.plan.json, or a
# fallback summary, rather than the bundle's repr). Each bundle therefore
# defines __str__ to return that artifact text — defaulting to the module text —
# so the stock loop needs no split-stage hook to tell value and artifact apart.
@dataclass(frozen=True)
class RPUPlanStageBundle:
    module: object
    kernel_name: str
    pattern: str
    artifact_text: str | None = None

    def __str__(self):
        return self.artifact_text if self.artifact_text is not None else str(self.module)


@dataclass(frozen=True)
class RPUExecutableStageBundle:
    module: object
    kernel_name: str
    pattern: str
    source_kind: str
    fallback_reason: str | None = None
    artifact_text: str | None = None

    def __str__(self):
        return self.artifact_text if self.artifact_text is not None else str(self.module)


@dataclass(frozen=True)
class RPUNativeTLEStageBundle:
    ttir: object

    def __str__(self):
        return json.dumps({"source_kind": "native_tle_ttir", "kernel_name": self.ttir.get_entry_func_name()})


LEGACY_DIRECT_FALLBACK_REASONS = (
    "env_opt_out",
    "missing_executable_hooks",
    "unsupported_executable_shape",
)

# FlashAttention has a checked plan/emitter path but is not yet represented by
# the executable dialect.  Permit only this explicitly supported pattern to
# use the existing direct-plan stage; all other unsupported executable kinds
# remain hard failures.
DIRECT_PLAN_FALLBACK_PATTERNS = ("flashattention", )


class RPUBackend(BaseBackend):
    _module_contexts = {}
    supports_native_tensor_specialization = False

    @staticmethod
    def supports_target(target: GPUTarget):
        return target.backend == "rpu"

    def __init__(self, target: GPUTarget) -> None:
        super().__init__(target)
        self.binary_ext = "rpuelf"

    def hash(self) -> str:
        # Invocation-policy changes must not reuse binaries from old flags.
        policy = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
        key = f"rpu-{self.target.arch}-{self.target.warp_size}-{policy}"
        return hashlib.sha256(key.encode("utf-8")).hexdigest()

    def parse_options(self, options: dict) -> RPUOptions:
        accepted = {name: options[name] for name in RPUOptions.__dataclass_fields__ if name in options}
        if accepted.get("instrumentation_mode"):
            raise NotImplementedError("Triton instrumentation is not supported by the RPU backend")
        native_tle = accepted.get("native_tle")
        if native_tle is not None and type(native_tle) is not bool:
            raise ValueError("native_tle must be a boolean")
        accepted["native_tle_identity"] = self._native_tle_identity() if _native_tle_enabled(native_tle) else ""
        if "pl_contract" in accepted:
            fields = accepted["pl_contract"]
            if not isinstance(fields, tuple) or (
                    fields and
                (len(fields) != 8 or any(type(v) is not int or not -(2**31) <= v < 2**31 for v in fields))):
                raise ValueError("pl_contract requires eight i32 fields")
        split = accepted.get("block_split", 1)
        if type(split) is not int or not 1 <= split <= 32768:
            raise ValueError("block_split must be an integer in 1..32768")
        grid = accepted.get("launch_grid", ())
        if type(grid) is not tuple or (grid and
                                       (len(grid) != 3 or any(type(v) is not int or not 1 <= v <= 65535
                                                              for v in grid))):
            raise ValueError("launch_grid requires three integers in 1..65535")
        if split > 1 and grid and grid != (split, 1, 1):
            raise ValueError("launch_grid must match block_split")
        cores = accepted.get("launch_cores", 0)
        if type(cores) is not int or not 0 <= cores <= 8:
            raise ValueError("launch_cores must be an integer in 0..8")
        if os.getenv("RPU_EMIT_BLOCK_SPLIT") is not None:
            raise ValueError("RPU_EMIT_BLOCK_SPLIT was replaced by the cached block_split compile option")
        accepted.setdefault("llvm_root", os.getenv("HXCC_ROOT") or os.getenv("RPU_LLVM_ROOT") or RPUOptions.llvm_root)
        compiler = Path(os.getenv("RPU_HXCC") or str(Path(accepted["llvm_root"]) / "bin" / "hxcc")).resolve()
        if not compiler.is_file():
            raise RuntimeError(f"RPU compiler not found: {compiler}; set HXCC_ROOT to the Hxcc installation")
        accepted["compiler_path"] = str(compiler)
        accepted["compiler_identity"] = self._compiler_identity(compiler)
        return RPUOptions(**accepted)

    @staticmethod
    def _native_tle_identity():
        package = Path(__file__).resolve().parent
        files = (package / "native_tle.py", package / "driver.py", package / "native_tle_runtime.py", *sorted(
            (package / "native_tle_device").glob("*.h")))
        digest = hashlib.sha256()
        for path in files:
            digest.update(path.name.encode("utf-8"))
            digest.update(hashlib.sha256(path.read_bytes()).digest())
        return digest.hexdigest()

    def add_stages(self, stages: dict, options: RPUOptions, language) -> None:
        if language != Language.TRITON:
            raise NotImplementedError(f"RPU backend does not yet support language={language}")
        stages["ttir"] = lambda src, metadata: self.make_ttir(src, metadata, options)
        stages["rpuplan"] = lambda src, metadata: self._make_rpuplan_or_native_tle(src, metadata, options)
        stages["rpuexec"] = lambda src, metadata: self.make_rpuexec(src, metadata)
        stages["rpurc"] = lambda src, metadata: self.make_rpurc(src, metadata)
        stages["rpuelf"] = lambda src, metadata: self.make_rpuelf(src, metadata, options)

    def load_dialects(self, context):
        if rpu is not None and hasattr(rpu, "load_dialects"):
            return rpu.load_dialects(context)
        return None

    def get_module_map(self) -> Dict[str, ModuleType]:
        return {}

    def get_codegen_implementation(self, options):
        # min_dot_size must accept (lhs_type, rhs_type) and return a 3-tuple
        # of minimum dot shape (M, N, K). RPU has no special min — return 1s
        # so tl.dot accepts any shape; the actual dot tile lowering is enforced
        # later by the RPU executable dialect/emitter, not at the Triton front-end.
        return {"min_dot_size": lambda lhs_type, rhs_type: (1, 1, 1)}

    @staticmethod
    def _record_pipeline_event(metadata, stage: str, event: str, detail: dict | None = None):
        events = metadata.get("rpu_pipeline_events")
        if events is None:
            events = []
            metadata["rpu_pipeline_events"] = events
        events.append({"stage": stage, "event": event, "detail": detail or {}})

    @staticmethod
    def _record_direct_executable_lower_event(metadata, event, detail=None):
        RPUBackend._record_pipeline_event(
            metadata,
            "direct_executable_lower",
            event,
            detail,
        )

    @staticmethod
    def _record_rpurc_failure(metadata, failure_kind: str, error, summary: dict | None = None,
                              detail: dict | None = None):
        event_detail = {
            "kernel_name": summary.get("kernel_name") if summary is not None else metadata.get("name"),
            "pattern": summary.get("pattern") if summary is not None else metadata.get("rpu_pattern"),
            "source": "rpu_plan.kernel",
            "failure_kind": failure_kind,
            "error": str(error),
        }
        if detail:
            event_detail.update(detail)
        RPUBackend._record_pipeline_event(metadata, "rpurc_emit", "fail", event_detail)
        RPUBackend._write_debug_failure_manifest(metadata)

    @staticmethod
    def _debug_bundle_root():
        root = os.getenv("RPU_DEBUG_ARTIFACT_DIR", "")
        if not root:
            return None
        return Path(root).expanduser().resolve()

    @staticmethod
    def _debug_bundle_error(path, error):
        raise RuntimeError(f"RPU debug bundle failed for {path}: {error}") from error

    @staticmethod
    def _get_debug_bundle(metadata):
        root = RPUBackend._debug_bundle_root()
        if root is None:
            return None
        bundle = metadata.get("rpu_debug_bundle")
        if bundle is not None:
            return bundle
        try:
            root.mkdir(parents=True, exist_ok=True)
            bundle_dir = Path(tempfile.mkdtemp(prefix="rpu_debug_", dir=str(root))).resolve()
        except Exception as error:
            RPUBackend._debug_bundle_error(root, error)
        bundle = {
            "dir": str(bundle_dir),
            "manifest": str((bundle_dir / "manifest.json").resolve()),
            "files": {},
        }
        metadata["rpu_debug_bundle"] = bundle
        RPUBackend._write_debug_manifest(metadata)
        return bundle

    @staticmethod
    def _record_debug_bytes_artifact(metadata, logical_name, filename, data):
        bundle = RPUBackend._get_debug_bundle(metadata)
        if bundle is None:
            return
        path = Path(bundle["dir"]) / filename
        try:
            path.write_bytes(data)
        except Exception as error:
            RPUBackend._debug_bundle_error(path, error)
        bundle["files"][logical_name] = {
            "path": str(path.resolve()),
            "bytes": len(data),
            "sha256": hashlib.sha256(data).hexdigest(),
        }
        RPUBackend._write_debug_manifest(metadata)

    @staticmethod
    def _record_debug_text_artifact(metadata, logical_name, filename, text):
        RPUBackend._record_debug_bytes_artifact(
            metadata,
            logical_name,
            filename,
            str(text).encode("utf-8"),
        )

    @staticmethod
    def _write_debug_manifest(metadata):
        bundle = metadata.get("rpu_debug_bundle")
        if bundle is None:
            return
        manifest_path = Path(bundle["manifest"])
        manifest = {
            "version": 1,
            "kernel_name": metadata.get("name"),
            "pattern": metadata.get("rpu_pattern"),
            "files": bundle.get("files", {}),
            "pipeline_events": metadata.get("rpu_pipeline_events", []),
        }
        try:
            manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
        except Exception as error:
            RPUBackend._debug_bundle_error(manifest_path, error)

    @staticmethod
    def _write_debug_failure_manifest(metadata):
        if RPUBackend._debug_bundle_root() is None:
            return
        RPUBackend._get_debug_bundle(metadata)
        RPUBackend._write_debug_manifest(metadata)

    @staticmethod
    def make_ttir(src, metadata, options=None):
        split = options.block_split if options else 1
        metadata["rpu_launch_grid"] = (options.launch_grid if options and options.launch_grid else (split, 1, 1))
        metadata["rpu_launch_cores"] = options.launch_cores if options else 0
        metadata["_rpu_requested_launch_grid"] = options.launch_grid if options else ()
        metadata["rpu_block_split"] = split
        if split > 1:
            src.set_attr("rpu.block_split", ir.builder(src.context).get_int32_attr(split))
        if options and options.pl_contract:
            builder = ir.builder(src.context)
            for name, value in zip(("m", "n", "k", "cores", "tm", "tn", "row", "bias"), options.pl_contract):
                src.set_attr("rpu.pl_" + name, builder.get_int32_attr(value))
        RPUBackend._record_pipeline_event(metadata, "ttir_cleanup", "start")
        metadata["shared"] = 0
        try:
            cleanup_passes = RPUBackend._run_ttir_cleanup_passes(src)
        except Exception as error:
            RPUBackend._record_pipeline_event(
                metadata,
                "ttir_cleanup",
                "fail",
                {"error": str(error)},
            )
            RPUBackend._record_debug_text_artifact(metadata, "ttir", "ttir.mlir", str(src))
            RPUBackend._write_debug_manifest(metadata)
            raise
        RPUBackend._record_pipeline_event(
            metadata,
            "ttir_cleanup",
            "end",
            {"passes": cleanup_passes},
        )
        RPUBackend._record_debug_text_artifact(metadata, "ttir", "ttir.mlir", str(src))
        if options and _native_tle_enabled(options.native_tle):
            metadata["_rpu_native_tle_ttir"] = hashlib.sha256(src.str_nodebug().encode("utf-8")).hexdigest()
        return src

    @staticmethod
    def _run_ttir_cleanup_passes(mod):
        if ir is None:
            raise RuntimeError("RPU MLIR plan recognizer requires triton._C.libtriton.ir") from _ir_import_error
        if passes is None:
            raise RuntimeError("RPU MLIR plan recognizer requires triton._C.libtriton.passes") from _passes_import_error
        if not hasattr(passes, "common") or not hasattr(passes, "ttir"):
            return []

        pm = ir.pass_manager(mod.context)
        passes.common.add_inliner(pm)
        passes.ttir.add_rewrite_tensor_pointer(pm)
        passes.ttir.add_combine(pm)
        passes.common.add_canonicalizer(pm)
        passes.ttir.add_reorder_broadcast(pm)
        passes.common.add_cse(pm)
        passes.common.add_licm(pm)
        passes.common.add_symbol_dce(pm)
        pm.run(mod, "rpu_ttir_cleanup")
        return [
            "common.inliner",
            "ttir.rewrite_tensor_pointer",
            "ttir.combine",
            "common.canonicalizer",
            "ttir.reorder_broadcast",
            "common.cse",
            "common.licm",
            "common.symbol_dce",
        ]

    @staticmethod
    def make_post_ttir(src, metadata):
        if isinstance(src, str) or not hasattr(src, "context"):
            raise RuntimeError("RPU post-ttir stage expects an MLIR module; TTIR text fallback is disabled")
        return RPUBackend._make_post_ttir_stage_from_mlir_module(src, metadata)

    @staticmethod
    def make_rpuplan(src, metadata):
        return RPUBackend.make_post_ttir(src, metadata)

    @staticmethod
    def _make_rpuplan_or_native_tle(src, metadata, options):
        fresh_ttir = metadata.pop("_rpu_native_tle_ttir", None)
        if fresh_ttir is None:
            if options.native_tle is True:
                raise ValueError("native_tle requires fresh TTIR from the Triton frontend")
            return RPUBackend.make_post_ttir(src, metadata)
        ttir = src.str_nodebug()
        if hashlib.sha256(ttir.encode("utf-8")).hexdigest() != fresh_ttir:
            raise ValueError("native_tle cannot use overridden TTIR")
        if options.native_tle is True:
            return RPUBackend._bind_native_tle_plan(src, metadata, options)
        if (options.block_split != 1 or options.launch_grid or options.launch_cores or options.pl_contract
                or (hasattr(rpu, "_has_flash_attention_contract") and rpu._has_flash_attention_contract(src))
                or (hasattr(rpu, "_has_parallel_linear_contract") and rpu._has_parallel_linear_contract(src))):
            return RPUBackend.make_post_ttir(src, metadata)
        try:
            return RPUBackend.make_post_ttir(src, metadata)
        except RuntimeError:
            trace = RPUBackend._get_optional_module_str_attr(src, "rpu.plan.trace")
            if not trace or json.loads(trace).get("matched") is not False:
                raise
        # Earlier recognizers may have modified their input. Use the fresh
        # frontend TTIR captured before those passes for the native emitter.
        with tempfile.TemporaryDirectory(prefix="rpu-native-tle-ttir-") as directory:
            path = Path(directory) / "input.ttir"
            path.write_text(ttir, encoding="utf-8")
            native_src = ir.parse_mlir_module(str(path), src.context)
        native_src.context = src.context
        return RPUBackend._bind_native_tle_plan(native_src, metadata, options)

    @staticmethod
    def _bind_native_tle_plan(src, metadata, options):
        if (options.num_warps != 1 or options.num_ctas != 1 or options.cluster_dims != (1, 1, 1)
                or options.block_split != 1 or options.launch_grid or options.launch_cores or options.pl_contract):
            raise ValueError("native_tle requires a single-warp, single-CTA JIT launch without AOT options")
        metadata["rpu_pattern"] = "native_tle"
        metadata["rpu_launch_abi"] = "native_tle"
        metadata.pop("_rpu_requested_launch_grid", None)
        metadata.pop("rpu_launch_grid", None)
        metadata.pop("rpu_launch_cores", None)
        return RPUNativeTLEStageBundle(src)

    @staticmethod
    def _record_optional_plan_trace(mod, metadata):
        try:
            trace_json = RPUBackend._get_optional_module_str_attr(mod, "rpu.plan.trace")
            if trace_json is None:
                return
            trace = json.loads(trace_json)
        except Exception:
            return
        metadata["rpu_plan_trace"] = trace
        RPUBackend._record_debug_text_artifact(
            metadata,
            "rpuplan_trace",
            "rpu.plan.trace.json",
            trace_json,
        )

    @staticmethod
    def _record_rpuplan_mlir_artifact(mod, metadata):
        if RPUBackend._debug_bundle_root() is None:
            return
        RPUBackend._record_debug_text_artifact(
            metadata,
            "rpuplan_mlir",
            "rpu.plan.mlir",
            str(mod),
        )

    @staticmethod
    def _record_rpuexec_mlir_artifact(mod, metadata):
        if RPUBackend._debug_bundle_root() is None:
            return
        RPUBackend._record_debug_text_artifact(
            metadata,
            "rpuexec_mlir",
            "rpu.exec.mlir",
            str(mod),
        )

    @staticmethod
    def _make_post_ttir_stage_from_mlir_module(mod, metadata):
        if ir is None:
            raise RuntimeError("RPU MLIR plan recognizer requires triton._C.libtriton.ir") from _ir_import_error
        if rpu is None:
            raise RuntimeError("RPU MLIR plan recognizer requires triton._C.libtriton.rpu") from _rpu_import_error
        if metadata.get("rpu_block_split", 1) > 1:
            # The recognizer proves this is add. Do not treat an arbitrary
            # generic elementwise executable as an admissible split kernel.
            return RPUBackend._make_rpuplan_stage_from_mlir_module_via_recognizer(mod, metadata)
        # FA has a typed Plan emitter. The tag selects its pipeline; the C++
        # recognizer still proves the graph. Avoid an unrelated executable
        # probe printing an error and reproducer for successful FA compiles.
        if ((hasattr(rpu, "_has_flash_attention_contract") and rpu._has_flash_attention_contract(mod))
                or (hasattr(rpu, "_has_parallel_linear_contract") and rpu._has_parallel_linear_contract(mod))):
            return RPUBackend._make_rpuplan_stage_from_mlir_module_via_recognizer(mod, metadata)
        stage = RPUBackend._try_make_direct_executable_stage_from_ttir(mod, metadata)
        if stage is not None:
            return stage
        return RPUBackend._make_rpuplan_stage_from_mlir_module_via_recognizer(mod, metadata)

    @staticmethod
    def _make_rpuplan_from_mlir_module(mod, metadata):
        return RPUBackend._make_post_ttir_stage_from_mlir_module(mod, metadata)

    @staticmethod
    def _make_rpuexec_stage_bundle_from_module(mod):
        exec_summary = RPUBackend._get_rpuexec_kernel_summary(mod)
        # artifact_text defaults to None, so the bundle serializes as str(mod).
        bundle = RPUExecutableStageBundle(
            module=mod,
            kernel_name=exec_summary["kernel_name"],
            pattern=exec_summary["pattern"],
            source_kind="rpu_executable",
            fallback_reason=None,
        )
        return bundle, exec_summary

    @staticmethod
    def _try_make_direct_executable_stage_from_ttir(mod, metadata):
        if os.environ.get("RPU_USE_EXECUTABLE_DIALECT", "1") == "0":
            return None
        if not hasattr(rpu, "passes") or not hasattr(rpu.passes, "add_lower_supported_ttir_to_executable"):
            return None

        direct_executable_patterns = []
        if hasattr(rpu, "_supported_executable_kernel_kinds"):
            direct_executable_patterns = list(RPUBackend._supported_executable_patterns())

        RPUBackend._record_direct_executable_lower_event(
            metadata,
            "start",
            {"patterns": direct_executable_patterns},
        )
        try:
            pm = ir.pass_manager(mod.context)
            rpu.passes.add_lower_supported_ttir_to_executable(pm)
            pm.run(mod, "rpu_lower_supported_ttir_to_executable")
            direct_executable_module = mod
            metadata["rpu_direct_executable_candidate"] = True
            RPUBackend._record_direct_executable_lower_event(
                metadata,
                "candidate",
                {
                    "status": "available",
                    "patterns": direct_executable_patterns,
                },
            )
        except Exception as error:
            metadata["rpu_direct_executable_candidate"] = False
            RPUBackend._record_direct_executable_lower_event(
                metadata,
                "skip",
                {
                    "reason": "unsupported_ttir",
                    "error": str(error),
                },
            )
            return None

        try:
            direct_bundle, exec_summary = RPUBackend._make_rpuexec_stage_bundle_from_module(direct_executable_module)
        except Exception as error:
            RPUBackend._record_direct_executable_lower_event(
                metadata,
                "fail",
                {"error": str(error)},
            )
            RPUBackend._write_debug_failure_manifest(metadata)
            raise RuntimeError(
                "RPU direct executable stage summary failed while creating executable-first stage value") from error

        RPUBackend._bind_launch_contract(exec_summary, metadata)
        metadata["name"] = exec_summary["kernel_name"]
        metadata["shared"] = 0
        metadata["rpu_pattern"] = exec_summary["pattern"]
        RPUBackend._record_rpuexec_mlir_artifact(direct_executable_module, metadata)
        RPUBackend._record_direct_executable_lower_event(
            metadata,
            "artifact",
            {
                "status": "available",
                "source_boundary": "rpu_executable",
                "artifact_kind": "rpu_exec_mlir",
            },
        )
        RPUBackend._record_direct_executable_lower_event(
            metadata,
            "end",
            {
                "kernel_name": exec_summary["kernel_name"],
                "pattern": exec_summary["pattern"],
                "artifact_source": "rpu_exec_mlir",
            },
        )
        RPUBackend._write_debug_manifest(metadata)
        return direct_bundle

    @staticmethod
    def _make_rpuplan_stage_from_mlir_module_via_recognizer(mod, metadata):
        RPUBackend._record_pipeline_event(
            metadata,
            "rpuplan_recognize",
            "start",
        )
        pm = ir.pass_manager(mod.context)
        rpu.passes.add_recognize_plan(pm)
        try:
            pm.run(mod, "rpu_recognize_plan")
        except Exception as error:
            RPUBackend._record_pipeline_event(
                metadata,
                "rpuplan_recognize",
                "fail",
                {"error": str(error)},
            )
            RPUBackend._record_optional_plan_trace(mod, metadata)
            RPUBackend._write_debug_manifest(metadata)
            raise
        try:
            plan_json = rpu.get_module_str_attr(mod, "rpu.plan.json")
        except Exception as error:
            RPUBackend._record_pipeline_event(
                metadata,
                "rpuplan_recognize",
                "fail",
                {"error": str(error)},
            )
            RPUBackend._write_debug_failure_manifest(metadata)
            raise RuntimeError("RPU MLIR plan recognizer failed to produce rpu.plan.json artifact") from error
        try:
            summary = RPUBackend._get_rpuplan_kernel_summary(mod)
        except Exception as error:
            RPUBackend._record_pipeline_event(
                metadata,
                "rpuplan_recognize",
                "fail",
                {"error": str(error)},
            )
            RPUBackend._write_debug_failure_manifest(metadata)
            raise
        RPUBackend._bind_launch_contract(summary, metadata)
        metadata["name"] = summary["kernel_name"]
        metadata["shared"] = 0
        metadata["rpu_pattern"] = summary["pattern"]
        RPUBackend._record_debug_text_artifact(metadata, "rpuplan", "rpu.plan.json", plan_json)
        RPUBackend._record_rpuplan_mlir_artifact(mod, metadata)
        RPUBackend._record_optional_plan_trace(mod, metadata)
        RPUBackend._record_pipeline_event(
            metadata,
            "rpuplan_recognize",
            "end",
            {"kernel_name": summary["kernel_name"], "pattern": summary["pattern"]},
        )
        RPUBackend._write_debug_manifest(metadata)
        # artifact_text=plan_json so the .rpuplan cache/dump artifact stays the
        # recognized plan JSON while the live module is passed to make_rpuexec.
        return RPUPlanStageBundle(
            module=mod,
            kernel_name=summary["kernel_name"],
            pattern=summary["pattern"],
            artifact_text=plan_json,
        )

    @staticmethod
    def _make_rpuplan_from_mlir_module_via_recognizer(mod, metadata):
        return RPUBackend._make_rpuplan_stage_from_mlir_module_via_recognizer(mod, metadata)

    @staticmethod
    def _get_optional_module_str_attr(mod, name):
        try:
            return rpu.get_module_str_attr(mod, name)
        except Exception:
            return None

    @staticmethod
    def _bind_launch_contract(summary, metadata):
        # The verified IR, rather than JSON text or caller flags, owns launch
        # geometry. Independent SPM kernels have no required physical core
        # count; profile kernels do.
        expected = tuple(summary.get("launch_grid", (metadata.get("rpu_block_split", 1), 1, 1)))
        requested = metadata.pop("_rpu_requested_launch_grid", ())
        if requested and tuple(requested) != expected:
            raise ValueError(f"launch_grid {requested} disagrees with verified lowering {expected}")
        cores = summary.get("launch_cores", 0)
        requested_cores = metadata.get("rpu_launch_cores", 0)
        if cores and requested_cores and requested_cores != cores:
            raise ValueError(f"launch_cores {requested_cores} disagrees with verified lowering {cores}")
        metadata["rpu_launch_grid"] = expected
        metadata["rpu_launch_cores"] = cores or requested_cores
        metadata["rpu_launch_abi"] = summary.get("launch_abi", "spm")

    @staticmethod
    def _get_rpuplan_kernel_summary(mod):
        try:
            summary = rpu._get_rpuplan_kernel_summary(mod)
        except Exception as error:
            raise RuntimeError("RPU MLIR plan recognizer failed to produce a valid rpu_plan.kernel") from error
        result = {"kernel_name": summary["kernel_name"], "pattern": summary["pattern"]}
        for key in ("launch_grid", "launch_cores", "launch_abi"):
            if key in summary:
                result[key] = summary[key]
        return result

    @staticmethod
    def _get_rpuexec_kernel_summary(mod):
        try:
            summary = rpu._get_rpuexec_kernel_summary(mod)
        except Exception as error:
            raise RuntimeError("RPU executable stage summary failed") from error
        return {
            "kernel_name": summary["kernel_name"],
            "pattern": summary["pattern"],
        }

    @staticmethod
    def _remember_module_context(mod, context):
        RPUBackend._module_contexts[id(mod)] = context
        try:
            mod.context = context
        except Exception:
            pass

    @staticmethod
    def _get_module_context(mod):
        context = getattr(mod, "context", None)
        if context is not None:
            return context
        context = RPUBackend._module_contexts.get(id(mod))
        if context is not None:
            return context
        raise RuntimeError("RPU MLIR module context is unavailable")

    @staticmethod
    def _supported_executable_patterns():
        return tuple(rpu._supported_executable_kernel_kinds())

    @staticmethod
    def _format_rpuexec_fallback_artifact(summary, reason, detail=None):
        return ("# rpu rpuexec direct fallback\n"
                f"kernel_name: {summary['kernel_name']}\n"
                f"pattern: {summary['pattern']}\n"
                "source_kind: rpu_plan_kernel\n"
                f"reason: {reason}\n" + (f"detail: {detail}\n" if detail else ""))

    @staticmethod
    def make_rpuexec(src, metadata):
        if isinstance(src, RPUNativeTLEStageBundle):
            return src
        if isinstance(src, RPUExecutableStageBundle):
            summary = {"kernel_name": src.kernel_name, "pattern": src.pattern}
            metadata["name"] = summary["kernel_name"]
            metadata["shared"] = 0
            metadata["rpu_pattern"] = summary["pattern"]
            metadata["rpu_rpuexec_source_kind"] = src.source_kind
            RPUBackend._record_pipeline_event(
                metadata,
                "rpuexec_lower",
                "rpu_executable",
                {
                    "kernel_name": summary["kernel_name"],
                    "pattern": summary["pattern"],
                    "source_boundary": "executable_stage_value",
                },
            )
            RPUBackend._record_rpuexec_mlir_artifact(src.module, metadata)
            # Pass the executable bundle through unchanged; it serializes as
            # str(src.module) (artifact_text is None for executable bundles).
            return src

        if not isinstance(src, RPUPlanStageBundle):
            error = ("RPU make_rpuexec requires RPUPlanStageBundle or "
                     "RPUExecutableStageBundle from rpuplan stage")
            RPUBackend._record_pipeline_event(
                metadata,
                "rpuexec_lower",
                "fail",
                {"error": error},
            )
            RPUBackend._write_debug_failure_manifest(metadata)
            raise RuntimeError(error)

        summary = {"kernel_name": src.kernel_name, "pattern": src.pattern}
        metadata["name"] = summary["kernel_name"]
        metadata["shared"] = 0
        metadata["rpu_pattern"] = summary["pattern"]

        use_exec = os.environ.get("RPU_USE_EXECUTABLE_DIALECT", "1") != "0"
        has_executable_hooks = (hasattr(rpu, "_rpuplan_supports_executable_lowering")
                                and hasattr(rpu, "_lower_rpuplan_to_executable_module")
                                and hasattr(rpu, "get_module_str_attr") and hasattr(rpu, "passes")
                                and hasattr(rpu.passes, "add_emit_executable_to_rpurc")
                                and hasattr(rpu, "_get_rpuexec_kernel_summary")
                                and hasattr(rpu, "_supported_executable_kernel_kinds"))
        executable_patterns = tuple()
        if has_executable_hooks:
            executable_patterns = RPUBackend._supported_executable_patterns()
            metadata["rpu_executable_patterns"] = list(executable_patterns)
        reason = None
        fallback_detail = None
        if not use_exec:
            reason = "env_opt_out"
        elif not has_executable_hooks:
            reason = "missing_executable_hooks"
        elif summary["pattern"] not in executable_patterns:
            reason = "unsupported_executable_pattern"
        elif not rpu._rpuplan_supports_executable_lowering(src.module):
            reason = "unsupported_executable_shape"
            if hasattr(rpu, "_rpuplan_executable_lowering_failure_reason"):
                fallback_detail = rpu._rpuplan_executable_lowering_failure_reason(src.module)

        if reason is None:
            try:
                exec_module = rpu._lower_rpuplan_to_executable_module(src.module)
                try:
                    RPUBackend._remember_module_context(
                        exec_module,
                        RPUBackend._get_module_context(src.module),
                    )
                except RuntimeError:
                    pass
                exec_bundle, exec_summary = RPUBackend._make_rpuexec_stage_bundle_from_module(exec_module)
            except Exception as error:
                RPUBackend._record_pipeline_event(
                    metadata,
                    "rpuexec_lower",
                    "fail",
                    {"pattern": src.pattern, "error": str(error)},
                )
                RPUBackend._write_debug_failure_manifest(metadata)
                raise RuntimeError(f"RPU executable stage lowering failed for pattern {src.pattern}") from error

            metadata["rpu_rpuexec_source_kind"] = "rpu_executable"
            metadata["name"] = exec_summary["kernel_name"]
            metadata["rpu_pattern"] = exec_summary["pattern"]
            RPUBackend._record_pipeline_event(
                metadata,
                "rpuexec_lower",
                "rpu_executable",
                {
                    "kernel_name": exec_summary["kernel_name"],
                    "pattern": exec_summary["pattern"],
                },
            )
            RPUBackend._record_rpuexec_mlir_artifact(exec_module, metadata)
            return exec_bundle

        allow_checked_direct_pattern = (reason == "unsupported_executable_pattern"
                                        and summary["pattern"] in DIRECT_PLAN_FALLBACK_PATTERNS)
        if reason not in LEGACY_DIRECT_FALLBACK_REASONS and not allow_checked_direct_pattern:
            error = ("RPU executable stage does not allow direct fallback for reason "
                     f"{reason} and pattern {summary['pattern']}")
            RPUBackend._record_pipeline_event(
                metadata,
                "rpuexec_lower",
                "fail",
                {
                    "error": error,
                    "pattern": summary["pattern"],
                    "fallback_reason": reason,
                    "supported_executable_patterns": list(executable_patterns),
                },
            )
            RPUBackend._write_debug_failure_manifest(metadata)
            raise RuntimeError(error)

        if not hasattr(rpu, "_direct_rpurc_supported_patterns"):
            error = ("RPU direct fallback requires _direct_rpurc_supported_patterns "
                     f"for pattern {summary['pattern']}")
            RPUBackend._record_pipeline_event(
                metadata,
                "rpuexec_lower",
                "fail",
                {
                    "error": error,
                    "pattern": summary["pattern"],
                    "fallback_reason": reason,
                },
            )
            RPUBackend._write_debug_failure_manifest(metadata)
            raise RuntimeError(error)

        direct_patterns = tuple(rpu._direct_rpurc_supported_patterns())
        metadata["rpu_direct_rpurc_patterns"] = list(direct_patterns)
        if summary["pattern"] not in direct_patterns:
            error = (f"RPU direct fallback for pattern {summary['pattern']} does not "
                     "have a direct rpurc stage emitter")
            RPUBackend._record_pipeline_event(
                metadata,
                "rpuexec_lower",
                "fail",
                {
                    "error": error,
                    "pattern": summary["pattern"],
                    "fallback_reason": reason,
                    "supported_patterns": list(direct_patterns),
                },
            )
            RPUBackend._write_debug_failure_manifest(metadata)
            raise RuntimeError(error)

        metadata["rpu_rpuexec_source_kind"] = "rpu_plan_kernel"
        fallback_event_detail = {
            "kernel_name": summary["kernel_name"],
            "pattern": summary["pattern"],
            "reason": reason,
        }
        if fallback_detail:
            fallback_event_detail["executable_builder_failure"] = fallback_detail
        RPUBackend._record_pipeline_event(
            metadata,
            "rpuexec_lower",
            "rpu_plan_kernel",
            fallback_event_detail,
        )
        # artifact_text is the human-readable fallback summary; the live module
        # is still passed to make_rpurc via the bundle.
        return RPUExecutableStageBundle(
            module=src.module,
            kernel_name=summary["kernel_name"],
            pattern=summary["pattern"],
            source_kind="rpu_plan_kernel",
            fallback_reason=reason,
            artifact_text=RPUBackend._format_rpuexec_fallback_artifact(summary, reason, fallback_detail),
        )

    @staticmethod
    def _emit_rpurc_from_executable_via_pass(module):
        context = RPUBackend._get_module_context(module)
        pm = ir.pass_manager(context)
        rpu.passes.add_emit_executable_to_rpurc(pm)
        pm.run(module, "rpu_emit_rpurc_from_executable")
        return {
            "kernel_name": rpu.get_module_str_attr(module, "rpu.rpurc.kernel_name"),
            "source_kind": rpu.get_module_str_attr(module, "rpu.rpurc.source_kind"),
            "source": rpu.get_module_str_attr(module, "rpu.rpurc.source"),
        }

    @staticmethod
    def make_rpurc(src, metadata):
        if isinstance(src, RPUNativeTLEStageBundle):
            from .native_tle import lower

            source = lower(src.ttir, metadata)
            if not isinstance(metadata.get("rpu_native_tle"), dict):
                raise RuntimeError("native_tle emitter did not provide launch metadata")
            metadata["name"] = src.ttir.get_entry_func_name()
            metadata["rpu_rpurc_source_kind"] = "native_tle_ttir"
            return source
        if not isinstance(src, RPUExecutableStageBundle):
            error = "RPU make_rpurc requires RPUExecutableStageBundle from rpuexec stage"
            RPUBackend._record_rpurc_failure(metadata, "missing_rpuexec_bundle", error)
            raise RuntimeError(error)

        summary = {"kernel_name": src.kernel_name, "pattern": src.pattern}
        metadata["name"] = summary["kernel_name"]
        metadata["shared"] = 0
        metadata["rpu_pattern"] = summary["pattern"]

        if src.source_kind == "rpu_executable":
            try:
                exec_result = RPUBackend._emit_rpurc_from_executable_via_pass(src.module)
            except Exception as error:
                RPUBackend._record_rpurc_failure(
                    metadata,
                    "executable_emitter_failure",
                    error,
                    summary,
                )
                raise RuntimeError(f"RPU executable rpurc emission failed for pattern {summary['pattern']}") from error

            metadata["name"] = exec_result["kernel_name"]
            metadata["shared"] = 0
            metadata["rpu_pattern"] = src.pattern
            metadata["rpu_rpurc_source_kind"] = exec_result["source_kind"]
            source = exec_result["source"]
            RPUBackend._record_pipeline_event(
                metadata,
                "rpurc_emit",
                "rpu_executable",
                {
                    "kernel_name": exec_result["kernel_name"],
                    "pattern": src.pattern,
                    "source": "rpu.executable",
                },
            )
            RPUBackend._record_debug_text_artifact(metadata, "rpurc", "rpurc.rc", source)
            return source

        if src.source_kind != "rpu_plan_kernel":
            error = f"RPU make_rpurc received unsupported source kind {src.source_kind}"
            RPUBackend._record_rpurc_failure(
                metadata,
                "unsupported_rpurc_source_kind",
                error,
                summary,
            )
            raise RuntimeError(error)

        try:
            direct_result = rpu._emit_rpurc_from_plan(src.module)
        except Exception as error:
            RPUBackend._record_rpurc_failure(
                metadata,
                "direct_emitter_failure",
                error,
                summary,
            )
            raise RuntimeError(f"RPU rpurc stage emission failed for pattern {summary['pattern']}") from error

        metadata["name"] = direct_result["kernel_name"]
        metadata["shared"] = 0
        metadata["rpu_pattern"] = direct_result["pattern"]
        metadata["rpu_rpurc_source_kind"] = "rpu_plan_kernel"
        source = direct_result["source"]
        RPUBackend._record_pipeline_event(
            metadata,
            "rpurc_emit",
            "rpu_plan_kernel",
            {
                "kernel_name": direct_result["kernel_name"],
                "pattern": direct_result["pattern"],
                "source": "rpu_plan.kernel",
            },
        )
        RPUBackend._record_debug_text_artifact(metadata, "rpurc", "rpurc.rc", source)
        return source

    @staticmethod
    def _compiler_identity(compiler):
        # Hxcc resolves bundled headers/tools from its installation. Cache keys
        # bind those contents as well as the executable, not only a version label.
        root = compiler.parent.parent
        if not any((root / "lib").rglob("rpu_tile.h")):
            raise RuntimeError(f"Hxcc bundled rpu_tile.h not found under {root / 'lib'}")
        files = [compiler] + sorted(path for path in (root / "lib").rglob("*") if path.is_file())
        identity = hashlib.sha256()
        for path in files:
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            identity.update(str(path.relative_to(root)).encode() + b"\0" + digest.encode())
        return identity.hexdigest()

    @staticmethod
    def _compiler_command(options):
        if type(options.rpu_board) is not bool:
            raise ValueError("rpu_board must be a boolean")
        return [
            options.compiler_path, *(["-DRPU_BOARD=1"] if options.rpu_board else []), "-O2", "-std=c++17",
            "-fno-exceptions"
        ]

    @staticmethod
    def make_rpuelf(src, metadata, options: RPUOptions):
        """Compile generated RPU-C using the official REF-only Hxcc interface."""
        kernel_name = metadata.get("name", "rpu_kernel")
        RPUBackend._record_debug_text_artifact(metadata, "rpurc", "rpurc.rc", str(src))
        RPUBackend._record_pipeline_event(metadata, "rpuelf_compile", "start", {"kernel_name": kernel_name})
        metadata["rpu_compiler_identity"] = options.compiler_identity
        with tempfile.TemporaryDirectory(prefix="triton_rpu_") as temp_dir:
            directory = Path(temp_dir)
            source = directory / f"{kernel_name}.rc"
            output = directory / "rpuelf.ref"
            source.write_text(str(src))
            RPUBackend._record_debug_text_artifact(metadata, "compiler_source", source.name, str(src))
            command = RPUBackend._compiler_command(options) + ["-c", str(source), "-o", str(output)]
            metadata["rpu_compiler_command"] = command
            repro = RPUBackend._compiler_command(options) + ["-c", source.name, "-o", "rpuelf.ref"]
            RPUBackend._record_debug_text_artifact(metadata, "compiler_command", "compiler_command.json",
                                                   json.dumps({"cwd": ".", "argv": repro}, indent=2) + "\n")
            env = dict(os.environ, TMPDIR=temp_dir)
            try:
                result = subprocess.run(command, cwd=temp_dir, env=env, text=True, capture_output=True)
            except OSError as error:
                RPUBackend._record_pipeline_event(metadata, "rpuelf_compile", "fail", {"error": str(error)})
                RPUBackend._write_debug_failure_manifest(metadata)
                raise RuntimeError(f"Cannot execute RPU Hxcc: {command[0]}") from error
            metadata["rpu_compiler_output"] = {"stdout": result.stdout, "stderr": result.stderr}
            for name, value in (("compiler_stdout", result.stdout), ("compiler_stderr", result.stderr)):
                RPUBackend._record_debug_text_artifact(metadata, name, name + ".txt", value)
            fatal_lines = [
                line for text in (result.stdout, result.stderr) for line in text.splitlines()
                if line.lstrip().startswith(("Error Str!!!!:", "Error Ins!!!!:"))
            ]
            if fatal_lines:
                metadata["rpu_assembler_errors"] = fatal_lines
            if result.returncode or fatal_lines or not output.is_file():
                RPUBackend._record_pipeline_event(
                    metadata, "rpuelf_compile", "fail",
                    {"returncode": result.returncode, "stdout": result.stdout, "stderr": result.stderr})
                RPUBackend._write_debug_failure_manifest(metadata)
                raise RuntimeError("RPU Hxcc failed or did not emit REF\n"
                                   f"command: {' '.join(command)}\n"
                                   f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}")
            binary = output.read_bytes()
            if len(binary) < 64 or binary[:4] != b"\x7fELF":
                RPUBackend._record_pipeline_event(metadata, "rpuelf_compile", "fail",
                                                  {"error": "invalid REF ELF image"})
                RPUBackend._write_debug_failure_manifest(metadata)
                raise RuntimeError("RPU Hxcc returned an invalid REF ELF image")
            metadata["rpu_artifacts"] = {"rpuelf": {"bytes": len(binary), "sha256": hashlib.sha256(binary).hexdigest()}}
            checksum = 14695981039346656037
            for byte in binary:
                checksum = ((checksum ^ byte) * 1099511628211) & ((1 << 64) - 1)
            metadata["rpu_launch_elf_fnv1a64"] = f"{checksum:016x}"
            RPUBackend._record_debug_bytes_artifact(metadata, "rpuelf", "rpuelf.ref", binary)
            RPUBackend._record_pipeline_event(metadata, "rpuelf_compile", "end",
                                              {"artifacts": metadata["rpu_artifacts"]})
            RPUBackend._write_debug_manifest(metadata)
            return binary

    def pack_metadata(self, metadata):
        return (
            metadata.num_warps,
            metadata.num_ctas,
            metadata.shared,
            metadata.cluster_dims[0],
            metadata.cluster_dims[1],
            metadata.cluster_dims[2],
        )
