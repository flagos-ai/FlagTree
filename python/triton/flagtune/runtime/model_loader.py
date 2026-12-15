# Copyright 2025-     FlagOS Contributors
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
"""Resolve, validate, download, and cache FlagTune model archives.

The manager owns the runtime lifecycle of a self-contained model bundle:
selection of a SemVer revision, source precedence, archive safety checks, YAML
contract compilation, identity/version compatibility checks, XGBoost loading,
and an in-process cache keyed by complete model identity plus revision.  It is
used lazily by :mod:`predict`; callers normally use ``load_model_bundle`` or
``make_config_proposer`` rather than constructing archive paths themselves.

Environment variables:
  * ``FLAGTUNE_MODEL_DIR``: optional local model root with highest precedence.
    It contains flat ``<platform_key>_v<version>.tar.gz`` packages.
  * ``FLAGTUNE_LOCAL_MANIFEST``: optional path override for the local schema-1
    Manifest. The default cache path is ``$FLAGTUNE_MODEL_CACHE/manifest.json``.
  * ``FLAGTUNE_MODEL_BASE_URL``: optional HTTPS base URL used for model package
    URL mirroring.
  * ``FLAGTUNE_MANIFEST_URL``: optional HTTPS URL of the Manifest tar.gz.
    Defaults to the FlagOS-hosted FlagTune XGBoost Manifest when no usable
    local or cached Manifest exists.
  * ``FLAGTUNE_MANIFEST_TTL``: optional cache lifetime in seconds (default 86400).
  * ``FLAGTUNE_MANIFEST_REFRESH``: when set to ``1``, refresh the Manifest cache.
  * ``FLAGTUNE_MODEL_CACHE``: writable package-cache root. Defaults to
    ``~/.flagtree/flagtune_models``.
  * ``FLAGTUNE_MODEL_VERSION``: optional strict-SemVer exact version pin. An
    explicit ``model_version=`` API argument takes precedence.
  * ``FLAGTUNE_MODEL_DOWNLOAD_LATEST``: when set to ``1``, consult the Manifest
    before the package cache and select its highest SemVer for the platform.
    Exact version pins still take precedence.
  * ``FLAGTUNE_DISABLE_REMOTE``: when set to ``1``, prevent Manifest and model
    package downloads; the user root, cached Manifest, and package cache remain available.

Remote artifacts and redirects must use HTTPS, and artifacts must carry a
lowercase SHA-256 digest. The digest and complete bundle contract are validated
before an atomic create-if-absent cache publication. Concurrent publishers may
reuse identical bytes, but a same-version package is never overwritten.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import socket
import tempfile
import time
from concurrent.futures import Future
from contextlib import suppress
from dataclasses import dataclass
from http.client import HTTPSConnection
from pathlib import Path
from threading import Lock, Thread
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple
from urllib.error import HTTPError
from urllib.parse import urlparse
from urllib.request import HTTPSHandler, HTTPRedirectHandler

from triton.flagtune._dependencies import require_optional_dependency, require_xgboost
from triton.flagtune._version import __version__ as _FLAGTUNE_VERSION
from triton.flagtune.contract.archive import (
    ModelArchiveError,
    PlatformPackage,
    parse_model_version,
    read_model_archive_bytes,
    read_platform_package,
    read_platform_package_bytes,
    platform_package_name,
    validate_model_version,
)
from triton.flagtune.contract.identity import ModelIdentity
from triton.flagtune.runtime.errors import (
    FlagTuneError,
    ModelSourceError,
    ModelUnavailableError,
    ModelValidationError,
    flagtune_errors,
)
from triton.flagtune.contract.operator_schema import (
    VariantInfo,
    load_model_config_bytes,
    model_config_sha256,
    model_identity_from_config,
)

np = require_optional_dependency(
    "numpy",
    distribution_name="numpy",
    feature="FlagTune model loading",
)

if TYPE_CHECKING:
    from triton.flagtune.runtime.model_sources import RemotePackage

logger = logging.getLogger(__name__)
_PACKAGE_DOWNLOAD_TIMEOUT_SECONDS = 120


def _cache_root() -> Path:
    """Return the writable cache root, without creating it during lookup."""
    env = os.environ.get("FLAGTUNE_MODEL_CACHE")
    if env:
        return Path(env)
    return Path.home() / ".flagtree" / "flagtune_models"


def _user_model_root() -> Optional[Path]:
    """Return the optional highest-priority user model root."""
    env = os.environ.get("FLAGTUNE_MODEL_DIR", "").strip()
    return Path(env) if env else None


class _PlatformPackageNotFoundError(ModelUnavailableError, FileNotFoundError):
    """An unversioned Manifest miss, also understood by legacy FlagGems."""


class IncompatibleModelError(ModelValidationError):
    """Indicate that a resolved archive cannot serve the requested contract."""


class ModelBundleMissingError(ModelUnavailableError, IncompatibleModelError):
    """Report that a resolved platform package carries no bundle for one identity.

    A platform package legitimately covers only the operators, variants, and
    dtype combinations it was built for, so this is a statement about coverage
    rather than about the package being wrong. It is raised only when the outer
    package parsed and validated but has no entry for the requested identity;
    every other loading failure keeps its own error.

    Integration layers may treat this as "unadapted here" and fall back to their
    own tuning. Build pipelines should not: they know the identity set they
    intended to publish and should keep enforcing it at packaging time. It
    subclasses :class:`IncompatibleModelError` so existing handlers are
    unaffected.
    """


@dataclass(frozen=True)
class LoadedFlagTuneModel:
    """Hold a validated identity, compiled variant, predictor, and archive path."""

    identity: ModelIdentity
    variant: VariantInfo
    predictor: Any
    package_path: Path
    model_member: str
    model_version: str
    package_version: Optional[str] = None


def _environment_model_version(explicit: Optional[str]) -> Optional[str]:
    """Resolve an explicit API version before the process environment pin."""
    if explicit is not None:
        return validate_model_version(explicit)
    configured = os.environ.get("FLAGTUNE_MODEL_VERSION", "").strip()
    return validate_model_version(configured) if configured else None


def _environment_switch(name: str) -> bool:
    """Parse an explicit 0/1 environment switch and reject ambiguous values."""
    value = os.environ.get(name, "").strip()
    if value in ("", "0"):
        return False
    if value == "1":
        return True
    raise ValueError(f"{name} must be 0 or 1, got {value!r}")


def _download_latest_requested() -> bool:
    """Return whether Manifest-first highest-version selection is requested."""
    return _environment_switch("FLAGTUNE_MODEL_DOWNLOAD_LATEST")


def _remote_disabled() -> bool:
    """Return whether package downloads are explicitly disabled."""
    return _environment_switch("FLAGTUNE_DISABLE_REMOTE")


class _HttpsOnlyRedirectHandler(HTTPRedirectHandler):

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        parsed = urlparse(newurl)
        if parsed.scheme.lower() != "https" or not parsed.netloc:
            raise HTTPError(newurl, code, "FlagTune redirects must remain HTTPS", headers, fp)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _open_https(request, *, timeout: int, handlers=()):
    from urllib.request import build_opener

    return build_opener(_HttpsOnlyRedirectHandler(), *handlers).open(request, timeout=timeout)


class _PackageHTTPSHandler(HTTPSHandler):
    """Keep a socket handle that can interrupt TLS and HTTP reads on timeout."""

    def __init__(self):
        super().__init__()
        self._lock = Lock()
        self._cancelled = False
        self._socket = None

    def https_open(self, request):
        return self.do_open(self._connection, request, context=self._context)

    def _connection(self, host, **kwargs):
        connection = HTTPSConnection(host, **kwargs)
        connection._create_connection = self._connect
        return connection

    def _connect(self, address, timeout, source_address):
        connection = socket.create_connection(address, timeout, source_address)
        try:
            with self._lock:
                if self._cancelled:
                    raise TimeoutError("FlagTune package download cancelled")
                if self._socket is not None:
                    self._socket.close()
                # TLS takes ownership of the original descriptor. A duplicate
                # can still shut down the connection even during the handshake.
                self._socket = connection.dup()
        except BaseException:
            connection.close()
            raise
        return connection

    def cancel(self):
        with self._lock:
            self._cancelled = True
            if self._socket is not None:
                with self._socket, suppress(OSError):
                    self._socket.shutdown(socket.SHUT_RDWR)
                self._socket = None


def _read_remote_package(request) -> bytes:
    timeout = _PACKAGE_DOWNLOAD_TIMEOUT_SECONDS
    deadline = time.monotonic() + timeout
    handler = _PackageHTTPSHandler()
    result = Future()

    def read():
        try:
            with _open_https(request, timeout=timeout, handlers=(handler, )) as response:
                payload = response.read()
            if time.monotonic() >= deadline:
                raise TimeoutError("FlagTune package download exceeded its deadline")
        except BaseException as exc:
            result.set_exception(exc)
        else:
            result.set_result(payload)

    # urllib's socket timeout only bounds individual waits. Use one deadline
    # across connection setup, redirects and the entire response body.
    Thread(target=read, name="flagtune-package-download", daemon=True).start()
    try:
        return result.result(timeout=max(0, deadline - time.monotonic()))
    except TimeoutError as exc:
        raise ModelUnavailableError(
            f"FlagTune package download timed out after {timeout}s: {request.full_url}") from exc
    finally:
        handler.cancel()


def _archive_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _publish_package_bytes(path: Path, payload: bytes, expected_digest: str) -> None:
    """Atomically publish immutable package bytes without replacing a winner."""
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        try:
            os.link(temporary, path)
        except FileExistsError:
            if path.is_symlink():
                raise IncompatibleModelError(f"FlagTune package cache destination is a symlink: {path}")
            try:
                winner_digest = _archive_sha256(path)
            except OSError as exc:
                raise IncompatibleModelError(
                    f"cannot inspect concurrent FlagTune package winner at {path}: {exc}") from exc
            if winner_digest != expected_digest:
                raise IncompatibleModelError(
                    f"immutable FlagTune package at {path} already exists with a different SHA-256")
    finally:
        try:
            temporary.unlink()
        except FileNotFoundError:
            pass


class FlagTuneModelManager:
    """Resolve one versioned package per platform and load indexed child models."""

    def __init__(self) -> None:
        self._loaded: Dict[Tuple[ModelIdentity, str], LoadedFlagTuneModel] = {}
        self._implicit_loaded: Dict[ModelIdentity, LoadedFlagTuneModel] = {}
        self._packages: Dict[Tuple[str, str, str], PlatformPackage] = {}

    @staticmethod
    def _package_version(path: Path, platform_key: str) -> str:
        prefix = f"{platform_key}_v"
        suffix = ".tar.gz"
        name = path.name
        if not name.startswith(prefix) or not name.endswith(suffix):
            raise IncompatibleModelError(f"noncanonical FlagTune platform package filename: {name!r}")
        version = validate_model_version(name[len(prefix):-len(suffix)])
        if name != platform_package_name(platform_key, version):
            raise IncompatibleModelError(f"noncanonical FlagTune platform package filename: {name!r}")
        return version

    @staticmethod
    def _select_user_package(root: Path, platform_key: str, requested: Optional[str]) -> Optional[Path]:
        if requested is not None:
            candidate = root / platform_package_name(platform_key, requested)
            return candidate if candidate.is_file() and not candidate.is_symlink() else None
        if not root.is_dir():
            return None
        candidates = []
        prefix = f"{platform_key}_v"
        for entry in root.iterdir():
            if entry.is_symlink() or not entry.is_file() or not entry.name.startswith(prefix):
                continue
            try:
                version = FlagTuneModelManager._package_version(entry, platform_key)
                parsed = parse_model_version(version)
            except (ValueError, IncompatibleModelError):
                logger.warning("Ignoring invalid FlagTune platform package: %s", entry)
                continue
            candidates.append((parsed.selection_key, entry))
        return max(candidates, key=lambda item: item[0])[1] if candidates else None

    @staticmethod
    def _select_cache_package(root: Path, platform_key: str, requested: Optional[str]) -> Optional[Path]:
        platform_root = root / "packages" / platform_key
        if requested is not None:
            candidate = platform_root / requested / platform_package_name(platform_key, requested)
            return candidate if candidate.is_file() and not candidate.is_symlink() else None
        if not platform_root.is_dir():
            return None
        candidates = []
        for entry in platform_root.iterdir():
            if entry.is_symlink() or not entry.is_dir():
                continue
            try:
                parsed = parse_model_version(entry.name)
            except ValueError:
                logger.warning("Ignoring invalid FlagTune package version directory: %s", entry)
                continue
            package = entry / platform_package_name(platform_key, parsed.text)
            if package.is_file() and not package.is_symlink():
                candidates.append((parsed.selection_key, package))
        return max(candidates, key=lambda item: item[0])[1] if candidates else None

    @flagtune_errors(ModelValidationError)
    def load(
        self,
        op_id: str,
        variant: str,
        *,
        platform_key: str,
        dtype_key: str,
        model_version: Optional[str] = None,
    ) -> LoadedFlagTuneModel:
        """Load a child; ``model_version`` selects the outer package revision.

        The result reports the child's own ``model_version`` separately from
        ``package_version``. In-memory caches remain keyed by package revision.
        """
        identity = ModelIdentity(platform_key, op_id, variant, dtype_key)
        implicit = model_version is None
        if implicit and identity in self._implicit_loaded:
            return self._implicit_loaded[identity]
        requested = _environment_model_version(model_version)
        if requested is not None and (identity, requested) in self._loaded:
            return self._loaded[(identity, requested)]

        # Fail before source resolution if the XGBoost predictor cannot be loaded.
        require_xgboost("FlagTune model loading")
        package_path = self.resolve(
            op_id,
            variant,
            platform_key=identity.platform_key,
            dtype_key=identity.dtype_key,
            model_version=requested,
        )
        resolved_version = self._package_version(package_path, identity.platform_key)
        cached = self._loaded.get((identity, resolved_version))
        if cached is not None:
            if implicit:
                self._implicit_loaded[identity] = cached
            return cached

        digest = _archive_sha256(package_path)
        package_key = (identity.platform_key, resolved_version, digest)
        package = self._packages.get(package_key)
        if package is None:
            try:
                package = read_platform_package(
                    package_path,
                    expected_platform_key=identity.platform_key,
                    expected_version=resolved_version,
                )
            except (OSError, ModelArchiveError) as exc:
                raise IncompatibleModelError(f"invalid FlagTune platform package at {package_path}: {exc}") from exc
            self._packages[package_key] = package

        entry = package.models.get(identity.artifact_key)
        if entry is None:
            raise ModelBundleMissingError(
                f"FlagTune platform package {package_path} has no model for {identity.artifact_key!r}")
        member = entry["path"]
        try:
            members = read_model_archive_bytes(
                package.archives[identity.artifact_key],
                source=f"{package_path}:{member}",
            )
        except (KeyError, ModelArchiveError) as exc:
            raise IncompatibleModelError(f"invalid FlagTune child model at {package_path}:{member}: {exc}") from exc
        loaded = self._load_bundle_members(
            identity,
            entry.get("model_version", resolved_version),
            members,
            package_path,
            member,
            package_version=resolved_version,
        )
        self._loaded[(identity, resolved_version)] = loaded
        if implicit:
            self._implicit_loaded[identity] = loaded
        return loaded

    @flagtune_errors(ModelSourceError)
    def resolve(
        self,
        op_id: str,
        variant: str,
        *,
        platform_key: str,
        dtype_key: str,
        model_version: Optional[str] = None,
    ) -> Path:
        """Return the selected outer platform package without extracting it."""
        download_latest = _download_latest_requested()
        remote_disabled = _remote_disabled()
        identity = ModelIdentity(platform_key, op_id, variant, dtype_key)
        requested = _environment_model_version(model_version)

        user_root = _user_model_root()
        if user_root is not None:
            user = self._select_user_package(user_root, identity.platform_key, requested)
            if user is not None:
                logger.info("FlagTune platform package found at user path: %s", user)
                return user

        cache_root = _cache_root()
        if requested is not None or not download_latest:
            cached = self._select_cache_package(cache_root, identity.platform_key, requested)
            if cached is not None:
                logger.info("FlagTune platform package found in cache: %s", cached)
                return cached
            if remote_disabled:
                suffix = f" at version {requested!r}" if requested is not None else ""
                raise ModelUnavailableError(
                    f"FlagTune package for platform {identity.platform_key!r}{suffix} is not cached and "
                    "FLAGTUNE_DISABLE_REMOTE=1 prevents downloading it")

        from triton.flagtune.runtime.model_sources import resolve_package_info

        package = resolve_package_info(
            identity.platform_key,
            version=requested,
        )
        if package is not None:
            return self._download_package(
                identity.platform_key,
                package,
                remote_disabled=remote_disabled,
            )

        suffix = f" at version {requested!r}" if requested is not None else ""
        # FlagGems v5.3.5 probes platform availability before calling the proposer.
        # It recognizes this exact unversioned miss via FileNotFoundError and
        # the message prefix below, then selects legacy tuning. Preserve that
        # protocol without hiding download failures or explicit version misses.
        # New integrations still see ModelUnavailableError; legacy users should
        # update FlagGems to its supported Cost Model fallback integration.
        error_type = _PlatformPackageNotFoundError if requested is None else ModelUnavailableError
        raise error_type(f"FlagTune Manifest has no package for platform {identity.platform_key!r}{suffix}; "
                         f"checked flat user packages and package cache {cache_root} first")

    def _load_bundle_members(
        self,
        identity: ModelIdentity,
        model_version: str,
        members: Dict[str, bytes],
        package_path: Path,
        model_member: str,
        *,
        package_version: Optional[str] = None,
    ) -> LoadedFlagTuneModel:
        source = f"{package_path}:{model_member}"
        variant, predictor = self._validate_bundle_members(identity, model_version, members, source)
        return LoadedFlagTuneModel(identity, variant, predictor, package_path, model_member, model_version,
                                   package_version or model_version)

    def _validate_bundle_members(
        self,
        identity: ModelIdentity,
        model_version: str,
        members: Dict[str, bytes],
        source: str,
    ) -> tuple[VariantInfo, Any]:
        """Validate config, training summary, and Booster binding for one child."""
        variant, config = load_model_config_bytes(
            members["flagtune_config.yaml"],
            source=f"{source}:flagtune_config.yaml",
        )
        declared = model_identity_from_config(config)
        if declared != identity:
            raise IncompatibleModelError(f"model identity mismatch for {source}: requested {identity.artifact_key!r}, "
                                         f"config declares {declared.artifact_key!r}")
        declared_version = config.get("model_version")
        if declared_version != model_version:
            raise IncompatibleModelError(
                f"model version mismatch for {source}: expected={model_version!r}, config={declared_version!r}")
        config_digest = model_config_sha256(config)
        predictor = _XGBoostPredictorCompat(
            members["xgboost_ranker.json"],
            variant,
            config_digest,
            Path(source),
        )
        try:
            summary = json.loads(members["training_summary.json"].decode("utf-8"))
        except (KeyError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise IncompatibleModelError(f"invalid FlagTune training summary at {source}: {exc}") from exc
        if not isinstance(summary, dict):
            raise IncompatibleModelError(f"FlagTune training summary must be an object at {source}")
        expected_features = list(variant.feature_names)
        expected_summary = {
            "feature_cols": expected_features,
            "feature_count": len(expected_features),
            "model_config_sha256": config_digest,
            "model_version": model_version,
        }
        for name, expected in expected_summary.items():
            actual = summary.get(name)
            if name == "feature_count" and type(actual) is not int:
                actual = None
            if actual != expected:
                raise IncompatibleModelError(f"FlagTune training summary {name} mismatch at {source}: "
                                             f"{actual!r} != {expected!r}")
        for name, expected in (("op_id", identity.op_id), ("variant", identity.variant)):
            if name in summary and summary[name] != expected:
                raise IncompatibleModelError(f"FlagTune training summary {name} mismatch at {source}: "
                                             f"{summary[name]!r} != {expected!r}")
        return variant, predictor

    def _validate_package_for_cache(
        self,
        package: PlatformPackage,
        source: str,
    ) -> None:
        """Validate only model artifacts requested by the caller."""
        for artifact in sorted(package.models):
            identity_parts = artifact.split("/")
            identity = ModelIdentity(
                identity_parts[0],
                "/".join(identity_parts[1:-2]),
                identity_parts[-2],
                identity_parts[-1],
            )
            member = package.models[artifact]["path"]
            try:
                members = read_model_archive_bytes(package.archives[artifact], source=f"{source}:{member}")
            except (KeyError, ModelArchiveError) as exc:
                raise IncompatibleModelError(f"invalid FlagTune child model at {source}:{member}: {exc}") from exc
            self._validate_bundle_members(
                identity,
                package.models[artifact].get("model_version", package.package_version),
                members,
                f"{source}:{member}",
            )

    def _download_package(
        self,
        platform_key: str,
        package: RemotePackage,
        *,
        remote_disabled: Optional[bool] = None,
    ) -> Path:
        if remote_disabled is None:
            remote_disabled = _remote_disabled()
        parsed = urlparse(package.url)
        expected_name = platform_package_name(platform_key, package.version)
        if parsed.scheme.lower() != "https" or not parsed.netloc:
            raise IncompatibleModelError(f"FlagTune platform package URL must use HTTPS: {package.url}")
        destination = _cache_root() / "packages" / platform_key / package.version / expected_name
        try:
            if destination.is_symlink():
                raise IncompatibleModelError(f"FlagTune package cache destination is a symlink: {destination}")
            if destination.exists():
                if not destination.is_file():
                    raise IncompatibleModelError(f"FlagTune package cache destination is not a file: {destination}")
                digest = _archive_sha256(destination)
                if digest != package.sha256:
                    raise IncompatibleModelError(
                        f"immutable FlagTune package {platform_key!r} version {package.version!r} "
                        "already exists with a different SHA-256")
                package_key = (platform_key, package.version, digest)
                if package_key not in self._packages:
                    try:
                        parsed_package = read_platform_package(
                            destination,
                            expected_platform_key=platform_key,
                            expected_version=package.version,
                        )
                    except (OSError, ModelArchiveError) as exc:
                        raise IncompatibleModelError(
                            f"invalid cached FlagTune platform package at {destination}: {exc}") from exc
                    self._validate_package_for_cache(parsed_package, str(destination))
                    self._packages[package_key] = parsed_package
                logger.info("FlagTune platform package already cached: %s", destination)
                return destination
            if remote_disabled:
                hint = ""
                if _download_latest_requested():
                    hint = (" FLAGTUNE_MODEL_DOWNLOAD_LATEST=1 restricted the cache lookup to this "
                            "version; unset it to accept an older cached package.")
                raise ModelUnavailableError(
                    f"FlagTune package {platform_key!r} version {package.version!r} is not cached and "
                    f"FLAGTUNE_DISABLE_REMOTE=1 prevents downloading it.{hint}")

            from urllib.request import Request

            # Package validation requires XGBoost, so check before downloading.
            require_xgboost("FlagTune model loading")
            request = Request(package.url, headers={"User-Agent": f"FlagTune/{_FLAGTUNE_VERSION}"})
            payload = _read_remote_package(request)
            digest = hashlib.sha256(payload).hexdigest()
            if digest != package.sha256:
                raise IncompatibleModelError(f"FlagTune platform package SHA-256 mismatch for {package.url}: "
                                             f"expected {package.sha256}, got {digest}")
            try:
                parsed_package = read_platform_package_bytes(
                    payload,
                    expected_platform_key=platform_key,
                    expected_version=package.version,
                    source=package.url,
                )
            except ModelArchiveError as exc:
                raise IncompatibleModelError(f"invalid FlagTune platform package from {package.url}: {exc}") from exc
            self._validate_package_for_cache(parsed_package, package.url)
            if destination.is_file() and not destination.is_symlink():
                if _archive_sha256(destination) != package.sha256:
                    raise IncompatibleModelError(
                        f"immutable FlagTune package {platform_key!r} version {package.version!r} "
                        "already exists with a different SHA-256")
                return destination
            _publish_package_bytes(destination, payload, package.sha256)
            self._packages[(platform_key, package.version, digest)] = parsed_package
            logger.info("FlagTune platform package cached to %s", destination)
            return destination
        except (FlagTuneError, FileNotFoundError, ImportError, ValueError):
            raise
        except Exception as exc:
            raise RuntimeError(
                f"failed to download FlagTune platform package for {platform_key!r} from {package.url}") from exc


class _XGBoostPredictorCompat:
    """Adapt an XGBoost ranker while enforcing its embedded schema contract.

    The booster must carry the SHA-256 digest of the bundled YAML and expose
    the same ordered feature names and count as the compiled variant.  This
    rejects a model trained against a reordered feature schema before any
    prediction.  It requires XGBoost at runtime and intentionally exposes only
    ``predict`` rather than the full estimator API.
    """

    def __init__(
        self,
        model_payload: bytes,
        variant: VariantInfo,
        config_digest: str,
        model_path: Path,
    ) -> None:
        self.feature_cols: List[str] = list(variant.feature_names)
        self._model = require_xgboost("FlagTune model loading").XGBRanker()
        self._model.load_model(bytearray(model_payload))
        booster = self._model.get_booster()
        stored_digest = booster.attr("flagtune_config_sha256")
        if stored_digest != config_digest:
            raise IncompatibleModelError(f"FlagTune config digest mismatch at {model_path}: "
                                         f"model={stored_digest!r}, config={config_digest!r}")
        stored_features = list(booster.feature_names or [])
        if stored_features and stored_features != self.feature_cols:
            raise IncompatibleModelError(f"FlagTune feature order mismatch at {model_path}: "
                                         f"model={stored_features}, config={self.feature_cols}")
        if int(booster.num_features()) != len(self.feature_cols):
            raise IncompatibleModelError(f"FlagTune feature count mismatch at {model_path}: "
                                         f"model={booster.num_features()}, config={len(self.feature_cols)}")

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Return ranking scores for a feature matrix already in config order."""
        return self._model.predict(X)
