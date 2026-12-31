# Trident: test the host integration contract without building the native part.
import os
import shutil
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT_ROOT))

from python.setup_tools import setup_helper  # noqa: E402

# The build policy is part of the Trident checkout; the tests use the real one.
BUILD_SCRIPT = PROJECT_ROOT / "third_party" / "Trident" / "python" / "trident_build.py"
# Same values as python/setup_tools/trident_setup.py; the production code
# checks them against the checkout's build script (see the layout tests).
ARTIFACT_DIRS = ("core", "ffi", "lib")
HOST_PACKAGE = Path("python") / "flagtree" / "trident"

if not BUILD_SCRIPT.is_file():
    pytest.skip(
        "Trident sources are not available (expected at third_party/Trident)",
        allow_module_level=True)


@pytest.fixture(autouse=True)
def trident_environment(monkeypatch, tmp_path):
    """Keep the switch, the source override and the backend under test control."""
    monkeypatch.delenv("TRITON_BUILD_TRIDENT", raising=False)
    monkeypatch.delenv("TRIDENT_SOURCE_DIR", raising=False)
    monkeypatch.setattr(setup_helper.configs, "flagtree_backend", "")
    # The location of the native build results is derived from the CMake build
    # directory; keep it inside the test's own directory.
    monkeypatch.setenv("TRITON_BUILD_DIR", str(tmp_path / "cmake-build"))


def _record_install_dir(setup, tmp_path, install):
    """Do what the host's CMake build does after installing Trident: record
    the install location for the packaging step."""
    build_dir = tmp_path / "cmake-build"
    build_dir.mkdir(exist_ok=True)
    (build_dir / "trident-install-dir.txt").write_text(f"{install}\n")


def _enabled(monkeypatch):
    monkeypatch.setenv("TRITON_BUILD_TRIDENT", "ON")


@pytest.fixture
def downloads():
    """Collect download attempts instead of fetching a checkout.

    Pass the list to ``TridentSetup(download=...)``: one entry is added per
    attempt, so ``[]`` means no download was tried.
    """
    return []


def _create(project_root, downloads):
    return setup_helper.TridentSetup(project_root, download=lambda: downloads.append("Trident"))


@pytest.fixture
def checkout(tmp_path):
    """A stand-in Trident checkout with the layout the host relies on."""
    root = tmp_path / "Trident"
    package = root / "python" / "trident"
    (package / "utils").mkdir(parents=True)
    for directory in (package, package / "utils"):
        (directory / "__init__.py").write_text("")
    shutil.copy(BUILD_SCRIPT, root / "python" / "trident_build.py")
    return root


@pytest.mark.parametrize(
    ("value", "enabled"),
    ((None, False), ("OFF", False), ("ON", True), ("1", True)),
)
def test_switch_defaults_to_off(monkeypatch, tmp_path, downloads, checkout, value, enabled):
    if value is not None:
        monkeypatch.setenv("TRITON_BUILD_TRIDENT", value)
    monkeypatch.setenv("TRIDENT_SOURCE_DIR", str(checkout))

    setup = _create(tmp_path, downloads)

    assert setup.enabled is enabled
    assert downloads == []


def test_disabled_setup_contributes_nothing(tmp_path):
    setup = setup_helper.TridentSetup(tmp_path)

    assert setup.cmake_args("build") == ["-DTRITON_BUILD_TRIDENT=OFF"]
    assert setup.packages() == ()
    assert setup.package_dirs() == ()
    assert setup.console_scripts() == []


def test_enabled_setup_reads_the_build_policy_from_the_checkout(monkeypatch, tmp_path, downloads, checkout):
    _enabled(monkeypatch)
    monkeypatch.setenv("TRIDENT_SOURCE_DIR", str(checkout))

    setup = _create(tmp_path, downloads)

    assert setup.source_root == checkout
    assert setup.cmake_args("build") == [
        "-DTRITON_BUILD_TRIDENT=ON",
        f"-DTRIDENT_SOURCE_DIR={checkout}",
        "-DTRIDENT_PYTHON_PACKAGE_PREFIX=flagtree.trident",
    ]
    # The package layout comes from the linked sources, not from find_packages.
    assert setup.packages() == ("flagtree.trident", "flagtree.trident.utils")
    # Like the host's own mappings, the paths are relative to the project root.
    assert dict(setup.package_dirs()) == {
        "flagtree.trident": "python/flagtree/trident",
        "flagtree.trident.utils": "python/flagtree/trident/utils",
    }
    assert downloads == []


def test_missing_checkout_is_downloaded(monkeypatch, tmp_path, downloads):
    _enabled(monkeypatch)
    with pytest.raises(RuntimeError, match="Trident sources are missing"):
        _create(tmp_path, downloads)

    assert downloads == ["Trident"]


def test_checkout_without_build_script_is_rejected(monkeypatch, tmp_path, downloads, checkout):
    _enabled(monkeypatch)
    (checkout / "python" / "trident_build.py").unlink()
    monkeypatch.setenv("TRIDENT_SOURCE_DIR", str(checkout))

    with pytest.raises(RuntimeError, match="does not contain python/trident_build.py"):
        _create(tmp_path, downloads)
    assert downloads == []


def test_missing_source_override_is_rejected_without_downloading(monkeypatch, tmp_path, downloads):
    _enabled(monkeypatch)
    monkeypatch.setenv("TRIDENT_SOURCE_DIR", str(tmp_path / "elsewhere"))

    with pytest.raises(RuntimeError, match="TRIDENT_SOURCE_DIR must point to an existing directory"):
        _create(tmp_path, downloads)


def test_relative_source_override_resolves_from_the_project_root(monkeypatch, tmp_path, downloads, checkout):
    monkeypatch.chdir(tmp_path.parent)
    _enabled(monkeypatch)
    monkeypatch.setenv("TRIDENT_SOURCE_DIR", checkout.name)

    setup = _create(tmp_path, downloads)

    assert setup.source_root == checkout
    assert downloads == []


@pytest.mark.parametrize("backend", ("ascend", "xpu", "metax", "iluvatar"))
def test_unsupported_backend_is_rejected_before_any_download(monkeypatch, tmp_path, downloads, backend):
    monkeypatch.setattr(setup_helper.configs, "flagtree_backend", backend)
    _enabled(monkeypatch)

    with pytest.raises(RuntimeError, match="only supported when FLAGTREE_BACKEND is nvidia or hcu"):
        _create(tmp_path, downloads)


@pytest.mark.parametrize("backend", ("nvidia", "hcu"))
def test_supported_backends_are_accepted(monkeypatch, tmp_path, downloads, checkout, backend):
    monkeypatch.setattr(setup_helper.configs, "flagtree_backend", backend)
    _enabled(monkeypatch)
    monkeypatch.setenv("TRIDENT_SOURCE_DIR", str(checkout))

    assert _create(tmp_path, downloads).enabled
    assert downloads == []


def _build_tree(tmp_path):
    """A build_lib holding the package sources as build_py leaves them."""
    package = tmp_path / "build_lib" / "flagtree" / "trident"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("")
    return package.parent.parent, package


def test_rebuild_clears_what_the_previous_build_left_in_the_build_tree(monkeypatch, tmp_path, downloads,
                                                                       checkout):
    """An enabled build starts from an empty package directory.

    Sources are copied file by file. Without clearing the directory, a file
    of the previous build stays when the source no longer has it, for example
    after a file was removed or renamed in Trident, or when another checkout
    is built. It would then be shipped as part of a Trident it does not
    belong to.
    """
    _enabled(monkeypatch)
    monkeypatch.setenv("TRIDENT_SOURCE_DIR", str(checkout))
    setup = _create(tmp_path, downloads)
    build_lib, package = _build_tree(tmp_path)
    (package.parent / "__init__.py").write_text("")  # the host's own package
    (package / "utils").mkdir()
    (package / "utils" / "removed_in_the_meantime.py").write_text("")  # source file of the previous build
    for name in ARTIFACT_DIRS:
        (package / name).mkdir()
        (package / name / "stale.so").write_text("stale")

    setup.prepare_build_tree(str(build_lib))

    assert not package.exists()
    assert (package.parent / "__init__.py").is_file()  # the host's own package is not touched


def test_finalize_build_tree_copies_results_and_skips_build_leftovers(monkeypatch, tmp_path, downloads, checkout):
    _enabled(monkeypatch)
    monkeypatch.setenv("TRIDENT_SOURCE_DIR", str(checkout))
    setup = _create(tmp_path, downloads)
    build_lib, package = _build_tree(tmp_path)
    install = tmp_path / "cmake-build" / "third_party" / "Trident" / "install"
    _record_install_dir(setup, tmp_path, install)
    for relative in ("core/_mlir_libs", "core/__pycache__", "ffi", "lib/objects-Release/obj.X"):
        (install / relative).mkdir(parents=True)
    files = {
        "core/ir.py": "",
        "core/__pycache__/ir.cpython-312.pyc": "",
        "core/_mlir_libs/libTridentCoreMLIRAggregateCAPI.so": "",
        "core/_mlir_libs/libStale.a": "",
        "ffi/__init__.py": "",
        "lib/libTridentFFI.so": "",
        "lib/objects-Release/obj.X/a.o": "",
    }
    for relative, content in files.items():
        (install / relative).write_text(content)

    setup.finalize_build_tree(str(build_lib))

    packaged = sorted(str(path.relative_to(package)) for path in package.rglob("*") if path.is_file())
    assert packaged == [
        "__init__.py",
        "core/_mlir_libs/libTridentCoreMLIRAggregateCAPI.so",
        "core/ir.py",
        "ffi/__init__.py",
        "lib/libTridentFFI.so",
    ]
    assert downloads == []


def test_finalize_build_tree_reports_missing_build_results(monkeypatch, tmp_path, downloads, checkout):
    _enabled(monkeypatch)
    monkeypatch.setenv("TRIDENT_SOURCE_DIR", str(checkout))
    setup = _create(tmp_path, downloads)
    build_lib, _package = _build_tree(tmp_path)

    with pytest.raises(RuntimeError, match="did not run its Trident step"):
        setup.finalize_build_tree(str(build_lib))
    assert downloads == []


def test_disabled_setup_removes_artifacts_of_an_earlier_enabled_build(tmp_path):
    build_lib, package = _build_tree(tmp_path)
    (package / "lib").mkdir()
    (package / "lib" / "libTridentFFI.so").write_text("")

    setup_helper.TridentSetup(tmp_path).finalize_build_tree(str(build_lib))

    # A disabled build ships no Trident at all, so nothing of it stays behind.
    assert not package.exists()


def test_source_link_targets_the_checkout_that_is_built(monkeypatch, tmp_path, downloads, checkout):
    """The host tree must import the sources of the checkout that is built.

    The committed link targets the default location below third_party. A build
    of another checkout (TRIDENT_SOURCE_DIR) needs the link to follow it, or
    the package would contain the sources of a different checkout than the
    one whose native part was built.
    """
    project = tmp_path / "FlagTree"
    link = project / HOST_PACKAGE
    link.parent.mkdir(parents=True)
    os.symlink("../../third_party/Trident/python/trident", link)  # the committed link
    assert not link.exists()  # the default checkout is not there in this test

    _enabled(monkeypatch)
    monkeypatch.setenv("TRIDENT_SOURCE_DIR", str(checkout))
    setup = _create(project, downloads)
    setup.prepare_build_tree(str(tmp_path / "build_lib"))

    assert link.is_symlink()
    assert link.resolve() == (checkout / "python" / "trident").resolve()


def test_link_to_the_default_checkout_is_left_untouched(monkeypatch, tmp_path, downloads, checkout):
    """Building the default checkout must not rewrite the committed link."""
    project = tmp_path / "FlagTree"
    (project / "third_party").mkdir(parents=True)
    # The default checkout is this test's checkout, placed where the host looks for it.
    os.rename(checkout, project / "third_party" / "Trident")
    checkout = project / "third_party" / "Trident"
    link = project / HOST_PACKAGE
    link.parent.mkdir(parents=True)
    os.symlink(os.path.relpath(checkout / "python" / "trident", link.parent), link)

    _enabled(monkeypatch)
    setup = _create(project, downloads)
    before = os.readlink(link)
    setup.prepare_build_tree(str(tmp_path / "build_lib"))

    assert os.readlink(link) == before


def test_trident_is_registered_as_a_third_party_module():
    module = setup_helper.utils.flagtree_submodules["Trident"]

    assert module.name == "Trident"
    assert module.url == "https://github.com/flagos-ai/Trident.git"
    assert Path(module.dst_path) == Path(setup_helper.configs.flagtree_submodule_dir) / "Trident"


def test_package_lookup_does_not_follow_links_to_build_results(tmp_path, monkeypatch):
    """While an editable build is active, the source package contains links to
    the build results. The generic package lookup follows links and would
    report the generated modules below them as packages; Trident's packages
    are therefore enumerated separately."""
    from setuptools import find_packages

    checkout = tmp_path / "Trident"
    package = checkout / "python" / "trident"
    (package / "utils").mkdir(parents=True)
    for directory in (package, package / "utils"):
        (directory / "__init__.py").write_text("")
    install = tmp_path / "install"
    for name in ARTIFACT_DIRS:
        (install / name / "dialects").mkdir(parents=True)
        (install / name / "__init__.py").write_text("")
        (install / name / "dialects" / "__init__.py").write_text("")
        (package / name).symlink_to(install / name)

    found = find_packages(where=str(checkout / "python"), include=["trident", "trident.*"])
    assert "trident.core" in found  # the lookup follows the link

    trident_only = find_packages(
        where=str(checkout / "python"), include=["trident", "trident.*"],
        exclude=["trident.core", "trident.core.*", "trident.ffi", "trident.ffi.*", "trident.lib", "trident.lib.*"])
    assert trident_only == ["trident", "trident.utils"]


def test_install_location_comes_from_the_build_not_from_a_derived_path(monkeypatch, tmp_path, downloads, checkout):
    """The packaging step must use the directory the CMake build installed to.

    It is recorded by the build; the packaging step does not derive it, so a
    change of the location in the CMake files needs no change here.
    """
    _enabled(monkeypatch)
    monkeypatch.setenv("TRIDENT_SOURCE_DIR", str(checkout))
    setup = _create(tmp_path, downloads)
    build_lib, package = _build_tree(tmp_path)
    # A location nothing in the packaging step could guess.
    install = tmp_path / "somewhere-else" / "results"
    for name in ARTIFACT_DIRS:
        (install / name).mkdir(parents=True)
        (install / name / "f.so").write_text("")
    _record_install_dir(setup, tmp_path, install)

    setup.finalize_build_tree(str(build_lib))

    assert (package / "lib" / "f.so").is_file()


def test_finalize_reports_incomplete_build_results(monkeypatch, tmp_path, downloads, checkout):
    _enabled(monkeypatch)
    monkeypatch.setenv("TRIDENT_SOURCE_DIR", str(checkout))
    setup = _create(tmp_path, downloads)
    build_lib, _package = _build_tree(tmp_path)
    install = tmp_path / "cmake-build" / "third_party" / "Trident" / "install"
    (install / "core").mkdir(parents=True)  # ffi and lib are missing
    _record_install_dir(setup, tmp_path, install)

    with pytest.raises(RuntimeError, match="Trident build results are incomplete: ffi, lib"):
        setup.finalize_build_tree(str(build_lib))


def test_broken_build_policy_in_the_checkout_is_reported_as_such(monkeypatch, tmp_path, downloads, checkout):
    _enabled(monkeypatch)
    monkeypatch.setenv("TRIDENT_SOURCE_DIR", str(checkout))
    (checkout / "python" / "trident_build.py").write_text("this is not valid python (")

    with pytest.raises(RuntimeError, match="Failed to load the Trident build policy") as error:
        _create(tmp_path, downloads)

    # The original error stays available for diagnosis.
    assert isinstance(error.value.__cause__, SyntaxError)


def test_build_policy_disagreeing_on_the_layout_is_reported(monkeypatch, tmp_path, downloads, checkout):
    _enabled(monkeypatch)
    monkeypatch.setenv("TRIDENT_SOURCE_DIR", str(checkout))
    script = checkout / "python" / "trident_build.py"
    script.write_text(script.read_text().replace(
        'BUILD_ARTIFACT_DIRS = ("core", "ffi", "lib")', 'BUILD_ARTIFACT_DIRS = ("core", "ffi", "lib", "bin")'))

    with pytest.raises(RuntimeError, match="names the build results"):
        _create(tmp_path, downloads)


def test_build_results_linked_by_an_editable_build_are_not_source_packages(monkeypatch, tmp_path, downloads,
                                                                          checkout):
    """An editable build links the build results into the source package.

    The next build enumerates the packages before it removes those links, so
    the links are present when the package list is computed. The results are
    not source packages: listed as such, the build fails when it looks for
    their directories after removing the links.
    """
    package = checkout / "python" / "trident"
    for name in ARTIFACT_DIRS:
        (tmp_path / "results" / name / "dialects").mkdir(parents=True)
        (package / name).symlink_to(tmp_path / "results" / name)
    _enabled(monkeypatch)
    monkeypatch.setenv("TRIDENT_SOURCE_DIR", str(checkout))

    setup = _create(tmp_path, downloads)

    assert setup.packages() == ("flagtree.trident", "flagtree.trident.utils")
    assert not any(name.startswith(("flagtree.trident.core", "flagtree.trident.ffi", "flagtree.trident.lib"))
                   for name, _dir in setup.package_dirs())


def test_disabled_build_does_not_ship_the_trident_sources(tmp_path):
    """With Trident disabled the sources must not get into the package.

    They sit below ``flagtree`` as a link, and package data is collected for
    the ``flagtree`` package regardless of which packages are listed.
    """
    excluded = setup_helper.TridentSetup(tmp_path).excluded_package_data()

    assert "trident/*" in excluded["flagtree"]


def test_enabled_build_leaves_the_build_results_to_the_packaging_step(monkeypatch, tmp_path, downloads, checkout):
    _enabled(monkeypatch)
    monkeypatch.setenv("TRIDENT_SOURCE_DIR", str(checkout))
    excluded = _create(tmp_path, downloads).excluded_package_data()

    # Only the build results are excluded; the sources are not.
    assert excluded["flagtree"] == [f"trident/{name}/*" for name in ARTIFACT_DIRS]


def test_disabled_build_clears_what_an_enabled_build_left_in_the_build_tree(tmp_path):
    """The wheel is assembled from the whole package directory of the build tree.

    So a disabled build must also remove the sources an earlier enabled build
    copied there, not only the native results; otherwise they are shipped for
    a Trident whose native part was not built.
    """
    build_lib = tmp_path / "build_lib"
    triton = build_lib / "triton" / "__init__.py"
    triton.parent.mkdir(parents=True)
    triton.write_text("")
    package = build_lib / "flagtree" / "trident"
    (package / "utils").mkdir(parents=True)
    (package / "__init__.py").write_text("")  # left by the earlier enabled build
    (package / "utils" / "__init__.py").write_text("")
    (package / "lib").mkdir()
    (package / "lib" / "libTridentFFI.so").write_text("")

    setup_helper.TridentSetup(tmp_path).prepare_build_tree(str(build_lib))

    assert not package.exists()
    assert triton.is_file()  # the rest of the build tree is not touched
