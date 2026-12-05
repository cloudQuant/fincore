"""Wheel contents contract tests.

Builds the wheel from the checkout and asserts the artifact layout:

- runtime assets ship (the report model module and ``py.typed``);
- no stray assets: tests/examples/docs never ship, and the only ``.js`` is
  the report asset; no example CSV/XLSX anywhere;
- METADATA carries the single-source version, the full extras set, the Beta
  classifier, and no ``Requires-Dist: fincore[...]`` self-dependency.
"""

from __future__ import annotations

import email
import os
import shutil
import subprocess
import sys
import tarfile
import tomllib
import zipfile
from pathlib import Path

import pytest
from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

REPO_ROOT = Path(os.environ.get("FINCORE_0042R2_SOURCE_ROOT", Path(__file__).resolve().parents[2])).resolve()
PYPROJECT = REPO_ROOT / "pyproject.toml"

FUNCTIONAL_EXTRAS = {
    "factor-analysis",
    "visualization",
    "interactive",
    "report-pdf",
    "report-xlsx",
    "bayesian",
    "data-yahoo",
    "data-alphavantage",
    "data-pandas-datareader",
    "data-cn",
}
ALIAS_EXTRAS: set[str] = set()
PROHIBITED_EXTERNAL_REQUIREMENTS = {"alphalens", "empyrical"}
CONTRIBUTOR_REQUIREMENTS = {"requirements.txt", "requirements-test.txt"}
_BUILD_SOURCE_IGNORES = (
    ".git",
    "build",
    "dist",
    "__pycache__",
    ".pytest_cache",
    ".pytest_tmp",
    ".mypy_cache",
    ".ruff_cache",
    ".hypothesis",
    ".codegraph",
    ".coverage*",
)


def _pyproject() -> dict:
    with PYPROJECT.open("rb") as fh:
        return tomllib.load(fh)


def _pyproject_version() -> str:
    return str(_pyproject()["project"]["version"])


def _staged_build_source(out_dir: Path) -> Path:
    """Copy a source-only build context next to an artifact directory.

    Setuptools can otherwise reuse an ignored, stale ``build/lib`` directory
    from a developer checkout and silently package files no longer present in
    source.  A fresh staged source makes the artifact contract independent of
    local generated outputs while still exercising the actual checkout files.
    """

    source = out_dir.parent / f"{out_dir.name}-source"
    shutil.copytree(
        REPO_ROOT,
        source,
        ignore=shutil.ignore_patterns(*_BUILD_SOURCE_IGNORES),
        ignore_dangling_symlinks=True,
    )
    return source


def _build_wheel(out_dir: Path) -> Path:
    """Build a wheel from a source-only checkout copy."""

    source = _staged_build_source(out_dir)
    attempts: list[list[str]] = [
        [sys.executable, "-m", "build", "--wheel", "--no-isolation", "--outdir", str(out_dir), str(source)],
        [sys.executable, "-m", "build", "--wheel", "--outdir", str(out_dir), str(source)],
        [
            sys.executable,
            "-m",
            "pip",
            "wheel",
            "--no-deps",
            "--no-build-isolation",
            "--wheel-dir",
            str(out_dir),
            str(source),
        ],
    ]
    for cmd in attempts:
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=600, cwd=source)
        except FileNotFoundError as exc:  # interpreter missing (should not happen)
            raise AssertionError(f"cannot run {cmd[0]}: {exc}") from exc
        if proc.returncode == 0:
            break
        if "No module named build" in proc.stderr:
            continue  # `build` package not installed; try the pip fallback
        if "Cannot import 'setuptools.build_meta'" in proc.stderr or "BackendUnavailable" in proc.stderr:
            continue  # build backend absent without isolation; try isolated or fallback
        if "--no-isolation" in cmd:
            continue
        raise AssertionError(f"wheel build failed: {' '.join(cmd)}\n{proc.stdout}\n{proc.stderr}")
    else:
        pytest.skip("cannot build a wheel: `build` and `pip wheel` are both unavailable")
    wheels = sorted(out_dir.glob("fincore-*.whl"))
    assert wheels, "wheel build produced no artifact"
    return wheels[0]


def _build_sdist(out_dir: Path) -> Path:
    """Build the source distribution from the same source-only staging rule."""

    source = _staged_build_source(out_dir)
    attempts: list[list[str]] = [
        [sys.executable, "-m", "build", "--sdist", "--no-isolation", "--outdir", str(out_dir), str(source)],
        [sys.executable, "-m", "build", "--sdist", "--outdir", str(out_dir), str(source)],
    ]
    proc: subprocess.CompletedProcess[str] | None = None
    for cmd in attempts:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=600,
            cwd=source,
        )
        if proc.returncode == 0:
            break
        if "--no-isolation" in cmd:
            continue
    assert proc is not None
    if proc.returncode != 0:
        raise AssertionError(f"sdist build failed:\n{proc.stdout}\n{proc.stderr}")
    sdists = sorted(out_dir.glob("fincore-*.tar.gz"))
    assert sdists, "sdist build produced no artifact"
    return sdists[0]


@pytest.fixture(scope="session")
def wheel_path(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return _build_wheel(tmp_path_factory.mktemp("fincore-wheel"))


@pytest.fixture(scope="session")
def sdist_path(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return _build_sdist(tmp_path_factory.mktemp("fincore-sdist"))


def _names(wheel: Path) -> set[str]:
    with zipfile.ZipFile(wheel) as zf:
        return set(zf.namelist())


def _metadata(wheel: Path) -> email.message.Message:
    with zipfile.ZipFile(wheel) as zf:
        dist_info = next(n for n in zf.namelist() if n.endswith(".dist-info/METADATA"))
        return email.message_from_bytes(zf.read(dist_info))


def _sdist_names(sdist: Path) -> set[str]:
    with tarfile.open(sdist) as tf:
        return {Path(name).name for name in tf.getnames()}


def _sdist_metadata(sdist: Path) -> email.message.Message:
    with tarfile.open(sdist) as tf:
        pkg_info = next(name for name in tf.getnames() if name.endswith("/PKG-INFO"))
        return email.message_from_bytes(tf.extractfile(pkg_info).read())  # type: ignore[union-attr]


def _assert_metadata_requirement_is_integrated(raw: str) -> None:
    """Reject external compatibility distributions in built package metadata."""
    requirement = Requirement(raw)
    assert canonicalize_name(requirement.name) not in PROHIBITED_EXTERNAL_REQUIREMENTS, raw
    assert requirement.url is None, raw


def test_build_source_staging_excludes_generated_outputs(tmp_path: Path) -> None:
    """Ignored build products can never re-enter a wheel through setuptools."""

    source = _staged_build_source(tmp_path / "artifacts")

    assert not (source / "build").exists()
    assert not (source / "dist").exists()
    assert not (source / ".pytest_tmp").exists()


# ---------------------------------------------------------------------------
# Artifact layout
# ---------------------------------------------------------------------------


def test_runtime_assets_ship_in_wheel(wheel_path: Path) -> None:
    names = _names(wheel_path)
    assert "fincore/report/models.py" in names, "report model module missing from wheel"
    assert "fincore/report/portfolio/compute.py" in names, "portfolio report workflow missing from wheel"
    assert "fincore/report/renderers/html.py" in names, "HTML report renderer missing from wheel"
    assert "fincore/py.typed" in names, "py.typed marker missing from wheel"
    required_modules = {
        "fincore/factor_analysis/__init__.py",
        "fincore/factor_analysis/data.py",
        "fincore/factor_analysis/performance.py",
        "fincore/factor_analysis/portfolio.py",
        "fincore/attribution/performance.py",
        "fincore/runtime/catalog.py",
    }
    assert required_modules <= names, f"canonical runtime modules missing: {sorted(required_modules - names)}"
    assert not any(
        name.startswith(("fincore/alphalens/", "fincore/empyrical", "fincore/pyfolio", "fincore/tearsheets/"))
        for name in names
    )


def test_wheel_includes_mit_project_license_and_third_party_notices(wheel_path: Path) -> None:
    """The artifact separates Fincore's MIT license from third-party terms."""
    with zipfile.ZipFile(wheel_path) as zf:
        license_files = {
            name.rsplit(".dist-info/licenses/", 1)[1] for name in zf.namelist() if ".dist-info/licenses/" in name
        }
        assert license_files == {
            "LICENSE",
            "NOTICE",
            "THIRD_PARTY_NOTICES.md",
            "THIRD_PARTY_LICENSES/Apache-2.0.txt",
        }
        dist_info = next(name.rsplit("/", 1)[0] for name in zf.namelist() if name.endswith(".dist-info/METADATA"))
        license_text = zf.read(f"{dist_info}/licenses/LICENSE").decode("utf-8")
        notice_text = zf.read(f"{dist_info}/licenses/NOTICE").decode("utf-8")
        third_party_text = zf.read(f"{dist_info}/licenses/THIRD_PARTY_NOTICES.md").decode("utf-8")
        apache_text = zf.read(f"{dist_info}/licenses/THIRD_PARTY_LICENSES/Apache-2.0.txt").decode("utf-8")
    assert license_text.startswith("MIT License")
    assert "Apache-2.0" in notice_text
    assert "Copyright 2017-2024 The Apache Software Foundation" in notice_text
    assert "Microsoft Corporation" in notice_text
    assert "upstream_version" in third_party_text
    assert apache_text.startswith("                                 Apache License")
    metadata = _metadata(wheel_path)
    assert metadata["License-Expression"] == "MIT"
    assert set(metadata.get_all("License-File", [])) == license_files


def test_no_stray_assets_in_wheel(wheel_path: Path) -> None:
    names = _names(wheel_path)
    for banned_prefix in ("tests/", "examples/", "docs/", "benchmarks/", "site/"):
        assert not any(n.startswith(banned_prefix) for n in names), f"stray {banned_prefix!r} content in wheel"
    js_files = [n for n in names if n.endswith(".js")]
    assert js_files == ["fincore/report/assets/echarts.min.js"], f"unexpected .js assets: {js_files}"
    data_files = [n for n in names if n.endswith((".csv", ".xlsx", ".ipynb", ".png"))]
    assert not data_files, f"example/notebook data files must not ship in the wheel: {data_files}"
    forbidden_fragments = ("versioneer", "requirements-alphalens", "requirements-empyrical", "requirements-pyfolio")
    assert not [n for n in names if any(fragment in n.lower() for fragment in forbidden_fragments)], (
        "compatibility oracle or Versioneer files must not ship in the wheel"
    )
    assert not {Path(name).name for name in names} & CONTRIBUTOR_REQUIREMENTS, (
        "contributor requirements files must not ship in the wheel"
    )


def test_sdist_excludes_contributor_and_test_requirement_artifacts(sdist_path: Path) -> None:
    """The sdist is source-only and cannot carry contributor/test requirements."""
    assert not _sdist_names(sdist_path) & CONTRIBUTOR_REQUIREMENTS


def test_wheel_filename_embeds_single_source_version(wheel_path: Path) -> None:
    assert wheel_path.name.startswith(f"fincore-{_pyproject_version()}-"), (
        f"wheel filename {wheel_path.name} disagrees with pyproject version {_pyproject_version()}"
    )


# ---------------------------------------------------------------------------
# METADATA contract
# ---------------------------------------------------------------------------


def test_metadata_version_matches_pyproject(wheel_path: Path) -> None:
    assert _metadata(wheel_path)["Version"] == _pyproject_version()


def test_metadata_declares_full_extra_set(wheel_path: Path) -> None:
    provides = set(_metadata(wheel_path).get_all("Provides-Extra", []))
    expected = FUNCTIONAL_EXTRAS | ALIAS_EXTRAS | {"dev", "all"}
    assert provides == expected, f"Provides-Extra mismatch: {provides ^ expected}"


def test_metadata_has_no_self_dependency(wheel_path: Path) -> None:
    for req in _metadata(wheel_path).get_all("Requires-Dist", []):
        assert not req.strip().lower().startswith("fincore"), f"self-dependency in wheel metadata: {req!r}"


@pytest.mark.parametrize("artifact", ("wheel", "sdist"))
def test_distribution_metadata_has_no_external_compatibility_requirements_or_urls(
    artifact: str, wheel_path: Path, sdist_path: Path
) -> None:
    """Built METADATA/PKG-INFO cannot pull an external Alphalens/Empyrical."""
    metadata = _metadata(wheel_path) if artifact == "wheel" else _sdist_metadata(sdist_path)
    for raw in metadata.get_all("Requires-Dist", []):
        _assert_metadata_requirement_is_integrated(raw)


@pytest.mark.parametrize("raw", ("Empyrical>=1", "AlphaLens>=1"))
def test_wheel_metadata_guard_rejects_mixed_case_external_names(raw: str) -> None:
    """PEP 503 name variants cannot bypass the wheel metadata guard."""
    with pytest.raises(AssertionError, match=raw):
        _assert_metadata_requirement_is_integrated(raw)


def test_metadata_classifier_is_beta_not_production(wheel_path: Path) -> None:
    classifiers = _metadata(wheel_path).get_all("Classifier", [])
    assert "Development Status :: 4 - Beta" in classifiers
    assert "Development Status :: 5 - Production/Stable" not in classifiers
