"""Packaging guarantees: the installable package stays lean.

The whole point of keeping the stress harness and the adapted upstream
simulations in ``examples/`` is that ``pip install 3d-dots`` never ships them.
These tests pin that property down without building a wheel (which would make
the suite slow and require network access for build isolation).
"""

from __future__ import annotations

import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _pyproject() -> dict:
    with (ROOT / "pyproject.toml").open("rb") as handle:
        return tomllib.load(handle)


def test_wheel_packages_only_threeddots() -> None:
    data = _pyproject()
    find = data["tool"]["setuptools"]["packages"]["find"]
    assert find["where"] == ["src"]
    assert find["include"] == ["threeddots*"]
    # A single wildcard package pattern rooted at src/ cannot reach examples/.
    assert (ROOT / "src" / "threeddots" / "__init__.py").is_file()
    assert not (ROOT / "src" / "examples").exists()


def test_core_package_has_no_third_party_assets() -> None:
    package = ROOT / "src" / "threeddots"
    forbidden = {".html", ".js", ".png", ".glb", ".hdr", ".woff", ".ttf"}
    offenders = [
        path.relative_to(ROOT).as_posix()
        for path in package.rglob("*")
        if path.is_file() and path.suffix.lower() in forbidden
    ]
    assert not offenders, f"non-Python assets leaked into the wheel: {offenders}"


def test_core_package_size_budget() -> None:
    package = ROOT / "src" / "threeddots"
    # "A few dozen kilobytes of Python" is the documented promise; keep a
    # generous ceiling so a future feature does not silently bloat the wheel.
    total = sum(
        path.stat().st_size
        for path in package.rglob("*.py")
        if "__pycache__" not in path.parts
    )
    assert total < 400_000, f"core package grew to {total / 1024:.0f} KiB"


def test_sdist_manifest_ships_upstream_licenses() -> None:
    manifest = (ROOT / "MANIFEST.in").read_text(encoding="utf-8")
    assert "examples/upstream/licenses" in manifest
    assert "recursive-include examples *.py" in manifest
    assert "prune examples/upstream/output" in manifest
    licenses = sorted((ROOT / "examples" / "upstream" / "licenses").glob("*.txt"))
    assert len(licenses) >= 5, [path.name for path in licenses]
    for path in licenses:
        text = path.read_text(encoding="utf-8", errors="replace")
        assert "Permission is hereby granted" in text, path.name
