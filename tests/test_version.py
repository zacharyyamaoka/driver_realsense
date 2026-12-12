"""The package knows which version and commit it is (src/driver_realsense/_version.py, package_template's copy of
package_standard/version.py), and the version it reports is the one pyproject.toml and CHANGELOG.md say."""

import tomllib
from pathlib import Path

from driver_realsense._version import checkout_info, version_info

PROJECT = Path(__file__).resolve().parents[1]


def test_the_installed_version_is_pyprojects():
    pyproject = tomllib.loads((PROJECT / "pyproject.toml").read_text(encoding="utf-8"))
    assert version_info().version == pyproject["project"]["version"]


def test_one_line_names_the_version_and_the_commit():
    info = checkout_info(PROJECT)
    assert str(info).startswith(f"{info.name} {info.version} ("), str(info)
    assert info.local.startswith(info.version)
