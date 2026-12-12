"""Version + commit of a package: what is running, or what is checked out. Standard library only.

    from <module>._version import version_info
    info = version_info()        # this package, as installed
    str(info)                    # "robot-components 1.0.0 (6b36844, clean)"
    info.label                   # "1.0.0 (6b36844)"; "1.0.0 (6b36844, dirty)" with uncommitted edits
    info.local                   # "1.0.0+g6b36844" (PEP 440: the version + a local label; "+g6b36844.dirty")

    version_info("robot-components")      # another installed distribution (or its import name)
    checkout_info("/home/bam/robot_components")   # a source checkout: pyproject.toml + git

package_template copies this file verbatim into every package as src/<module>/_version.py (template machinery:
fix it here, in package_standard/version.py, never in a copy; package_template's tests hold the copy byte for byte).
`package-standard version [PATH | DISTRIBUTION]` prints the same line from the command line.

Where the commit comes from, most exact first:
1. installed from git (`name @ git+https://…@<rev>`): PEP 610's direct_url.json `vcs_info.commit_id`, clean by definition;
2. an editable or local-directory install, or a checkout: `git rev-parse --short HEAD` in its directory, dirty when a
   tracked file under the project's directory has uncommitted edits;
3. otherwise (a wheel from an index): unknown, and the label says so.

WHY one version + commit everywhere (Zach, 2026-12-12: "upgrading our packages to support versioning as first class
thing ... version + commit generally"): the version says which contract (SemVer), the commit says exactly which code.
"""
from __future__ import annotations

import json
import subprocess
import tomllib
from dataclasses import dataclass
from importlib import metadata
from pathlib import Path
from urllib.parse import unquote, urlparse

__all__ = ["VersionInfo", "checkout_info", "version_info"]


@dataclass(frozen=True)
class VersionInfo:
    """A package's version (pyproject's `[project].version`, SemVer) and the commit it was built from."""

    name: str
    version: str
    commit: str = ""             # short sha; "" = not known (a wheel from an index)
    dirty: bool = False          # uncommitted edits to tracked files (only a checkout or an editable install has them)
    source: str = ""             # "git" (installed from git), "editable", "directory", "checkout", "index"

    @property
    def label(self) -> str:
        """`1.0.0 (6b36844)`, `1.0.0 (6b36844, dirty)`, or `1.0.0` when the commit is unknown."""
        if not self.commit:
            return self.version
        return f"{self.version} ({self.commit}{', dirty' if self.dirty else ''})"

    @property
    def local(self) -> str:
        """One PEP 440 string: `1.0.0+g6b36844`, `1.0.0+g6b36844.dirty`, `1.0.0` (the `g` marks a git sha, as
        setuptools-scm and `git describe` write it; local labels are letters and digits joined by dots)."""
        if not self.commit:
            return self.version
        joiner = "." if "+" in self.version else "+"
        return f"{self.version}{joiner}g{self.commit}{'.dirty' if self.dirty else ''}"

    def __str__(self) -> str:
        if not self.commit:
            return f"{self.name} {self.version} (commit unknown)"
        return f"{self.name} {self.version} ({self.commit}, {'dirty' if self.dirty else 'clean'})"


def _git(directory: Path, *args: str) -> str | None:
    try:
        result = subprocess.run(["git", "-C", str(directory), *args], capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.SubprocessError):
        return None
    return result.stdout.strip() if result.returncode == 0 else None


def _git_state(directory: Path) -> tuple[str, bool]:
    """(short HEAD sha, dirty) of the git checkout holding `directory`; ("", False) outside one."""
    commit = _git(directory, "rev-parse", "--short", "HEAD") or ""
    if not commit:
        return "", False
    # `-- .` keeps it to this project: a lanes package's python/ is clean even while js/ has edits.
    status = _git(directory, "status", "--porcelain", "--untracked-files=no", "--", ".")
    return commit, bool(status)


def _pyproject(path: Path) -> Path | None:
    for candidate in (path / "pyproject.toml", path / "python" / "pyproject.toml"):
        if candidate.is_file():
            return candidate
    return None


def checkout_info(path: str | Path = ".") -> VersionInfo:
    """A source checkout's version (its pyproject.toml, or python/pyproject.toml in a lanes package) and git commit."""
    root = Path(path).expanduser().resolve()
    pyproject = _pyproject(root)
    if pyproject is None:
        raise FileNotFoundError(f"no pyproject.toml in {root} (or its python/)")
    project = tomllib.loads(pyproject.read_text(encoding="utf-8")).get("project", {})
    version = str(project.get("version") or "dynamic")
    commit, dirty = _git_state(pyproject.parent)
    return VersionInfo(str(project.get("name") or root.name), version, commit, dirty, "checkout")


def _distribution_name(name: str) -> str:
    """A distribution name from a distribution or import name (`robot_components` -> `robot-components`)."""
    try:
        metadata.distribution(name)
        return name
    except metadata.PackageNotFoundError:
        pass
    found = metadata.packages_distributions().get(name.split(".")[0])
    return found[0] if found else name.replace("_", "-")


def version_info(name: str | None = None) -> VersionInfo:
    """The installed distribution `name` (or import name); None = the package this file sits in."""
    name = _distribution_name(name or (__package__ or __name__).split(".")[0])
    dist = metadata.distribution(name)
    version = dist.version
    shown = dist.metadata.get("Name") or name
    direct = dist.read_text("direct_url.json")
    if not direct:
        return VersionInfo(shown, version, source="index")
    try:
        record = json.loads(direct)
    except json.JSONDecodeError:
        return VersionInfo(shown, version, source="index")
    vcs = record.get("vcs_info") or {}
    if vcs.get("commit_id"):
        return VersionInfo(shown, version, str(vcs["commit_id"])[:7], False, "git")
    url = urlparse(record.get("url", ""))
    if url.scheme == "file":
        directory = Path(unquote(url.path))
        commit, dirty = _git_state(directory)
        editable = bool((record.get("dir_info") or {}).get("editable"))
        return VersionInfo(shown, version, commit, dirty, "editable" if editable else "directory")
    return VersionInfo(shown, version, source="index")


if __name__ == "__main__":   # python -m <module>._version [NAME]: this package's line
    import sys

    print(version_info(sys.argv[1] if len(sys.argv) > 1 else None))
