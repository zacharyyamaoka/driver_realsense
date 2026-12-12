#!/usr/bin/env python3
"""Release this package: pending change fragments in, a version bump + CHANGELOG section + git tag out.

    python3 tools/release.py --dry-run    # the plan: next version, fragments, API check, the CHANGELOG section
    python3 tools/release.py              # do it: bump pyproject, towncrier build, commit "Release X.Y.Z", tag vX.Y.Z
    python3 tools/release.py --push       # ... and push main + the tag
    python3 tools/release.py --trailer "Co-Authored-By: Name <email>"   # a trailer on the release commit

The convention (versioning/1, Zach 2026-12-12): docs/explanation/versioning.md. Stdlib only; towncrier writes the
CHANGELOG, griffe checks the Python API, git does the rest (all run as subprocesses).
Template machinery (package_template): fix it in the template, then `copier update`.
"""

from __future__ import annotations

import argparse
import re
import shutil
import subprocess
import sys
import tomllib
from pathlib import Path

# WHY absolute(), not resolve(): package_template links its own tools/ to these files; the repo is where the link is.
ROOT = Path(__file__).absolute().parent.parent

# fragment type -> (bump at >= 1.0, bump while 0.x). The highest pending type sets the release's bump.
# WHY 0.x shifts every bump down one (SemVer 2.0 §4): under 0.x the minor is the compatibility line, so a breaking
# change bumps the minor and anything else the patch; dependents pin `>=0.2,<0.3`.
TYPES = {
    "breaking": ("major", "minor"),
    "added": ("minor", "patch"),
    "changed": ("minor", "patch"),
    "deprecated": ("minor", "patch"),
    "fixed": ("patch", "patch"),
    "trivial": (None, None),  # kept out of the CHANGELOG, never bumps
}
ORDER = {None: 0, "patch": 1, "minor": 2, "major": 3}
FRAGMENT = re.compile(r"^(?P<slug>.+)\.(?P<type>[a-z]+)(?:\.\d+)?\.md$")
SEMVER = re.compile(r"^(\d+)\.(\d+)\.(\d+)$")


class Refused(Exception):
    """A release that must not happen; the message says why and what to do."""


def git(*args: str, check: bool = True) -> subprocess.CompletedProcess:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=check)


def pyproject_path() -> Path:
    """The package's pyproject.toml: at the root (one language) or in python/ (language lanes)."""
    for candidate in (ROOT / "pyproject.toml", ROOT / "python" / "pyproject.toml"):
        if candidate.is_file():
            return candidate
    raise Refused("no pyproject.toml at the root or in python/")


def current_version(pyproject: Path) -> str:
    project = tomllib.loads(pyproject.read_text(encoding="utf-8")).get("project", {})
    version = project.get("version")
    # WHY static only (versioning/1 §1): the version in pyproject is the one truth a dependent pins; dynamic hides it.
    if not isinstance(version, str) or not SEMVER.match(version):
        raise Refused(f"{pyproject.relative_to(ROOT)}: [project].version must be a static MAJOR.MINOR.PATCH, "
                      f"got {version!r}")
    return version


def set_version(pyproject: Path, version: str) -> None:
    """Rewrite only the `version = "…"` line of the [project] table, so comments and layout are kept."""
    text = pyproject.read_text(encoding="utf-8")
    table = re.search(r"(?ms)^\[project\][ \t]*\n(.*?)(?=^\[|\Z)", text)
    if table is None:
        raise Refused("pyproject.toml has no [project] table")
    body, count = re.subn(r'(?m)^(version\s*=\s*)"[^"]*"', rf'\g<1>"{version}"', table.group(1), count=1)
    if count != 1:
        raise Refused("pyproject.toml [project] has no `version = \"…\"` line")
    pyproject.write_text(text[: table.start(1)] + body + text[table.end(1):], encoding="utf-8")


def fragments() -> list[tuple[Path, str]]:
    """Pending fragments as (path, type). An unknown type is refused, not silently dropped from the CHANGELOG."""
    found, unknown = [], []
    for path in sorted((ROOT / "changes").glob("*.md")):
        if path.name.lower() == "readme.md":
            continue
        match = FRAGMENT.match(path.name)
        if match and match["type"] in TYPES:
            found.append((path, match["type"]))
        else:
            unknown.append(path.name)
    if unknown:
        raise Refused(f"fragment names must be <slug>.<type>.md with type one of {', '.join(TYPES)}: "
                      f"{', '.join(unknown)}")
    return found


def next_version(version: str, types: set[str]) -> tuple[str | None, str | None, str | None]:
    """(new version, bump, the type that set it); (None, None, None) when nothing bumps (only trivial)."""
    major, minor, patch = map(int, SEMVER.match(version).groups())
    column = 0 if major >= 1 else 1
    highest = max(sorted(types), key=lambda kind: ORDER[TYPES[kind][column]], default=None)
    bump = TYPES[highest][column] if highest else None
    if bump == "major":
        return f"{major + 1}.0.0", bump, highest
    if bump == "minor":
        return f"{major}.{minor + 1}.0", bump, highest
    if bump == "patch":
        return f"{major}.{minor}.{patch + 1}", bump, highest
    return None, None, None


def tag_exists(tag: str) -> bool:
    return git("rev-parse", "-q", "--verify", f"refs/tags/{tag}", check=False).returncode == 0


def tool(name: str, module: str) -> list[str] | None:
    """How to run a dev tool's command line: on PATH, as `python -m`, or through uvx; None when none of them runs.

    WHY each candidate is run (`--version`), not just found: mkdocstrings installs `griffelib`, which ships the
    `griffe` module without its command line, so `import griffe` works while `python -m griffe` crashes
    (robot_components' first release, 2026-12-12, was refused for a "break" that was that crash).
    """
    candidates = []
    if shutil.which(name):
        candidates.append([name])
    candidates.append([sys.executable, "-m", module])
    if shutil.which("uvx"):
        candidates.append(["uvx", name])
    for command in candidates:
        try:
            probe = subprocess.run([*command, "--version"], cwd=ROOT, capture_output=True, text=True, timeout=120)
        except (OSError, subprocess.SubprocessError):
            continue
        if probe.returncode == 0:
            return command
    return None


def import_names(pyproject: Path) -> tuple[Path, list[str]]:
    src = pyproject.parent / "src"
    names = sorted(p.parent.name for p in src.glob("*/__init__.py")) if src.is_dir() else []
    return src, names


BREAKING_LINE = re.compile(r"^\s*(?:[-*]\s*)?breaking\b", re.I | re.M)
# One griffe breakage: `src/pkg/mod.py:42: Thing.attr: Attribute value was changed` (path:line: object: what changed).
GRIFFE_BREAK = re.compile(r"^\S+:\d+: \S.*: \S.*$", re.M)


def api_breaks(version: str, pyproject: Path) -> list[str]:
    """Public API breaks since tag v<version>: griffe for Python, plus tools/contract.py where the repo has one.

    WHY (versioning/1 §5.2): a removed or renamed public name is `breaking` whether or not someone wrote the
    fragment; a release that would ship one under a smaller bump is refused, naming what broke.
    """
    tag = f"v{version}"
    if not tag_exists(tag):
        print(f"  API check  skipped: no tag {tag} to compare against (first release)")
        return []
    breaks: list[str] = []
    griffe = tool("griffe", "griffe")
    src, names = import_names(pyproject)
    if griffe is None:
        print("  API check  skipped: griffe CLI unavailable (install griffe: uv sync --group dev)")
    for name in names if griffe else []:
        search = src.relative_to(ROOT).as_posix()
        result = subprocess.run([*griffe, "check", name, "-a", tag, "-s", search], cwd=ROOT,
                                capture_output=True, text=True)
        output = (result.stdout + result.stderr).strip()
        found = GRIFFE_BREAK.findall(output) if result.returncode != 0 else []
        # WHY only griffe's own breakage lines refuse: a crash or a usage error is not evidence the API broke, and
        # refusing on it blocks every release; it is reported, the release goes on without the Python check.
        if result.returncode != 0 and not found:
            first = next((line for line in reversed(output.splitlines()) if line.strip()), "no output")
            print(f"  API check  skipped: griffe {name} could not run ({first.strip()[:160]})")
            continue
        breaks += [f"griffe: {line}" for line in found]
        print(f"  API check  griffe {name} vs {tag}: {'BREAKS' if found else 'no breaking change'}")
    contract = ROOT / "tools" / "contract.py"
    if contract.is_file():
        # WHY treat its output like griffe's: robot_components' ports and config fields are an API that griffe
        # cannot see (versioning/1 §10). Non-zero exit or a line starting "breaking" = a break.
        result = subprocess.run([sys.executable, str(contract), "diff", "--against", tag], cwd=ROOT,
                                capture_output=True, text=True)
        output = (result.stdout + result.stderr).strip()
        broke = result.returncode != 0 or bool(BREAKING_LINE.search(result.stdout))
        if broke:
            breaks += [f"contract: {line}" for line in output.splitlines() if line.strip()] or ["contract: diff failed"]
        print(f"  API check  tools/contract.py diff vs {tag}: {'BREAKS' if broke else 'no breaking change'}")
    return breaks


def towncrier(version: str, pyproject: Path, *extra: str) -> subprocess.CompletedProcess:
    command = tool("towncrier", "towncrier")
    if command is None:
        raise Refused("towncrier is not installed: `uv sync --group dev`, or put uv on PATH")
    # WHY --config and --dir both: with language lanes the config is python/pyproject.toml while changes/ and
    # CHANGELOG.md stay at the repo root.
    return subprocess.run([*command, "build", "--version", version, "--config", str(pyproject), "--dir", str(ROOT),
                           *extra], cwd=ROOT, capture_output=True, text=True)


def refresh_lock(pyproject: Path) -> Path | None:
    """uv.lock records the package's own version; refresh it so `uv sync --locked` still passes after the bump."""
    lock = pyproject.parent / "uv.lock"
    if not lock.is_file() or not shutil.which("uv"):
        return None
    for offline in (["--offline"], []):
        if subprocess.run(["uv", "lock", *offline, "--project", str(pyproject.parent)], cwd=ROOT,
                          capture_output=True).returncode == 0:
            return lock
    print("  warning    `uv lock` failed; uv.lock still records the old version", file=sys.stderr)
    return None


def release(dry_run: bool, push: bool, trailers: list[str] | None = None) -> int:
    if git("rev-parse", "--git-dir", check=False).returncode != 0:
        raise Refused(f"{ROOT} is not a git repository")
    pyproject = pyproject_path()
    version = current_version(pyproject)
    pending = fragments()
    if not pending:
        print(f"Nothing to release: no fragments in changes/ (version stays {version}).")
        return 0
    types = {kind for _, kind in pending}
    new, bump, highest = next_version(version, types)
    if new is None:
        print(f"Nothing to release: only trivial fragments ({len(pending)}); version stays {version}.")
        return 0
    tag = f"v{new}"
    if tag_exists(tag):
        raise Refused(f"tag {tag} already exists")

    print(f"Release plan{' (dry run: nothing is written)' if dry_run else ''}")
    rule = ", 0.x: one step down" if version.startswith("0.") else ""
    print(f"  version    {version} -> {new}  ({bump} bump: highest change is `{highest}`{rule})")
    for path, kind in pending:
        print(f"  fragment   {kind:<10} {path.relative_to(ROOT).as_posix()}")
    breaks = api_breaks(version, pyproject)
    if breaks and "breaking" not in types:
        listing = "\n".join(f"    {line}" for line in breaks)
        raise Refused(f"the public API broke since v{version} but no `breaking` fragment says so:\n{listing}\n"
                      "Add changes/<slug>.breaking.md (what broke + how to migrate), or restore the API.")
    print(f"  then       set {pyproject.relative_to(ROOT).as_posix()} version, towncrier build, "
          f"commit \"Release {new}\", tag {tag}, " + ("push main + tag" if push else "no push (--push to push)"))

    draft = towncrier(new, pyproject, "--draft")
    if draft.returncode != 0:
        raise Refused(f"towncrier --draft failed:\n{draft.stdout}{draft.stderr}")
    if dry_run:
        section = draft.stdout.split("What is seen below is what would be written.", 1)[-1].strip()
        print("\n--- CHANGELOG.md gets ---\n" + section)
        return 0

    changelog = ROOT / "CHANGELOG.md"
    dirty = git("status", "--porcelain", "--", str(pyproject), str(changelog)).stdout.strip()
    if dirty:
        raise Refused(f"commit or discard these first, the release commit would swallow them:\n{dirty}")
    if push and git("branch", "--show-current").stdout.strip() != "main":
        raise Refused("--push releases from main only (check out main, or release without --push)")

    set_version(pyproject, new)
    built = towncrier(new, pyproject, "--yes")
    if built.returncode != 0:
        git("checkout", "--", str(pyproject), check=False)
        raise Refused(f"towncrier build failed (pyproject restored):\n{built.stdout}{built.stderr}")
    paths = [str(pyproject), str(changelog), str(ROOT / "changes")]
    lock = refresh_lock(pyproject)
    if lock is not None and git("ls-files", "--error-unmatch", str(lock), check=False).returncode == 0:
        paths.append(str(lock))
    git("add", "--", *paths)
    # WHY commit by pathspec: other work may be staged in a shared checkout; the release commit is only these files.
    message = f"Release {new}" + ("\n\n" + "\n".join(trailers) if trailers else "")
    git("commit", "-q", "-m", message, "--", *paths)
    git("tag", "-a", tag, "-m", f"Release {new}")
    sha = git("rev-parse", "--short", "HEAD").stdout.strip()
    print(f"Released {new}: commit {sha}, tag {tag}.")
    if push:
        # WHY opt-in (versioning/1 §5.4): a v* tag triggers publish.yml (PyPI) where a repo has one, and putting a
        # release out is Zach's call. --atomic: main and the tag land together or not at all.
        pushed = git("push", "--atomic", "origin", "main", tag, check=False)
        if pushed.returncode != 0:
            raise Refused(f"push failed (the release commit and tag are local):\n{pushed.stderr}")
        print(f"Pushed main and {tag}.")
    else:
        print(f"Not pushed. To publish: git push --atomic origin main {tag}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--dry-run", action="store_true", help="print the plan and the CHANGELOG section; write nothing")
    parser.add_argument("--push", action="store_true", help="also push main and the new tag to origin")
    # WHY: agents releasing for Zach sign the commit (Co-Authored-By) like every other commit they make.
    parser.add_argument("--trailer", action="append", default=[], metavar="LINE",
                        help='append a trailer line to the "Release X.Y.Z" commit (repeatable), '
                             'e.g. "Co-Authored-By: Name <email>"')
    args = parser.parse_args(argv)
    try:
        return release(args.dry_run, args.push, args.trailer)
    except Refused as refused:
        print(f"Refused: {refused}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
