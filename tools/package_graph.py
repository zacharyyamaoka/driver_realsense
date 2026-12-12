#!/usr/bin/env python3
"""Write (or check) the README's generated "Built on", "Used by" and "Decisions" sections.

    python3 tools/package_graph.py --write --roots ~      # regenerate both from package.toml files under ~/*/
    python3 tools/package_graph.py --check                # CI: Built on matches package.toml, one_line is in README

Built on comes from this package's package.toml `[[built_on]]`. Used by is the reverse: every repo under --roots
whose package.toml lists this package's `name` in its built_on (with the `for` it gave), or whose pyproject.toml lists
this package's distribution name in `[project].dependencies`, `[project.optional-dependencies]` or
`[dependency-groups]`. Names compare PEP 503-normalized (case, `-` / `_` / `.`).
WHY generated, never hand-kept (Zach, 2026-12-10): a hand-written downstream list goes stale the day a new consumer
appears; each package declares only its own upstream edges and the graph is inverted here. Stdlib only.
WHY pyproject too (2026-12-11): robot_diagnostics said "no package uses this" while ~10 repos depended on it, because
most consumers declare the dependency only where pip reads it, never in a package.toml.
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
import tomllib
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
MARKER = re.compile(r"(<!-- package-graph:(?P<key>built-on|used-by|decisions)[^>]*-->\n)(?P<body>.*?)(<!-- /package-graph:(?P=key) -->)", re.S)


def load(path: Path) -> dict:
    return tomllib.loads(path.read_text(encoding="utf-8"))


def link(name: str, url: str | None) -> str:
    return f"[{name}]({url})" if url else name


def built_on_table(package: dict) -> str:
    rows = package.get("built_on", [])
    if not rows:
        return "_Nothing yet: add `[[built_on]]` entries to package.toml._\n"
    lines = ["| Part | Kind | Used for |", "|---|---|---|"]
    lines += [f"| {link(row['name'], row.get('url'))} | {row.get('kind', 'stock')} | {row.get('for', '')} |" for row in rows]
    return "\n".join(lines) + "\n"


def normalize(name: str) -> str:
    """PEP 503: `Robot_Diagnostics`, `robot-diagnostics` and `robot.diagnostics` are one distribution."""
    return re.sub(r"[-_.]+", "-", name).lower()


def requirement_name(requirement) -> str:
    """The distribution in a PEP 508 string (`robot-msgs[viz]>=0.34; python_version>'3.10'` -> `robot-msgs`)."""
    if not isinstance(requirement, str):
        return ""  # a dependency-groups `{include-group = ...}` table
    match = re.match(r"\s*([A-Za-z0-9][A-Za-z0-9._-]*)", requirement)
    return normalize(match.group(1)) if match else ""


def pyproject_of(folder: Path) -> Path | None:
    """A repo's Python project: at its root, or in python/ when it has language lanes."""
    for candidate in (folder / "pyproject.toml", folder / "python" / "pyproject.toml"):
        if candidate.is_file():
            return candidate
    return None


def distribution(folder: Path, package: dict | None = None) -> str:
    """This repo's distribution name: pyproject's [project].name, else package.toml's name, else the folder name."""
    pyproject = pyproject_of(folder)
    if pyproject:
        try:
            name = load(pyproject).get("project", {}).get("name")
        except (tomllib.TOMLDecodeError, OSError):
            name = None
        if name:
            return name
    return (package or {}).get("name") or folder.name


def dependency_use(pyproject: dict, wanted: str) -> str | None:
    """Where a pyproject depends on `wanted` (normalized): "dependency", "`x` extra" or "`x` group"; None if nowhere."""
    project = pyproject.get("project", {})
    if any(requirement_name(item) == wanted for item in project.get("dependencies", [])):
        return "dependency"
    for extra, items in sorted(project.get("optional-dependencies", {}).items()):
        if any(requirement_name(item) == wanted for item in items):
            return f"`{extra}` extra"
    for group, items in sorted(pyproject.get("dependency-groups", {}).items()):
        if any(requirement_name(item) == wanted for item in items):
            return f"`{group}` group"
    return None


def git_common_dir(folder: Path) -> Path | None:
    """The repo a checkout belongs to: a worktree or lane (`<repo>-<suffix>`) shares its main checkout's common dir."""
    try:
        out = subprocess.run(["git", "-C", str(folder), "rev-parse", "--path-format=absolute", "--git-common-dir"],
                             capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return Path(out.stdout.strip()).resolve() if out.returncode == 0 and out.stdout.strip() else None


def github_url(folder: Path) -> str | None:
    try:
        out = subprocess.run(["git", "-C", str(folder), "config", "--get", "remote.origin.url"],
                             capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.TimeoutExpired):
        return None
    url = out.stdout.strip()
    match = re.match(r"(?:git@github\.com:|https://github\.com/)(.+?)(?:\.git)?/?$", url)
    return f"https://github.com/{match.group(1)}" if match else None


def consumers(name: str, roots: list[Path], dist: str | None = None) -> list[tuple[dict, dict]]:
    """Every repo under `roots` that uses this package, once each, as (who, edge) with edge["for"] saying how."""
    wanted = {normalize(name), normalize(dist or name)}
    own_repo = git_common_dir(REPO)
    # A repo is a folder under a root with a package.toml or a pyproject.toml, at its top or in python/ (language lanes).
    folders = sorted({manifest.parents[depth] for root in roots
                      for pattern, depth in (("*/package.toml", 0), ("*/pyproject.toml", 0), ("*/python/pyproject.toml", 1))
                      for manifest in root.expanduser().glob(pattern)})
    found: dict[object, tuple[Path, dict, dict]] = {}
    for folder in folders:
        if folder.resolve() == REPO:
            continue
        other: dict = {}
        if (folder / "package.toml").is_file():
            try:
                other = load(folder / "package.toml")
            except (tomllib.TOMLDecodeError, OSError):
                other = {}
            if other.get("schema") != "package/1":
                other = {}
            if other.get("status") == "retired":
                continue  # a retired package is no longer a user
        edge = next((dict(item) for item in other.get("built_on", []) if normalize(item.get("name", "")) in wanted), None)
        pyproject = pyproject_of(folder)
        if edge is None and pyproject:
            try:
                where = dependency_use(load(pyproject), normalize(dist or name))
            except (tomllib.TOMLDecodeError, OSError):
                where = None
            if where is None and normalize(name) != normalize(dist or name):
                try:
                    where = dependency_use(load(pyproject), normalize(name))
                except (tomllib.TOMLDecodeError, OSError):
                    where = None
            edge = {"for": where} if where else None
        if edge is None:
            continue
        who = dict(other) if other else {"name": distribution(folder)}
        if normalize(who.get("name", "")) in wanted:
            continue  # a renamed copy of this very package
        # WHY one row per repo (2026-12-10, widened 2026-12-11): worktrees and lanes of a repo (`robot_diagnostics-dx`,
        # `<repo>-<suffix>`) are the same package, so scanning ~/* listed them again; checkouts sharing a git common
        # dir collapse to one, the main checkout (its .git a folder) preferred. This repo's own lanes are skipped.
        common = git_common_dir(folder)
        if common is not None and common == own_repo:
            continue
        key = common or folder.resolve()
        main = (folder / ".git").is_dir()
        if key in found and not (main and not (found[key][0] / ".git").is_dir()):
            continue
        if not who.get("links"):
            url = github_url(folder)
            who["links"] = {"github": url} if url else {}
        found[key] = (folder, who, edge)
    unique: dict[str, tuple[dict, dict]] = {}
    for _, who, edge in found.values():
        unique.setdefault(normalize(who["name"]), (who, edge))
    return sorted(unique.values(), key=lambda pair: normalize(pair[0]["name"]))


def used_by_list(name: str, roots: list[Path], dist: str | None = None) -> str:
    """The same table as Built on, inverted: who uses this package, what kind, and what for.

    WHY a table (Zach, 2026-12-11: "please make the Used by section also a table though the same as Built on"): the
    two sections read as one graph, in and out. "Used for" is the user's own `built_on` `for` when it declares one,
    else where its pyproject lists this package (a dependency, an extra, a dependency group).
    """
    rows = consumers(name, roots, dist)
    if not rows:
        return "_No package under the scanned roots depends on this one yet._\n"
    lines = ["| Part | Kind | Used for |", "|---|---|---|"]
    for other, edge in rows:
        links = other.get("links", {})
        url = links.get("docs") or links.get("github")
        use = str(edge.get("for") or "").replace("|", "\\|")
        lines.append(f"| {link(other['name'], url)} | ours | {use} |")
    return "\n".join(lines) + "\n"


def decisions_list(limit: int = 3) -> str:
    folder = REPO / "docs" / "peps"
    found = []
    for path in sorted(folder.glob("[0-9][0-9][0-9][0-9]-*.md")) if folder.is_dir() else []:
        head = path.read_text(encoding="utf-8").split("---", 2)
        meta = dict(re.findall(r'^(\w+):[ \t]*"?(.*?)"?[ \t]*$', head[1], re.M)) if len(head) == 3 else {}
        found.append((meta.get("date", ""), meta.get("id", path.name[:4]), meta.get("title") or path.stem[5:], meta.get("status", ""), path.name))
    if not found:
        return "_No decisions recorded yet._\n"
    newest = sorted(found, reverse=True)[:limit]
    return "".join(f"- [{number} · {title}](docs/peps/{name}) — {status}, {date}\n" for date, number, title, status, name in newest)


def render(readme: str, tables: dict[str, str]) -> str:
    def swap(match: re.Match) -> str:
        key = match.group("key")
        body = tables.get(key, match.group("body"))
        return f"{match.group(1)}{body}{match.group(4)}"
    return MARKER.sub(swap, readme)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--write", action="store_true", help="rewrite the README's generated tables")
    parser.add_argument("--check", action="store_true", help="exit 1 if Built on or one_line is out of date")
    parser.add_argument("--roots", nargs="*", type=Path, default=[], help="folders whose */package.toml and */pyproject.toml are scanned for Used by")
    args = parser.parse_args()
    package = load(REPO / "package.toml")
    readme_path = REPO / "README.md"
    readme = readme_path.read_text(encoding="utf-8")
    found = {match.group("key") for match in MARKER.finditer(readme)}
    problems = [f"README is missing the {key} markers" for key in ("built-on", "used-by") if key not in found]
    tables = {"built-on": built_on_table(package), "decisions": decisions_list()}
    if args.roots:
        tables["used-by"] = used_by_list(package["name"], args.roots, distribution(REPO, package))
    if args.write:
        readme_path.write_text(render(readme, tables), encoding="utf-8")
        print(f"wrote {readme_path.name}: built-on, decisions" + (", used-by" if args.roots else ""))
    if args.check:
        if render(readme, {"built-on": tables["built-on"]}) != readme:
            problems.append("README Built on differs from package.toml: run tools/package_graph.py --write")
        if render(readme, {"decisions": tables["decisions"]}) != readme:
            problems.append("README Decisions differs from docs/peps: run tools/package_graph.py --write")
        if package["one_line"] not in readme:
            problems.append("README does not contain package.toml's one_line")
        for problem in problems:
            print(f"package-graph: {problem}", file=sys.stderr)
        return 1 if problems else 0
    return 0


if __name__ == "__main__":
    sys.exit(main())
