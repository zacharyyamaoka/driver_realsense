#!/usr/bin/env python3
"""Write (or check) the README's generated "Built on", "Used by" and "Decisions" sections.

    python3 tools/package_graph.py --write --roots ~      # regenerate both from package.toml files under ~/*/
    python3 tools/package_graph.py --check                # CI: Built on matches package.toml, one_line is in README

Built on comes from this package's package.toml `[[built_on]]`. Used by is the reverse: every package under --roots
whose package.toml lists this package's `name` in its built_on, with the `for` it gave.
WHY generated, never hand-kept (Zach, 2026-12-10): a hand-written downstream list goes stale the day a new consumer
appears; each package declares only its own upstream edges and the graph is inverted here. Stdlib only.
"""

from __future__ import annotations

import argparse
import re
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


def consumers(name: str, roots: list[Path]) -> list[tuple[dict, dict]]:
    found, seen = [], set()
    for root in roots:
        for manifest in sorted(root.expanduser().glob("*/package.toml")):
            # WHY skip worktrees and repeats (2026-12-10): a worktree of a package is the same package, so scanning
            # ~/* listed source-highlighter twice; a retired package (status = "retired") is no longer a user.
            if manifest.parent.resolve() == REPO or (manifest.parent / ".git").is_file():
                continue
            try:
                other = load(manifest)
            except (tomllib.TOMLDecodeError, OSError):
                continue
            if other.get("schema") != "package/1" or other.get("status") == "retired":
                continue
            if other.get("name") in seen or other.get("name") == name:
                continue
            seen.add(other.get("name"))
            for edge in other.get("built_on", []):
                if edge.get("name") == name:
                    found.append((other, edge))
    return sorted(found, key=lambda pair: pair[0]["name"])


def used_by_table(name: str, roots: list[Path]) -> str:
    rows = consumers(name, roots)
    if not rows:
        return "_No package under the scanned roots lists this one in its `built_on` yet._\n"
    lines = ["| Project | Uses it for |", "|---|---|"]
    for other, edge in rows:
        links = other.get("links", {})
        lines.append(f"| {link(other['name'], links.get('docs') or links.get('github'))} | {edge.get('for', '')} |")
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
    parser.add_argument("--roots", nargs="*", type=Path, default=[], help="folders whose */package.toml are scanned for Used by")
    args = parser.parse_args()
    package = load(REPO / "package.toml")
    readme_path = REPO / "README.md"
    readme = readme_path.read_text(encoding="utf-8")
    found = {match.group("key") for match in MARKER.finditer(readme)}
    problems = [f"README is missing the {key} markers" for key in ("built-on", "used-by") if key not in found]
    tables = {"built-on": built_on_table(package), "decisions": decisions_list()}
    if args.roots:
        tables["used-by"] = used_by_table(package["name"], args.roots)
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
