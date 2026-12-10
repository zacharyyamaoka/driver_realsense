"""MkDocs hook: list docs/peps records on the Decisions page, newest first, from their frontmatter.

WHY a generated list (2026-12-10, package decisions standard): the records' frontmatter is the one source; this page
is the GitHub-readable twin of the vault's decisions Base, so it is never hand-kept.
"""

from __future__ import annotations

import re
from pathlib import Path

import yaml

MARKER = re.compile(r"<!-- decisions:list[^>]*-->")
RECORD = re.compile(r"^\d{4}-.+\.md$")


def _frontmatter(path: Path) -> dict:
    text = path.read_text(encoding="utf-8")
    if not text.startswith("---"):
        return {}
    try:
        return yaml.safe_load(text.split("---", 2)[1]) or {}
    except yaml.YAMLError:
        return {}


def _table(folder: Path) -> str:
    rows = []
    for path in sorted(folder.iterdir()):
        if not RECORD.match(path.name):
            continue
        meta = _frontmatter(path)
        rows.append((str(meta.get("date") or ""), str(meta.get("id") or path.name[:4]), meta, path.name))
    if not rows:
        return "_No decisions recorded yet._"
    lines = ["| # | Decision | Status | Date |", "|---|---|---|---|"]
    for date, number, meta, name in sorted(rows, key=lambda row: (row[0], row[1]), reverse=True):
        title = str(meta.get("title") or name[5:-3].replace("-", " "))
        status = str(meta.get("status") or "")
        link = f"[{title}]({name})"
        if status == "superseded":
            link = f"~~{link}~~"
            successor = str(meta.get("superseded_by") or "").strip("[]\"'")
            status += f" by {successor}" if successor else ""
        lines.append(f"| {number} | {link} | {status} | {date} |")
    return "\n".join(lines)


def on_page_markdown(markdown, page, config, files, **kwargs):
    if page.file.src_uri != "peps/index.md" or not MARKER.search(markdown):
        return markdown
    return MARKER.sub(lambda _: _table(Path(config["docs_dir"]) / "peps"), markdown)
