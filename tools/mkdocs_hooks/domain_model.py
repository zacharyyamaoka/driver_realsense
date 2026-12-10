"""MkDocs hook: draw the package's domain model from its code — the public types with their fields and methods, and
the public functions — as pseudocode and as a block diagram (Mermaid class diagram).

WHY generated (Zach, 2026-12-10: "a standard page for domain model … the types, their parameters and the functions …
and then also show it with like a block view"): read from the code with Griffe (the static analyser mkdocstrings
already uses; nothing is imported or run), so the picture can't drift from the code. The page around the marker is
hand-written: say what the types mean and how they flow.
"""

from __future__ import annotations

import re
from pathlib import Path

MARKER = re.compile(r"<!-- domain-model[^>]*-->")


def _source_roots(root: Path) -> list[Path]:
    return [path for path in (root / "src", root / "python" / "src") if path.is_dir()]


def _packages(src: Path) -> list[str]:
    return sorted(path.parent.name for path in src.glob("*/__init__.py"))


def _public(module) -> list:
    names = list(module.exports) if getattr(module, "exports", None) else [n for n in module.members if not n.startswith("_")]
    found = []
    for name in names:
        member = module.members.get(name)
        if member is None:
            continue
        try:
            target = member.final_target if member.is_alias else member
        except Exception:  # an alias to something outside the package: not part of this domain model
            continue
        if target.kind.value in ("class", "function"):
            found.append(target)
    return found


def _annotation(value) -> str:
    return str(value) if value is not None else ""


def _signature(function) -> str:
    parts = []
    for parameter in function.parameters:
        if parameter.name in ("self", "cls"):
            continue
        text = parameter.name
        if parameter.annotation is not None:
            text += f": {_annotation(parameter.annotation)}"
        if parameter.default is not None:
            text += f" = {parameter.default}"
        parts.append(text)
    returns = f" -> {_annotation(function.returns)}" if function.returns is not None else ""
    return f"({', '.join(parts)}){returns}"


def _fields(cls) -> list:
    return [m for n, m in cls.members.items() if not n.startswith("_") and not m.is_alias and m.kind.value == "attribute"]


def _methods(cls) -> list:
    return [m for n, m in cls.members.items() if not n.startswith("_") and not m.is_alias and m.kind.value == "function"]


def _pseudocode(objects: list) -> str:
    lines = []
    for obj in objects:
        if obj.kind.value == "class":
            bases = ", ".join(str(base) for base in obj.bases)
            lines.append(f"type {obj.name}{f'({bases})' if bases else ''}:")
            for field in _fields(obj):
                lines.append(f"    {field.name}: {_annotation(field.annotation) or '?'}")
            for method in _methods(obj):
                lines.append(f"    {method.name}{_signature(method)}")
            if not _fields(obj) and not _methods(obj):
                lines.append("    …")
            lines.append("")
    functions = [obj for obj in objects if obj.kind.value == "function"]
    if functions:
        lines.append("functions:")
        lines += [f"    {fn.name}{_signature(fn)}" for fn in functions]
    return "\n".join(lines).rstrip()


def _mermaid_type(text: str) -> str:
    text = text.replace("[", "~").replace("]", "~").replace(" | ", " or ").replace("|", " or ")
    return re.sub(r"[^\w~ ,.]", "", text)


def _diagram(objects: list, module_name: str) -> str:
    classes = [obj for obj in objects if obj.kind.value == "class"]
    names = {cls.name for cls in classes}
    lines = ["classDiagram", "  direction LR"]
    edges = set()
    for cls in classes:
        # WHY inheritance edges (2026-12-10, dataclass_values: FloatValue is a Value but drew as an unlinked box).
        for base in cls.bases:
            base_name = str(base).split(".")[-1].split("[")[0]
            if base_name in names and base_name != cls.name:
                edges.add(f"  {base_name} <|-- {cls.name}")
        lines.append(f"  class {cls.name} {{")
        for field in _fields(cls):
            annotation = _annotation(field.annotation)
            lines.append(f"    +{_mermaid_type(annotation) or 'any'} {field.name}")
            for other in names - {cls.name}:
                if re.search(rf"\b{re.escape(other)}\b", annotation):
                    edges.add(f"  {cls.name} --> {other} : {field.name}")
        for method in _methods(cls):
            returns = _mermaid_type(_annotation(method.returns))
            lines.append(f"    +{method.name}() {returns}".rstrip())
            for other in names - {cls.name}:
                if re.search(rf"\b{re.escape(other)}\b", _annotation(method.returns)):
                    edges.add(f"  {cls.name} ..> {other} : {method.name}()")
        lines.append("  }")
    functions = [obj for obj in objects if obj.kind.value == "function"]
    if functions:
        box = re.sub(r"\W", "_", module_name)
        lines.append(f"  class {box} {{")
        lines.append("    <<functions>>")
        lines += [f"    +{fn.name}() {_mermaid_type(_annotation(fn.returns))}".rstrip() for fn in functions]
        lines.append("  }")
        for fn in functions:
            for other in names:
                if re.search(rf"\b{re.escape(other)}\b", _annotation(fn.returns)):
                    edges.add(f"  {box} ..> {other} : {fn.name}()")
    return "\n".join(lines + sorted(edges))


def render(root: Path) -> str:
    try:
        import griffe
    except ImportError:
        return "_Griffe is not installed (it comes with mkdocstrings), so the domain model can't be drawn._"
    blocks = []
    for src in _source_roots(root):
        for name in _packages(src):
            try:
                module = griffe.load(name, search_paths=[str(src)], resolve_aliases=True, resolve_external=False)
            except Exception as error:  # a package Griffe can't read: say so on the page rather than fail the build
                blocks.append(f"_Could not read `{name}`: {error}_")
                continue
            objects = _public(module)
            if not objects:
                continue
            blocks.append(f"### `{name}`\n\n**As pseudocode**\n\n```text\n{_pseudocode(objects)}\n```\n\n"
                          f"**As blocks**\n\n```mermaid\n{_diagram(objects, name)}\n```")
    return "\n\n".join(blocks) or "_No public Python types or functions found under src/._"


def on_page_markdown(markdown, page, config, files, **kwargs):
    if not MARKER.search(markdown):
        return markdown
    root = Path(config["config_file_path"]).parent
    return MARKER.sub(lambda _: render(root), markdown)
