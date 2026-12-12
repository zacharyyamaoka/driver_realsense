"""MkDocs hook: the README's hero image is the first gallery example's first figure.

After mkdocs-gallery has run the examples (its on_pre_build), copy docs/gallery/images/mkd_glr_<first example>_001.*
to docs/assets/hero.png, so the README's `![…](docs/assets/hero.png)` shows the package's real result on GitHub and
the docs site serves the same file. Written only when the bytes changed, so `mkdocs serve` does not rebuild forever.
Commit the refreshed docs/assets/hero.png with the example that changed it.

WHY (Zach, 2026-12-11, README proposal "A · Card": "really slim it down"): a cover page leads with a picture of the
real thing; the first gallery example already draws one (tools/mkdocs_hooks/gallery_cards.py makes sure), so the hero
is never hand-made and never goes stale. Until an example draws a figure, the template's neutral "no figure yet"
placeholder stays in place, so a new package shows an empty hero instead of a broken image.
"""

from __future__ import annotations

import logging
from pathlib import Path

log = logging.getLogger("mkdocs.hooks.hero")


def first_figure(images: Path) -> Path | None:
    """The first example's first figure: gallery examples are numbered (plot_01_…), so name order is reading order."""
    figures = sorted(images.glob("mkd_glr_*_001.png")) if images.is_dir() else []
    return figures[0] if figures else None


def on_files(files, config, **kwargs):
    docs = Path(config["docs_dir"])
    figure = first_figure(docs / "gallery" / "images")
    if figure is None:
        return files
    hero = docs / "assets" / "hero.png"
    data = figure.read_bytes()
    if not hero.exists() or hero.read_bytes() != data:
        hero.parent.mkdir(parents=True, exist_ok=True)
        hero.write_bytes(data)
        log.info("hero: %s -> %s", figure.name, hero.relative_to(docs.parent))
    return files
