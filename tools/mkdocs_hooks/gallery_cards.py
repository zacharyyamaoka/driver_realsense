"""MkDocs hook: gallery cards that read at a glance.

1. Every example must draw a picture. An example page whose output has no figure gets a build WARNING (so
   `mkdocs build --strict` fails) naming the example — its gallery card would otherwise show mkdocs-gallery's
   placeholder blobs.
2. Thumbnails are excluded from pan & zoom (class `pz-ignore`, which mkdocs-panzoom-plugin and mkdocs-glightbox's skip_classes skip): a card is a link,
   not a diagram, and the zoom hint text covered the card titles.

WHY (Zach, /rate bad 2026-12-10: "please ensure that all the gallery thumbnails show something sensible"): text-only
examples showed the default placeholder, and the zoom plugin wrapped every card.
"""

from __future__ import annotations

import logging
import re

log = logging.getLogger("mkdocs.hooks.gallery_cards")

THUMB = re.compile(r'<img (alt="[^"]*" src="images/thumb/)')
FIGURE = re.compile(r"images/mkd_glr_\w+?_\d{3}\.(png|jpg|jpeg|svg|gif)")


def on_page_markdown(markdown, page, config, files, **kwargs):
    path = page.file.src_uri
    if not path.startswith("gallery/"):
        return markdown
    if path.endswith("index.md"):
        return THUMB.sub(r'<img class="pz-ignore" \1', markdown)
    if "mkd-glr-" in markdown and not FIGURE.search(markdown):
        log.warning("gallery example %s draws no picture, so its card shows a placeholder: make it draw a figure "
                    "of its real result (matplotlib, or the package's own image output)", path)
    return markdown
