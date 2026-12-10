"""The docs build ``--strict``, and every gallery card is the example's own figure.

WHY (Zach, /rate bad 2026-12-10: "please ensure that all the gallery thumbnails show something sensible"): an example
that only printed got mkdocs-gallery's placeholder card. tools/mkdocs_hooks/gallery_cards.py (from package_template
6973038) turns that into a strict-build warning; this test runs the strict build so it cannot come back.

Slow (runs every gallery example and installs the docs group on first use).
"""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = sorted((ROOT / "examples").glob("plot_*.py"))


@pytest.fixture(scope="module")
def built_site(tmp_path_factory):
    if shutil.which("uv") is None:
        pytest.skip("uv is not on PATH")
    site = tmp_path_factory.mktemp("site")
    environment = {key: value for key, value in os.environ.items() if key != "VIRTUAL_ENV"}
    environment.update(NO_MKDOCS_2_WARNING="1", MPLBACKEND="Agg")
    build = subprocess.run(["uv", "run", "--project", str(ROOT), "--group", "docs", "mkdocs", "build", "--strict",
                            "--site-dir", str(site)], cwd=ROOT, capture_output=True, text=True, env=environment)
    assert build.returncode == 0, build.stdout[-4000:] + build.stderr[-4000:]
    return site


def test_the_docs_build_strict(built_site):
    assert (built_site / "index.html").exists()


@pytest.mark.parametrize("example", EXAMPLES, ids=lambda path: path.stem)
def test_every_gallery_card_is_the_examples_own_figure(built_site, example):
    images = ROOT / "docs" / "gallery" / "images"
    assert sorted(images.glob(f"mkd_glr_{example.stem}_*.png")), f"{example.name} draws no figure"
    thumb = images / "thumb" / f"mkd_glr_{example.stem}_thumb.png"
    # WHY > 20 kB: mkdocs-gallery's placeholder card is a small flat PNG; a real 800x500 figure thumbnail is not.
    assert thumb.exists() and thumb.stat().st_size > 20_000, f"{example.name}'s card is not its figure"
    index = (built_site / "gallery" / "index.html").read_text(encoding="utf-8")
    assert example.stem in index
