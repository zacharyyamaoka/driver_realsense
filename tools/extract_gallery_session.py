"""Turn the real-vs-twin gallery's "requested vs read back" table into a conf session (rung D2's one real recording).

    python3 tools/extract_gallery_session.py [GALLERY_HTML] > docs/evidence/2026-08-22-d435-gallery-readback.jsonl

Source: bam_ws intel_rgbd ``out/gallery/index.html`` (untracked there), written by ``examples/capture_gallery.py`` on
the rack D435 044322072026 (fw 5.15.1). That script ran ``start(MANUAL)``, ``apply`` of each sweep cell, then
``apply(VERIFY_CONFIG)`` and ``read_back()``; the html keeps only the last read-back, for ten fields, so the session
is ``start(MANUAL)`` -> ``apply(VERIFY_CONFIG)`` -> ``read_back`` with exactly those ten recorded values (the sweep
applies in between are not in the file and are not invented). Reads the html only; writes stdout.
"""

from __future__ import annotations

import hashlib
import html
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

DEFAULT = Path("/home/bam/bam_ws/src/core/mdp/agent/sensors/intel_rgbd/out/gallery/index.html")
MANUAL = {"color": {"auto_exposure": False, "auto_white_balance": False}, "depth": {"auto_exposure": False}}
# examples/capture_gallery.py VERIFY_CONFIG (MANUAL plus these); the requested column of the table repeats them.
VERIFY = {
    "color": {"auto_exposure": False, "auto_white_balance": False, "exposure": 250.0, "gain": 32.0,
              "white_balance_k": 3000.0, "brightness": 20.0, "contrast": 70.0},
    "depth": {"auto_exposure": False, "exposure_us": 12000.0, "gain": 48.0, "laser_power": 300.0,
              "emitter_enabled": False},
}


def table_rows(text: str) -> list[list[str]]:
    table = [t for t in re.findall(r"<table.*?</table>", text, re.S) if "read-back" in t][-1]
    rows = []
    for row in re.findall(r"<tr>(.*?)</tr>", table, re.S):
        cells = [html.unescape(re.sub(r"<[^>]+>", "", cell)).strip() for cell in re.findall(r"<t[dh][^>]*>(.*?)</t[dh]>", row, re.S)]
        rows.append(cells)
    return rows


def value(text: str):
    if text in ("True", "False"):
        return text == "True"
    return float(text)


def main(argv: list[str]) -> int:
    source = Path(argv[1]) if len(argv) > 1 else DEFAULT
    raw = source.read_bytes()
    rows = table_rows(raw.decode())
    header, body = rows[0], rows[1:]
    real = header.index("REAL read-back")
    read_back: dict[str, dict] = {"color": {}, "depth": {}}
    for cells in body:
        section, name = cells[0].split(".", 1)
        read_back[section][name] = value(cells[real])
    stamp = datetime.fromtimestamp(source.stat().st_mtime, timezone.utc).isoformat(timespec="seconds")
    lines = [
        {"schema": "driver_realsense.conf_session/1",
         "device": {"model": "D435", "serial": "044322072026", "firmware": "5.15.1"},
         "source": f"{source} (sha256 {hashlib.sha256(raw).hexdigest()}, mtime {stamp}): the REAL read-back column",
         "recorded": stamp,
         "note": "reconstructed from the gallery table: only the final read-back of ten fields was kept"},
        {"op": "start", "config": MANUAL, "reply": {"ok": True}},
        {"op": "apply", "config": VERIFY, "reply": {"ok": True}},
        {"op": "read_back", "reply": read_back},
    ]
    sys.stdout.write("".join(json.dumps(line) + "\n" for line in lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
