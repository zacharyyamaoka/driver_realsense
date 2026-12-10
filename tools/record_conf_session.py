"""Record a conf session on a REAL RealSense for rung D2 (the firmware twin must then replay it exactly).

    cd ~/driver_realsense && DRIVER_REALSENSE_REAL=1 uv run --extra real python tools/record_conf_session.py docs/evidence/<date>-<model>-probe.jsonl [--serial S]

Runs ``replay.standard_probe(model)`` on the camera: every writable option in range off its step (a clamp), just past
each end (two rejects), read back and restored to its default; a read-only write; the laser-power/emitter coupling; a
final read-back. Writes options and starts a stream, so it refuses unless ``DRIVER_REALSENSE_REAL=1`` (the same gate
as the real half of the test suite) and nothing else may hold the camera. Not run yet: no recording of this kind
exists (README ladder, D2).
"""

from __future__ import annotations

import argparse
import os
import sys
from datetime import datetime, timezone
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("out", type=Path)
    parser.add_argument("--serial")
    args = parser.parse_args(argv)
    if os.environ.get("DRIVER_REALSENSE_REAL") != "1":
        print("refused: this writes options on a real camera; set DRIVER_REALSENSE_REAL=1", file=sys.stderr)
        return 2
    from driver_realsense import RealSenseCamera, replay

    camera = RealSenseCamera(args.serial)
    camera.start(replay.RgbdConfig().manual())
    model = camera.model or "D435"
    description = camera.description
    header = {
        "device": {"model": model, "serial": description.serial, "firmware": description.firmware},
        "source": f"tools/record_conf_session.py on {description.serial}",
        "recorded": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    try:
        lines = replay.record(camera, replay.standard_probe(model), header)
    finally:
        camera.stop()
    args.out.write_text("\n".join(lines) + "\n")
    print(f"wrote {len(lines) - 1} steps to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
