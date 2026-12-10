"""A raw-depth capture: N consecutive metric depth frames of one camera, its intrinsics and depth scale, in one ``.npz``.

WHY a file of its own (Codex audit 2026-11-04 r5, gap 2): the watch writes a colourised depth preview for the page, which no depth-quality
statistic can read; RobotDx's depth diagnostics (io-diagnostics stock_diagnostics: depth.fill_rate, depth.temporal_noise, depth.plane_rms)
read the newest of these captures instead. Fill rate and temporal noise hold on any still scene; plane RMS needs a flat target at a known
distance, so a capture of one says so with ``flat_target_mm`` and an untagged capture never feeds it.

The capture reads only the sensor contract (``start`` first, then ``capture`` and ``description``), so the real camera
(``RealSenseCamera``) and the MuJoCo twin write the same file. Each frame's depth is aligned to the colour grid (real.py aligns), so the
colour intrinsics are the depth pixels' intrinsics.

Record one from the real camera (it opens the camera's streams; nothing moves):

    cd ~/driver_realsense
    uv run --extra real python -m driver_realsense.depth_capture --serial 218622274411 --frames 30 --out /archive/datasets/bam_rig/rack_2026-11-05/depth

A flat target (a matte board square to the camera filling its centre) at a measured 600 mm adds ``--flat-target-mm 600``.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import os
import tempfile
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

SCHEMA = "intel_rgbd.depth_capture/1"  # WHY kept: files already on /archive carry this id


@dataclass(frozen=True)
class DepthCapture:
    depth_m: np.ndarray  # (N, H, W) float32 metres, 0 = no data
    timestamp_s: np.ndarray  # (N,) each frame's device stamp
    frame_number: np.ndarray  # (N,) consecutive
    serial: str
    kind: str
    depth_scale_m: float
    intrinsics: dict[str, Any]
    flat_target_mm: float | None
    note: str
    recorded_at: str
    path: Path


def record_depth_capture(sensor: Any, out_dir: Path | str, *, frames: int = 30, flat_target_mm: float | None = None, note: str = "",
                         timeout_s: float = 5.0, clock: Callable[[], float] = time.time) -> Path:
    """Capture ``frames`` consecutive frames from a started sensor and write ``depth_<serial>_<UTC>.npz`` into ``out_dir``. At least two
    frames (a temporal statistic needs two); ``flat_target_mm``, when given, is the measured distance to a flat target in view."""

    if frames < 2:
        raise ValueError(f"a depth capture needs at least 2 frames (temporal noise compares them); got {frames}")
    if flat_target_mm is not None and not (math.isfinite(flat_target_mm) and flat_target_mm > 0):
        raise ValueError(f"flat_target_mm is a measured distance in mm, > 0; got {flat_target_mm}")
    taken = [sensor.capture(timeout_s) for _ in range(frames)]
    description = sensor.description
    intrinsics = description.color_intrinsics
    depth = np.stack([frame.depth_m for frame in taken]).astype(np.float32)
    if intrinsics is None or (intrinsics.width, intrinsics.height) != (depth.shape[2], depth.shape[1]):
        raise ValueError("the sensor reports no intrinsics of its depth grid")
    stamp = clock()
    meta = {"schema": SCHEMA, "serial": description.serial, "kind": description.kind, "firmware": description.firmware,
            "depth_scale_m": description.depth_scale_m, "flat_target_mm": flat_target_mm, "note": note,
            "recorded_at": dt.datetime.fromtimestamp(stamp, dt.timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z"),
            "intrinsics": {"width": intrinsics.width, "height": intrinsics.height, "fx": intrinsics.fx, "fy": intrinsics.fy,
                           "ppx": intrinsics.ppx, "ppy": intrinsics.ppy, "model": intrinsics.model, "coeffs": list(intrinsics.coeffs)}}
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    name = f"depth_{description.serial}_{dt.datetime.fromtimestamp(stamp, dt.timezone.utc).strftime('%Y%m%dT%H%M%SZ')}.npz"
    handle, temporary = tempfile.mkstemp(prefix=f".{name}.", suffix=".npz", dir=out)
    os.close(handle)
    try:
        np.savez_compressed(temporary, depth_m=depth, timestamp_s=np.asarray([frame.timestamp_s for frame in taken], float),
                            frame_number=np.asarray([frame.frame_number for frame in taken], np.int64), meta=np.str_(json.dumps(meta)))
        os.replace(temporary, out / name)  # WHY atomic: RobotDx reads the newest capture; it must never see half a file
    finally:
        Path(temporary).unlink(missing_ok=True)
    return out / name


def load_depth_capture(path: Path | str) -> DepthCapture:
    path = Path(path)
    with np.load(path) as archive:
        meta = json.loads(str(archive["meta"]))
        if meta.get("schema") != SCHEMA:
            raise ValueError(f"{path} is not a {SCHEMA} capture")
        return DepthCapture(depth_m=archive["depth_m"], timestamp_s=archive["timestamp_s"], frame_number=archive["frame_number"],
                            serial=meta["serial"], kind=meta["kind"], depth_scale_m=float(meta["depth_scale_m"]),
                            intrinsics=meta["intrinsics"], flat_target_mm=meta.get("flat_target_mm"), note=meta.get("note") or "",
                            recorded_at=meta.get("recorded_at") or "", path=path)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--serial", required=True, help="the RealSense SDK serial")
    parser.add_argument("--frames", type=int, default=30)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--flat-target-mm", type=float, default=None, help="measured distance to a flat target filling the centre")
    parser.add_argument("--note", default="")
    args = parser.parse_args(argv)
    from .real import RealSenseCamera
    from .records import RgbdConfig

    camera = RealSenseCamera(args.serial)
    camera.start(RgbdConfig())
    try:
        for _ in range(15):  # WHY: auto exposure and the projector settle over the first frames
            camera.capture()
        path = record_depth_capture(camera, args.out, frames=args.frames, flat_target_mm=args.flat_target_mm, note=args.note)
    finally:
        camera.stop()
    print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
