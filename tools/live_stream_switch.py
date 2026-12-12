"""Switch a running RealSense owner's streams on and off over its like_keras attach socket, and record what arrives.

    /home/bam/robot_drivers/.venv/bin/python3 /home/bam/driver_realsense/tools/live_stream_switch.py \
        --at unix:/run/user/1000/like_keras/usb:8086:0b5b:130523071221.sock \
        --out /home/bam/driver_realsense/reports/media/live-config-2026-12-11

What it does, from a separate process (the proof Zach asked for, 2026-12-11: "can we turn on and off a port streaming
basically"; docs/peps/0005): attach; turn both streams on; then depth off, depth on, an atomic set with one field the
owner refuses (depth off + gain: nothing changes, the response names gain), a dry run; then both off (idle, as the
owner was). Every arrival on current_state / depth / current_config / response is timestamped on this side. Writes
`frames.json` (per-second frame counts per port, the phases, each set_config's response and the current_config that
followed, the restart gaps) and PNG stills (colour | depth) for both-on, depth-off and depth-back-on.

Runs with any Python that has like_keras + robot_msgs (the robot_drivers venv, the runner's). No motion: a camera.
"""

from __future__ import annotations

import argparse
import json
import struct
import time
import zlib
from pathlib import Path

import numpy as np
from like_keras.attach import _Link
from robot_msgs.sensor import CameraConfig
from robot_msgs.std import Header

PORTS = ("current_state", "depth", "current_config", "response", "diagnostics")


def png(path: Path, rgb: np.ndarray) -> None:
    """A minimal RGB PNG writer (no imaging dependency in the runner's env)."""

    height, width, _ = rgb.shape
    raw = b"".join(b"\x00" + rgb[row].astype(np.uint8).tobytes() for row in range(height))

    def chunk(kind: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)

    path.write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
                     + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b""))


def colourised(depth: np.ndarray | None, shape: tuple[int, int]) -> np.ndarray:
    """Depth (m) as a turbo-ish false colour, 0.05..1.0 m; grey "DEPTH OFF" panel when there is none."""

    if depth is None:
        panel = np.full((*shape, 3), 40, np.uint8)
        panel[shape[0] // 2 - 4: shape[0] // 2 + 4, :] = 90  # a bar: nothing arrived on the depth port
        return panel
    scaled = np.clip((depth - 0.05) / 0.95, 0.0, 1.0)
    out = np.stack([np.clip(1.5 - abs(4 * scaled - 3), 0, 1), np.clip(1.5 - abs(4 * scaled - 2), 0, 1),
                    np.clip(1.5 - abs(4 * scaled - 1), 0, 1)], axis=-1)
    out[depth <= 0.0] = 0.0
    return (out * 255).astype(np.uint8)


class Recorder:
    def __init__(self, address: str) -> None:
        self.link = _Link(address, 2.0, "live-stream-switch", PORTS)
        self.t0 = time.monotonic()
        self.arrivals: list[tuple[float, str, float | None, tuple[int, ...] | None]] = []
        self.latest: dict[str, object] = {}

    def now(self) -> float:
        return time.monotonic() - self.t0

    def pump(self, seconds: float) -> None:
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            for port in PORTS:
                value = self.link.take(port)
                if value is None:
                    continue
                data = getattr(value, "data", None)
                shape = tuple(getattr(data, "shape", ())) if data is not None else None
                if port in ("current_state", "depth") and (not shape or 0 in shape):
                    port = f"{port}(idle)"  # the idle owner's empty presence frame, not a picture
                stamp = getattr(getattr(value, "header", None), "stamp", None)
                self.arrivals.append((self.now(), port, stamp, shape))
                self.latest[port] = value
            time.sleep(0.001)

    def send(self, config: CameraConfig, wait_s: float = 8.0) -> tuple[float, object, object]:
        """Write one set_config; pump until its response arrives (or wait_s); (sent at, response, config after)."""

        request_id = config.header.meta["request_id"]
        self.latest.pop("response", None)
        sent = self.now()
        self.link.write("set_config", config)
        end = time.monotonic() + wait_s
        response = None
        while time.monotonic() < end:
            self.pump(0.02)
            candidate = self.latest.get("response")
            if candidate is not None and getattr(candidate, "request_id", "") == request_id:
                response = candidate
                break
        self.pump(0.3)
        return sent, response, self.latest.get("current_config")

    def close(self) -> None:
        self.link.close()


def ask(**fields) -> CameraConfig:
    meta = {key: str(fields.pop(key)) for key in ("request_id", "atomic", "dry_run") if key in fields}
    return CameraConfig(**fields, header=Header(meta=meta))


def config_row(config) -> dict:
    if config is None:
        return {}
    return {"color_enabled": config.color_enabled, "depth_enabled": config.depth_enabled,
            "frame_rate": config.frame_rate, "apply": json.loads(config.header.meta.get("apply", "{}")),
            "generation": config.header.meta.get("generation")}


def response_row(response) -> dict:
    if response is None:
        return {"status": "NO RESPONSE"}
    meta = response.header.meta
    return {"request_id": response.request_id, "status": response.status, "text": response.text,
            "outcomes": json.loads(meta.get("outcomes", "[]")), "generation": meta.get("generation")}


def rates(arrivals, start: float, end: float) -> dict[str, float]:
    span = max(end - start, 1e-9)
    counts: dict[str, int] = {}
    for at, port, *_ in arrivals:
        if start <= at < end and port in ("current_state", "depth"):
            counts[port] = counts.get(port, 0) + 1
    return {port: round(counts.get(port, 0) / span, 2) for port in ("current_state", "depth")}


def per_second(arrivals, end: float) -> list[dict]:
    rows = []
    for second in range(int(end) + 1):
        row = {"t": second}
        for port in ("current_state", "depth", "current_state(idle)"):
            row[port] = sum(1 for at, name, *_ in arrivals if name == port and second <= at < second + 1)
        rows.append(row)
    return rows


def gap_around(arrivals, port: str, at: float, window_s: float = 6.0) -> dict:
    """The longest silence on `port` from 0.5 s before a set sent at `at` to `window_s` after (the restart gap: frames
    already in flight when the set was written still arrive first), and when frames resumed after it."""

    times = [t for t, name, *_ in arrivals if name == port and at - 0.5 <= t <= at + window_s]
    if len(times) < 2:
        return {"frames": len(times), "gap_ms": None}
    gap, start = max((b - a, a) for a, b in zip(times, times[1:]))
    return {"frames": len(times), "gap_ms": round(gap * 1e3, 1), "gap_starts_after_set_ms": round((start - at) * 1e3, 1),
            "resumed_after_set_ms": round((start + gap - at) * 1e3, 1)}


def steady(arrivals, start: float, end: float) -> dict[str, float]:
    """Frames per second per port after the phase's last gap over 0.5 s, plus 0.5 s to settle."""

    colour = [t for t, name, *_ in arrivals if name == "current_state" and start <= t < end]
    if not colour:
        return {"current_state": 0.0, "depth": 0.0}
    begin = colour[0]
    for a, b in zip(colour, colour[1:]):
        if b - a > 0.5:
            begin = b
    return rates(arrivals, begin + 0.5, end)


def still(recorder: Recorder, path: Path) -> None:
    colour = recorder.latest.get("current_state")
    depth = recorder.latest.get("depth")
    heard = [at for at, port, *_ in recorder.arrivals if port == "depth"]
    if not heard or recorder.now() - heard[-1] > 0.5:
        depth = None  # nothing arrived on depth lately: the port is silent, so the still shows it off
    if colour is None or getattr(colour, "data", np.zeros(0)).size == 0:
        return
    rgb = np.asarray(colour.data)
    panel = colourised(None if depth is None else np.asarray(depth.data), rgb.shape[:2])
    png(path, np.concatenate([rgb, panel], axis=1))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--at", required=True)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--hold", type=float, default=5.0, help="seconds per phase")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    recorder = Recorder(args.at)
    phases, sets = [], []

    def phase(name: str, config: CameraConfig | None, hold: float) -> float:
        start = recorder.now()
        if config is not None:
            sent, response, after = recorder.send(config)
            sets.append({"phase": name, "sent_s": round(sent, 4), "asked": {k: v for k, v in config.to_dict().items()
                                                                            if v is not None and k not in ("_type", "header")},
                         "meta": dict(config.header.meta), "response": response_row(response),
                         "current_config": config_row(after)})
        recorder.pump(hold)
        end = recorder.now()
        phases.append({"phase": name, "start_s": round(start, 3), "end_s": round(end, 3),
                       "steady_rates_hz": steady(recorder.arrivals, start, end)})
        return start

    phase("idle (as deployed)", None, 2.0)
    phase("both on", ask(color_enabled=True, depth_enabled=True, request_id="both-on"), args.hold)
    still(recorder, args.out / "1-both-on.png")
    off_at = phase("depth off", ask(depth_enabled=False, request_id="depth-off"), args.hold)
    still(recorder, args.out / "2-depth-off.png")
    on_at = phase("depth back on", ask(depth_enabled=True, request_id="depth-on"), args.hold)
    still(recorder, args.out / "3-depth-back-on.png")
    bad_at = phase("atomic set with a refused field", ask(depth_enabled=False, gain=20.0, request_id="bad-atomic"), 2.0)
    phase("dry run", ask(depth_enabled=False, request_id="dry", dry_run="true"), 2.0)
    phase("both off (idle again)", ask(color_enabled=False, depth_enabled=False, request_id="idle"), 2.0)
    recorder.close()

    arrivals = recorder.arrivals
    sent = {row["phase"]: row["sent_s"] for row in sets}
    evidence = {
        "address": args.at, "phases": phases, "set_configs": sets,
        "restart": {name: {port: gap_around(arrivals, port, sent[name]) for port in ("current_state", "depth")}
                    for name in sent},
        "per_second": per_second(arrivals, recorder.now()),
        "arrivals": [{"t": round(t, 4), "port": port, "stamp": stamp, "shape": shape}
                     for t, port, stamp, shape in arrivals if port in ("current_state", "depth")],
    }
    del off_at, on_at, bad_at
    (args.out / "frames.json").write_text(json.dumps(evidence, indent=1))
    print(json.dumps({key: evidence[key] for key in ("phases", "restart")}, indent=1))
    for row in sets:
        print(row["phase"], "->", row["response"]["status"], row["response"].get("outcomes"),
              "| config:", {k: row["current_config"].get(k) for k in ("color_enabled", "depth_enabled", "generation")})


if __name__ == "__main__":
    main()
