"""realsense_node: the dora wrapper around the base driver (docs/drivers.md).

Inputs: ``tick`` (dora/timer/millis/100), ``command`` (protocol.Command JSON).
Outputs:
- ``rgb``    HxWx3 uint8, flattened; metadata ``encoding="rgb8"``, ``width``, ``height``, ``primitive="image"``
- ``depth``  HxW uint16 millimetres, flattened; metadata ``encoding="mono16"``, ``width``, ``height``,
  ``primitive="depth"``, plus ``focal`` / ``resolution`` (fx, fy / ppx, ppy) as dora-hub's dora-pyrealsense sends
- ``state``  (2 Hz), ``health`` (1 Hz), ``reply`` (per command): JSON strings

All behaviour is in :class:`Service`, which has no dora in it, so the tests drive it on the twin; the dora loop at the
bottom is the only code that calls dora.

WHY a restart changes nothing anyone can see: ``restart_policy: always`` restarts this node at any moment. Starting a
RealSense stream needs a config, so ``start()`` pushes the node's configured RealsenseConfig — the same one every time,
and the driver never re-writes a value the device already holds — and then replays the ``conf_set`` overrides the node
has accepted (persisted to ``overrides_path`` when one is given). It never calls ``hardware_reset``.
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

from .options import OptionError
from .protocol import PROTOCOL, Command, Reply
from .records import RgbdConfig, RgbdFrame, SensorNotStartedError

HEALTH_PERIOD_S = 1.0
STATE_PERIOD_S = 0.5
RETRY_S = 2.0
CAPTURE_TIMEOUT_S = 1.0

Output = tuple[str, Any, dict[str, Any]]  # (output id, str | np.ndarray, metadata)


def image_outputs(frame: RgbdFrame, intrinsics) -> list[Output]:
    """One frame as dora-hub image topics."""

    height, width = frame.depth_m.shape
    stamp = {"frame_number": frame.frame_number, "timestamp_s": frame.timestamp_s}
    depth_mm = np.clip(np.rint(frame.depth_m * 1000.0), 0, 65535).astype(np.uint16)
    depth_meta = {"encoding": "mono16", "width": width, "height": height, "primitive": "depth",
                  "depth_scale_m": 0.001, **stamp}
    if intrinsics is not None:
        depth_meta["focal"] = [float(intrinsics.fx), float(intrinsics.fy)]
        depth_meta["resolution"] = [float(intrinsics.ppx), float(intrinsics.ppy)]
    return [
        ("rgb", frame.rgb.ravel(),
         {"encoding": "rgb8", "width": width, "height": height, "primitive": "image", **stamp}),
        ("depth", depth_mm.ravel(), depth_meta),
    ]


class Service:
    def __init__(self, camera: Any, config: RgbdConfig | None = None, *, overrides_path: Path | None = None,
                 log=print, clock=time.time, monotonic=time.monotonic) -> None:
        self.camera = camera
        self.config = config if config is not None else RgbdConfig()
        self.overrides_path = Path(overrides_path) if overrides_path else None
        self.overrides: dict[str, float] = self._load_overrides()
        self.log, self.clock, self.monotonic = log, clock, monotonic
        self.open = False
        self.error = ""
        self.last_frame: RgbdFrame | None = None
        self.conf_seq = 0
        self.last_conf: dict[str, Any] | None = None
        self.last_command: dict[str, Any] | None = None
        self._next_health = 0.0
        self._next_state = 0.0
        self._next_retry = 0.0

    # -- device ------------------------------------------------------------

    def _load_overrides(self) -> dict[str, float]:
        if self.overrides_path is None or not self.overrides_path.is_file():
            return {}
        try:
            return {str(k): float(v) for k, v in json.loads(self.overrides_path.read_text()).items()}
        except (OSError, ValueError):
            return {}

    def _save_overrides(self) -> None:
        if self.overrides_path is None:
            return
        self.overrides_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.overrides_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.overrides, indent=1))
        tmp.replace(self.overrides_path)

    def _ensure_open(self) -> bool:
        if self.open:
            return True
        if self.monotonic() < self._next_retry:
            return False
        self._next_retry = self.monotonic() + RETRY_S
        try:
            self.camera.start(self.config)
            for option, value in self.overrides.items():
                try:
                    self.camera.conf_set(option, value)
                except OptionError as exc:  # an override the device no longer takes: say so, drop it
                    self.log(f"realsense_node: override {option}={value} dropped: {exc}")
        except Exception as exc:  # noqa: BLE001 - health says why; the node keeps running
            self.error = f"{type(exc).__name__}: {exc}"
            return False
        self.open, self.error = True, ""
        return True

    def _intrinsics(self):
        description = self.camera.description
        return description.color_intrinsics if description is not None else None

    # -- commands ----------------------------------------------------------

    def handle(self, command: Command) -> list[Output]:
        now = self.clock()

        def reply(accepted: bool, reason: str = "", **extra: Any) -> list[Output]:
            return [("reply", Reply(command.seq, command.sender, command.op, accepted, reason, **extra).to_json(), {})]

        self.last_command = {"op": command.op, "by": command.sender, "wall": round(now, 3)}
        if command.op == "ping":
            return reply(True)
        if not self._ensure_open():
            return reply(False, f"no device: {self.error or 'opening'}")
        try:
            if command.op == "conf_get":
                return reply(True, option=command.option, value=self.camera.conf_get(command.option))
            if command.op == "conf_options":
                rows = {name: [spec.minimum, spec.maximum, spec.step, spec.default, spec.read_only, spec.verified]
                        for name, spec in self.camera.conf_options().items()}
                return reply(True, data={"columns": ["min", "max", "step", "default", "read_only", "verified"],
                                         "rows": rows})
            held = self.camera.conf_set(command.option, float(command.value))
        except OptionError as exc:
            return reply(False, f"{type(exc).__name__}: {exc}", option=command.option)
        except SensorNotStartedError as exc:
            self.open = False
            return reply(False, f"no device: {exc}", option=command.option)
        # last writer wins: log it, count it, keep it for the next start
        self.overrides[command.option] = held
        self._save_overrides()
        self.conf_seq += 1
        self.last_conf = {"option": command.option, "asked": command.value, "held": held,
                          "by": command.sender, "wall": round(now, 3)}
        self.log(f"realsense_node: {json.dumps(self.last_conf)}")
        return reply(True, option=command.option, value=held)

    # -- tick --------------------------------------------------------------

    def tick(self) -> list[Output]:
        outputs: list[Output] = []
        now = self.clock()
        if self._ensure_open():
            try:
                frame = self.camera.capture(timeout_s=CAPTURE_TIMEOUT_S)
            except Exception as exc:  # noqa: BLE001 - a lost camera reopens on a later tick
                self.error = f"{type(exc).__name__}: {exc}"
                self.open = False
                try:
                    self.camera.stop()
                except Exception:  # noqa: BLE001
                    pass
            else:
                self.last_frame = frame
                outputs.extend(image_outputs(frame, self._intrinsics()))
        if self.monotonic() >= self._next_state:
            self._next_state = self.monotonic() + STATE_PERIOD_S
            frame = self.last_frame
            outputs.append(("state", json.dumps({
                "protocol": PROTOCOL, "wall": round(now, 3), "open": self.open,
                "serial": getattr(self.camera, "serial", None), "model": getattr(self.camera, "model", None),
                "kind": self.camera.description.kind if self.open else None,
                "config": asdict(self.config),
                "frame_number": frame.frame_number if frame else None,
                "actual_exposure": frame.actual_exposure if frame else None,
                "actual_gain": frame.actual_gain if frame else None,
                "mean_luma": round(frame.mean_luma, 4) if frame else None,
                "valid_depth_fraction": round(frame.valid_depth_fraction, 4) if frame else None,
                "conf_seq": self.conf_seq, "overrides": self.overrides, "last_conf": self.last_conf,
                "last_command": self.last_command}), {}))
        if self.monotonic() >= self._next_health:
            self._next_health = self.monotonic() + HEALTH_PERIOD_S
            level = "ok" if self.open and not self.error else ("warn" if self.open else "error")
            outputs.append(("health", json.dumps({
                "protocol": PROTOCOL, "wall": round(now, 3), "level": level,
                "code": "" if level == "ok" else "NoDevice",
                "message": "camera streaming" if level == "ok" else (self.error or "opening"),
                "pid": os.getpid()}), {}))
        return outputs


def run(node: Any, service: Service) -> None:
    import pyarrow as pa

    for event in node:
        kind = event.get("type")
        if kind == "INPUT" and event["id"] == "tick":
            outputs = service.tick()
        elif kind == "INPUT" and event["id"] == "command":
            try:
                outputs = service.handle(Command.from_json(str(event["value"][0].as_py())))
            except Exception as exc:  # noqa: BLE001 - never die on input
                service.log(f"realsense_node: bad command dropped: {exc}")
                continue
        elif kind == "STOP":
            break
        else:
            continue  # ERROR "timed out" and the rest: keep going
        for output_id, payload, metadata in outputs:
            array = pa.array([payload]) if isinstance(payload, str) else pa.array(payload)
            node.send_output(output_id, array, metadata)


def camera_from_env(env: dict[str, str] | None = None) -> Any:
    """REALSENSE_TWIN=1 -> the firmware twin (REALSENSE_MODEL, default D435); else the real camera (REALSENSE_SERIAL)."""

    env = os.environ if env is None else env
    from .driver import open_camera

    if env.get("REALSENSE_TWIN") == "1":
        return open_camera("firmware_twin", model=env.get("REALSENSE_MODEL") or "D435")
    return open_camera("real", serial=env.get("REALSENSE_SERIAL") or None, model=env.get("REALSENSE_MODEL") or None)


def main() -> int:
    from dora import Node

    camera = camera_from_env()
    config_path = os.environ.get("REALSENSE_CONFIG")  # optional JSON: {"color": {...}, "depth": {...}}
    config = RgbdConfig()
    if config_path:
        raw = json.loads(Path(config_path).read_text())
        config = RgbdConfig().with_color(**raw.get("color", {})).with_depth(**raw.get("depth", {}))
    state_dir = Path(os.environ.get("REALSENSE_STATE_DIR") or Path.home() / ".local/state/realsense-net")
    service = Service(camera, config, overrides_path=state_dir / f"{camera.serial}-overrides.json",
                      log=lambda text: print(text, flush=True))
    try:
        run(Node(), service)
    finally:
        camera.stop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
