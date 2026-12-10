"""Record a conf session on a real camera, replay it through the firmware twin, and list every difference (rung D2).

A session is JSON lines (schema ``driver_realsense.conf_session/1``): one header line, then one line per step, each
step carrying the reply the camera gave::

    {"schema": "driver_realsense.conf_session/1", "device": {...}, "source": "...", "recorded": "..."}
    {"op": "start", "config": {...}, "reply": {"ok": true}}
    {"op": "conf_set", "option": "color.gain", "value": 500, "reply": {"fault": "OptionOutOfRange"}}
    {"op": "conf_set", "option": "color.white_balance", "value": 3005, "reply": {"held": 3000.0}}
    {"op": "conf_get", "option": "depth.emitter_enabled", "reply": {"value": 1.0}}
    {"op": "read_back", "reply": {"color": {...}, "depth": {...}}}

WHY one executor for both (:func:`run_step`): recording is "run the steps on the real camera and keep its replies";
replay is "run the same steps on the twin and compare". The oracle is the camera's own replies, never our code.
Only accept / reject / clamp (the held value) and read-backs are compared; frames and physics are not.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from .firmware_twin import Fault
from .options import OptionError
from .records import ColorConfig, DepthConfig, RgbdConfig  # noqa: F401  (RgbdConfig: the recorder script uses it)

SCHEMA = "driver_realsense.conf_session/1"
TOLERANCE = 1e-6


def config_to_json(config: RgbdConfig) -> dict[str, Any]:
    return {"color": asdict(config.color), "depth": asdict(config.depth)}


def config_from_json(data: dict[str, Any]) -> RgbdConfig:
    return RgbdConfig(color=ColorConfig(**data.get("color", {})), depth=DepthConfig(**data.get("depth", {})))


def run_step(camera: Any, step: dict[str, Any]) -> dict[str, Any]:
    """Do one step on ``camera`` (any backend with the driver API) and return the reply it gave."""

    op = step["op"]
    try:
        if op == "start":
            camera.start(config_from_json(step["config"]))
            return {"ok": True}
        if op == "apply":
            camera.apply(config_from_json(step["config"]))
            return {"ok": True}
        if op == "conf_set":
            return {"held": float(camera.conf_set(step["option"], step["value"]))}
        if op == "conf_get":
            return {"value": float(camera.conf_get(step["option"]))}
        if op == "read_back":
            return config_to_json(camera.read_back())
        if op == "hardware_reset":
            camera.hardware_reset()
            return {"ok": True}
    except OptionError as error:
        return {"fault": Fault.from_error(error).code, "message": str(error)}
    raise ValueError(f"unknown step op {op!r}")


@dataclass(frozen=True)
class Mismatch:
    index: int  # the step's line number in the session, 1 = the first step after the header
    step: dict[str, Any]
    recorded: dict[str, Any]
    replayed: dict[str, Any]
    why: str


def _differences(recorded: Any, replayed: Any, path: str = "") -> list[str]:
    """Every key the recording names that the replay answers differently (keys the recording lacks are not checked)."""

    if isinstance(recorded, dict):
        if not isinstance(replayed, dict):
            return [f"{path or 'reply'}: recorded {recorded!r}, replayed {replayed!r}"]
        found: list[str] = []
        for key, value in recorded.items():
            if key == "message":
                continue  # the wording of a refusal is librealsense's, not part of the behaviour
            found += _differences(value, replayed.get(key), f"{path}.{key}" if path else key)
        return found
    if isinstance(recorded, bool) or isinstance(replayed, bool):
        return [] if bool(recorded) == bool(replayed) else [f"{path}: recorded {recorded!r}, replayed {replayed!r}"]
    if isinstance(recorded, (int, float)) and isinstance(replayed, (int, float)):
        return [] if abs(float(recorded) - float(replayed)) <= TOLERANCE else [
            f"{path}: recorded {recorded!r}, replayed {replayed!r}"]
    return [] if recorded == replayed else [f"{path}: recorded {recorded!r}, replayed {replayed!r}"]


def load(path: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """``(header, steps)`` from a session file."""

    lines = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    if not lines or lines[0].get("schema") != SCHEMA:
        raise ValueError(f"{path}: not a {SCHEMA} session (first line must be its header)")
    return lines[0], lines[1:]


def replay(steps: Sequence[dict[str, Any]], camera: Any) -> list[Mismatch]:
    """Run every recorded step on ``camera`` and return where its replies differ from the recorded ones."""

    mismatches: list[Mismatch] = []
    for index, step in enumerate(steps, start=1):
        recorded = step["reply"]
        replayed = run_step(camera, {key: value for key, value in step.items() if key != "reply"})
        whys = _differences(recorded, replayed)
        if "fault" in replayed and "fault" not in recorded:
            # WHY explicit: the camera accepted what the twin refused; that is the headline, not a missing value
            whys.insert(0, f"fault: recorded none (accepted), replayed {replayed['fault']}")
        for why in whys:
            mismatches.append(Mismatch(index, step, recorded, replayed, why))
    return mismatches


def record(camera: Any, steps: Iterable[dict[str, Any]], header: dict[str, Any]) -> list[str]:
    """Run ``steps`` on ``camera`` (the real one) and return the session's JSON lines, header first."""

    lines = [json.dumps({"schema": SCHEMA, **header})]
    for step in steps:
        lines.append(json.dumps({**step, "reply": run_step(camera, step)}))
    return lines


def standard_probe(model: str = "D435") -> list[dict[str, Any]]:
    """The steps the recorder runs by default: every writable option of the model's table, in range off the step
    (a clamp), just past each end (two rejects), then read back; plus the couplings and a read-only write."""

    from .options import model_options

    manual = RgbdConfig().manual()
    steps: list[dict[str, Any]] = [{"op": "start", "config": config_to_json(manual)}]
    for row in model_options(model).rows:
        option = f"{row.sensor}.{row.name}"
        if row.read_only:
            steps.append({"op": "conf_set", "option": option, "value": row.default})
            continue
        if row.step > 1.0:
            steps.append({"op": "conf_set", "option": option, "value": row.minimum + row.step * 1.4})
        steps.append({"op": "conf_set", "option": option, "value": row.maximum + max(row.step, 1.0)})
        steps.append({"op": "conf_set", "option": option, "value": row.minimum - max(row.step, 1.0)})
        steps.append({"op": "conf_get", "option": option})
        steps.append({"op": "conf_set", "option": option, "value": row.default})
    if model_options(model).spec("depth", "laser_power") is not None:
        steps += [
            {"op": "conf_set", "option": "depth.emitter_enabled", "value": 0},
            {"op": "conf_set", "option": "depth.laser_power", "value": 200},
            {"op": "conf_get", "option": "depth.emitter_enabled"},
        ]
    steps.append({"op": "read_back"})
    return steps


__all__ = ["SCHEMA", "Mismatch", "config_from_json", "config_to_json", "load", "record", "replay", "run_step",
           "standard_probe"]
