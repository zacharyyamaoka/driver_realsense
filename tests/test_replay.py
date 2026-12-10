"""Rung D2: the firmware twin replays a recorded real session; every accept / reject / clamp and read-back must match.

The oracle is the real camera's recorded replies (docs/evidence/), never this package's code. Frames and physics are
not compared.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from driver_realsense import FirmwareTwin, RealsenseConfig, replay

EVIDENCE = Path(__file__).resolve().parents[1] / "docs" / "evidence"
REAL_SESSIONS = sorted(EVIDENCE.glob("*.jsonl"))


class FlatScene:
    """A robot_models Scene: uniform grey (128 in sRGB, read at the D435's default exposure) on a plane 1.0 m away."""

    def look(self, camera, camera_pose=None):
        from robot_models.sensors.camera_model import SceneView

        shape = (camera.height, camera.width)
        return SceneView(radiance=np.full((*shape, 3), (128 / 255) ** 2.2), depth_m=np.full(shape, 1.0))

    def default_camera(self, width, height, **others):
        from robot_models.sensors.camera_model import PinholeCameraModel

        return PinholeCameraModel(width, height, 600.0, 600.0, width / 2, height / 2, **others)


def twin(model="D435"):
    return FirmwareTwin(FlatScene(), model=model)


def test_there_is_at_least_one_real_recording():
    assert REAL_SESSIONS, "docs/evidence/ holds no real conf session"


@pytest.mark.parametrize("path", REAL_SESSIONS, ids=lambda path: path.name)
def test_the_firmware_twin_replays_every_real_session_exactly(path):
    header, steps = replay.load(path)
    assert header["device"]["serial"] and steps
    mismatches = replay.replay(steps, twin(header["device"]["model"]))
    assert mismatches == [], "\n".join(m.why for m in mismatches)


def test_the_gate_goes_red_when_the_twin_disagrees(tmp_path):
    """Mutation check: a recording the twin cannot match must fail, or the green above proves nothing."""

    header, steps = replay.load(REAL_SESSIONS[0])
    wrong = [dict(step) for step in steps]
    wrong[-1] = {**wrong[-1], "reply": {"depth": {"emitter_enabled": True}}}  # the camera never said this
    mismatches = replay.replay(wrong, twin())
    assert [m.why for m in mismatches] == ["depth.emitter_enabled: recorded True, replayed False"]


def test_rejects_and_clamps_are_compared():
    steps = [
        {"op": "start", "config": replay.config_to_json(RealsenseConfig().manual()), "reply": {"ok": True}},
        {"op": "conf_set", "option": "color.gain", "value": 500, "reply": {"fault": "OptionOutOfRange"}},
        {"op": "conf_set", "option": "color.white_balance", "value": 3005, "reply": {"held": 3000.0}},
        {"op": "conf_set", "option": "depth.asic_temperature", "value": 1, "reply": {"fault": "OptionReadOnly"}},
    ]
    assert replay.replay(steps, twin()) == []
    clamp_wrong = [*steps[:2], {**steps[2], "reply": {"held": 3010.0}}]
    reject_wrong = [steps[0], {**steps[1], "reply": {"held": 128.0}}]
    assert len(replay.replay(clamp_wrong, twin())) == 1 and len(replay.replay(reject_wrong, twin())) == 2


def test_the_recorder_and_the_replay_share_one_executor(tmp_path):
    """The recorder's own output replays clean on the backend that made it; its probe has rejects and clamps."""

    lines = replay.record(twin(), replay.standard_probe("D435"), {"device": {"model": "D435", "serial": "TWIN"}})
    path = tmp_path / "session.jsonl"
    path.write_text("\n".join(lines) + "\n")
    _, steps = replay.load(path)
    faults = {step["reply"].get("fault") for step in steps}
    assert {"OptionOutOfRange", "OptionReadOnly"} <= faults
    assert any("held" in step["reply"] and step["reply"]["held"] != step["value"] for step in steps)  # a clamp
    assert replay.replay(steps, twin()) == []


def test_the_recorder_script_refuses_without_the_real_flag(tmp_path):
    import subprocess
    import sys

    script = Path(__file__).resolve().parents[1] / "tools" / "record_conf_session.py"
    completed = subprocess.run([sys.executable, str(script), str(tmp_path / "out.jsonl")], capture_output=True,
                               text=True, env={"PATH": "/usr/bin:/bin"}, timeout=60)
    assert completed.returncode == 2 and "DRIVER_REALSENSE_REAL=1" in completed.stderr
    assert not (tmp_path / "out.jsonl").exists()
