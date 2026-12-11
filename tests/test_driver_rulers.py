"""robot_models' shared driver rulers (docs/peps/0008), adopted in one file: ``class TestRealSenseRulers(DriverRulers)``.

What pytest collects from it, for this driver:

- ``test_twin_conformance[<check>]``: robot_models' ``CAMERA_RGBD`` conformance suite on ``RealSenseCameraPart`` over
  the firmware twin (rung D3's outside);
- ``test_recorded_sessions_replay_identically``: every real conf session in ``docs/evidence/`` replays on a fresh
  firmware twin through this driver's own D2 harness (``driver_realsense.replay``): every accept / reject / clamp and
  read-back identical;
- ``test_a_doctored_recording_fails_the_replay``: the replay can say no (the recording's last read-back doctored);
- ``test_a_twin_that_ignores_commands_fails_conformance``: a twin whose firmware never acts on a command
  (``FirmwareTwin.send``, the one door to ``firmware_twin.step``, replaced by a no-op) fails an acting check.
- ``test_inner_model_conformance[<check>]`` and ``test_an_inner_model_that_ignores_commands_fails_conformance``:
  robot_models' ``CAMERA_MODEL`` conformance suite on the physics behind the twin as a part (``FirmwareTwin.model_part``:
  ``CameraSettings`` + pose in, robot_msgs ``RgbdFrame`` out; robot_models PEP 0011), and that part made to ignore its
  commands held red. The twin itself calls the same physics through the stepped ``camera_model`` signature
  (``FirmwareTwin.sensor_model``, robot_models PEP 0013); robot_models' model rulers judge that in
  ``tests/test_stepped_sensor.py``.

- ``test_d1_*``: robot_drivers' D1 rung over ``driver_realsense.codec`` (robot_msgs <-> pyrealsense2's own values and
  back), when robot_drivers is installed (the registry's gate); skipped in this repo's own environment.

WHY the twin's scene is robot_models' ``IdealScene`` here: the rulers judge the firmware and the outside, not a
world; the test card is the cheapest scene that still develops a real frame (and needs no MuJoCo).
"""

from __future__ import annotations

import dataclasses
from pathlib import Path

from robot_models.interfaces import CAMERA_RGBD
from robot_models.interfaces.driver_rulers import DriverRulers
from robot_models.interfaces.driver_spec import DriverSpec, ignore_step

from driver_realsense import FirmwareTwin, IdealScene, PinholeCameraModel, replay
from driver_realsense.part import RealSenseCameraPart

EVIDENCE = Path(__file__).resolve().parents[1] / "docs" / "evidence"


def twin_part() -> RealSenseCameraPart:
    return RealSenseCameraPart("front_camera", FirmwareTwin(IdealScene(depth_m=0.5)))


def real_part() -> RealSenseCameraPart:
    """For the driver's own gated tests (DRIVER_REALSENSE_REAL=1); the rulers never open it."""

    return RealSenseCameraPart("front_camera", backend="real")


def replay_on_a_fresh_twin(path: Path) -> list[replay.Mismatch]:
    """This driver's D2 harness: the session's steps on a new firmware twin of the recorded product."""

    header, steps = replay.load(path)
    return replay.replay(steps, FirmwareTwin(IdealScene(), product=header["device"]["model"]))


def replay_a_doctored_recording() -> list[replay.Mismatch]:
    """The first real session with its last read-back claiming what the camera never said (emitter back on)."""

    header, steps = replay.load(sorted(EVIDENCE.glob("*.jsonl"))[0])
    doctored = [dict(step) for step in steps]
    doctored[-1] = {**doctored[-1], "reply": {"depth": {"emitter_enabled": True}}}
    return replay.replay(doctored, FirmwareTwin(IdealScene(), product=header["device"]["model"]))


def inner_model_part():
    """The physics behind the firmware twin, as the twin builds it: robot_models' CAMERA_MODEL part over the test card
    at the default 640x480 colour stream (the D435's exposure response)."""

    return FirmwareTwin(IdealScene(depth_m=0.5)).model_part(640, 480)


def optics_the_pinhole_cannot_render():
    """A fisheye calibration (``equidistant``): the pinhole model renders plumb_bob only, so ``configure`` refuses it
    with nothing changed (the inner case's refusal; a whole-value ``CameraInfo`` has no unset field to derive one)."""

    from robot_msgs.sensor import CameraInfo

    lens = PinholeCameraModel.ideal(640, 480)
    return CameraInfo(width=640, height=480, k=[[lens.fx, 0.0, lens.cx], [0.0, lens.fy, lens.cy], [0.0, 0.0, 1.0]],
                      distortion_model="equidistant", d=[0.1, 0.01, 0.0, 0.0])


SPEC = DriverSpec(
    name="driver_realsense",
    contract=CAMERA_RGBD,
    parts={"twin": twin_part, "real": real_part},
    replay_bundle=EVIDENCE,
    replay=replay_on_a_fresh_twin,
    doctored_replay=replay_a_doctored_recording,
    mutate_twin=ignore_step("driver.send"),
    inner=inner_model_part,  # inner_contract defaults from the camera outside: CAMERA_MODEL
    inner_refused=optics_the_pinhole_cannot_render(),
)


def d1_codec():
    """``DriverSpec.messages``: this driver's D1 codec (``driver_realsense.codec.codec``), or None where robot_drivers (the
    rulers' package, not a runtime dependency) is not installed.

    WHY optional: this repo's own environment pins a robot_models whose DriverSpec predates ``messages``; the registry's
    gate (``robot-drivers status --run``) runs these rulers with robot_drivers on top, where D1 is judged."""

    try:
        from driver_realsense.codec import codec  # noqa: PLC0415
        return codec()
    except ModuleNotFoundError as missing:
        if (missing.name or "").split(".")[0] != "robot_drivers":
            raise
        return None


if "messages" in {field.name for field in dataclasses.fields(DriverSpec)}:
    SPEC = dataclasses.replace(SPEC, messages=d1_codec())


class TestRealSenseRulers(DriverRulers):
    spec = SPEC
