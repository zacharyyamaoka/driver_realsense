"""The firmware twin pushes on its physics through robot_models' ``camera_model`` signature (robot_models PEP 0013).

WHY (Zach, 2026-12-10: the inside contract is "a plain function or callable, something going in and something coming
out"): each frame the twin calls a stepped camera model, ``sensor(settings, pose, dt_s=1/fps) -> RgbdFrame``, with the
exposure and gain its firmware chose (robot_msgs ``CameraSettings``) and ``pose=None`` (the scene's own camera) as two
ports. No ``CameraCommand`` bundle (deprecated in robot_msgs 0.34.0). The model is :class:`PinholeSensor`, robot_models'
``SteppedCamera`` over the twin's whole ``PinholeCameraModel`` (its exposure response travels with it, which
``CameraInfo`` cannot carry). robot_models' own model rulers (``ModelCase`` / ``run_model_case``) judge it, and say no
to one that ignores its exposure.
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest
from robot_models.interfaces.conformance import ModelCase, run_model_case
from robot_models.interfaces.signatures import SteppedCamera, camera_model, conforms
from robot_models.sensors.camera_model import PinholeCameraModel
from robot_msgs.sensor import CameraInfo, CameraSettings, RgbdFrame

from driver_realsense import IdealScene, RgbdConfig
from driver_realsense.firmware_twin import D435_EXPOSURE_RESPONSE, FirmwareTwin, frame_exposure, sensor_settings
from driver_realsense.sensor_model import PinholeSensor


def started_twin(config: RgbdConfig | None = None, **others) -> FirmwareTwin:
    twin = FirmwareTwin(IdealScene(depth_m=0.5), seed=0, **others)
    twin.start(config if config is not None else RgbdConfig().manual())
    return twin


def the_twins_sensor() -> PinholeSensor:
    """The physics behind the twin at the default 640x480 colour stream, as the twin builds it."""

    return FirmwareTwin(IdealScene(depth_m=0.5)).sensor_model(640, 480)


def test_the_sensor_conforms_to_the_camera_model_signature():
    assert conforms(PinholeSensor, camera_model)
    sensor = the_twins_sensor()
    assert isinstance(sensor, SteppedCamera)
    assert sensor.model.exposure_response == D435_EXPOSURE_RESPONSE, "the whole pinhole, exposure response included"


@pytest.mark.parametrize("check", ["model_signature", "model_output", "model_physics"])
def test_robot_models_model_rulers_pass_the_twins_sensor(check):
    case = ModelCase("driver_realsense sensor", camera_model, the_twins_sensor, dt_s=1 / 30)
    outcome = next(outcome for outcome in run_model_case(case) if outcome.check == check)
    assert outcome.result == "pass", outcome


def test_a_sensor_that_ignores_its_exposure_fails_the_rulers():
    class IgnoresExposure(PinholeSensor):
        def __call__(self, settings: CameraSettings, pose, /, *, dt_s: float) -> RgbdFrame:
            return super().__call__(CameraSettings(exposure_time=0.004), pose, dt_s=dt_s)

    def mutant() -> PinholeSensor:
        sensor = the_twins_sensor()
        return IgnoresExposure.of(sensor.model, sensor.scene)

    case = ModelCase("ignores exposure", camera_model, mutant, dt_s=1 / 30)
    verdicts = {outcome.check: outcome.result for outcome in run_model_case(case)}
    assert verdicts["model_physics"] == "fail", verdicts


def test_each_frame_is_one_call_with_settings_and_pose_as_two_ports(monkeypatch):
    calls = []
    original = PinholeSensor.__call__

    def recording(self, settings, pose, /, *, dt_s):
        calls.append((settings, pose, dt_s))
        return original(self, settings, pose, dt_s=dt_s)

    monkeypatch.setattr(PinholeSensor, "__call__", recording)
    config = RgbdConfig()  # auto exposure: a new exposure every frame
    twin = started_twin(config)
    expected = []
    for _ in range(3):
        expected.append(sensor_settings(frame_exposure(twin.state, twin.state.config.color), config.color.gain))
        twin._develop(twin.state.config, twin.scene, timestamp_s=0.0)
    twin.stop()
    assert [settings for settings, _, _ in calls] == expected
    assert all(isinstance(settings, CameraSettings) and pose is None for settings, pose, _ in calls)
    assert all(dt_s == pytest.approx(1 / config.color.fps) for _, _, dt_s in calls), "one frame period per call"


def test_no_deprecated_camera_command_is_built():
    twin = started_twin(RgbdConfig())
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        for _ in range(2):
            twin._develop(twin.state.config, twin.scene, timestamp_s=0.0)
    twin.stop()
    import driver_realsense.firmware_twin as firmware_twin

    assert not hasattr(firmware_twin, "CameraCommand")


def test_the_sensor_renders_what_the_camera_model_part_renders():
    """Same pixels as robot_models' CAMERA_MODEL part over the same optics and scene (the 0.8.0 path)."""

    from robot_models.interfaces.camera_model import camera_model_part

    optics = PinholeCameraModel.ideal(640, 480, exposure_response=D435_EXPOSURE_RESPONSE)
    scene = IdealScene(depth_m=0.5)
    settings = sensor_settings(166.0, 64.0)
    sensor = PinholeSensor.of(optics, scene)
    part = camera_model_part(optics, scene, name="color")
    part.command(settings, None)
    expected = part.read()
    frame = sensor(settings, None, dt_s=1 / 30)
    assert frame.color.data.tobytes() == expected.color.data.tobytes()
    assert frame.depth.data.tobytes() == expected.depth.data.tobytes()


def test_a_stream_size_change_builds_the_sensor_at_the_new_optics():
    lens = PinholeCameraModel(1920, 1080, 1367.85, 1367.81, 961.95, 531.22,
                              distortion=(0.1, -0.05, 0.001, 0.0, 0.0), exposure_response=300.0)
    twin = FirmwareTwin(IdealScene(depth_m=0.7), model=lens, seed=0)
    twin.start(RgbdConfig().manual().with_color(width=640, height=360))
    twin._develop(twin.state.config, twin.scene, timestamp_s=0.0)
    assert twin.sensor_model(640, 360).model == lens.scaled_to(640, 360)
    kept = twin.sensor_model(640, 360)
    twin._develop(twin.state.config, twin.scene, timestamp_s=0.0)
    assert twin.sensor_model(640, 360) is kept, "one sensor per stream size, kept frame to frame"
    twin.apply(RgbdConfig().manual().with_color(width=1280, height=720))
    frame = twin._develop(twin.state.config, twin.scene, timestamp_s=0.0)
    assert twin.sensor_model(1280, 720).model == lens.scaled_to(1280, 720)
    assert frame.rgb.shape == (720, 1280, 3)
    twin.stop()


def test_the_optics_port_is_camera_info():
    sensor = the_twins_sensor()
    assert isinstance(sensor.optics, CameraInfo) and (sensor.optics.width, sensor.optics.height) == (640, 480)
    assert np.allclose(np.asarray(sensor.optics.k), [[sensor.model.fx, 0, sensor.model.cx],
                                                     [0, sensor.model.fy, sensor.model.cy], [0, 0, 1]])
