"""The firmware twin talks to its physics through robot_models' inner seam, ``CAMERA_MODEL`` (robot_models PEP 0011).

WHY (Zach, 2026-12-10: "just like there is the contract between the outside world and the model there is a contract
between the driver and the physics model. That allows us to just switch in and out the model and the driver doesn't
care"): the twin calls its camera model with a robot_msgs ``CameraConfig`` (the exposure the firmware chose) and the
camera pose as two ports (robot_models PEP 0013, 2026-12-10: the 0.8.0 ``CameraCommand`` bundle is deprecated; this file
follows that rename, every assertion kept) and reads a robot_msgs ``RgbdFrame`` (linear float colour + metric depth); it never calls the model's ``render`` itself. Its ISP,
AE / AWB and depth processing stay in the twin (software). Frames are byte-identical to the direct-render path
(tests/test_isp_parity.py, unedited, holds the ISP; :func:`test_frames_match_the_direct_render_path` holds the seam).
"""

from __future__ import annotations

import numpy as np
import pytest
from robot_models.interfaces.camera_model import CAMERA_MODEL, CameraModelBehindContract, CameraModelPart
from robot_models.sensors.camera_model import PinholeCameraModel
from robot_msgs.sensor import CameraInfo, CameraConfig, RgbdFrame

from driver_realsense import IdealScene, RgbdConfig, isp
from driver_realsense.firmware_twin import FirmwareTwin, auto_step, frame_exposure, sensor_settings
from driver_realsense.noise_ahead import NoiseAhead
from driver_realsense.sensor_model import PinholeSensor


@pytest.fixture
def commands(monkeypatch) -> list[tuple[CameraConfig, object]]:
    """Every (settings, pose) any camera model the twin holds receives, in order."""

    seen: list[tuple[CameraConfig, object]] = []
    original = PinholeSensor.__call__

    def recording(self, settings, pose, /, *, dt_s):
        seen.append((settings, pose))
        return original(self, settings, pose, dt_s=dt_s)

    monkeypatch.setattr(PinholeSensor, "__call__", recording)
    return seen


def started_twin(config: RgbdConfig | None = None, **others) -> FirmwareTwin:
    twin = FirmwareTwin(IdealScene(depth_m=0.5), seed=0, **others)
    twin.start(config if config is not None else RgbdConfig().manual())
    return twin


def test_the_twin_holds_its_physics_as_a_camera_model_part():
    twin = started_twin()
    part = twin.model_part(640, 480)
    assert isinstance(part, CameraModelPart) and isinstance(part, CameraModelBehindContract)
    assert CAMERA_MODEL.settings_type is CameraInfo and CAMERA_MODEL.read_type is RgbdFrame
    assert part.model == twin.optics(640, 480), "the part renders through the optics the twin chose"
    assert part.scene is twin.scene
    assert twin.model_part(640, 480) is part, "one part per scene, reused frame to frame"
    twin.stop()


def test_each_frame_is_one_camera_command_at_the_firmwares_exposure_and_gain(commands, monkeypatch):
    rendered_outside_a_part = []
    original_render = PinholeCameraModel.render

    def render(self, scene, settings, camera_pose=None, **storage):  # storage: robot_models 0.9.1's dtype=
        inside = any(frame.f_code.co_name == "__call__" and isinstance(frame.f_locals.get("self"), PinholeSensor)
                     for frame in _stack())
        if not inside:
            rendered_outside_a_part.append(settings)
        return original_render(self, scene, settings, camera_pose, **storage)

    monkeypatch.setattr(PinholeCameraModel, "render", render)
    config = RgbdConfig()  # auto exposure: the firmware picks a new exposure every frame
    twin = started_twin(config)
    expected = []
    for _ in range(4):
        expected.append(sensor_settings(frame_exposure(twin.state, twin.state.config.color), config.color.gain))
        twin._develop(twin.state.config, twin.scene, timestamp_s=0.0)
    twin.stop()
    assert len(commands) == 4, "one camera model call per frame"
    assert all(isinstance(settings, CameraConfig) and pose is None for settings, pose in commands)
    assert [settings for settings, _ in commands] == expected
    assert rendered_outside_a_part == [], "the twin never renders the model itself; the camera model does"


def _stack():
    import inspect

    return [record.frame for record in inspect.stack(0)]


def test_frames_match_the_direct_render_path():
    """The seam moves no byte: the same twin, seed and scene developed from ``model.render`` directly."""

    config = RgbdConfig()
    twin = started_twin(config)
    reference = FirmwareTwin(IdealScene(depth_m=0.5), seed=0)
    reference.start(config)
    noise = NoiseAhead(np.random.default_rng(0))
    for _ in range(3):
        frame = twin._develop(twin.state.config, twin.scene, timestamp_s=0.0)
        color = reference.state.config.color
        optics = reference.optics(color.width, color.height)
        exposure = frame_exposure(reference.state, color)
        render = optics.render(reference.scene, sensor_settings(exposure, color.gain))
        sensor_linear = np.asarray(render.pixels, dtype=np.float32)
        reference.state, exposure, white_balance_k = auto_step(reference.state, sensor_linear, color)
        draws = noise.frame_noise(color.height, color.width)
        rgb = isp.develop_color(sensor_linear, color, white_balance_k=white_balance_k, rng=draws)
        depth_m = isp.depth_pipeline(render.depth_m, reference.state.config.depth, optics.fx, rng=draws)
        assert frame.actual_exposure == exposure
        assert frame.rgb.tobytes() == rgb.tobytes()
        assert frame.depth_m.tobytes() == depth_m.tobytes()
    noise.stop()
    twin.stop()
    reference.stop()


def test_a_stream_size_change_reconfigures_the_parts_optics_with_camera_info():
    lens = PinholeCameraModel(1920, 1080, 1367.85, 1367.81, 961.95, 531.22,
                              distortion=(0.1, -0.05, 0.001, 0.0, 0.0), exposure_response=300.0)
    twin = FirmwareTwin(IdealScene(depth_m=0.7), model=lens, seed=0)
    twin.start(RgbdConfig().manual().with_color(width=640, height=360))
    twin._develop(twin.state.config, twin.scene, timestamp_s=0.0)
    part = twin.model_part(640, 360)
    assert part.model == lens.scaled_to(640, 360)
    twin.apply(RgbdConfig().manual().with_color(width=1280, height=720))
    frame = twin._develop(twin.state.config, twin.scene, timestamp_s=0.0)
    assert twin.model_part(1280, 720) is part, "the same part, configured with new optics (CameraInfo)"
    assert part.model == lens.scaled_to(1280, 720)
    assert part.settings().width == 1280 and part.settings().height == 720
    assert frame.rgb.shape == (720, 1280, 3)
    twin.stop()


def test_a_snapshot_is_drawn_through_a_camera_model_part_too(commands):
    class SnapshotScene:
        """IdealScene whose ``at(snapshot)`` is the card at the snapshot's distance (a stand-in world)."""

        def __init__(self):
            self.inner = IdealScene(depth_m=0.5)

        def look(self, camera, camera_pose=None):
            return self.inner.look(camera, camera_pose)

        def at(self, snapshot):
            return IdealScene(depth_m=0.5 + snapshot.time_s)

    from driver_realsense.records import WorldSnapshot

    twin = FirmwareTwin(SnapshotScene(), seed=0)
    twin.start(RgbdConfig().manual())
    frame = twin.capture_snapshot(WorldSnapshot(time_s=0.25, qpos=np.zeros(1)))
    twin.stop()
    assert len(commands) == 1
    assert frame.timestamp_s == 0.25
    valid = frame.depth_m[frame.depth_m > 0]
    assert abs(float(np.median(valid)) - 0.75) < 0.01, "the snapshot's world, not the live one"


def test_the_driver_spec_declares_the_inner_seam():
    from test_driver_rulers import SPEC

    assert SPEC.inner is not None
    assert SPEC.inner_contract is CAMERA_MODEL
    assert isinstance(SPEC.inner(), CameraModelPart)


# WHY (2026-12-12, Zach): a twin must move its own model. The part shows the very sensor its frames come from as
# `model` and the adapter that pushes on it as `inner`; a real camera's part shows neither.
def test_the_parts_model_is_the_sensor_every_frame_is_rendered_by():
    from driver_realsense.part import RealSenseCameraPart

    part = RealSenseCameraPart("front_camera", FirmwareTwin(IdealScene(depth_m=0.5)))
    try:
        model, inner = part.model, part.inner
        assert isinstance(model, PinholeSensor) and inner.model is model
        assert inner.read() is None, "nothing rendered before the first read"
        part.configure(CameraConfig(auto_exposure=False, exposure_time=0.002))
        part.read()
        frame = inner.read()
        assert isinstance(frame, RgbdFrame) and part.model is model and part.inner is inner
        assert model.time_s > 0.0, "the frame was rendered by this sensor, not a second one"
    finally:
        part.close()


def test_a_real_parts_driver_shows_no_model_to_the_ruler():
    from driver_realsense.part import RealSenseCameraPart

    class RealLike:  # a non-twin backend (the real driver's shape, its product word in `model`); opens no device
        model = "D435"

        def read_back(self):
            return RgbdConfig().manual()

    part = RealSenseCameraPart("front_camera", RealLike())
    assert not part.simulated
    assert getattr(part, "model", None) is None and getattr(part, "inner", None) is None
