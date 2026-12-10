"""Twin-specific behavior: the parts of the model the contract can't pin
against an arbitrary real-world scene (auto-algorithm convergence,
projector physics, determinism, frame pacing under long exposure)."""

import numpy as np
import pytest

from driver_realsense import RealSenseDigitalTwin, RgbdConfig, measure_fps, settle

MANUAL = RgbdConfig().manual()


def test_auto_exposure_converges_near_target_luma(twin):
    twin.start(RgbdConfig())
    frame = settle(twin, frames=30)
    # Converged: the reported exposure stops moving.
    follow_up = settle(twin, frames=3)
    assert follow_up.actual_exposure == pytest.approx(frame.actual_exposure, rel=0.05)
    # And the image is neither crushed nor blown out.
    assert 0.15 < follow_up.mean_luma < 0.75


def test_auto_white_balance_estimates_neutral_scene(twin):
    twin.start(RgbdConfig())
    settle(twin, frames=20)
    estimate = twin.read_back().color.white_balance_k
    assert 3800.0 <= estimate <= 5400.0


def test_same_seed_same_config_is_deterministic(shared_scene):
    def run():
        twin = RealSenseDigitalTwin(shared_scene, seed=123)
        shared_scene.reset()
        twin.start(MANUAL)
        frame = twin.capture()
        return frame

    first, second = run(), run()
    assert np.array_equal(first.rgb, second.rgb)
    assert np.array_equal(first.depth_m, second.depth_m)


def test_emitter_off_loses_depth_coverage(twin):
    twin.start(MANUAL)
    with_projector = settle(twin, frames=4).valid_depth_fraction
    twin.apply(MANUAL.with_depth(emitter_enabled=False))
    without_projector = settle(twin, frames=4).valid_depth_fraction
    assert without_projector < with_projector


def test_frameset_rate_holds_under_long_manual_exposure(twin):
    # Matches the measured real behavior: aligned framesets keep the
    # configured rate even when color integration exceeds the interval.
    twin.start(MANUAL.with_color(exposure=1000.0))
    fps = measure_fps(twin, frames=10, warmup=2)
    assert 24.0 < fps < 36.0


def test_frameset_rate_holds_on_a_calibrated_mount_without_opengl():
    """A twin over a calibration (``model=`` + a ``camera_pose`` mount) keeps 30 fps on the CPU ray cast alone (the
    sandbox's fallback, and any box with no GL context). Measured before the fix: 18 fps (a mounted scene ray cast on
    one thread, ~34 ms a 640x480 frame)."""

    from driver_realsense.mujoco_scene import OwnedMujocoScene, optical_pose

    mount = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 1.0, -1.5], [0.0, -1.0, 0.0, 0.45], [0.0, 0.0, 0.0, 1.0]])
    scene = OwnedMujocoScene(camera_pose=optical_pose(mount), backend="raycast")
    twin = RealSenseDigitalTwin(scene, model=scene.default_camera(640, 480))
    twin.start(MANUAL)
    fps = measure_fps(twin, frames=20, warmup=5)
    twin.stop()
    assert 24.0 < fps < 36.0, f"configured 30 fps, measured {fps:.1f}"


def test_twin_always_reports_actual_exposure_under_ae(twin):
    # Richer than the real firmware (which drops the metadata under AE):
    # the twin's frames always carry the exposure that produced them.
    twin.start(RgbdConfig())
    frame = settle(twin, frames=10)
    assert frame.actual_exposure is not None
    assert 1.0 <= frame.actual_exposure <= 10000.0


def test_stream_shape_change_via_apply_restarts(twin):
    twin.start(MANUAL)
    assert twin.capture().rgb.shape == (480, 640, 3)
    twin.apply(MANUAL.with_color(width=424, height=240, fps=30))
    assert twin.capture().rgb.shape == (240, 424, 3)


def test_description_reports_twin_identity_and_intrinsics(twin):
    twin.start(MANUAL)
    description = twin.description
    assert description.kind == "digital-twin-d435"
    intrinsics = description.color_intrinsics
    assert intrinsics is not None and intrinsics.width == 640
    # fovy 42 degrees -> fy = 240 / tan(21 deg) ~= 625 px.
    assert intrinsics.fy == pytest.approx(625.0, rel=0.02)
