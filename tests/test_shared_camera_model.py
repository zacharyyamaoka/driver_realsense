"""R7b acceptance: the D435 twin over the shared CameraModel, and a camera on an external clock.

Brief: src/dev/bam_rig_loop/briefs/R7b.md. Design: reports/media/sim-first-design-2026-10-02/
design-camera-kinsim.md, sections 3, 4, 6 (traps 2, 9, 10, 11) and CAM-5.

What is pinned here (the new API is imported inside each test, so one missing piece fails one
test):

* ``MuJoCoRgbdScene(..., camera_model=CameraModel)`` renders what
  ``generic_rgbd_camera.PoseRenderer`` renders for the same qpos: RGB within 1 LSB, depth within
  1e-6 m on every pixel, with matched multisampling (colour as PoseRenderer's colour, depth
  single-sample) and depth 0 where nothing is hit. That holds for the paced path (``render(t)``
  steps the scene's own MjData, the image must show the qpos it stepped to) and for
  ``render_snapshot(WorldSnapshot)``, which never steps and never touches the scene's own MjData.
* The packaged default scene (fovy camera, no CameraModel) reports the intrinsics it renders: the
  OpenCV principal point ((W-1)/2, (H-1)/2), not W/2 (trap 2).
* ``Intrinsics`` gains defaulted ``model`` / ``coeffs`` (additive) and
  ``Intrinsics.from_realsense`` copies a pyrealsense2 intrinsics object exactly (a device-less
  ``rs.intrinsics()`` and a duck-typed fake; no device is ever opened).
* ``RealSenseDigitalTwin.capture_snapshot(WorldSnapshot)`` is the unpaced exposure on an external
  clock: the frame is stamped with the snapshot's exposure time, never sleeps, never steps
  physics. A pendulum plant stepped by 100 Hz servo ticks under R4's time model (whole physics
  steps up to the injected clock's present; nothing moves between clock readings) is observed by a
  30 fps camera whose exposures are scheduled on the same clock: frame times are the exposure
  times whatever the servo rate, and the plant's trajectory is bitwise the same with and without
  the camera.

WHY the R4 runner itself is not imported: driver_realsense cannot depend on traj_integration_tests or
bam_sim (dependency direction). The R4 time model is reproduced here in a few lines; the end-to-end
wiring of a camera into ``run_real_trajectory`` belongs to traj_integration_tests.

Run from driver_realsense's own uv project (the sim/test extra needs ``generic-rgbd-camera[mujoco]``):

    cd ~/driver_realsense
    env -u VIRTUAL_ENV MUJOCO_GL=egl uv run --extra test pytest -q tests/test_shared_camera_model.py
"""

from __future__ import annotations

import math
import os
import types
from fractions import Fraction
from pathlib import Path

# WHY before mujoco is imported: EGL keeps rendering GPU-backed and display-free; a caller-set
# MUJOCO_GL (osmesa on a GPU-less box) still wins.
os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

from driver_realsense import Intrinsics, RgbdConfig, SensorNotStartedError  # noqa: E402
from driver_realsense.mujoco_scene import DEFAULT_SCENE_PATH, MuJoCoRgbdScene  # noqa: E402

# The plant owner's own handles on MuJoCo stepping, bound before any test patches the module
# attributes to raise: the plant may step, the camera may not.
PLANT_STEP = mujoco.mj_step
STEPPING_ENTRY_POINTS = ("mj_step", "mj_step1", "mj_step2", "mj_RungeKutta")

WIDTH, HEIGHT = 640, 480
PHYSICS_DT_S = 0.002
RGB_TOLERANCE_LSB = 1
DEPTH_TOLERANCE_M = 1e-6

# A 1-DOF pendulum cell. The camera named "rgbd" in the MJCF is a DECOY (overhead, fovy 90): a scene
# built with a CameraModel must take pose and intrinsics from the model, not from the MJCF. The back
# wall is low enough that the top rows see nothing, so "depth 0 = nothing hit" is exercised too.
PENDULUM_CELL_XML = f"""
<mujoco model="r7b_pendulum_cell">
  <compiler angle="radian" autolimits="true"/>
  <option timestep="{PHYSICS_DT_S}" gravity="0 0 -9.81" integrator="implicitfast"/>
  <visual>
    <global offwidth="{WIDTH}" offheight="{HEIGHT}"/>
    <map znear="0.05" zfar="8"/>
    <headlight ambient="0.35 0.35 0.35" diffuse="0.55 0.55 0.55" specular="0 0 0"/>
  </visual>
  <worldbody>
    <light name="key" pos="0.6 -0.8 2.2" dir="-0.25 0.35 -1" diffuse="0.6 0.6 0.6"/>
    <geom name="floor" type="box" pos="0 0 -0.05" size="2.5 2.5 0.05" rgba="0.30 0.32 0.36 1"/>
    <geom name="back_wall" type="box" pos="0 0.9 0.45" size="2.5 0.04 0.45"
          rgba="0.52 0.50 0.46 1"/>
    <geom name="post" type="box" pos="0 0.08 0.36" size="0.02 0.02 0.36" rgba="0.60 0.62 0.66 1"/>
    <body name="pendulum" pos="0 0 0.72">
      <joint name="hinge" type="hinge" axis="0 1 0" damping="0.002"/>
      <geom name="rod" type="capsule" fromto="0 0 0 0 0 -0.32" size="0.008"
            rgba="0.75 0.75 0.78 1" mass="0.04"/>
      <geom name="bob" type="sphere" pos="0 0 -0.32" size="0.05" rgba="0.85 0.22 0.12 1"
            mass="1.0"/>
      <geom name="tick_mark" type="box" pos="0.05 -0.03 -0.32" size="0.02 0.004 0.02"
            rgba="0.10 0.55 0.85 1" mass="0.001"/>
    </body>
    <camera name="rgbd" pos="0 0 3.5" fovy="90"/>
  </worldbody>
  <actuator>
    <motor name="servo" joint="hinge" ctrlrange="-6 6"/>
  </actuator>
  <keyframe>
    <key name="released" qpos="1.0"/>
  </keyframe>
</mujoco>
"""

# WHY an anisotropic, off-centre K: a near-centred square K hides principal-point sign slips and
# fx/fy swaps (trap 1). Off the OpenCV centre (319.5, 239.5) by +19.2 / -13.2 px, 12 % anisotropic.
CAMERA_K = {"width": WIDTH, "height": HEIGHT, "fx": 560.0, "fy": 500.0, "cx": 338.7, "cy": 226.3}
CAMERA_POSITION = (0.25, -1.6, 0.9)
CAMERA_TARGET = (0.0, 0.0, 0.45)


# --------------------------------------------------------------------------- helpers (the ruler)


def look_at_optical(position, target, up=(0.0, 0.0, 1.0)) -> np.ndarray:
    """T_world_optical: +z forward, +x image right, +y image down (OpenCV / ROS optical frame)."""

    position = np.asarray(position, dtype=float)
    forward = np.asarray(target, dtype=float) - position
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, np.asarray(up, dtype=float))
    right /= np.linalg.norm(right)
    down = np.cross(forward, right)
    transform = np.eye(4)
    transform[:3, :3] = np.column_stack((right, down, forward))
    transform[:3, 3] = position
    return transform


def camera_model():
    from generic_rgbd_camera.model import CameraModel

    mount = look_at_optical(CAMERA_POSITION, CAMERA_TARGET)
    return CameraModel(**CAMERA_K, T_parent_optical=tuple(mount.ravel()))


def integration_state(model, data) -> np.ndarray:
    """MuJoCo's complete integration state (time, qpos, qvel, act, warmstart, ctrl, mocap, ...)."""

    signature = mujoco.mjtState.mjSTATE_INTEGRATION
    state = np.empty(mujoco.mj_stateSize(model, signature))
    mujoco.mj_getState(model, data, state, signature)
    return state


def parity_report(rgb, depth, reference) -> dict:
    """Disagreement between an (rgb, depth) pair and a PoseRenderer frame, over every pixel."""

    rgb = np.asarray(rgb)
    depth = np.asarray(depth)
    assert rgb.shape == reference.rgb.shape and rgb.dtype == np.uint8, (rgb.shape, rgb.dtype)
    assert depth.shape == reference.depth_m.shape, (depth.shape, reference.depth_m.shape)
    rgb_error = np.abs(rgb.astype(np.int16) - reference.rgb.astype(np.int16)).max(axis=2)
    depth_error = np.abs(depth.astype(np.float64) - reference.depth_m.astype(np.float64))
    return {
        "rgb_max_lsb": int(rgb_error.max()),
        "rgb_pixels_over_1_lsb": int(np.count_nonzero(rgb_error > RGB_TOLERANCE_LSB)),
        "depth_max_m": float(depth_error.max()),
        "depth_pixels_over_1um": int(np.count_nonzero(depth_error > DEPTH_TOLERANCE_M)),
        "nothing_hit_disagree": int(np.count_nonzero((depth == 0) != (reference.depth_m == 0))),
    }


def assert_parity(rgb, depth, reference, label: str) -> dict:
    report = parity_report(rgb, depth, reference)
    assert report["rgb_max_lsb"] <= RGB_TOLERANCE_LSB, (
        f"{label}: RGB differs from PoseRenderer: {report}"
    )
    assert report["depth_max_m"] <= DEPTH_TOLERANCE_M, (
        f"{label}: depth differs from PoseRenderer: {report}"
    )
    assert report["nothing_hit_disagree"] == 0, (
        f"{label}: depth-0 (nothing hit) pixels differ: {report}"
    )
    return report


def assert_reference_is_not_vacuous(reference) -> None:
    """The reference must exercise surfaces AND nothing-hit pixels, or parity proves little."""

    hit_fraction = float(np.count_nonzero(reference.depth_m > 0) / reference.depth_m.size)
    assert 0.5 <= hit_fraction <= 0.99, (
        f"reference hits {hit_fraction:.3f} of pixels; the cell is mis-framed"
    )


class GlPassRecorder:
    """Every ``mjr_readPixels`` call, classified, with the sample count of the GL context used.

    WHY at the ``mjr_*`` seam and read off ``MjrContext.offSamples``: it is the sample count the GL
    buffer really has, on every backend. Numeric depth damage from MSAA shows on NVIDIA but not on
    llvmpipe (generic_rgbd_camera audit finding 7), so the numbers alone cannot prove the match.
    """

    def __init__(self, monkeypatch):
        self.reads: list[tuple[str, int]] = []
        self._segmented_render: dict[int, bool] = {}
        original_render, original_read = mujoco.mjr_render, mujoco.mjr_readPixels

        def recording_render(viewport, scn, con):
            self._segmented_render[id(con)] = bool(scn.flags[mujoco.mjtRndFlag.mjRND_SEGMENT])
            return original_render(viewport, scn, con)

        def recording_read(rgb, depth, viewport, con):
            if depth is not None:
                kind = "depth"
            elif self._segmented_render.get(id(con), False):
                kind = "segmentation"
            else:
                kind = "colour"
            self.reads.append((kind, int(con.offSamples)))
            return original_read(rgb, depth, viewport, con)

        monkeypatch.setattr(mujoco, "mjr_render", recording_render)
        monkeypatch.setattr(mujoco, "mjr_readPixels", recording_read)

    def samples(self, kind: str) -> set[int]:
        return {samples for read_kind, samples in self.reads if read_kind == kind}

    def clear(self) -> None:
        self.reads.clear()


def forbid_stepping(monkeypatch) -> list[str]:
    """Make every MuJoCo stepping entry point raise; the plant keeps its pre-bound PLANT_STEP."""

    calls: list[str] = []

    def forbidden(name):
        def raise_on_call(*args, **kwargs):
            calls.append(name)
            raise AssertionError(
                f"mujoco.{name} called by the camera: a frame must never advance physics"
            )

        return raise_on_call

    for name in STEPPING_ENTRY_POINTS:
        monkeypatch.setattr(mujoco, name, forbidden(name))
    return calls


def step_until(model, data, time_s: float) -> np.ndarray:
    """Step a private copy of the plant exactly the way ``MuJoCoRgbdScene.render`` does (while
    data.time < t); return the qpos one physics step before the last, for the stale-image mutant."""

    previous_qpos = data.qpos.copy()
    while data.time < time_s:
        previous_qpos = data.qpos.copy()
        PLANT_STEP(model, data)
    return previous_qpos


# --------------------------------------------------------------------------- fixtures


@pytest.fixture(scope="module")
def cell_path(tmp_path_factory) -> Path:
    path = tmp_path_factory.mktemp("r7b_cell") / "pendulum_cell.xml"
    path.write_text(PENDULUM_CELL_XML)
    return path


@pytest.fixture
def scene(cell_path):
    built = MuJoCoRgbdScene(cell_path, keyframe="released", camera_model=camera_model())
    built.prepare(WIDTH, HEIGHT)
    yield built
    built.close()


@pytest.fixture(scope="module")
def pose_renderer():
    from generic_rgbd_camera.render import PoseRenderer

    renderer = PoseRenderer(PENDULUM_CELL_XML, camera_model())
    yield renderer
    renderer.close()


def reference_frame(pose_renderer, qpos):
    return pose_renderer.render(qpos=np.asarray(qpos, dtype=float), channels=("rgb", "depth"))


# ------------------------------------------------------------------- (1) parity with PoseRenderer


def test_paced_render_shows_the_qpos_its_own_mjdata_stepped_to(scene, pose_renderer):
    """``render(t)`` steps the scene's own physics; the image must show the qpos it stepped to.

    Mutant guard: the image of the state ONE physics step earlier (what a renderer that skips
    mj_kinematics after mj_step draws: mj_step computes positions before it integrates) must miss
    the 1 LSB gate by far, so this test can fail on that bug.
    """

    plant_model = mujoco.MjModel.from_xml_string(PENDULUM_CELL_XML)
    plant_data = mujoco.MjData(plant_model)
    mujoco.mj_resetDataKeyframe(plant_model, plant_data, 0)
    exposure_s = 0.137
    one_step_stale_qpos = step_until(plant_model, plant_data, exposure_s)

    rgb, depth = scene.render(exposure_s)
    np.testing.assert_allclose(
        scene.data.qpos,
        plant_data.qpos,
        rtol=0,
        atol=1e-12,
        err_msg="the scene's own physics no longer steps like the MJCF it was given",
    )
    assert abs(float(scene.data.qvel[0])) > 1.0, (
        "the pendulum must be moving, or staleness is invisible"
    )

    reference = reference_frame(pose_renderer, scene.data.qpos.copy())
    assert_reference_is_not_vacuous(reference)
    assert_parity(rgb, depth, reference, "paced render(t)")

    stale = parity_report(rgb, depth, reference_frame(pose_renderer, one_step_stale_qpos))
    assert stale["rgb_pixels_over_1_lsb"] >= 30, (
        f"a one-step-stale image would pass the gate: {stale}"
    )


def test_snapshot_render_matches_pose_renderer_and_never_touches_the_scene_physics(
    scene, pose_renderer, monkeypatch
):
    from driver_realsense import WorldSnapshot

    stepping_calls = forbid_stepping(monkeypatch)
    state_before = integration_state(scene.model, scene.data)
    # WHY qpos far from the scene's own (1.0 rad at its keyframe): a snapshot render that draws the
    # live MjData instead of the snapshot cannot pass by coincidence.
    for exposure_s, hinge_rad in ((0.0123, -0.9), (0.4, 0.35), (0.81, 1.4)):
        snapshot = WorldSnapshot(time_s=exposure_s, qpos=np.array([hinge_rad]))
        rgb, depth = scene.render_snapshot(snapshot)
        reference = reference_frame(pose_renderer, [hinge_rad])
        assert_reference_is_not_vacuous(reference)
        assert_parity(rgb, depth, reference, f"render_snapshot(q={hinge_rad})")

    assert stepping_calls == []
    np.testing.assert_array_equal(
        integration_state(scene.model, scene.data),
        state_before,
        err_msg="render_snapshot changed the scene's own physics state",
    )


def test_snapshot_parity_holds_for_the_packaged_sort_cell():
    """Same contract on the packaged scene, whose own "rgbd" camera is a targetbody camera."""

    from generic_rgbd_camera.model import CameraModel
    from generic_rgbd_camera.render import PoseRenderer

    from driver_realsense import WorldSnapshot

    model = CameraModel(
        width=WIDTH,
        height=HEIGHT,
        fx=600.0,
        fy=560.0,
        cx=310.2,
        cy=251.7,
        T_parent_optical=tuple(look_at_optical((0.15, -1.5, 0.95), (0.0, 0.0, 0.22)).ravel()),
    )
    sort_cell = MuJoCoRgbdScene(camera_model=model)
    try:
        sort_cell.prepare(WIDTH, HEIGHT)
        qpos = sort_cell.data.qpos.copy()
        qpos[0] = 0.83  # the carousel's spin joint, somewhere the keyframe never put it
        rgb, depth = sort_cell.render_snapshot(WorldSnapshot(time_s=0.5, qpos=qpos))
        with PoseRenderer(DEFAULT_SCENE_PATH.read_text(), model) as renderer:
            reference = renderer.render(qpos=qpos, channels=("rgb", "depth"))
        assert_parity(rgb, depth, reference, "sort_cell render_snapshot")
    finally:
        sort_cell.close()


def test_scene_multisampling_matches_pose_renderer(scene, pose_renderer, monkeypatch):
    """Matched multisampling: colour as PoseRenderer's colour, depth single-sample (truth)."""

    from driver_realsense import WorldSnapshot

    recorder = GlPassRecorder(monkeypatch)
    reference_frame(pose_renderer, [0.3])
    pose_colour, pose_depth = recorder.samples("colour"), recorder.samples("depth")
    assert pose_colour and pose_depth == {0}, f"PoseRenderer's own passes changed: {recorder.reads}"

    recorder.clear()
    scene.render_snapshot(WorldSnapshot(time_s=0.0, qpos=np.array([0.3])))
    assert recorder.samples("colour") == pose_colour, (
        f"colour passes {recorder.reads} vs PoseRenderer {pose_colour}"
    )
    assert recorder.samples("depth") == {0}, (
        f"depth must be single-sample truth, got {recorder.reads}"
    )

    recorder.clear()
    scene.render(0.05)
    assert recorder.samples("colour") == pose_colour, f"paced colour passes {recorder.reads}"
    assert recorder.samples("depth") == {0}, (
        f"paced depth must be single-sample truth, got {recorder.reads}"
    )


def test_default_scene_reports_the_intrinsics_it_renders():
    """Trap 2: a fovy camera's principal point is the image centre, OpenCV ((W-1)/2, (H-1)/2).

    The ruler: PoseRenderer, given the reported K at the scene camera's own optical pose, must
    redraw the scene's RGB within 1 LSB and its depth within 1e-5 m (fovy and focal-pixel frusta
    differ by float rounding, measured 3.1e-6 m). Measured on today's W/2 report: 14 348 pixels
    over 1 LSB.
    """

    from generic_rgbd_camera.model import CameraModel
    from generic_rgbd_camera.render import PoseRenderer

    default_scene = MuJoCoRgbdScene()
    try:
        default_scene.prepare(WIDTH, HEIGHT)
        intrinsics = default_scene.intrinsics(WIDTH, HEIGHT)
        focal_px = (HEIGHT / 2.0) / math.tan(math.radians(42.0) / 2.0)  # sort_cell.xml: fovy="42"
        assert (intrinsics.ppx, intrinsics.ppy) == ((WIDTH - 1) / 2.0, (HEIGHT - 1) / 2.0), (
            intrinsics
        )
        assert intrinsics.fx == pytest.approx(
            focal_px, rel=1e-9
        ) and intrinsics.fy == pytest.approx(focal_px, rel=1e-9)

        rgb, depth = default_scene.render(0.0)  # data.time is 0 after reset: nothing steps
        camera_id = mujoco.mj_name2id(default_scene.model, mujoco.mjtObj.mjOBJ_CAMERA, "rgbd")
        mount = np.eye(4)
        mount[:3, :3] = default_scene.data.cam_xmat[camera_id].reshape(3, 3) @ np.diag(
            [1.0, -1.0, -1.0]
        )
        mount[:3, 3] = default_scene.data.cam_xpos[camera_id]
        reported = CameraModel(
            width=WIDTH,
            height=HEIGHT,
            fx=intrinsics.fx,
            fy=intrinsics.fy,
            cx=intrinsics.ppx,
            cy=intrinsics.ppy,
            T_parent_optical=tuple(mount.ravel()),
        )
        with PoseRenderer(DEFAULT_SCENE_PATH.read_text(), reported) as renderer:
            reference = renderer.render(
                qpos=default_scene.data.qpos.copy(), channels=("rgb", "depth")
            )
        report = parity_report(rgb, depth, reference)
        assert report["rgb_max_lsb"] <= RGB_TOLERANCE_LSB, report
        assert report["depth_max_m"] <= 1e-5, report
    finally:
        default_scene.close()


# --------------------------------------------------------------------------- Intrinsics (additive)


def test_intrinsics_model_and_coeffs_are_additive_and_default_to_no_distortion():
    positional = Intrinsics(640, 480, 600.0, 601.0, 320.5, 240.5)
    assert (positional.width, positional.height, positional.fx, positional.fy) == (
        640,
        480,
        600.0,
        601.0,
    )
    assert (positional.ppx, positional.ppy) == (320.5, 240.5)
    np.testing.assert_array_equal(
        positional.as_matrix(), [[600.0, 0.0, 320.5], [0.0, 601.0, 240.5], [0.0, 0.0, 1.0]]
    )
    assert positional.model == "none"
    assert all(coefficient == 0.0 for coefficient in positional.coeffs)
    distorted = Intrinsics(
        640,
        480,
        600.0,
        601.0,
        320.5,
        240.5,
        model="brown_conrady",
        coeffs=(0.1, -0.2, 0.001, 0.002, 0.05),
    )
    assert distorted.model == "brown_conrady" and tuple(distorted.coeffs) == (
        0.1,
        -0.2,
        0.001,
        0.002,
        0.05,
    )
    assert distorted != positional  # the lens is part of the record's identity


class _FakeDistortion:
    """pybind11's enum shape: ``.name`` and ``str() == 'distortion.<name>'``."""

    def __init__(self, name: str):
        self.name = name

    def __str__(self) -> str:
        return f"distortion.{self.name}"


def test_from_realsense_copies_a_fake_rs_intrinsics_exactly():
    # WHY odd values: ppx/ppy off the centre by non-half amounts, so a "fix" of +-0.5 px or a W/2
    # substitution on the way in is caught by exact equality.
    native = types.SimpleNamespace(
        width=1920,
        height=1080,
        fx=1367.8499755859375,
        fy=1367.81005859375,
        ppx=961.9500122070312,
        ppy=531.219970703125,
        model=_FakeDistortion("inverse_brown_conrady"),
        coeffs=[
            0.10000000149011612,
            -0.20000000298023224,
            0.0010000000474974513,
            0.0020000000949949026,
            0.05000000074505806,
        ],
    )
    intrinsics = Intrinsics.from_realsense(native)
    assert (intrinsics.width, intrinsics.height) == (1920, 1080)
    assert (intrinsics.fx, intrinsics.fy, intrinsics.ppx, intrinsics.ppy) == (
        native.fx,
        native.fy,
        native.ppx,
        native.ppy,
    )
    assert intrinsics.model == "inverse_brown_conrady"
    assert tuple(intrinsics.coeffs) == tuple(native.coeffs)


def test_from_realsense_copies_a_deviceless_pyrealsense2_intrinsics_exactly():
    rs = pytest.importorskip("pyrealsense2", reason="pyrealsense2 is in driver_realsense's test extra")
    native = rs.intrinsics()  # a plain SDK value: no context, no device, no pipeline
    native.width, native.height = 1280, 720
    native.fx, native.fy, native.ppx, native.ppy = 912.3, 911.7, 641.17, 362.83
    native.model = rs.distortion.brown_conrady
    native.coeffs = [0.12, -0.31, 0.0007, -0.0004, 0.09]
    intrinsics = Intrinsics.from_realsense(native)
    # The SDK stores float32; the record must hold exactly what the SDK reports, nothing re-derived.
    assert (intrinsics.fx, intrinsics.fy, intrinsics.ppx, intrinsics.ppy) == (
        native.fx,
        native.fy,
        native.ppx,
        native.ppy,
    )
    assert (intrinsics.width, intrinsics.height) == (1280, 720)
    assert intrinsics.model == "brown_conrady"
    assert tuple(intrinsics.coeffs) == tuple(native.coeffs)


def test_scene_with_a_camera_model_reports_its_k_exactly(scene):
    from driver_realsense import RealSenseDigitalTwin

    intrinsics = scene.intrinsics(WIDTH, HEIGHT)
    assert (intrinsics.fx, intrinsics.fy, intrinsics.ppx, intrinsics.ppy) == (
        CAMERA_K["fx"],
        CAMERA_K["fy"],
        CAMERA_K["cx"],
        CAMERA_K["cy"],
    )
    assert intrinsics.model == "none"  # MuJoCo draws an ideal pinhole
    twin = RealSenseDigitalTwin(scene, seed=7)
    twin.start(RgbdConfig().manual())
    assert twin.description.color_intrinsics == intrinsics


# --------------------------------------------------------------------------- the snapshot value


def test_world_snapshot_owns_its_qpos():
    """A snapshot is the world at its exposure time: stepping the live MjData must not move it."""

    from driver_realsense import WorldSnapshot

    plant_model = mujoco.MjModel.from_xml_string(PENDULUM_CELL_XML)
    plant_data = mujoco.MjData(plant_model)
    mujoco.mj_resetDataKeyframe(plant_model, plant_data, 0)
    snapshot = WorldSnapshot(time_s=0.25, qpos=plant_data.qpos)  # deliberately the live buffer
    for _ in range(20):
        PLANT_STEP(plant_model, plant_data)
    assert float(plant_data.qpos[0]) != 1.0, "the plant must have moved"
    assert snapshot.qpos.tolist() == [1.0]
    assert snapshot.time_s == 0.25


# ------------------------------------------------------------- (3) the camera on an external clock


class VirtualClock:
    """The injected clock of R4's runner (``RunClock.monotonic``), advanced by the timeline."""

    def __init__(self):
        self._now_s = 0.0

    def monotonic(self) -> float:
        return self._now_s

    def advance_to(self, time_s: float) -> None:
        assert time_s >= self._now_s, (time_s, self._now_s)
        self._now_s = time_s


class PendulumPlant:
    """R4's twin time model on a pendulum: on every look, integrate the whole physics steps that
    fit before the clock's present, under the command latched until then; between readings nothing
    moves. A 100 Hz-class servo latches a PD torque toward a slow sine at each tick."""

    CLOCK_TOLERANCE_S = 1e-9  # same tolerance R4's MoteusTwinHardware uses

    def __init__(self, clock: VirtualClock):
        self.clock = clock
        self.model = mujoco.MjModel.from_xml_string(PENDULUM_CELL_XML)
        self.data = mujoco.MjData(self.model)
        mujoco.mj_resetDataKeyframe(self.model, self.data, 0)
        self._origin_s = clock.monotonic()
        self._steps_done = 0

    def advance_to_present(self) -> None:
        elapsed_s = self.clock.monotonic() - self._origin_s
        steps_due = math.floor((elapsed_s + self.CLOCK_TOLERANCE_S) / self.model.opt.timestep)
        for _ in range(steps_due - self._steps_done):
            PLANT_STEP(self.model, self.data)
        self._steps_done = max(self._steps_done, steps_due)

    def servo_tick(self) -> None:
        self.advance_to_present()
        target_rad = 0.6 * math.sin(2.0 * math.pi * 0.7 * self.clock.monotonic())
        position_rad, velocity_rad_s = float(self.data.qpos[0]), float(self.data.qvel[0])
        self.data.ctrl[0] = np.clip(
            8.0 * (target_rad - position_rad) - 0.4 * velocity_rad_s, -6.0, 6.0
        )


# WHY 12.3 ms: on neither the servo grid nor the physics grid, and not the twin's own 1/30 cadence.
EXPOSURE_PHASE_S = Fraction(123, 10000)
CAMERA_FPS = 30
RUN_S = 1


def exposure_times() -> list[Fraction]:
    times, index = [], 0
    while EXPOSURE_PHASE_S + Fraction(index, CAMERA_FPS) < RUN_S:
        times.append(EXPOSURE_PHASE_S + Fraction(index, CAMERA_FPS))
        index += 1
    return times


def run_shared_clock(servo_rate_hz: int, *, twin=None):
    """One run on one clock: servo ticks at ``servo_rate_hz`` and (optionally) camera exposures at
    ``CAMERA_FPS``, interleaved in time order (at a shared instant the servo goes first). Exact
    Fractions order the events; the clock and every stamp carry the float of that Fraction."""

    from driver_realsense import WorldSnapshot

    clock = VirtualClock()
    plant = PendulumPlant(clock)
    events = [(Fraction(k, servo_rate_hz), 0, "servo") for k in range(servo_rate_hz * RUN_S)]
    if twin is not None:
        events += [(time_s, 1, "exposure") for time_s in exposure_times()]
    frames, exposures, servo_states, scene_states = [], [], [], []
    for time_s, _, kind in sorted(events):
        clock.advance_to(float(time_s))
        if kind == "servo":
            plant.servo_tick()
            servo_states.append((float(time_s), plant.data.qpos.copy(), plant.data.qvel.copy()))
            continue
        plant.advance_to_present()
        exposure_s = clock.monotonic()
        plant_before = integration_state(plant.model, plant.data)
        scene_before = integration_state(twin.scene.model, twin.scene.data)
        frame = twin.capture_snapshot(WorldSnapshot(time_s=exposure_s, qpos=plant.data.qpos))
        np.testing.assert_array_equal(integration_state(plant.model, plant.data), plant_before)
        scene_states.append(
            np.array_equal(integration_state(twin.scene.model, twin.scene.data), scene_before)
        )
        frames.append(frame)
        exposures.append(exposure_s)
    return {
        "frames": frames,
        "exposures": exposures,
        "servo_states": servo_states,
        "scene_unchanged": scene_states,
    }


def test_frames_are_stamped_at_exposure_times_independent_of_servo_ticks(scene, monkeypatch):
    from driver_realsense import RealSenseDigitalTwin

    stepping_calls = forbid_stepping(monkeypatch)

    def no_pacing(seconds):
        raise AssertionError(
            f"capture_snapshot slept {seconds} s: an exposure on an external clock is unpaced"
        )

    monkeypatch.setattr("time.sleep", no_pacing)

    def twin():
        built = RealSenseDigitalTwin(scene, seed=11)
        built.start(RgbdConfig().manual())
        return built

    at_100_hz = run_shared_clock(100, twin=twin())
    at_250_hz = run_shared_clock(250, twin=twin())
    without_camera = run_shared_clock(100)

    expected = [float(time_s) for time_s in exposure_times()]
    assert (
        len(expected) == 30
        and len(at_100_hz["servo_states"]) == 100
        and len(at_250_hz["servo_states"]) == 250
    )

    # Frame time IS the exposure time on the injected clock: not the twin's cadence, not the wall.
    for run in (at_100_hz, at_250_hz):
        stamps = [frame.timestamp_s for frame in run["frames"]]
        assert stamps == pytest.approx(expected, rel=0, abs=1e-12)
        assert [frame.frame_number for frame in run["frames"]] == list(range(1, 31))
        assert all(
            frame.rgb.shape == (HEIGHT, WIDTH, 3) and frame.depth_m.shape == (HEIGHT, WIDTH)
            for frame in run["frames"]
        )
    # ...and does not depend on the servo rate at all.
    assert [frame.timestamp_s for frame in at_100_hz["frames"]] == [
        frame.timestamp_s for frame in at_250_hz["frames"]
    ]

    # No frame advances physics: nothing stepped, the scene's own MjData never moved, and the
    # plant's trajectory at every servo tick is bitwise the one it has with no camera at all.
    assert stepping_calls == []
    assert all(at_100_hz["scene_unchanged"]) and all(at_250_hz["scene_unchanged"])
    assert len(without_camera["servo_states"]) == len(at_100_hz["servo_states"])
    for (time_a, qpos_a, qvel_a), (time_b, qpos_b, qvel_b) in zip(
        at_100_hz["servo_states"], without_camera["servo_states"], strict=True
    ):
        assert time_a == time_b
        np.testing.assert_array_equal(qpos_a, qpos_b)
        np.testing.assert_array_equal(qvel_a, qvel_b)

    # Ruler guards: this setup separates the right answer from the two plausible wrong ones.
    tick_quantized = [math.ceil(time_s * 100 - 1e-9) / 100 for time_s in expected]
    assert sum(abs(a - b) > 1e-3 for a, b in zip(tick_quantized, expected, strict=True)) >= 20, (
        "a tick-driven camera would pass"
    )
    own_cadence = [(index + 1) / CAMERA_FPS for index in range(len(expected))]
    assert all(abs(a - b) > 1e-3 for a, b in zip(own_cadence, expected, strict=True)), (
        "the twin's internal clock would pass"
    )


def test_capture_snapshot_draws_the_snapshot_not_the_live_state(scene, pose_renderer):
    """The frame shows the snapshot's world; the scene's live MjData (pendulum at +1.0 rad) is
    ignored.

    Judged on the pixels where the two worlds disagree (bob in one, background in the other),
    through the twin's ISP depth noise, so medians rather than exact values.
    """

    from driver_realsense import RealSenseDigitalTwin, WorldSnapshot

    live_qpos = scene.data.qpos.copy()
    assert live_qpos.tolist() == [1.0]
    snapshot_qpos = np.array([-1.0])
    twin = RealSenseDigitalTwin(scene, seed=3)
    twin.start(RgbdConfig().manual())
    frame = twin.capture_snapshot(WorldSnapshot(time_s=2.5, qpos=snapshot_qpos))
    assert frame.timestamp_s == 2.5

    snapshot_ideal = pose_renderer.render(qpos=snapshot_qpos, channels=("depth", "segmentation"))
    live_ideal = pose_renderer.render(qpos=live_qpos, channels=("depth", "segmentation"))
    bob = pose_renderer.drawable_ids.index("bob")
    disagree = (snapshot_ideal.segmentation == bob) ^ (live_ideal.segmentation == bob)
    measured = disagree & (frame.depth_m > 0)
    assert np.count_nonzero(measured) >= 200, "too few disagreeing pixels to judge"
    to_snapshot = np.median(np.abs(frame.depth_m[measured] - snapshot_ideal.depth_m[measured]))
    to_live = np.median(np.abs(frame.depth_m[measured] - live_ideal.depth_m[measured]))
    assert to_snapshot < 0.02, f"frame depth is {to_snapshot:.4f} m from the snapshot's world"
    assert to_live > 0.3, (
        f"frame depth is only {to_live:.4f} m from the live world: it drew the live state"
    )


def test_capture_snapshot_requires_start(scene):
    from driver_realsense import RealSenseDigitalTwin, WorldSnapshot

    twin = RealSenseDigitalTwin(scene)
    with pytest.raises(SensorNotStartedError):
        twin.capture_snapshot(WorldSnapshot(time_s=0.0, qpos=np.array([0.0])))
