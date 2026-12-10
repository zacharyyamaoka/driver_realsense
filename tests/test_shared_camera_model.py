"""R7b acceptance: the D435 twin over a calibrated camera model, and a camera on an external clock.

Brief: src/dev/bam_rig_loop/briefs/R7b.md. Design: reports/media/sim-first-design-2026-10-02/
design-camera-kinsim.md, sections 3, 4, 6 (traps 2, 9, 10, 11) and CAM-5.

Ported 2026-12-10 to robot_models' physics (docs/peps/0008): the scene is robot_models' ``MujocoScene`` (CPU ray
casting) behind :class:`driver_realsense.mujoco_scene.OwnedMujocoScene`, the calibration is a robot_models
``PinholeCameraModel`` (K) plus the scene's ``camera_pose`` (the optical mount). The ruler was bam_ws
the shared OpenGL ``PoseRenderer`` from bam_ws; it is now ``tests/_ray_oracle.py``, which shares no code with the scene
(see its docstring). Every gate below kept its number; "RGB within 1 LSB" is now on the scene's linear radiance x 255.
Since robot_models 0.7.0 (OpenGL or a threaded ray cast) a second, independent ruler is back: ``tests/_gl_oracle.py``,
MuJoCo's own rasteriser from the MJCF camera, held to statistical gates on both backends (exact per-pixel gates stay
on ``backend="raycast"``).

What is pinned here (the API is reached inside each test, so one missing piece fails one test):

* ``OwnedMujocoScene(..., camera_pose=mount)`` with the calibration's K shows what the oracle shows for the same qpos:
  RGB within 1 LSB, depth within 1e-6 m on every pixel, depth 0 where nothing is hit. That holds for the paced path
  (``advance_to(t)`` steps the scene's own world; the view must show the qpos it stepped to) and for
  ``at(WorldSnapshot)``, which never steps and never touches the scene's own world.
* The packaged default scene (fovy camera, no calibration) reports the pinhole it draws: the OpenCV principal point
  ((W-1)/2, (H-1)/2), not W/2 (trap 2). Every pixel is one ray through its centre (no multisampling; depth is truth).
* ``Intrinsics`` gains defaulted ``model`` / ``coeffs`` (additive) and ``Intrinsics.from_realsense`` copies a
  pyrealsense2 intrinsics object exactly (a device-less ``rs.intrinsics()`` and a duck-typed fake; no device is ever
  opened).
* ``RealSenseDigitalTwin.capture_snapshot(WorldSnapshot)`` is the unpaced exposure on an external clock: the frame is
  stamped with the snapshot's exposure time, never sleeps, never steps physics. A pendulum world stepped by 100 Hz
  servo ticks under R4's time model (whole physics steps up to the injected clock's present; nothing moves between
  clock readings) is observed by a 30 fps camera whose exposures are scheduled on the same clock: frame times are the
  exposure times whatever the servo rate, and the world's trajectory is bitwise the same with and without the camera.

WHY the R4 runner itself is not imported: driver_realsense cannot depend on traj_integration_tests or bam_sim
(dependency direction). The R4 time model is reproduced here in a few lines.

Run from driver_realsense's own uv project (the test extra brings robot_models[mujoco]):

    cd ~/driver_realsense
    env -u VIRTUAL_ENV uv run --extra test pytest -q tests/test_shared_camera_model.py
"""

from __future__ import annotations

import math
import sys
import types
from fractions import Fraction
from pathlib import Path

import mujoco
import numpy as np
import pytest
from robot_models.sensors.camera_model import PinholeCameraModel

from driver_realsense import Intrinsics, RgbdConfig, SensorNotStartedError
from driver_realsense.mujoco_scene import DEFAULT_SCENE_PATH, OwnedMujocoScene, optical_pose

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _gl_oracle as gl_oracle  # noqa: E402
import _ray_oracle as oracle  # noqa: E402

# The world owner's own handle on MuJoCo stepping, bound before any test patches the module attributes to raise: the
# world may step, the camera may not.
WORLD_STEP = mujoco.mj_step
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


MOUNT = look_at_optical(CAMERA_POSITION, CAMERA_TARGET)


def camera_model() -> PinholeCameraModel:
    """The calibration's lens: CAMERA_K (its mount is MOUNT, the scene's camera_pose)."""

    return PinholeCameraModel(**CAMERA_K)


def oracle_frame(qpos, *, world=None, mount=MOUNT, keyframe="released", **lens):
    """The oracle's view of the pendulum cell (or ``world``) at ``qpos`` through CAMERA_K (or ``lens``) from ``mount``."""

    return oracle.view(PENDULUM_CELL_XML if world is None else world, qpos=qpos, mount=mount, keyframe=keyframe,
                       **(lens or CAMERA_K))


def integration_state(model, data) -> np.ndarray:
    """MuJoCo's complete integration state (time, qpos, qvel, act, warmstart, ctrl, mocap, ...)."""

    signature = mujoco.mjtState.mjSTATE_INTEGRATION
    state = np.empty(mujoco.mj_stateSize(model, signature))
    mujoco.mj_getState(model, data, state, signature)
    return state


def assert_parity(view, reference, label: str, *, depth_tolerance_m: float = DEPTH_TOLERANCE_M) -> dict:
    report = oracle.disagreement(view.radiance, view.depth_m, reference)
    assert report["rgb_max_lsb"] <= RGB_TOLERANCE_LSB, f"{label}: RGB differs from the oracle: {report}"
    assert report["depth_max_m"] <= depth_tolerance_m, f"{label}: depth differs from the oracle: {report}"
    assert report["nothing_hit_disagree"] == 0, f"{label}: depth-0 (nothing hit) pixels differ: {report}"
    return report


def assert_reference_is_not_vacuous(reference) -> None:
    """The reference must exercise surfaces AND nothing-hit pixels, or parity proves little."""

    hit_fraction = float(np.count_nonzero(reference.depth_m > 0) / reference.depth_m.size)
    assert 0.5 <= hit_fraction <= 0.99, f"reference hits {hit_fraction:.3f} of pixels; the cell is mis-framed"


class RayCastRecorder:
    """Every ``mj_multiRay`` call the scene makes: its ray count and its unit directions.

    WHY at the ``mj_multiRay`` seam: it is the one place a ray-cast scene samples the world, so what it is handed is
    exactly how many samples each pixel got and where they point (the GL path's MSAA question, asked of rays).
    """

    def __init__(self, monkeypatch):
        self.calls: list[tuple[int, np.ndarray, np.ndarray]] = []
        original = mujoco.mj_multiRay

        def recording(model, data, origin, directions, *rest):
            count = rest[-2]
            self.calls.append((int(count), np.array(origin, dtype=float), np.array(directions, dtype=float)))
            return original(model, data, origin, directions, *rest)

        monkeypatch.setattr(mujoco, "mj_multiRay", recording)


def forbid_stepping(monkeypatch) -> list[str]:
    """Make every MuJoCo stepping entry point raise; the world's owner keeps its pre-bound WORLD_STEP."""

    calls: list[str] = []

    def forbidden(name):
        def raise_on_call(*args, **kwargs):
            calls.append(name)
            raise AssertionError(f"mujoco.{name} called by the camera: a frame must never advance physics")

        return raise_on_call

    for name in STEPPING_ENTRY_POINTS:
        monkeypatch.setattr(mujoco, name, forbidden(name))
    return calls


def step_until(model, data, time_s: float) -> np.ndarray:
    """Step a private copy of the world exactly the way ``OwnedMujocoScene.advance_to`` does (while data.time < t);
    return the qpos one physics step before the last, for the stale-image mutant."""

    previous_qpos = data.qpos.copy()
    while data.time < time_s:
        previous_qpos = data.qpos.copy()
        WORLD_STEP(model, data)
    return previous_qpos


# --------------------------------------------------------------------------- fixtures


@pytest.fixture(scope="module")
def cell_path(tmp_path_factory) -> Path:
    path = tmp_path_factory.mktemp("r7b_cell") / "pendulum_cell.xml"
    path.write_text(PENDULUM_CELL_XML)
    return path


@pytest.fixture
def scene(cell_path):
    built = OwnedMujocoScene(cell_path, keyframe="released", camera_pose=optical_pose(MOUNT))
    yield built
    built.close()


# ------------------------------------------------------------------- (1) parity with the oracle


def test_paced_render_shows_the_qpos_its_own_mjdata_stepped_to(scene):
    """``advance_to(t)`` steps the scene's own world; the view must show the qpos it stepped to.

    Mutant guard: the view of the state ONE physics step earlier (what a scene that skips mj_kinematics after mj_step
    draws: mj_step computes positions before it integrates) must miss the 1 LSB gate by far, so this test can fail on
    that bug.
    """

    world_model = mujoco.MjModel.from_xml_string(PENDULUM_CELL_XML)
    world_data = mujoco.MjData(world_model)
    mujoco.mj_resetDataKeyframe(world_model, world_data, 0)
    exposure_s = 0.137
    one_step_stale_qpos = step_until(world_model, world_data, exposure_s)

    scene.advance_to(exposure_s)
    view = scene.look(camera_model())
    np.testing.assert_allclose(
        scene.world.data.qpos, world_data.qpos, rtol=0, atol=1e-12,
        err_msg="the scene's own physics no longer steps like the MJCF it was given",
    )
    assert abs(float(scene.world.data.qvel[0])) > 1.0, "the pendulum must be moving, or staleness is invisible"

    reference = oracle_frame(scene.world.data.qpos.copy())
    assert_reference_is_not_vacuous(reference)
    assert_parity(view, reference, "paced advance_to(t) + look")

    stale = oracle.disagreement(view.radiance, view.depth_m, oracle_frame(one_step_stale_qpos))
    assert stale["rgb_pixels_over_1_lsb"] >= 30, f"a one-step-stale image would pass the gate: {stale}"


def test_snapshot_render_matches_the_oracle_and_never_touches_the_scene_physics(scene, monkeypatch):
    from driver_realsense import WorldSnapshot

    stepping_calls = forbid_stepping(monkeypatch)
    state_before = integration_state(scene.world.model, scene.world.data)
    # WHY qpos far from the scene's own (1.0 rad at its keyframe): a snapshot render that draws the
    # live MjData instead of the snapshot cannot pass by coincidence.
    for exposure_s, hinge_rad in ((0.0123, -0.9), (0.4, 0.35), (0.81, 1.4)):
        snapshot = WorldSnapshot(time_s=exposure_s, qpos=np.array([hinge_rad]))
        view = scene.at(snapshot).look(camera_model())
        reference = oracle_frame([hinge_rad])
        assert_reference_is_not_vacuous(reference)
        assert_parity(view, reference, f"at(snapshot q={hinge_rad})")

    assert stepping_calls == []
    np.testing.assert_array_equal(
        integration_state(scene.world.model, scene.world.data), state_before,
        err_msg="at(snapshot) changed the scene's own physics state",
    )


def test_snapshot_parity_holds_for_the_packaged_sort_cell():
    """Same contract on the packaged scene, whose own "rgbd" camera is a targetbody camera."""

    from driver_realsense import WorldSnapshot

    lens = {"width": WIDTH, "height": HEIGHT, "fx": 600.0, "fy": 560.0, "cx": 310.2, "cy": 251.7}
    mount = look_at_optical((0.15, -1.5, 0.95), (0.0, 0.0, 0.22))
    sort_cell = OwnedMujocoScene(camera_pose=optical_pose(mount))
    try:
        qpos = sort_cell.world.data.qpos.copy()
        qpos[0] = 0.83  # the carousel's spin joint, somewhere the keyframe never put it
        view = sort_cell.at(WorldSnapshot(time_s=0.5, qpos=qpos)).look(PinholeCameraModel(**lens))
        reference = oracle.view(DEFAULT_SCENE_PATH, qpos=qpos, mount=mount, keyframe="spinning", **lens)
        assert_parity(view, reference, "sort_cell at(snapshot)")
    finally:
        sort_cell.close()


def test_scene_casts_one_ray_per_pixel_centre(scene, monkeypatch):
    """No multisampling: depth is single-sample truth. Each look casts exactly one ray per pixel, through the pixel's
    centre (the oracle's own directions), on the snapshot path and the paced path alike.

    WHY this replaced "multisampling matches PoseRenderer": the GL renderer is gone; this is the same question (how
    many samples does a pixel get, and where) asked of the ray-cast scene.
    """

    from driver_realsense import WorldSnapshot

    lens = camera_model()
    expected = oracle.world_directions(
        oracle.pixel_rays(WIDTH, HEIGHT, lens.fx, lens.fy, lens.cx, lens.cy), MOUNT)
    recorder = RayCastRecorder(monkeypatch)
    scene.at(WorldSnapshot(time_s=0.0, qpos=np.array([0.3]))).look(lens)
    first_look_calls = len(recorder.calls)
    scene.advance_to(0.05)
    scene.look(lens)
    # WHY per look, in chunks: robot_models 0.7.0 splits a look's rays across threads (one mj_multiRay per chunk, in
    # any order); the question is unchanged: together a look's chunks cast every pixel-centre ray exactly once.
    for label, calls in (("snapshot look", recorder.calls[:first_look_calls]),
                         ("paced look", recorder.calls[first_look_calls:])):
        cast = np.zeros(WIDTH * HEIGHT, dtype=int)
        for count, origin, directions in calls:
            np.testing.assert_allclose(origin, MOUNT[:3, 3], rtol=0, atol=1e-12)
            chunk = directions.reshape(count, 3)
            start = int(np.argmin(np.linalg.norm(expected - chunk[0], axis=1)))
            np.testing.assert_allclose(chunk, expected[start:start + count], rtol=0, atol=1e-9,
                                       err_msg=f"{label}: a chunk's rays are not a run of pixel-centre rays")
            cast[start:start + count] += 1
        assert calls and np.all(cast == 1), f"{label}: pixels cast other than once: {np.bincount(cast)}"


def test_default_scene_reports_the_intrinsics_it_renders():
    """Trap 2: a fovy camera's principal point is the image centre, OpenCV ((W-1)/2, (H-1)/2).

    The ruler: the oracle, given the reported K at the scene camera's own optical pose, must redraw the scene's RGB
    within 1 LSB and its depth within 1e-5 m (the gate the GL path needed; a ray cast of the same rays meets it).
    """

    # WHY the ray cast: this gate is per pixel and exact; the OpenGL backend (float32 depth, faceted curves) is held to
    # its own gates against MuJoCo's renderer in test_default_scene_matches_mujocos_own_renderer.
    default_scene = OwnedMujocoScene(backend="raycast")
    try:
        lens = default_scene.default_camera(WIDTH, HEIGHT)
        focal_px = (HEIGHT / 2.0) / math.tan(math.radians(42.0) / 2.0)  # sort_cell.xml: fovy="42"
        assert (lens.cx, lens.cy) == ((WIDTH - 1) / 2.0, (HEIGHT - 1) / 2.0), lens
        assert lens.fx == pytest.approx(focal_px, rel=1e-9) and lens.fy == pytest.approx(focal_px, rel=1e-9)

        default_scene.advance_to(0.0)  # data.time is 0 after reset: nothing steps
        view = default_scene.look(lens)
        reference = oracle.view(DEFAULT_SCENE_PATH, qpos=default_scene.world.data.qpos.copy(), keyframe="spinning",
                                width=WIDTH, height=HEIGHT, fx=lens.fx, fy=lens.fy, cx=lens.cx, cy=lens.cy)
        assert_parity(view, reference, "default scene", depth_tolerance_m=1e-5)
    finally:
        default_scene.close()


# ------------------------------------------------------- (1b) a second ruler: MuJoCo's own renderer, and speed


@pytest.mark.parametrize("backend", ["raycast", "auto"])
def test_default_scene_matches_mujocos_own_renderer(backend):
    """The independent ruler (tests/_gl_oracle.py): MuJoCo's rasteriser, from the MJCF camera, must draw what the
    scene draws through the lens it reports, on both backends: the exact ray cast and ``auto`` (OpenGL when a context
    can be made: the twin's fast path). Ruler self-check: a lens a tenth of a pixel off fails the same gates.
    """

    why_not = gl_oracle.available()
    if why_not is not None:
        pytest.skip(f"no OpenGL context for MuJoCo's renderer: {why_not}")
    scene = OwnedMujocoScene(backend=backend)
    try:
        lens = scene.default_camera(WIDTH, HEIGHT)
        view = scene.look(lens)
        if backend == "auto":
            assert scene.last_backend == "opengl", f"auto did not take OpenGL: {scene.opengl_error}"
        reference = gl_oracle.view(DEFAULT_SCENE_PATH, width=WIDTH, height=HEIGHT,
                                   qpos=scene.world.data.qpos.copy(), keyframe="spinning")
        report = gl_oracle.agreement(view.radiance, view.depth_m, reference)
        assert gl_oracle.within_gates(report), f"{backend}: the scene and MuJoCo's renderer disagree: {report}"

        shifted = scene.look(PinholeCameraModel(width=WIDTH, height=HEIGHT, fx=lens.fx, fy=lens.fy,
                                                cx=lens.cx + 0.1, cy=lens.cy))
        shifted_report = gl_oracle.agreement(shifted.radiance, shifted.depth_m, reference)
        assert not gl_oracle.within_gates(shifted_report), f"a 0.1 px principal-point slip passes: {shifted_report}"
    finally:
        scene.close()


def test_a_mounted_scene_is_robot_models_fast_scene(cell_path):
    """A calibrated mount (``camera_pose=``) gets robot_models' backends and ray threads like any ``MujocoScene``, and
    so does its snapshot scene, which is made once (WHY: a new scene per snapshot frame would make a new OpenGL
    context and new ray caches every frame).

    Before (robot_models 0.6.0 API): a mounted scene skipped ``MujocoScene.__init__``, so it ray cast on one thread
    (~34 ms a 640x480 frame in the sandbox: 18 fps on a 30 fps stream).
    """

    from robot_models.mujoco_world import MujocoScene, MujocoWorld

    from driver_realsense import WorldSnapshot

    stock = MujocoScene(MujocoWorld.from_path(cell_path), "rgbd")
    mounted = OwnedMujocoScene(cell_path, keyframe="released", camera_pose=optical_pose(MOUNT))
    assert (mounted.backend, mounted.ray_threads) == ("auto", stock.ray_threads)

    chosen = OwnedMujocoScene(cell_path, keyframe="released", camera_pose=optical_pose(MOUNT), backend="raycast",
                              ray_threads=3)
    assert (chosen.backend, chosen.ray_threads) == ("raycast", 3)
    snapshot_scene = chosen.at(WorldSnapshot(time_s=0.0, qpos=np.array([0.3])))
    assert (snapshot_scene.backend, snapshot_scene.ray_threads) == ("raycast", 3)
    assert chosen.at(WorldSnapshot(time_s=0.1, qpos=np.array([0.4]))) is snapshot_scene
    for built in (stock, mounted, chosen):
        built.close()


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

    twin = RealSenseDigitalTwin(scene, model=camera_model(), seed=7)
    twin.start(RgbdConfig().manual())
    intrinsics = twin.description.color_intrinsics
    assert (intrinsics.fx, intrinsics.fy, intrinsics.ppx, intrinsics.ppy) == (
        CAMERA_K["fx"],
        CAMERA_K["fy"],
        CAMERA_K["cx"],
        CAMERA_K["cy"],
    )
    assert intrinsics.model == "none"  # the calibration has no distortion: an ideal pinhole


# --------------------------------------------------------------------------- the snapshot value


def test_world_snapshot_owns_its_qpos():
    """A snapshot is the world at its exposure time: stepping the live MjData must not move it."""

    from driver_realsense import WorldSnapshot

    world_model = mujoco.MjModel.from_xml_string(PENDULUM_CELL_XML)
    world_data = mujoco.MjData(world_model)
    mujoco.mj_resetDataKeyframe(world_model, world_data, 0)
    snapshot = WorldSnapshot(time_s=0.25, qpos=world_data.qpos)  # deliberately the live buffer
    for _ in range(20):
        WORLD_STEP(world_model, world_data)
    assert float(world_data.qpos[0]) != 1.0, "the world must have moved"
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


class PendulumWorld:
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
            WORLD_STEP(self.model, self.data)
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
    world = PendulumWorld(clock)
    events = [(Fraction(k, servo_rate_hz), 0, "servo") for k in range(servo_rate_hz * RUN_S)]
    if twin is not None:
        events += [(time_s, 1, "exposure") for time_s in exposure_times()]
    frames, exposures, servo_states, scene_states = [], [], [], []
    for time_s, _, kind in sorted(events):
        clock.advance_to(float(time_s))
        if kind == "servo":
            world.servo_tick()
            servo_states.append((float(time_s), world.data.qpos.copy(), world.data.qvel.copy()))
            continue
        world.advance_to_present()
        exposure_s = clock.monotonic()
        world_before = integration_state(world.model, world.data)
        scene_before = integration_state(twin.scene.world.model, twin.scene.world.data)
        frame = twin.capture_snapshot(WorldSnapshot(time_s=exposure_s, qpos=world.data.qpos))
        np.testing.assert_array_equal(integration_state(world.model, world.data), world_before)
        scene_states.append(
            np.array_equal(integration_state(twin.scene.world.model, twin.scene.world.data), scene_before)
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
        built = RealSenseDigitalTwin(scene, model=camera_model(), seed=11)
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
    # world's trajectory at every servo tick is bitwise the one it has with no camera at all.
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



def test_capture_snapshot_draws_the_snapshot_not_the_live_state(scene):
    """The frame shows the snapshot's world; the scene's live world (pendulum at +1.0 rad) is ignored.

    Judged on the pixels where the two worlds disagree (bob in one, background in the other),
    through the twin's ISP depth noise, so medians rather than exact values.
    """

    from driver_realsense import RealSenseDigitalTwin, WorldSnapshot

    live_qpos = scene.world.data.qpos.copy()
    assert live_qpos.tolist() == [1.0]
    snapshot_qpos = np.array([-1.0])
    twin = RealSenseDigitalTwin(scene, model=camera_model(), seed=3)
    twin.start(RgbdConfig().manual())
    frame = twin.capture_snapshot(WorldSnapshot(time_s=2.5, qpos=snapshot_qpos))
    assert frame.timestamp_s == 2.5

    snapshot_ideal = oracle_frame(snapshot_qpos)
    live_ideal = oracle_frame(live_qpos)
    bob = snapshot_ideal.geom("bob")
    disagree = (snapshot_ideal.geom_id == bob) ^ (live_ideal.geom_id == bob)
    measured = disagree & (frame.depth_m > 0)
    assert np.count_nonzero(measured) >= 200, "too few disagreeing pixels to judge"
    to_snapshot = np.median(np.abs(frame.depth_m[measured] - snapshot_ideal.depth_m[measured]))
    to_live = np.median(np.abs(frame.depth_m[measured] - live_ideal.depth_m[measured]))
    assert to_snapshot < 0.02, f"frame depth is {to_snapshot:.4f} m from the snapshot's world"
    assert to_live > 0.3, f"frame depth is only {to_live:.4f} m from the live world: it drew the live state"


def test_capture_snapshot_requires_start(scene):
    from driver_realsense import RealSenseDigitalTwin, WorldSnapshot

    twin = RealSenseDigitalTwin(scene)
    with pytest.raises(SensorNotStartedError):
        twin.capture_snapshot(WorldSnapshot(time_s=0.0, qpos=np.array([0.0])))
