"""H3 acceptance, camera items 7-11 and 13 (src/dev/bam_rig_loop/briefs/H3.md).

Item 12 (bam_robot_descriptions) is pinned in that package's own
tests/test_h3_robot_description_cameras.py.

What is pinned here (every new API is reached inside its test, so one missing piece fails one test):

* 7: ``RgbdConfig().manual()`` over a 1920x1080 calibration (a robot_models ``PinholeCameraModel`` passed as the
  twin's ``model=``) refuses with a ``ValueError`` that names ``ColorConfig`` and the model's 1920x1080 (640x480 is
  another aspect ratio). A same-aspect ``ColorConfig`` (1280x720, 640x360) streams a scaled readout: the reported K IS
  ``calibration.scaled_to(W, H)`` and the scene draws it (pixel truth). A ``ColorConfig`` that matches the model
  streams with the model's K (control).
* 8: two ``WorldSnapshot`` values at one time with different joint vectors are different worlds:
  unequal, and two keys in a set/dict. Equal (time, qpos) snapshots stay equal and hash equal.
* 9: ``Intrinsics.from_realsense`` with an int-valued ``model`` stores
  ``rs.distortion(value).name`` or refuses; never ``'4'``. An int that names no SDK member is
  refused (``rs.distortion(6).name`` is ``'???'``). The string spelling bam_runtime replays
  (``'distortion.inverse_brown_conrady'``) keeps working (control:
  ``bam_runtime.world.camera_model_from_record`` depends on it).
* 10: a scene whose keyframe places a mocap body shows it there, on both camera paths (the scene's
  fovy camera and a calibrated mount), from ``at(snapshot)`` and from the paced ``advance_to`` at
  boot. The oracle is the same cell with the keyframe's placement baked into the body. A snapshot
  frame never follows the live world's mocap (frame = f(snapshot, scene boot state)).
* 11: ``OwnedMujocoScene`` resolves its model path at construction: a later cwd change neither
  breaks it nor silently swaps in a same-named scene from the new cwd.
* 13: fovy-path depth parity holds at every carousel pose of the packaged sort cell, at the
  1e-5 m gate. Measured on the OpenGL path (MuJoCo 3.11, RTX 4080 SUPER, 2026-10-03): 16 of 36
  poses broke it where two geoms interpenetrate and the fovy frustum and the focal-pixel frustum
  picked different winners. Since 2026-12-10 the scene is ray cast through the K it reports, so the
  gate is held on ``backend="raycast"`` against an oracle that casts the same pixel-centre rays itself
  (tests/_ray_oracle.py), and both backends against MuJoCo's own rasteriser (tests/_gl_oracle.py, skipped without GL).

Ported 2026-12-10 to robot_models' physics (docs/peps/0008): the scene is robot_models' ``MujocoScene`` behind
``OwnedMujocoScene``; the old OpenGL pose renderer from bam_ws, the previous ruler, is gone with its dependency.

Every pixel-truth gate here is on depth; colour is only shape-checked.

Run from driver_realsense's own uv project:

    cd ~/driver_realsense
    env -u VIRTUAL_ENV uv run --extra test pytest -q tests/test_h3_camera_hardening.py
"""

from __future__ import annotations

import math
import sys
import types
from pathlib import Path

import mujoco
import numpy as np
import pytest
from robot_models.sensors.camera_model import PinholeCameraModel

from driver_realsense import Intrinsics, RealSenseDigitalTwin, RgbdConfig, WorldSnapshot
from driver_realsense.mujoco_scene import DEFAULT_SCENE_PATH, OwnedMujocoScene, optical_pose

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _gl_oracle as gl_oracle  # noqa: E402
import _ray_oracle as oracle  # noqa: E402

WIDTH, HEIGHT = 640, 480
DEPTH_TRUTH_TOLERANCE_M = 1e-6
FOVY_DEPTH_PARITY_GATE_M = 1e-5  # the gate test_shared_camera_model.py uses at t = 0

# --------------------------------------------------------------------------- the test cell

# Where the keyframe "placed" puts the mocap marker, and the hinge angle it holds the arm at. The
# marker's MJCF default (MARKER_DEFAULT_POS) is under the floor, out of every camera's view, so a
# frame that ignores the keyframe shows no marker at all.
MARKER_DEFAULT_POS = "0 0 -3"
MARKER_DEFAULT_QUAT = "1 0 0 0"
MARKER_KEYFRAME_POS = "0.22 0.05 0.32"
MARKER_KEYFRAME_QUAT = "0.9659258262890683 0 0 0.25881904510252074"  # 30 deg about z
MARKER_LIVE_POS = (-0.30, 0.10, 0.30)  # where a test moves the LIVE marker; still in view
HINGE_KEYFRAME_RAD = 0.35

CAMERA_POSITION = (0.20, -1.40, 0.85)
CAMERA_TARGET = (0.0, 0.10, 0.25)


def cell_xml(*, marker_pos: str, marker_quat: str, with_keyframe: bool) -> str:
    """A small lit cell: floor, back wall, a hinged arm, a mocap marker and a fovy camera "rgbd".

    WHY an explicit <statistic>: MuJoCo's znear/zfar are relative to the model extent, which a
    body's default position changes; the baked-oracle cell must have the depth range of the
    keyframed one.
    """

    keyframe = (
        f'<keyframe><key name="placed" qpos="{HINGE_KEYFRAME_RAD}" '
        f'mpos="{MARKER_KEYFRAME_POS}" mquat="{MARKER_KEYFRAME_QUAT}"/></keyframe>'
        if with_keyframe
        else ""
    )
    return f"""
<mujoco model="h3_mocap_cell">
  <compiler angle="radian" autolimits="true"/>
  <option timestep="0.002" gravity="0 0 -9.81"/>
  <statistic extent="2.5" center="0 0.2 0.3"/>
  <visual>
    <global offwidth="{WIDTH}" offheight="{HEIGHT}"/>
    <map znear="0.02" zfar="6"/>
    <headlight ambient="0.35 0.35 0.35" diffuse="0.55 0.55 0.55" specular="0 0 0"/>
  </visual>
  <worldbody>
    <light name="key" pos="0.6 -0.8 2.2" dir="-0.25 0.35 -1" diffuse="0.6 0.6 0.6"/>
    <geom name="floor" type="box" pos="0 0 -0.05" size="2.5 2.5 0.05" rgba="0.30 0.32 0.36 1"/>
    <geom name="back_wall" type="box" pos="0 0.9 0.6" size="2.5 0.04 0.6" rgba="0.52 0.50 0.46 1"/>
    <body name="camera_target" pos="{CAMERA_TARGET[0]} {CAMERA_TARGET[1]} {CAMERA_TARGET[2]}"/>
    <camera name="rgbd" mode="targetbody" target="camera_target"
            pos="{CAMERA_POSITION[0]} {CAMERA_POSITION[1]} {CAMERA_POSITION[2]}" fovy="45"/>
    <body name="arm" pos="-0.25 0.15 0.45">
      <joint name="hinge" type="hinge" axis="0 1 0" damping="0.5"/>
      <geom name="rod" type="capsule" fromto="0 0 0 0 0 -0.25" size="0.015" rgba="0.75 0.75 0.78 1"
            mass="0.1"/>
      <geom name="bob" type="sphere" pos="0 0 -0.25" size="0.05" rgba="0.85 0.22 0.12 1"
            mass="0.5"/>
    </body>
    <body name="marker" mocap="true" pos="{marker_pos}" quat="{marker_quat}">
      <geom name="marker_box" type="box" size="0.09 0.05 0.07" rgba="0.10 0.55 0.85 1"
            contype="0" conaffinity="0"/>
    </body>
  </worldbody>
  {keyframe}
</mujoco>
"""


KEYFRAMED_CELL_XML = cell_xml(
    marker_pos=MARKER_DEFAULT_POS, marker_quat=MARKER_DEFAULT_QUAT, with_keyframe=True
)
# The oracle: the keyframe's placement written into the body itself (no keyframe to forget).
BAKED_CELL_XML = cell_xml(
    marker_pos=MARKER_KEYFRAME_POS, marker_quat=MARKER_KEYFRAME_QUAT, with_keyframe=False
)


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


def vga_camera_model() -> PinholeCameraModel:
    """A 640x480 calibration with an off-centre, anisotropic K (sign slips and fx/fy swaps show); mount MOUNT."""

    return PinholeCameraModel(width=WIDTH, height=HEIGHT, fx=560.0, fy=520.0, cx=331.7, cy=231.2)


def d435_1080p_camera_model() -> PinholeCameraModel:
    """The D435 colour stream's factory K at 1920x1080; mount MOUNT."""

    return PinholeCameraModel(width=1920, height=1080, fx=1367.85, fy=1367.81, cx=961.95, cy=531.22)


def write_cell(directory: Path, xml: str, name: str = "cell.xml") -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / name
    path.write_text(xml)
    return path


def depth_disagreement(depth, reference_depth) -> dict:
    error = np.abs(np.asarray(depth, np.float64) - np.asarray(reference_depth, np.float64))
    return {
        "max_m": float(error.max()),
        "pixels_over_1um": int(np.count_nonzero(error > DEPTH_TRUTH_TOLERANCE_M)),
        "pixels_over_1cm": int(np.count_nonzero(error > 0.01)),
    }


# ========================================================== item 7: colour size vs the model


def assert_is_a_scaled_readout(calibration, intrinsics) -> None:
    """``intrinsics`` must equal ``calibration.scaled_to(W, H)`` (robot_models 0.7.0: focal lengths scale with the frame,
    the principal point about the frame's outer pixel edges). The unscaled K and a naive ``c * s`` centre (half a
    pixel off per scale step) are not."""

    width, height = int(intrinsics.width), int(intrinsics.height)
    expected = calibration.scaled_to(width, height)
    reported = (intrinsics.fx, intrinsics.fy, intrinsics.ppx, intrinsics.ppy)
    np.testing.assert_allclose(
        reported, (expected.fx, expected.fy, expected.cx, expected.cy), rtol=0, atol=1e-9,
        err_msg=f"reported K is not PinholeCameraModel.scaled_to({width}, {height})",
    )
    # Ruler self-check: the naive centre this helper exists to refuse really differs from the right one.
    naive_cx = calibration.cx * width / calibration.width
    assert abs(naive_cx - expected.cx) > 0.1, "this size cannot tell a naive c * s centre from the right one"


@pytest.mark.parametrize("width, height", [(1280, 720), (640, 360)])
def test_h3_item7_a_same_aspect_colour_stream_is_a_scaled_readout_of_the_1080p_calibration(tmp_path, width, height):
    """A ``ColorConfig`` at a resize of the calibration's frame (the D435 colour modes 1280x720 and 640x360 of a
    1920x1080 calibration) streams: the reported K IS ``calibration.scaled_to(W, H)``, and the scene draws that K
    from the calibration's own mount (pixel truth against the ray oracle). Restored 2026-12-10 with robot_models
    0.7.0's ``PinholeCameraModel.scaled_to``; robot_models 0.6.0 had no scaled readout, so the twin refused.
    """

    cell_path = write_cell(tmp_path, BAKED_CELL_XML)
    calibration = d435_1080p_camera_model()
    # WHY the ray cast: pixel truth here is exact; fx != fy by 0.04 px would allow OpenGL under auto.
    scene = OwnedMujocoScene(cell_path, keyframe=None, camera_pose=optical_pose(MOUNT), backend="raycast")
    twin = RealSenseDigitalTwin(scene, model=calibration, seed=3)
    twin.start(RgbdConfig().manual().with_color(width=width, height=height))

    reported = twin.description.color_intrinsics
    assert (reported.width, reported.height) == (width, height), reported
    assert_is_a_scaled_readout(calibration, reported)
    drawn = twin.optics(width, height)
    assert (drawn.fx, drawn.fy, drawn.cx, drawn.cy) == (reported.fx, reported.fy, reported.ppx, reported.ppy)
    assert drawn.exposure_response == calibration.exposure_response and drawn.distortion == calibration.distortion

    snapshot = WorldSnapshot(time_s=0.1, qpos=np.zeros(scene.world.model.nq))
    frame = twin.capture_snapshot(snapshot)
    assert frame.rgb.shape == (height, width, 3) and frame.depth_m.shape == (height, width)

    # Pixel truth: the scene draws the K it reports, from the calibration's own mount.
    view = scene.at(snapshot).look(drawn)
    reference = oracle.view(cell_path, qpos=snapshot.qpos, mount=MOUNT, width=width, height=height,
                            fx=reported.fx, fy=reported.fy, cx=reported.ppx, cy=reported.ppy)
    report = depth_disagreement(view.depth_m, reference.depth_m)
    assert report["max_m"] <= DEPTH_TRUTH_TOLERANCE_M, f"the scene does not draw the K it reports: {report}"
    twin.stop()


def test_h3_item7_manual_config_on_a_1080p_model_streams_a_scaled_readout_or_names_colour_config(
    tmp_path,
):
    """The README example: ``twin.start(RgbdConfig().manual())`` over a calibrated model.

    640x480 is not a resize of 1920x1080 (4:3 vs 16:9; the real D435 crops for it, and robot_models' ``scaled_to`` is
    a resize), so the twin refuses: the refusal must say the ``ColorConfig`` has to match the model, and name the
    model's size. A "works" that reports the 1080p K at 640x480 is not a fix. A same-aspect size streams a scaled
    readout (the test above).
    """

    cell_path = write_cell(tmp_path, BAKED_CELL_XML)
    calibration = d435_1080p_camera_model()

    # Control: a ColorConfig that matches the model streams at the model's size with the model's K.
    matched_scene = OwnedMujocoScene(cell_path, keyframe=None, camera_pose=optical_pose(MOUNT))
    matched_twin = RealSenseDigitalTwin(matched_scene, model=calibration, seed=3)
    matched_twin.start(RgbdConfig().manual().with_color(width=1920, height=1080))
    matched = matched_twin.description.color_intrinsics
    matched_k = (matched.fx, matched.fy, matched.ppx, matched.ppy)
    assert (matched.width, matched.height) == (1920, 1080)
    assert matched_k == (calibration.fx, calibration.fy, calibration.cx, calibration.cy)

    scene = OwnedMujocoScene(cell_path, keyframe=None, camera_pose=optical_pose(MOUNT))
    twin = RealSenseDigitalTwin(scene, model=calibration, seed=3)
    with pytest.raises(ValueError) as refusal:
        twin.start(RgbdConfig().manual())  # asks the ColorConfig default, 640x480
    message = str(refusal.value)
    assert "ColorConfig" in message, f"the refusal must say the ColorConfig has to match the model: {message!r}"
    assert "1920x1080" in message, f"the refusal must name the model's size: {message!r}"
    assert not twin.state.streaming, "a refused start must not leave the twin streaming"


# ========================================================== item 8: snapshot identity


def test_h3_item8_snapshots_at_one_time_with_different_worlds_are_different():
    one_world = WorldSnapshot(time_s=0.5, qpos=[0.1, 0.2])
    other_world = WorldSnapshot(time_s=0.5, qpos=[0.1, 0.3])
    assert one_world != other_world, "two different worlds at one time compare equal"
    assert not (one_world == other_world)
    assert len({one_world, other_world}) == 2, "a set of two different worlds holds one"
    frames_by_snapshot = {one_world: "frame of the first world"}
    assert other_world not in frames_by_snapshot, (
        "a frame cache keyed by snapshot would hand back the other world's frame"
    )


def test_h3_item8_snapshot_identity_is_time_and_the_exact_joint_vector():
    reference = WorldSnapshot(time_s=0.5, qpos=[0.1, 0.2])
    same_world = WorldSnapshot(time_s=0.5, qpos=np.array([0.1, 0.2]))
    assert reference == same_world and hash(reference) == hash(same_world)
    assert reference != WorldSnapshot(time_s=0.25, qpos=[0.1, 0.2]), "time is still identity"
    # Mutant guard: a broadcasting comparison (np.allclose, (a == b).all()) calls these equal.
    assert WorldSnapshot(time_s=0.5, qpos=[0.0]) != WorldSnapshot(time_s=0.5, qpos=[0.0, 0.0])
    # A one-ulp difference is a different world (identity is the bytes, not a tolerance).
    nudged = np.nextafter(0.2, 1.0)
    assert reference != WorldSnapshot(time_s=0.5, qpos=[0.1, nudged])
    assert (reference == "not a snapshot") is False


# ========================================================== item 9: int-valued SDK model


def realsense_intrinsics_with_model(model) -> types.SimpleNamespace:
    """The fields ``Intrinsics.from_realsense`` reads; ``model`` is whatever a caller hands it."""

    return types.SimpleNamespace(
        width=640,
        height=480,
        fx=607.9351196289062,
        fy=607.915283203125,
        ppx=320.86474609375,
        ppy=236.099853515625,
        model=model,
        coeffs=[0.0, 0.0, 0.0, 0.0, 0.0],
    )


@pytest.mark.parametrize(
    "model_value", [4, 2, np.int64(2)], ids=["int_brown_conrady", "int_inverse", "numpy_int"]
)
def test_h3_item9_an_int_valued_model_is_mapped_to_the_sdk_name_or_refused(model_value):
    rs = pytest.importorskip("pyrealsense2", reason="pyrealsense2 is in driver_realsense's test extra")
    expected_name = rs.distortion(int(model_value)).name  # the SDK's own spelling: the oracle
    try:
        intrinsics = Intrinsics.from_realsense(realsense_intrinsics_with_model(model_value))
    except (ValueError, TypeError) as refusal:
        assert "model" in str(refusal) or "distortion" in str(refusal), str(refusal)
        return
    assert intrinsics.model == expected_name, (
        f"model {model_value!r} stored as {intrinsics.model!r}, the SDK calls it {expected_name!r}"
    )


@pytest.mark.parametrize("model_value", [6, 99, -1], ids=["sdk_unknown_6", "far_99", "negative"])
def test_h3_item9_an_int_that_names_no_sdk_model_is_refused(model_value):
    """WHY refuse and not map: ``rs.distortion(6).name`` is ``'???'``, a name no lens has; storing
    it (or ``'6'``) is the same lie item 9 is about, one value further out."""

    with pytest.raises((ValueError, TypeError)):
        Intrinsics.from_realsense(realsense_intrinsics_with_model(model_value))


@pytest.mark.parametrize(
    ("model_value", "expected_name"),
    [
        ("distortion.inverse_brown_conrady", "inverse_brown_conrady"),  # bam_runtime's stored JSON
        ("brown_conrady", "brown_conrady"),
    ],
)
def test_h3_item9_string_spellings_keep_working(model_value, expected_name):
    """Control: bam_runtime replays d435_intrinsics.json, whose model is 'distortion.<name>'."""

    intrinsics = Intrinsics.from_realsense(realsense_intrinsics_with_model(model_value))
    assert intrinsics.model == expected_name


def test_h3_item9_the_sdk_enum_itself_keeps_working():
    rs = pytest.importorskip("pyrealsense2", reason="pyrealsense2 is in driver_realsense's test extra")
    native = rs.intrinsics()  # a plain SDK value: no context, no device, no pipeline
    native.width, native.height = 640, 480
    native.fx, native.fy, native.ppx, native.ppy = 600.0, 600.0, 320.0, 240.0
    native.model = rs.distortion.kannala_brandt4
    native.coeffs = [0.0, 0.0, 0.0, 0.0, 0.0]
    assert Intrinsics.from_realsense(native).model == "kannala_brandt4"


# ========================================================== item 10: keyframed mocap


CAMERA_PATHS = ("fovy_camera", "camera_model")


def build_scene(cell_path: Path, camera_path: str, *, keyframe: str | None):
    """``(scene, lens)``: the fovy path draws through the MJCF camera's own pinhole, the calibrated path through the
    VGA calibration from MOUNT."""

    if camera_path == "camera_model":
        scene = OwnedMujocoScene(cell_path, keyframe=keyframe, camera_pose=optical_pose(MOUNT))
        return scene, vga_camera_model()
    scene = OwnedMujocoScene(cell_path, keyframe=keyframe)
    return scene, scene.default_camera(WIDTH, HEIGHT)


def snapshot_depth(scene, lens, qpos) -> np.ndarray:
    return np.array(scene.at(WorldSnapshot(time_s=0.0, qpos=np.asarray(qpos, dtype=float))).look(lens).depth_m)


def baked_reference_depth(tmp_path: Path, camera_path: str) -> np.ndarray:
    """The depth the keyframed cell must show: the same cell, the placement baked into the body."""

    baked_scene, lens = build_scene(write_cell(tmp_path / "baked", BAKED_CELL_XML), camera_path, keyframe=None)
    return snapshot_depth(baked_scene, lens, [HINGE_KEYFRAME_RAD])


@pytest.mark.parametrize("camera_path", CAMERA_PATHS)
def test_h3_item10_the_oracle_sees_the_marker(tmp_path, camera_path):
    """Ruler self-check: the keyframe's marker placement is visible, so ignoring it cannot pass."""

    expected = baked_reference_depth(tmp_path, camera_path)
    hidden_scene, lens = build_scene(
        write_cell(tmp_path / "keyframed", KEYFRAMED_CELL_XML), camera_path, keyframe=None
    )
    depth_without_marker = snapshot_depth(hidden_scene, lens, [HINGE_KEYFRAME_RAD])
    report = depth_disagreement(depth_without_marker, expected)
    assert report["pixels_over_1cm"] >= 2000, f"the marker barely shows: {report}"


@pytest.mark.parametrize("camera_path", CAMERA_PATHS)
def test_h3_item10_snapshot_shows_mocap_where_the_keyframe_places_it(tmp_path, camera_path):
    expected = baked_reference_depth(tmp_path, camera_path)
    scene, lens = build_scene(
        write_cell(tmp_path / "keyframed", KEYFRAMED_CELL_XML), camera_path, keyframe="placed"
    )
    assert scene.world.data.qpos.tolist() == [HINGE_KEYFRAME_RAD]  # the keyframe did load
    depth = snapshot_depth(scene, lens, scene.world.data.qpos.copy())
    report = depth_disagreement(depth, expected)
    assert report["max_m"] <= DEPTH_TRUTH_TOLERANCE_M, (
        f"{camera_path}: at(snapshot) does not show the keyframe's mocap placement: {report}"
    )


@pytest.mark.parametrize("camera_path", CAMERA_PATHS)
def test_h3_item10_paced_render_at_boot_shows_the_keyframed_mocap(tmp_path, camera_path):
    """Sibling path: ``advance_to(0.0)`` steps nothing; it must show the keyframed world it booted."""

    expected = baked_reference_depth(tmp_path, camera_path)
    scene, lens = build_scene(
        write_cell(tmp_path / "keyframed", KEYFRAMED_CELL_XML), camera_path, keyframe="placed"
    )
    scene.advance_to(0.0)
    depth = scene.look(lens).depth_m
    assert scene.world.data.time == 0.0
    report = depth_disagreement(depth, expected)
    assert report["max_m"] <= DEPTH_TRUTH_TOLERANCE_M, (
        f"{camera_path}: paced view at boot does not show the keyframed mocap: {report}"
    )


@pytest.mark.parametrize("camera_path", CAMERA_PATHS)
def test_h3_item10_a_snapshot_never_follows_the_live_mocap(tmp_path, camera_path):
    """Mutant guard: copying the LIVE world's mocap into the snapshot's world would pass the
    keyframe test at boot, and then draw whatever the paced path last left there.

    WHY that is wrong: a snapshot is a value (time, qpos); its frame must be a function of it and of
    the scene's boot state, never of how far the paced path has run (bam_runtime's F4 contract).
    """

    expected = baked_reference_depth(tmp_path, camera_path)
    scene, lens = build_scene(
        write_cell(tmp_path / "keyframed", KEYFRAMED_CELL_XML), camera_path, keyframe="placed"
    )
    scene.world.data.mocap_pos[0] = MARKER_LIVE_POS
    mujoco.mj_forward(scene.world.model, scene.world.data)
    depth = snapshot_depth(scene, lens, [HINGE_KEYFRAME_RAD])
    report = depth_disagreement(depth, expected)
    assert report["max_m"] <= DEPTH_TRUTH_TOLERANCE_M, (
        f"{camera_path}: the snapshot followed the live mocap: {report}"
    )


# ========================================================== item 11: model path


@pytest.mark.parametrize("camera_path", CAMERA_PATHS)
def test_h3_item11_scene_path_is_resolved_at_construction(tmp_path, monkeypatch, camera_path):
    """A cwd change after ``__init__`` must not break or redirect the scene.

    Mutant guard: ``elsewhere/`` holds a DIFFERENT ``cell.xml`` (no marker, a far wall). A scene
    that resolved its relative path late would not crash, it would draw the decoy.
    """

    home = tmp_path / "home"
    cell_path = write_cell(home, BAKED_CELL_XML)
    # The decoy: same names and joints (so it loads and accepts the same qpos), marker hidden under
    # the floor and the back wall pushed 1.5 m further away.
    decoy_xml = cell_xml(
        marker_pos=MARKER_DEFAULT_POS, marker_quat=MARKER_DEFAULT_QUAT, with_keyframe=False
    ).replace('pos="0 0.9 0.6"', 'pos="0 2.4 0.6"')
    assert 'pos="0 2.4 0.6"' in decoy_xml
    elsewhere = tmp_path / "elsewhere"
    write_cell(elsewhere, decoy_xml)

    monkeypatch.chdir(home)
    camera_pose = optical_pose(MOUNT) if camera_path == "camera_model" else None
    scene = OwnedMujocoScene("cell.xml", keyframe=None, camera_pose=camera_pose)
    assert Path(scene.model_path).is_absolute(), scene.model_path
    assert Path(scene.model_path).samefile(cell_path)
    monkeypatch.chdir(elsewhere)
    lens = vga_camera_model() if camera_path == "camera_model" else scene.default_camera(WIDTH, HEIGHT)
    qpos = np.array([HINGE_KEYFRAME_RAD])
    depth = snapshot_depth(scene, lens, qpos)

    monkeypatch.chdir(home)
    reference_scene, reference_lens = build_scene(cell_path, camera_path, keyframe=None)
    expected = snapshot_depth(reference_scene, reference_lens, qpos)
    report = depth_disagreement(depth, expected)
    assert report["max_m"] <= DEPTH_TRUTH_TOLERANCE_M, (
        f"{camera_path}: after a cwd change the scene drew another scene: {report}"
    )
    if camera_path == "camera_model":
        # And it is the calibration's picture of the cell it was built on (not just consistent).
        truth = oracle.view(cell_path, qpos=qpos, mount=MOUNT, width=WIDTH, height=HEIGHT, fx=lens.fx, fy=lens.fy,
                            cx=lens.cx, cy=lens.cy).depth_m
        assert depth_disagreement(depth, truth)["max_m"] <= DEPTH_TRUTH_TOLERANCE_M


# ========================================================== item 13: fovy parity across poses

CAROUSEL_POSES_RAD = tuple(index * math.radians(10.0) for index in range(36))


def fovy_scene_and_its_reported_lens(backend: str = "raycast"):
    """The packaged sort cell's fovy camera, the pinhole it reports and the camera's optical mount at boot (a
    targetbody camera on a fixed target: the mount does not move with the carousel).

    WHY the ray cast by default: the 1e-5 m gate is per pixel and exact; the OpenGL backend is held to MuJoCo's own
    renderer at the rasteriser's gates (test_h3_item13_the_carousel_sweep_matches_mujocos_own_renderer)."""

    scene = OwnedMujocoScene(backend=backend)
    lens = scene.default_camera(WIDTH, HEIGHT)
    data = oracle.placed(oracle.load(DEFAULT_SCENE_PATH), None, "spinning")
    mount = oracle.camera_mount(scene.world.model, data, "rgbd")
    return scene, lens, mount


def test_h3_item13_fovy_depth_parity_holds_at_every_carousel_pose():
    scene, lens, mount = fovy_scene_and_its_reported_lens()
    boot_qpos = scene.world.data.qpos.copy()
    per_pose_max_m = {}
    reference_depths = {}
    for angle_rad in CAROUSEL_POSES_RAD:
        qpos = boot_qpos.copy()
        qpos[0] = angle_rad  # the carousel's spin joint
        depth = snapshot_depth(scene, lens, qpos)
        reference = oracle.view(DEFAULT_SCENE_PATH, qpos=qpos, mount=mount, keyframe="spinning", width=WIDTH,
                                height=HEIGHT, fx=lens.fx, fy=lens.fy, cx=lens.cx, cy=lens.cy).depth_m
        # The sort cell's back wall fills every pixel: "nothing hit" never happens here.
        assert np.count_nonzero(reference == 0.0) == 0, "the sort cell no longer fills the view"
        per_pose_max_m[round(math.degrees(angle_rad))] = depth_disagreement(depth, reference)["max_m"]
        reference_depths[round(math.degrees(angle_rad))] = reference

    # Ruler self-check: the sweep really moves the carousel through the image.
    moved = depth_disagreement(reference_depths[0], reference_depths[90])["pixels_over_1cm"]
    assert moved >= 1000, f"the carousel sweep barely changes the image ({moved} pixels)"

    over_gate = {
        angle_deg: error_m
        for angle_deg, error_m in per_pose_max_m.items()
        if error_m > FOVY_DEPTH_PARITY_GATE_M
    }
    assert not over_gate, (
        f"fovy-path depth parity breaks the {FOVY_DEPTH_PARITY_GATE_M:g} m gate at "
        f"{len(over_gate)}/{len(per_pose_max_m)} poses (deg: max m): {over_gate}"
    )


@pytest.mark.parametrize("backend", ["raycast", "auto"])
def test_h3_item13_the_carousel_sweep_matches_mujocos_own_renderer(backend):
    """The second ruler (tests/_gl_oracle.py, MuJoCo's rasteriser from the MJCF camera) at every carousel pose, for
    the exact ray cast and for ``auto`` (OpenGL where a context exists: the twin's fast path). It shares no code with
    the ray oracle above, so a pinhole convention both ray casts get wrong the same way cannot pass both."""

    why_not = gl_oracle.available()
    if why_not is not None:
        pytest.skip(f"no OpenGL context for MuJoCo's renderer: {why_not}")
    scene, lens, _ = fovy_scene_and_its_reported_lens(backend)
    boot_qpos = scene.world.data.qpos.copy()
    failing = {}
    for angle_rad in CAROUSEL_POSES_RAD:
        qpos = boot_qpos.copy()
        qpos[0] = angle_rad
        view = scene.at(WorldSnapshot(time_s=0.0, qpos=qpos)).look(lens)
        reference = gl_oracle.view(DEFAULT_SCENE_PATH, width=WIDTH, height=HEIGHT, qpos=qpos, keyframe="spinning")
        report = gl_oracle.agreement(view.radiance, view.depth_m, reference)
        if not gl_oracle.within_gates(report):
            failing[round(math.degrees(angle_rad))] = report
    assert not failing, f"{backend}: {len(failing)}/{len(CAROUSEL_POSES_RAD)} poses disagree with MuJoCo's renderer: {failing}"
