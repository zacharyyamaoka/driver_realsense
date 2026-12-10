"""H3 acceptance, camera items 7-11 and 13 (src/dev/bam_rig_loop/briefs/H3.md).

Item 12 (bam_robot_descriptions) is pinned in that package's own
tests/test_h3_robot_description_cameras.py.

What is pinned here (every new API is reached inside its test, so one missing piece fails one test):

* 7: ``RgbdConfig().manual()`` on a 1920x1080 ``CameraModel`` either streams 640x480 through a
  ``CameraModel.scaled_to`` readout of that calibration (the reported K IS a ``scaled_to`` result,
  and the pixels are drawn with it), or refuses with a ``ValueError`` that names ``ColorConfig`` and
  the model's 1920x1080. Today's refusal names neither ``ColorConfig`` nor the size to set. A
  ``ColorConfig`` that matches the model keeps working (control).
* 8: two ``WorldSnapshot`` values at one time with different joint vectors are different worlds:
  unequal, and two keys in a set/dict. Equal (time, qpos) snapshots stay equal and hash equal.
* 9: ``Intrinsics.from_realsense`` with an int-valued ``model`` stores
  ``rs.distortion(value).name`` or refuses; never ``'4'``. An int that names no SDK member is
  refused (``rs.distortion(6).name`` is ``'???'``). The string spelling bam_runtime replays
  (``'distortion.inverse_brown_conrady'``) keeps working (control:
  ``bam_runtime.world.camera_model_from_record`` depends on it).
* 10: a scene whose keyframe places a mocap body shows it there, on both camera paths (the scene's
  fovy camera and a ``CameraModel``), from ``render_snapshot`` and from the paced ``render`` at
  boot. The oracle is the same cell with the keyframe's placement baked into the body. A snapshot
  frame never follows the live MjData's mocap (frame = f(snapshot, scene boot state)).
* 11: ``MuJoCoRgbdScene`` resolves its model path at construction: a cwd change before
  ``prepare`` neither breaks it nor silently swaps in a same-named scene from the new cwd.
* 13: fovy-path depth parity holds at every carousel pose of the packaged sort cell, at the same
  1e-5 m gate the t = 0 test uses. Measured on HEAD (MuJoCo 3.11, RTX 4080 SUPER, 2026-10-03): 16
  of this test's 36 poses break it, worst 4.1e-5 m at 110 deg (a 72-pose sweep: worst 4.3e-5 m at
  25 deg). The excess sits where two geoms interpenetrate (hub, arms, cargo), where the fovy frustum
  and the focal-pixel frustum (fovy 42 vs 42.0000012 deg, ~1e-7 relative) pick different winners.
  A scene whose fovy camera carries the compiled focal-pixel intrinsics of the K it reports
  measured 0.0 m at every pose, so the gate can be met.

Constraint honoured (bam_runtime's F4 contract, tests/test_session_contract.py): colour is never
pinned bit-exact, because NVIDIA's MSAA colour is not bit-reproducible; every pixel-truth gate here
is on depth (single-sample), and colour is only shape-checked.

Run from driver_realsense's own uv project:

    cd ~/driver_realsense
    env -u VIRTUAL_ENV MUJOCO_GL=egl uv run --extra test pytest -q tests/test_h3_camera_hardening.py
"""

from __future__ import annotations

import math
import os
import types
from pathlib import Path

# WHY before mujoco is imported: EGL keeps rendering GPU-backed and display-free; a caller-set
# MUJOCO_GL (osmesa on a GPU-less box) still wins.
os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

from driver_realsense import Intrinsics, RealSenseDigitalTwin, RgbdConfig, WorldSnapshot  # noqa: E402
from driver_realsense.mujoco_scene import DEFAULT_SCENE_PATH, MuJoCoRgbdScene  # noqa: E402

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


def vga_camera_model():
    """A 640x480 calibration with an off-centre, anisotropic K (sign slips and fx/fy swaps show)."""

    from generic_rgbd_camera.model import CameraModel

    mount = look_at_optical(CAMERA_POSITION, CAMERA_TARGET)
    return CameraModel(
        width=WIDTH,
        height=HEIGHT,
        fx=560.0,
        fy=520.0,
        cx=331.7,
        cy=231.2,
        T_parent_optical=tuple(mount.ravel()),
    )


def d435_1080p_camera_model():
    """The D435 colour stream's factory K at 1920x1080 (the numbers generic_rgbd_camera pins)."""

    from generic_rgbd_camera.model import CameraModel

    mount = look_at_optical(CAMERA_POSITION, CAMERA_TARGET)
    return CameraModel(
        width=1920,
        height=1080,
        fx=1367.85,
        fy=1367.81,
        cx=961.95,
        cy=531.22,
        T_parent_optical=tuple(mount.ravel()),
    )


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


def assert_is_a_scaled_readout(calibration, intrinsics) -> tuple[int, int]:
    """``intrinsics`` must equal ``calibration.scaled_to(W, H, crop_px)`` for some whole-pixel crop.

    The crop is solved from the focal ratio (scale = W / (W0 - 2 crop)), so both an anisotropic
    resize (crop 0) and the D435's centre crop (240, 0) are admitted; the unscaled K, a naive c * s
    centre (half a pixel off) and a K whose centre ignores the crop are not.
    """

    width, height = int(intrinsics.width), int(intrinsics.height)
    crop_x = (calibration.width - width * calibration.fx / intrinsics.fx) / 2.0
    crop_y = (calibration.height - height * calibration.fy / intrinsics.fy) / 2.0
    assert crop_x >= -1e-6 and crop_y >= -1e-6, (crop_x, crop_y, intrinsics)
    assert abs(crop_x - round(crop_x)) < 1e-6 and abs(crop_y - round(crop_y)) < 1e-6, (
        f"no whole-pixel crop explains the reported focal lengths: crop=({crop_x}, {crop_y}), "
        f"{intrinsics}"
    )
    crop_px = (int(round(crop_x)), int(round(crop_y)))
    expected = calibration.scaled_to(width, height, crop_px)
    reported = (intrinsics.fx, intrinsics.fy, intrinsics.ppx, intrinsics.ppy)
    np.testing.assert_allclose(
        reported,
        (expected.fx, expected.fy, expected.cx, expected.cy),
        rtol=0,
        atol=1e-9,
        err_msg=f"reported K is not CameraModel.scaled_to({width}, {height}, {crop_px})",
    )
    return crop_px


def test_h3_item7_manual_config_on_a_1080p_model_streams_a_scaled_readout_or_names_colour_config(
    tmp_path,
):
    """The README example: ``twin.start(RgbdConfig().manual())`` over a calibrated CameraModel.

    Either outcome is a fix: the stream's model is derived with ``CameraModel.scaled_to`` (and the
    scene draws the K it reports), or the refusal says the ``ColorConfig`` must match the model. A
    refusal that names neither (today's message) or a "works" that reports the 1080p K at 640x480
    is not.
    """

    from generic_rgbd_camera.model import CameraModel
    from generic_rgbd_camera.render import PoseRenderer

    cell_path = write_cell(tmp_path, BAKED_CELL_XML)
    calibration = d435_1080p_camera_model()

    # Control: a ColorConfig that matches the model streams at the model's size with the model's K.
    matched_scene = MuJoCoRgbdScene(cell_path, keyframe=None, camera_model=calibration)
    try:
        matched_twin = RealSenseDigitalTwin(matched_scene, seed=3)
        matched_twin.start(RgbdConfig().manual().with_color(width=1920, height=1080))
        matched = matched_twin.description.color_intrinsics
        matched_k = (matched.fx, matched.fy, matched.ppx, matched.ppy)
        assert (matched.width, matched.height) == (1920, 1080)
        assert matched_k == (calibration.fx, calibration.fy, calibration.cx, calibration.cy)
    finally:
        matched_scene.close()

    scene = MuJoCoRgbdScene(cell_path, keyframe=None, camera_model=calibration)
    try:
        twin = RealSenseDigitalTwin(scene, seed=3)
        try:
            twin.start(RgbdConfig().manual())  # asks the ColorConfig default, 640x480
        except ValueError as refusal:
            message = str(refusal)
            assert "ColorConfig" in message, (
                f"the refusal must say the ColorConfig has to match the model: {message!r}"
            )
            assert "1920x1080" in message, f"the refusal must name the model's size: {message!r}"
            return

        reported = twin.description.color_intrinsics
        assert (reported.width, reported.height) == (WIDTH, HEIGHT), reported
        assert_is_a_scaled_readout(calibration, reported)
        assert scene.intrinsics(WIDTH, HEIGHT) == reported

        snapshot_qpos = np.zeros(scene.model.nq)
        frame = twin.capture_snapshot(WorldSnapshot(time_s=0.1, qpos=snapshot_qpos))
        assert frame.rgb.shape == (HEIGHT, WIDTH, 3) and frame.depth_m.shape == (HEIGHT, WIDTH)

        # Pixel truth: the scene draws the K it reports, from the calibration's own mount.
        _, depth = scene.render_snapshot(WorldSnapshot(time_s=0.1, qpos=snapshot_qpos))
        drawn_model = CameraModel(
            width=WIDTH,
            height=HEIGHT,
            fx=reported.fx,
            fy=reported.fy,
            cx=reported.ppx,
            cy=reported.ppy,
            T_parent_optical=calibration.T_parent_optical,
        )
        with PoseRenderer(cell_path.read_text(), drawn_model) as renderer:
            reference = renderer.render(qpos=snapshot_qpos, channels=("depth",))
        report = depth_disagreement(depth, reference.depth_m)
        assert report["max_m"] <= DEPTH_TRUTH_TOLERANCE_M, (
            f"the scene does not draw the K it reports: {report}"
        )
    finally:
        scene.close()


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


def build_scene(cell_path: Path, camera_path: str, *, keyframe: str | None) -> MuJoCoRgbdScene:
    camera_model = vga_camera_model() if camera_path == "camera_model" else None
    scene = MuJoCoRgbdScene(cell_path, keyframe=keyframe, camera_model=camera_model)
    scene.prepare(WIDTH, HEIGHT)
    return scene


def baked_reference_depth(tmp_path: Path, camera_path: str) -> np.ndarray:
    """The depth the keyframed cell must show: the same cell, the placement baked into the body."""

    baked_cell = write_cell(tmp_path / "baked", BAKED_CELL_XML)
    baked_scene = build_scene(baked_cell, camera_path, keyframe=None)
    try:
        _, depth = baked_scene.render_snapshot(
            WorldSnapshot(time_s=0.0, qpos=np.array([HINGE_KEYFRAME_RAD]))
        )
        return np.array(depth)
    finally:
        baked_scene.close()


@pytest.mark.parametrize("camera_path", CAMERA_PATHS)
def test_h3_item10_the_oracle_sees_the_marker(tmp_path, camera_path):
    """Ruler self-check: the keyframe's marker placement is visible, so ignoring it cannot pass."""

    expected = baked_reference_depth(tmp_path, camera_path)
    hidden_scene = build_scene(
        write_cell(tmp_path / "keyframed", KEYFRAMED_CELL_XML), camera_path, keyframe=None
    )
    try:
        _, depth_without_marker = hidden_scene.render_snapshot(
            WorldSnapshot(time_s=0.0, qpos=np.array([HINGE_KEYFRAME_RAD]))
        )
    finally:
        hidden_scene.close()
    report = depth_disagreement(depth_without_marker, expected)
    assert report["pixels_over_1cm"] >= 2000, f"the marker barely shows: {report}"


@pytest.mark.parametrize("camera_path", CAMERA_PATHS)
def test_h3_item10_snapshot_shows_mocap_where_the_keyframe_places_it(tmp_path, camera_path):
    expected = baked_reference_depth(tmp_path, camera_path)
    scene = build_scene(
        write_cell(tmp_path / "keyframed", KEYFRAMED_CELL_XML), camera_path, keyframe="placed"
    )
    try:
        assert scene.data.qpos.tolist() == [HINGE_KEYFRAME_RAD]  # the keyframe did load
        _, depth = scene.render_snapshot(WorldSnapshot(time_s=0.0, qpos=scene.data.qpos.copy()))
        report = depth_disagreement(depth, expected)
        assert report["max_m"] <= DEPTH_TRUTH_TOLERANCE_M, (
            f"{camera_path}: render_snapshot does not show the keyframe's mocap placement: {report}"
        )
    finally:
        scene.close()


@pytest.mark.parametrize("camera_path", CAMERA_PATHS)
def test_h3_item10_paced_render_at_boot_shows_the_keyframed_mocap(tmp_path, camera_path):
    """Sibling path: ``render(0.0)`` steps nothing; it must draw the keyframed world it booted."""

    expected = baked_reference_depth(tmp_path, camera_path)
    scene = build_scene(
        write_cell(tmp_path / "keyframed", KEYFRAMED_CELL_XML), camera_path, keyframe="placed"
    )
    try:
        _, depth = scene.render(0.0)
        assert scene.data.time == 0.0
        report = depth_disagreement(depth, expected)
        assert report["max_m"] <= DEPTH_TRUTH_TOLERANCE_M, (
            f"{camera_path}: paced render at boot does not show the keyframed mocap: {report}"
        )
    finally:
        scene.close()


@pytest.mark.parametrize("camera_path", CAMERA_PATHS)
def test_h3_item10_a_snapshot_never_follows_the_live_mocap(tmp_path, camera_path):
    """Mutant guard: copying the LIVE MjData's mocap into the snapshot's world would pass the
    keyframe test at boot, and then draw whatever the paced path last left there.

    WHY that is wrong: a snapshot is a value (time, qpos); its frame must be a function of it and of
    the scene's boot state, never of how far the paced path has run (bam_runtime's F4 contract).
    """

    expected = baked_reference_depth(tmp_path, camera_path)
    scene = build_scene(
        write_cell(tmp_path / "keyframed", KEYFRAMED_CELL_XML), camera_path, keyframe="placed"
    )
    try:
        scene.data.mocap_pos[0] = MARKER_LIVE_POS
        mujoco.mj_forward(scene.model, scene.data)
        _, depth = scene.render_snapshot(
            WorldSnapshot(time_s=0.0, qpos=np.array([HINGE_KEYFRAME_RAD]))
        )
        report = depth_disagreement(depth, expected)
        assert report["max_m"] <= DEPTH_TRUTH_TOLERANCE_M, (
            f"{camera_path}: the snapshot followed the live mocap: {report}"
        )
    finally:
        scene.close()


# ========================================================== item 11: model path


@pytest.mark.parametrize("camera_path", CAMERA_PATHS)
def test_h3_item11_scene_path_is_resolved_at_construction(tmp_path, monkeypatch, camera_path):
    """A cwd change between ``__init__`` and ``prepare`` must not break or redirect the scene.

    Mutant guard: ``elsewhere/`` holds a DIFFERENT ``cell.xml`` (no marker, a far wall). A scene
    that resolves its relative path late (at ``prepare``) does not crash, it draws the decoy.
    """

    from generic_rgbd_camera.render import PoseRenderer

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
    camera_model = vga_camera_model() if camera_path == "camera_model" else None
    scene = MuJoCoRgbdScene("cell.xml", keyframe=None, camera_model=camera_model)
    try:
        assert Path(scene.model_path).is_absolute(), scene.model_path
        assert Path(scene.model_path).samefile(cell_path)
        monkeypatch.chdir(elsewhere)
        scene.prepare(WIDTH, HEIGHT)
        qpos = np.array([HINGE_KEYFRAME_RAD])
        _, depth = scene.render_snapshot(WorldSnapshot(time_s=0.0, qpos=qpos))
    finally:
        scene.close()

    monkeypatch.chdir(home)
    reference_scene = build_scene(cell_path, camera_path, keyframe=None)
    try:
        _, expected = reference_scene.render_snapshot(WorldSnapshot(time_s=0.0, qpos=qpos))
    finally:
        reference_scene.close()
    report = depth_disagreement(depth, expected)
    assert report["max_m"] <= DEPTH_TRUTH_TOLERANCE_M, (
        f"{camera_path}: after a cwd change the scene drew another scene: {report}"
    )
    if camera_path == "camera_model":
        # And it is the camera model's picture of the cell it was built on (not just consistent).
        with PoseRenderer(cell_path, camera_model) as renderer:
            truth = renderer.render(qpos=qpos, channels=("depth",)).depth_m
        assert depth_disagreement(depth, truth)["max_m"] <= DEPTH_TRUTH_TOLERANCE_M


# ========================================================== item 13: fovy parity across poses

CAROUSEL_POSES_RAD = tuple(index * math.radians(10.0) for index in range(36))


def fovy_scene_and_its_reported_renderer():
    """The packaged sort cell's fovy camera, and PoseRenderer at the K and optical pose it reports.

    The ruler of test_shared_camera_model.py::test_default_scene_reports_the_intrinsics_it_renders.
    """

    from generic_rgbd_camera.model import CameraModel
    from generic_rgbd_camera.render import PoseRenderer

    scene = MuJoCoRgbdScene()
    scene.prepare(WIDTH, HEIGHT)
    intrinsics = scene.intrinsics(WIDTH, HEIGHT)
    camera_id = mujoco.mj_name2id(scene.model, mujoco.mjtObj.mjOBJ_CAMERA, "rgbd")
    mujoco.mj_kinematics(scene.model, scene.data)
    mujoco.mj_camlight(scene.model, scene.data)
    mount = np.eye(4)
    mount[:3, :3] = scene.data.cam_xmat[camera_id].reshape(3, 3) @ np.diag([1.0, -1.0, -1.0])
    mount[:3, 3] = scene.data.cam_xpos[camera_id]
    reported = CameraModel(
        width=WIDTH,
        height=HEIGHT,
        fx=intrinsics.fx,
        fy=intrinsics.fy,
        cx=intrinsics.ppx,
        cy=intrinsics.ppy,
        T_parent_optical=tuple(mount.ravel()),
    )
    return scene, PoseRenderer(DEFAULT_SCENE_PATH.read_text(), reported)


def test_h3_item13_fovy_depth_parity_holds_at_every_carousel_pose():
    scene, renderer = fovy_scene_and_its_reported_renderer()
    try:
        boot_qpos = scene.data.qpos.copy()
        per_pose_max_m = {}
        reference_depths = {}
        for angle_rad in CAROUSEL_POSES_RAD:
            qpos = boot_qpos.copy()
            qpos[0] = angle_rad  # the carousel's spin joint
            _, depth = scene.render_snapshot(WorldSnapshot(time_s=0.0, qpos=qpos))
            reference = renderer.render(qpos=qpos, channels=("depth",)).depth_m
            # The fovy path never zeroes "nothing hit"; the sort cell's back wall fills every pixel.
            assert np.count_nonzero(reference == 0.0) == 0, "the sort cell no longer fills the view"
            per_pose_max_m[round(math.degrees(angle_rad))] = depth_disagreement(
                depth, reference
            )["max_m"]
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
    finally:
        renderer.close()
        scene.close()
