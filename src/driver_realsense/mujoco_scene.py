"""The default plant behind the firmware twin's plug: an owned MuJoCo scene rendered as ideal RGBD.

**MOVES TO robot_models.** This is physics and rendering, not camera firmware (Zach, 2026-12-10: the physics behind a
twin "belongs to robot models not sim2real"). It stays here, behind :class:`driver_realsense.plant.Plant`, only until
robot_models has a camera-world module to receive it; this lane may not edit robot_models. Nothing in the firmware
twin depends on it except as the default plug (``FirmwareTwin(scene=None)``). See README "Left".

The firmware twin (:class:`driver_realsense.firmware_twin.FirmwareTwin`) is plant-agnostic;
anything satisfying :class:`driver_realsense.plant.Plant` works.  This
default implementation renders the packaged waste-sort cell with a camera
whose vertical FOV matches the D435 RGB module, and returns *ideal* pixels
— the twin's ISP model owns every camera imperfection.

Two ways to say where the camera is:

- the scene's own MJCF ``<camera>`` (default): a pinhole from ``fovy``;
- a ``generic_rgbd_camera.CameraModel`` (``camera_model=``): the calibrated K and
  optical-frame mount, drawn by ``generic_rgbd_camera.PoseRenderer`` so this twin, the
  kinematic tape and the real D435 path share one set of OpenCV/MuJoCo conversions.

Either way a frame can be drawn from the scene's own physics (:meth:`render`, which steps it) or
from a caller-supplied :class:`~driver_realsense.records.WorldSnapshot` (:meth:`render_snapshot`, which
never steps anything).
"""

from __future__ import annotations

import math
import os
from pathlib import Path

import numpy as np

from .records import Intrinsics, WorldSnapshot

MOVES_TO = "robot_models"  # WHY a constant: tests and docs name what still has to move, so it cannot be forgotten

# EGL keeps offscreen rendering GPU-backed and display-free on Linux;
# a caller-set MUJOCO_GL always wins.
os.environ.setdefault("MUJOCO_GL", "egl")

DEFAULT_SCENE_PATH = Path(__file__).resolve().parent / "scenes" / "sort_cell.xml"

# WHY depth (a truth channel) is never multisampled: an MSAA resolve takes one sample off the pixel
# centre, which biases depth on tilted planes by millimetres.  Colour keeps the model's own
# multisampling (a lens blurs edges).  Same rule as generic_rgbd_camera.render.PoseRenderer, whose
# pixels this scene must reproduce.  offsamples is read when a Renderer is constructed.
TRUTH_OFFSAMPLES = 0


class MuJoCoRgbdScene:
    """Owns one MuJoCo model/data pair and renders aligned ideal RGB + depth."""

    def __init__(
        self,
        model_path: str | Path = DEFAULT_SCENE_PATH,
        *,
        camera: str = "rgbd",
        keyframe: str | None = "spinning",
        camera_model: object | None = None,
    ):
        import mujoco

        self._mujoco = mujoco
        # WHY resolved here: a relative path read again at prepare() (PoseRenderer reloads it) would
        # follow a cwd change and could silently load a same-named scene from somewhere else.
        self.model_path = Path(model_path).resolve()
        self.camera = camera
        self.keyframe = keyframe
        # WHY a camera_model replaces the MJCF camera outright: the calibration owns pose and
        # intrinsics, so the scene's "rgbd" camera (if any) is ignored, never blended with it.
        self.camera_model = camera_model
        self.model = mujoco.MjModel.from_xml_path(str(self.model_path))
        self.data = mujoco.MjData(self.model)
        self._rgb_renderer: object | None = None
        self._depth_renderer: object | None = None
        self._pose_renderer: object | None = None
        self._snapshot_data: object | None = None
        self._size: tuple[int, int] | None = None
        self.reset()

    def prepare(self, width: int, height: int) -> None:
        """(Re)build renderers for one output size."""

        if self.camera_model is not None:
            self._require_calibrated_size(width, height)
            if self._pose_renderer is None:
                from generic_rgbd_camera.render import PoseRenderer

                self._pose_renderer = PoseRenderer(self.model_path, self.camera_model)
            self._size = (width, height)
            return
        max_width = int(self.model.vis.global_.offwidth)
        max_height = int(self.model.vis.global_.offheight)
        if width > max_width or height > max_height:
            raise ValueError(
                f"scene offscreen buffer is {max_width}x{max_height}; "
                f"cannot render {width}x{height}"
            )
        if self._size == (width, height):
            return
        self.close()
        self._write_reported_k_onto_fovy_camera(width, height)
        self._rgb_renderer = self._mujoco.Renderer(self.model, height=height, width=width)
        quality = self.model.vis.quality
        colour_offsamples = quality.offsamples
        quality.offsamples = TRUTH_OFFSAMPLES
        try:
            self._depth_renderer = self._mujoco.Renderer(self.model, height=height, width=width)
        finally:
            # WHY restore: the model is shared by every renderer built after this one.
            quality.offsamples = colour_offsamples
        self._depth_renderer.enable_depth_rendering()
        self._size = (width, height)

    def render(self, sim_time_s: float) -> tuple[np.ndarray, np.ndarray]:
        """Advance the scene's own physics to ``sim_time_s`` and render (rgb_u8, depth_m)."""

        self._require_prepared()
        while self.data.time < sim_time_s:
            self._mujoco.mj_step(self.model, self.data)
        return self._draw(self.data, time_s=float(self.data.time))

    def render_snapshot(self, snapshot: WorldSnapshot) -> tuple[np.ndarray, np.ndarray]:
        """Render the world as ``snapshot`` holds it; never steps, never touches ``self.data``."""

        self._require_prepared()
        if snapshot.qpos.shape != (self.model.nq,):
            raise ValueError(
                f"snapshot qpos has shape {snapshot.qpos.shape}; the scene's model has "
                f"nq={self.model.nq}"
            )
        # A private MjData, so the scene's own physics is exactly where the paced path left it.
        if self._snapshot_data is None:
            # WHY boot state and not the live data's: mocap bodies and actuator state are not in
            # qpos, so a fresh MjData would show them at the MJCF defaults, not where the keyframe
            # puts them.  Copying the LIVE mocap instead would make a frame depend on how far the
            # paced path has run; a snapshot's frame is a function of (snapshot, boot state).
            self._snapshot_data = self._mujoco.MjData(self.model)
            self._reset_to_boot(self._snapshot_data)
        self._snapshot_data.qpos[:] = snapshot.qpos
        return self._draw(self._snapshot_data, time_s=snapshot.time_s)

    def intrinsics(self, width: int, height: int) -> Intrinsics:
        """The K this scene renders, in OpenCV pixel convention."""

        if self.camera_model is not None:
            self._require_calibrated_size(width, height)
            model = self.camera_model
            # model="none": MuJoCo draws an ideal pinhole whatever lens the calibration describes.
            return Intrinsics(
                width=width, height=height, fx=model.fx, fy=model.fy, ppx=model.cx, ppy=model.cy
            )
        camera_id = self._mujoco.mj_name2id(
            self.model, self._mujoco.mjtObj.mjOBJ_CAMERA, self.camera
        )
        fovy_rad = math.radians(float(self.model.cam_fovy[camera_id]))
        fy = (height / 2.0) / math.tan(fovy_rad / 2.0)
        # WHY (N-1)/2 and not N/2: pixel centres sit at integers (OpenCV), so the middle of an
        # N-pixel image is (N-1)/2; N/2 is half a pixel off per axis and misplaced every back-projection.
        return Intrinsics(
            width=width,
            height=height,
            fx=fy,
            fy=fy,
            ppx=(width - 1) / 2.0,
            ppy=(height - 1) / 2.0,
        )

    def reset(self) -> None:
        """Return the world to its boot state (the twin's hardware reset)."""

        self._reset_to_boot(self.data)
        self._mujoco.mj_forward(self.model, self.data)

    def _reset_to_boot(self, data) -> None:
        self._mujoco.mj_resetData(self.model, data)
        if self.keyframe is not None:
            key_id = self._mujoco.mj_name2id(
                self.model, self._mujoco.mjtObj.mjOBJ_KEY, self.keyframe
            )
            if key_id >= 0:
                self._mujoco.mj_resetDataKeyframe(self.model, data, key_id)

    def _write_reported_k_onto_fovy_camera(self, width: int, height: int) -> None:
        """Give the fovy camera the compiled focal-pixel intrinsics of the K ``intrinsics`` reports.

        WHY: a fovy camera frustum and PoseRenderer's focal-pixel frustum for the same reported K
        differ by ~1e-7 relative (fovy 42 vs 42.0000012 deg), enough to pick different winners
        where two geoms interpenetrate: 4e-5 m of depth disagreement at some carousel poses.  The
        fields are compiled by ``generic_rgbd_camera.mujoco_camera.configure`` (the one place the
        conversion lives) so the float32 values are PoseRenderer's own, not a re-derivation.
        """

        from generic_rgbd_camera.model import CameraModel
        from generic_rgbd_camera.mujoco_camera import configure

        camera_id = self._mujoco.mj_name2id(
            self.model, self._mujoco.mjtObj.mjOBJ_CAMERA, self.camera
        )
        if camera_id < 0:
            return  # no such camera: Renderer.update_scene names it when the first frame is drawn
        reported = self.intrinsics(width, height)
        spec = self._mujoco.MjSpec()
        configure(
            spec.worldbody.add_camera(name="reported_k"),
            CameraModel(
                width=width,
                height=height,
                fx=reported.fx,
                fy=reported.fy,
                cx=reported.ppx,
                cy=reported.ppy,
            ),
            np.eye(4),
        )
        compiled = spec.compile()
        self.model.cam_resolution[camera_id] = compiled.cam_resolution[0]
        self.model.cam_sensorsize[camera_id] = compiled.cam_sensorsize[0]
        self.model.cam_intrinsic[camera_id] = compiled.cam_intrinsic[0]

    def close(self) -> None:
        for renderer in (self._rgb_renderer, self._depth_renderer, self._pose_renderer):
            if renderer is not None:
                renderer.close()
        self._rgb_renderer = None
        self._depth_renderer = None
        self._pose_renderer = None
        self._size = None

    # -- drawing -----------------------------------------------------------

    def _require_prepared(self) -> None:
        if self._size is None:
            raise RuntimeError("call prepare(width, height) before render()")

    def _require_calibrated_size(self, width: int, height: int) -> None:
        model = self.camera_model
        if (width, height) != (model.width, model.height):
            raise ValueError(
                f"the CameraModel is calibrated for {model.width}x{model.height}; the ColorConfig "
                f"asks for {width}x{height}.  Set ColorConfig(width={model.width}, "
                f"height={model.height}) to match the model, or build the scene with a "
                f"CameraModel.scaled_to({width}, {height}, ...) readout of it"
            )

    def _draw(self, data, *, time_s: float) -> tuple[np.ndarray, np.ndarray]:
        """Draw ``data``'s current joint state from the camera."""

        if self.camera_model is not None:
            return self._draw_with_pose_renderer(data, time_s)
        # WHY kinematics + camlight and not just update_scene: mj_step places bodies from the state
        # BEFORE it integrates, so a render straight after a step shows the previous physics step;
        # and only mj_camlight places cameras and lights.  Neither call moves the integration state.
        self._mujoco.mj_kinematics(self.model, data)
        self._mujoco.mj_camlight(self.model, data)
        self._rgb_renderer.update_scene(data, camera=self.camera)
        rgb = np.asarray(self._rgb_renderer.render(), dtype=np.uint8)
        self._depth_renderer.update_scene(data, camera=self.camera)
        depth = np.asarray(self._depth_renderer.render(), dtype=np.float32)
        return rgb, depth

    def _draw_with_pose_renderer(self, data, time_s: float) -> tuple[np.ndarray, np.ndarray]:
        # WHY mocap copied in: PoseRenderer poses from qpos alone and owns its own MjData, whose
        # mocap bodies would otherwise sit at the MJCF defaults whatever the keyframe says.
        self._pose_renderer.data.mocap_pos[:] = data.mocap_pos
        self._pose_renderer.data.mocap_quat[:] = data.mocap_quat
        frame = self._pose_renderer.render(qpos=data.qpos, time_s=time_s, channels=("rgb", "depth"))
        return frame.rgb, frame.depth_m
