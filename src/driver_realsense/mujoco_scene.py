"""The packaged sort cell as a robot_models scene: the smallest MuJoCo piece this driver still keeps.

The physics moved to robot_models (docs/peps/0008, Zach, 2026-12-10: "a twin copies software, a model approximates
physics"): a MuJoCo world is robot_models' :class:`~robot_models.mujoco_world.MujocoWorld`, and what a camera sees in
it is :class:`~robot_models.mujoco_world.MujocoScene` (robot_models >= 0.7.0: OpenGL when a context can be made, e.g.
``MUJOCO_GL=egl``, else a threaded CPU ray cast that needs no GL and runs in the device-free sandbox; both place the
world before every look). The firmware twin develops the ``RgbdFrame`` its stepped camera model renders from this
scene (robot_models PEP 0011 / 0013, the inner seam: the ``camera_model`` signature); it never draws.

What stays here, because robot_models has no equivalent (each is a few lines):

- the packaged waste-sort cell (``scenes/sort_cell.xml``, :data:`DEFAULT_SCENE_PATH`) and its boot keyframe;
- :class:`OwnedMujocoScene`: a scene over a world the camera owns when nothing else steps it. ``advance_to(t)`` steps
  that world on the twin's frame clock (robot_models' ``MujocoScene`` never steps), ``at(snapshot)`` draws a
  :class:`~driver_realsense.records.WorldSnapshot` on a private copy of the world (never stepping, never touching the
  live data), ``reset()`` goes back to the boot keyframe. Placing bodies after a step is robot_models' job since
  0.7.0 (``MujocoWorld.step`` ends with ``place()``, every look starts with it);
- a calibrated mount (``camera_pose=``): the optical frame in the world, used instead of the MJCF camera, so the
  calibration owns pose (the intrinsics are the twin's ``model=``, a robot_models ``PinholeCameraModel``);
- :meth:`OwnedMujocoScene.default_camera`: the pinhole the MJCF camera's ``fovy`` implies, at the OpenCV centre;
- the scene file's lighting level (:func:`illumination_of`, MJCF ``<custom><numeric name="illumination">``): robot_models'
  scene returns each surface's unlit albedo at full light (both backends), so a cell says how brightly it is lit.

A camera in a world someone else steps (an arm's servo twins on one ``MujocoWorld``) uses robot_models'
``MujocoScene(world, camera_name)`` directly: ``FirmwareTwin(scene=MujocoScene(world, "overhead"), model=optics)``.
"""

from __future__ import annotations

import math
import os
from pathlib import Path

import mujoco
import numpy as np
from robot_models.mujoco_world import SCENE_BACKENDS, MujocoScene, MujocoWorld
from robot_models.sensors.camera_model import IndexedSceneView, PinholeCameraModel, SceneView
from robot_msgs.geometry import Pose

from .records import WorldSnapshot

DEFAULT_SCENE_PATH = Path(__file__).resolve().parent / "scenes" / "sort_cell.xml"
DEFAULT_CAMERA = "rgbd"
DEFAULT_KEYFRAME = "spinning"


def reset_to_keyframe(world: MujocoWorld, data: mujoco.MjData, keyframe: str | None) -> None:
    """``data`` back to the world's boot state: MJCF defaults, then the keyframe (qpos, ctrl, mocap) if it exists."""

    mujoco.mj_resetData(world.model, data)
    if keyframe is not None:
        key_id = mujoco.mj_name2id(world.model, mujoco.mjtObj.mjOBJ_KEY, keyframe)
        if key_id >= 0:
            mujoco.mj_resetDataKeyframe(world.model, data, key_id)


def default_ray_threads() -> int:
    """robot_models' default ray-cast thread count (the cores this process may run on, at most 8)."""

    try:
        cores = len(os.sched_getaffinity(0))
    except AttributeError:  # not Linux
        cores = os.cpu_count() or 1
    return max(1, min(8, cores))


ILLUMINATION_NUMERIC = "illumination"


def illumination_of(world: MujocoWorld) -> float:
    """The scene file's declared lighting level (``<custom><numeric name="illumination" data="..."/>``), else 1."""

    numeric_id = mujoco.mj_name2id(world.model, mujoco.mjtObj.mjOBJ_NUMERIC, ILLUMINATION_NUMERIC)
    if numeric_id < 0:
        return 1.0
    return float(world.model.numeric_data[world.model.numeric_adr[numeric_id]])


class MountedMujocoScene(MujocoScene):
    """robot_models' ``MujocoScene`` with an optional fixed mount: ``camera_pose`` (the optical frame in the world)
    replaces the MJCF camera; ``None`` uses it. A look with an explicit ``camera_pose`` still wins. The radiance is
    robot_models' albedo times the scene file's declared illumination (:func:`illumination_of`).

    ``backend`` and ``ray_threads`` are robot_models' (``"auto"``: OpenGL when a context can be made, else the threaded
    ray cast; ``"raycast"``: exact; ``"opengl"``: refuse without GL)."""

    def __init__(self, world: MujocoWorld, camera_name: str = DEFAULT_CAMERA, *, camera_pose: Pose | None = None,
                 max_depth_m: float = 100.0, backend: str = "auto", ray_threads: int | None = None):
        has_camera = mujoco.mj_name2id(world.model, mujoco.mjtObj.mjOBJ_CAMERA, camera_name) >= 0
        if camera_pose is None or has_camera:
            super().__init__(world, camera_name, max_depth_m, backend=backend, ray_threads=ray_threads)
        else:
            # WHY no MJCF camera needed: a calibrated mount owns the pose, so the scene file may not have the camera
            # (robot_models' MujocoScene refuses a missing one). The same fields its __init__ sets; its caches are lazy.
            if backend not in SCENE_BACKENDS:
                raise ValueError(f"backend must be one of {SCENE_BACKENDS}, got {backend!r}")
            self.world, self.camera_name, self.max_depth_m = world, camera_name, float(max_depth_m)
            self.backend, self.camera_id = backend, -1
            self.ray_threads = int(ray_threads) if ray_threads is not None else default_ray_threads()
        self.mount = camera_pose
        self.illumination = illumination_of(world)

    def look(self, camera: PinholeCameraModel, camera_pose: Pose | None = None) -> SceneView:
        view = super().look(camera, camera_pose if camera_pose is not None else self.mount)
        if self.illumination == 1.0:
            return view
        # WHY scale the palette (robot_models 0.9.1 IndexedSceneView): per pixel the same product as scaling the
        # frame, without a frame-sized float64 pass (~2.5 ms a 640x480 frame)
        if isinstance(view, IndexedSceneView):
            return view.scaled(self.illumination)
        return SceneView(radiance=view.radiance * self.illumination, depth_m=view.depth_m)


class OwnedMujocoScene(MountedMujocoScene):
    """A MuJoCo world this camera owns, seen from one camera (default: the packaged sort cell, its ``rgbd`` camera).

    ``world`` is a robot_models ``MujocoWorld`` loaded from ``model_path`` (resolved at construction, so a later cwd
    change cannot swap in another file). The twin calls ``advance_to(t)`` before each paced frame, ``at(snapshot)``
    for a frame on someone else's clock and ``reset()`` on a hardware reset.
    """

    def __init__(self, model_path: str | Path = DEFAULT_SCENE_PATH, *, camera: str = DEFAULT_CAMERA,
                 keyframe: str | None = DEFAULT_KEYFRAME, camera_pose: Pose | None = None, backend: str = "auto",
                 ray_threads: int | None = None):
        self.model_path = Path(model_path).resolve()
        self.keyframe = keyframe
        super().__init__(MujocoWorld.from_path(self.model_path), camera, camera_pose=camera_pose, backend=backend,
                         ray_threads=ray_threads)
        self._snapshot_scene: MountedMujocoScene | None = None
        self.reset()

    # ---- the world's own clock
    def advance_to(self, time_s: float) -> None:
        """Step the owned world until its clock reaches ``time_s`` (whole physics steps; each ends placed)."""

        while self.world.time_s < time_s:
            self.world.step()

    def reset(self) -> None:
        """The world back to its boot state (the camera's hardware reset in a world it owns)."""

        reset_to_keyframe(self.world, self.world.data, self.keyframe)
        mujoco.mj_forward(self.world.model, self.world.data)

    # ---- someone else's clock
    def at(self, snapshot: WorldSnapshot) -> MountedMujocoScene:
        """The world as ``snapshot`` holds it, on a private copy: never steps, never touches ``self.world.data``.

        WHY boot state and not the live data's: mocap bodies and actuator state are not in qpos, so a fresh copy would
        show them at the MJCF defaults, not where the keyframe puts them. Copying the LIVE mocap instead would make a
        frame depend on how far the paced path has run; a snapshot's frame is a function of (snapshot, boot state).
        """

        model = self.world.model
        if snapshot.qpos.shape != (model.nq,):
            raise ValueError(f"snapshot qpos has shape {snapshot.qpos.shape}; the scene's model has nq={model.nq}")
        if self._snapshot_scene is None:
            # WHY one, kept: a new scene per snapshot frame would make a new OpenGL context and new ray caches.
            self._snapshot_scene = MountedMujocoScene(MujocoWorld(model), self.camera_name, camera_pose=self.mount,
                                                      max_depth_m=self.max_depth_m, backend=self.backend,
                                                      ray_threads=self.ray_threads)
        private = self._snapshot_scene.world
        reset_to_keyframe(private, private.data, self.keyframe)
        private.data.qpos[:] = snapshot.qpos  # the look places the bodies (robot_models' MujocoScene.look)
        return self._snapshot_scene

    # ---- the MJCF camera's lens
    def default_camera(self, width: int, height: int, **others) -> PinholeCameraModel:
        """The pinhole the MJCF camera's vertical ``fovy`` implies at ``width`` x ``height``.

        WHY (W-1)/2 and not W/2: pixel centres sit at integers (OpenCV), so the middle of an N-pixel image is (N-1)/2;
        N/2 is half a pixel off per axis and misplaces every back-projection.
        """

        if self.camera_id < 0:
            raise ValueError(f"no MJCF camera {self.camera_name!r} to take a fovy from: pass the twin a model=")
        fovy_rad = math.radians(float(self.world.model.cam_fovy[self.camera_id]))
        focal_px = (height / 2.0) / math.tan(fovy_rad / 2.0)
        return PinholeCameraModel(width=int(width), height=int(height), fx=focal_px, fy=focal_px,
                                  cx=(width - 1) / 2.0, cy=(height - 1) / 2.0, **others)

    def close(self) -> None:
        """Free the OpenGL renderers of the live and the snapshot scene (the ray cast holds nothing to free)."""

        if self._snapshot_scene is not None:
            self._snapshot_scene.close()
        super().close()


def optical_pose(transform: np.ndarray) -> Pose:
    """A 4x4 ``T_world_optical`` (x right, y down, z forward) as a robot_msgs ``Pose`` (a calibrated mount)."""

    return Pose.from_matrix(np.asarray(transform, dtype=float))


__all__ = ["DEFAULT_CAMERA", "DEFAULT_KEYFRAME", "DEFAULT_SCENE_PATH", "MountedMujocoScene", "OwnedMujocoScene",
           "illumination_of", "optical_pose", "reset_to_keyframe"]
