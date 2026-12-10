"""The plant: what the firmware twin needs from the physical world, as ONE plug. The driver implements no physics.

WHY a plug (Zach, 2026-12-10, on the physics behind a twin — mock / kinematic / analytical / MuJoCo: "agreed but
actually it belongs to robot models not sim2real"): a camera's firmware (option table, AE/AWB, the ISP) is the
driver's; what the lens sees is the world's. So the firmware twin asks a :class:`Plant` for ideal pixels and depth and
never draws a scene itself.

What a plant gives, in the camera's optical frame:

- ``prepare(width, height)``: get ready to draw at this colour resolution.
- ``render(sim_time_s) -> (rgb uint8 (H, W, 3) sRGB, depth float32 (H, W) metres, 0 = no return)``: ideal pixels,
  before any exposure, gain, white balance or noise (the firmware twin adds those).
- ``intrinsics(width, height) -> Intrinsics``: the pinhole the pixels came through.
- ``reset()``: back to the world's start (a hardware reset of the camera calls it).
- optional ``render_snapshot(WorldSnapshot) -> (rgb, depth)``: draw a world someone else stepped (shared clock).

Plants that exist:

- :class:`IdealCameraPlant`: robot_models' ``IdealCamera`` (a test pattern and a flat depth plane) as the world. Needs
  the ``robot-models`` extra. This is the plant robot_models already offers.
- :class:`driver_realsense.mujoco_scene.MuJoCoRgbdScene`: the packaged MuJoCo sort cell. **Moves to robot_models**
  (it is physics + rendering, not firmware); it stays here behind this plug until robot_models has a camera-world
  module, and nothing in the firmware twin imports it except as the default plug.
"""

from __future__ import annotations

from typing import Any, Protocol, runtime_checkable

import numpy as np

from .records import Intrinsics


@runtime_checkable
class Plant(Protocol):
    """What the firmware twin needs from a world: ideal aligned RGBD on demand."""

    def prepare(self, width: int, height: int) -> None: ...

    def render(self, sim_time_s: float) -> tuple[np.ndarray, np.ndarray]: ...

    def intrinsics(self, width: int, height: int) -> Intrinsics: ...

    def reset(self) -> None: ...


# WHY kept: the pass-1 (and bam_ws intel_rgbd) name of the same protocol.
SceneSource = Plant


class IdealCameraPlant:
    """robot_models' ``IdealCamera(kind="rgbd")`` used as the world: its frame is the ideal scene.

    WHY robot_models' camera and not a new pattern here: the driver implements no physics (see module doc); robot_models
    already offers a deterministic RGBD source. Its own exposure model is held at its reference point (4 ms, 0 dB,
    brightness x1), so the pixels it returns are the pattern itself and the firmware twin applies the RealSense's
    exposure, gain and white balance on top.
    """

    def __init__(self, *, depth_m: float = 0.5, name: str = "realsense_plant") -> None:
        self.depth_m = float(depth_m)
        self.name = name
        self._camera: Any = None

    def prepare(self, width: int, height: int) -> None:
        from robot_models.interfaces import IdealCamera

        self._camera = IdealCamera(self.name, "rgbd", width=int(width), height=int(height), depth_m=self.depth_m,
                                   exposure_time=0.004, gain=0.0)

    def _require(self) -> Any:
        if self._camera is None:
            raise RuntimeError("IdealCameraPlant: call prepare(width, height) first")
        return self._camera

    def render(self, sim_time_s: float) -> tuple[np.ndarray, np.ndarray]:
        frame = self._require().read()
        return np.asarray(frame.color.data, dtype=np.uint8), np.asarray(frame.depth.data, dtype=np.float32)

    def intrinsics(self, width: int, height: int) -> Intrinsics:
        if self._camera is None or (self._camera.width, self._camera.height) != (width, height):
            self.prepare(width, height)
        k = np.asarray(self._camera.camera_info().k, dtype=float).reshape(3, 3)
        return Intrinsics(int(width), int(height), float(k[0, 0]), float(k[1, 1]), float(k[0, 2]), float(k[1, 2]))

    def reset(self) -> None:
        if self._camera is not None:
            self.prepare(self._camera.width, self._camera.height)
