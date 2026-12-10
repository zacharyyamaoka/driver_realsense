"""The ruler for the MuJoCo scene tests: what an ideal pinhole sees in an MJCF world, written here from first principles.

WHY its own ruler (2026-12-10, PEP 0008): the scene under test is robot_models' ``MujocoScene`` (CPU ray casting)
behind this driver's ``OwnedMujocoScene`` (clock, keyframe, mount). Before, the ruler was bam_ws
the shared OpenGL ``PoseRenderer`` from bam_ws, which GitHub CI cannot fetch and which no longer draws the same
thing (lit, multisampled pixels vs the unlit albedo a ray cast returns). This ruler shares no code with either: it
loads the MJCF itself, places the world with ``mj_forward``, writes the pixel-centre rays from K and the optical mount
with its own arithmetic, and asks MuJoCo (the geometry's ground truth) where each ray first hits. The radiance of a
hit is its geom's colour (its material's when it has one), as MuJoCo's own renderer colours an unlit geom.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np

# MuJoCo cameras look down their -z with y up; the optical frame looks down +z with y down.
MUJOCO_TO_OPTICAL = np.diag([1.0, -1.0, -1.0])


@dataclass(frozen=True)
class OracleView:
    radiance: np.ndarray  # (H, W, 3)
    depth_m: np.ndarray  # (H, W), z-depth, 0 = nothing hit
    geom_id: np.ndarray  # (H, W), -1 = nothing hit
    model: mujoco.MjModel

    def geom(self, name: str) -> int:
        return mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, name)


def load(world: str | Path) -> mujoco.MjModel:
    text = str(world)
    if text.lstrip().startswith("<"):
        return mujoco.MjModel.from_xml_string(text)
    return mujoco.MjModel.from_xml_path(text)


def placed(model: mujoco.MjModel, qpos, keyframe: str | None) -> mujoco.MjData:
    data = mujoco.MjData(model)
    if keyframe is not None:
        key_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, keyframe)
        assert key_id >= 0, f"no keyframe {keyframe!r}"
        mujoco.mj_resetDataKeyframe(model, data, key_id)
    if qpos is not None:
        data.qpos[:] = np.asarray(qpos, dtype=float)
    mujoco.mj_forward(model, data)
    return data


def camera_mount(model: mujoco.MjModel, data: mujoco.MjData, camera: str) -> np.ndarray:
    """T_world_optical of the MJCF camera as the world stands."""

    camera_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, camera)
    assert camera_id >= 0, f"no camera {camera!r}"
    transform = np.eye(4)
    transform[:3, :3] = data.cam_xmat[camera_id].reshape(3, 3) @ MUJOCO_TO_OPTICAL
    transform[:3, 3] = data.cam_xpos[camera_id]
    return transform


def pixel_rays(width: int, height: int, fx: float, fy: float, cx: float, cy: float) -> np.ndarray:
    """(H*W, 3) optical-frame rays through every pixel centre (u right, v down), with z = 1."""

    v, u = np.meshgrid(np.arange(height, dtype=float), np.arange(width, dtype=float), indexing="ij")
    return np.stack([((u - cx) / fx).ravel(), ((v - cy) / fy).ravel(), np.ones(width * height)], axis=1)


def world_directions(rays: np.ndarray, mount: np.ndarray) -> np.ndarray:
    unit = rays / np.linalg.norm(rays, axis=1, keepdims=True)
    return unit @ np.asarray(mount)[:3, :3].T


def view(world: str | Path, *, width: int, height: int, fx: float, fy: float, cx: float, cy: float,
         qpos=None, mount: np.ndarray | None = None, camera: str = "rgbd", keyframe: str | None = None,
         max_depth_m: float = 100.0) -> OracleView:
    model = load(world)
    data = placed(model, qpos, keyframe)
    mount = camera_mount(model, data, camera) if mount is None else np.asarray(mount, dtype=float)
    rays = pixel_rays(width, height, fx, fy, cx, cy)
    directions = world_directions(rays, mount)
    count = directions.shape[0]
    geom_ids = np.full(count, -1, dtype=np.int32)
    distances = np.full(count, -1.0)
    mujoco.mj_multiRay(model, data, np.ascontiguousarray(mount[:3, 3]), np.ascontiguousarray(directions.ravel()),
                       None, 1, -1, geom_ids, distances, None, count, max_depth_m)
    hit = (geom_ids >= 0) & (distances >= 0.0)
    depth = np.zeros(count)
    depth[hit] = distances[hit] / np.linalg.norm(rays[hit], axis=1)  # along-ray distance -> z
    radiance = np.zeros((count, 3))
    for index in np.flatnonzero(hit):
        geom = geom_ids[index]
        material = model.geom_matid[geom]
        radiance[index] = model.mat_rgba[material, :3] if material >= 0 else model.geom_rgba[geom, :3]
    # The scene file's own lighting level, if it declares one (<custom><numeric name="illumination">): part of the
    # scene's definition, read here from the model, not from the scene under test.
    numeric_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_NUMERIC, "illumination")
    if numeric_id >= 0:
        radiance = radiance * float(model.numeric_data[model.numeric_adr[numeric_id]])
    return OracleView(radiance=radiance.reshape(height, width, 3), depth_m=depth.reshape(height, width),
                      geom_id=np.where(hit, geom_ids, -1).reshape(height, width), model=model)


def disagreement(radiance, depth_m, oracle: OracleView) -> dict:
    """How a scene's (radiance, depth) differs from the oracle, over every pixel. ``rgb`` counts 8-bit steps."""

    radiance, depth_m = np.asarray(radiance, dtype=float), np.asarray(depth_m, dtype=float)
    assert radiance.shape == oracle.radiance.shape and depth_m.shape == oracle.depth_m.shape
    rgb_error = np.abs(radiance - oracle.radiance).max(axis=2) * 255.0
    depth_error = np.abs(depth_m - oracle.depth_m)
    return {
        "rgb_max_lsb": float(rgb_error.max()),
        "rgb_pixels_over_1_lsb": int(np.count_nonzero(rgb_error > 1.0)),
        "depth_max_m": float(depth_error.max()),
        "depth_pixels_over_1um": int(np.count_nonzero(depth_error > 1e-6)),
        "nothing_hit_disagree": int(np.count_nonzero((depth_m == 0) != (oracle.depth_m == 0))),
    }
