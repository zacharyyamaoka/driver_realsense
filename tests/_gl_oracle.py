"""A second, independent ruler for the MuJoCo scene tests: MuJoCo's own OpenGL renderer, seen from the MJCF camera.

WHY a second ruler (2026-12-10): ``tests/_ray_oracle.py`` casts the same pixel-centre rays the scene under test casts,
so a mistake both make in the same way (a ray convention, a principal-point slip) passes it. This one draws by
rasterising instead of ray casting and takes the camera from MuJoCo's own ``mjvCamera`` (the MJCF ``fovy``, square
pixels, the image centre), sharing no code with robot_models' ``MujocoScene`` nor with the ray oracle. It is
``mujoco.Renderer`` with multisampling off (a multisampled depth reads from a sample offset by ~0.4 px), its depth
(linear z, float32) and its segmentation buffer (which geom each pixel shows).

Being a rasteriser, it is not exact: depth is float32 (~1e-7 m at 1 m), curved geoms are drawn as facets, and a pixel
on an edge may show either geom. Its gates (:func:`agreement`) are statistical; each test that uses it also checks the
gate fails a lens shifted by a tenth of a pixel, so the ruler can fail.

Needs an OpenGL context: ``MUJOCO_GL=egl`` (tests/conftest.py sets it) gives one on the GPU and, in the device-free
sandbox, on Mesa's software renderer. :func:`available` says whether one can be made here; a test skips without it.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import mujoco
import numpy as np

# Gates for "a ray cast and a rasteriser drew the same scene" (measured 2026-12-10 on the sort cell, 640x480, fovy
# camera: 0.007 % of pixels show another geom, median |depth error| 7e-8 m, 99th percentile 1.9e-4 m; a lens shifted
# 0.1 px: 0.037 % and 3.7e-4 m).
MAX_OTHER_GEOM_FRACTION = 2e-4
MAX_MEDIAN_DEPTH_ERROR_M = 2e-5  # robot_models' own GL-vs-ray-cast parity gate (tests/test_mujoco_scene_backends.py)
MAX_P99_DEPTH_ERROR_M = 3e-4


@dataclass(frozen=True)
class GlView:
    radiance: np.ndarray  # (H, W, 3), each pixel's geom albedo, x the scene file's illumination
    depth_m: np.ndarray  # (H, W), z-depth, 0 = nothing drawn
    geom_id: np.ndarray  # (H, W), -1 = nothing drawn


@lru_cache(maxsize=1)
def available() -> str | None:
    """``None`` when an OpenGL context can be made here, else why not."""

    try:
        model = mujoco.MjModel.from_xml_string("<mujoco><worldbody><geom size='1'/></worldbody></mujoco>")
        with mujoco.Renderer(model, 8, 8) as renderer:
            renderer.update_scene(mujoco.MjData(model))
            renderer.render()
    except Exception as error:  # any failure to make a context means "no OpenGL here"
        return f"{type(error).__name__}: {error}"
    return None


def albedo(model: mujoco.MjModel, geom_ids: np.ndarray) -> np.ndarray:
    """Each geom's colour (its material's when it has one), black where nothing was drawn."""

    table = np.zeros((model.ngeom + 1, 3))
    table[:model.ngeom] = model.geom_rgba[:, :3]
    with_material = model.geom_matid >= 0
    table[:model.ngeom][with_material] = model.mat_rgba[model.geom_matid[with_material], :3]
    radiance = table[np.where(geom_ids >= 0, geom_ids, model.ngeom)]
    numeric_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_NUMERIC, "illumination")
    if numeric_id >= 0:
        radiance = radiance * float(model.numeric_data[model.numeric_adr[numeric_id]])
    return radiance


def view(world: str | Path, *, width: int, height: int, qpos=None, camera: str = "rgbd",
         keyframe: str | None = None) -> GlView:
    """The MJCF ``camera``'s view of ``world`` at ``qpos`` (after ``keyframe``), drawn by MuJoCo's renderer."""

    text = str(world)
    model = mujoco.MjModel.from_xml_string(text) if text.lstrip().startswith("<") else mujoco.MjModel.from_xml_path(text)
    model.vis.quality.offsamples = 0  # WHY: one sample per pixel centre, as the scene's depth means
    data = mujoco.MjData(model)
    if keyframe is not None:
        key_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, keyframe)
        assert key_id >= 0, f"no keyframe {keyframe!r}"
        mujoco.mj_resetDataKeyframe(model, data, key_id)
    if qpos is not None:
        data.qpos[:] = np.asarray(qpos, dtype=float)
    mujoco.mj_forward(model, data)
    with mujoco.Renderer(model, height, width) as renderer:
        renderer.update_scene(data, camera=camera)
        renderer.enable_depth_rendering()
        depth = np.array(renderer.render(), dtype=float)
        renderer.disable_depth_rendering()
        renderer.enable_segmentation_rendering()
        segmentation = np.array(renderer.render())
    drawn = (segmentation[..., 1] == int(mujoco.mjtObj.mjOBJ_GEOM)) & (segmentation[..., 0] >= 0)
    geom_ids = np.where(drawn, segmentation[..., 0], -1)
    return GlView(radiance=albedo(model, geom_ids), depth_m=np.where(drawn, depth, 0.0), geom_id=geom_ids)


def agreement(radiance, depth_m, reference: GlView) -> dict:
    """How a scene's (radiance, depth) differs from the rasterised reference: the fraction of pixels showing another
    surface (by colour), and the median and 99th-percentile depth error over pixels both see something."""

    radiance, depth_m = np.asarray(radiance, dtype=float), np.asarray(depth_m, dtype=float)
    assert radiance.shape == reference.radiance.shape and depth_m.shape == reference.depth_m.shape
    other_geom = np.any(np.abs(radiance - reference.radiance) > 1e-6, axis=2) | ((depth_m > 0) != (reference.depth_m > 0))
    both = (depth_m > 0) & (reference.depth_m > 0)
    error = np.abs(depth_m - reference.depth_m)[both]
    return {
        "other_geom_fraction": float(np.count_nonzero(other_geom) / other_geom.size),
        "median_depth_error_m": float(np.median(error)) if error.size else 0.0,
        "p99_depth_error_m": float(np.quantile(error, 0.99)) if error.size else 0.0,
    }


def within_gates(report: dict) -> bool:
    return (report["other_geom_fraction"] <= MAX_OTHER_GEOM_FRACTION
            and report["median_depth_error_m"] <= MAX_MEDIAN_DEPTH_ERROR_M
            and report["p99_depth_error_m"] <= MAX_P99_DEPTH_ERROR_M)
