"""The firmware twin's frame cost and frame rate, with the machine's load beside every number.

    env -u VIRTUAL_ENV uv run --project /home/bam/driver_realsense --group dev python /home/bam/driver_realsense/tools/bench_twin_fps.py

WHY (2026-12-10, the inner seam, robot_models PEP 0011): the twin moved from calling ``model.render(scene, settings)``
to commanding robot_models' ``CAMERA_MODEL`` part (``CameraCommand`` in, robot_msgs ``RgbdFrame`` out), then (robot_models
0.9.0, PEP 0013) to calling the stepped ``camera_model`` signature (``PinholeSensor(settings, pose, dt_s)``). This
measures what that costs a frame, the same way before and after:

- ``develop``: ``FirmwareTwin._develop`` per 640x480 frame (the whole frame minus ``capture()``'s pacing sleep): CPU
  (``process_time``, every thread) and wall, median and best of ``--batches`` batches of ``--frames`` frames;
- ``capture_fps``: frames ``capture()`` delivers in ``--seconds`` at 30 fps configured (wall-clock, so load-bound);
- ``unpaced_fps``: ``1 / median develop wall``, what the twin could do with no pacing.

Two scenes: ``cached`` (one precomputed view: the scene costs nothing, so this is the twin + the seam) and ``ideal``
(robot_models' ``IdealScene`` test card). The MuJoCo sort cell is left out: its ray cast dominates and is
robot_models' cost, not the seam's.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import time

import numpy as np

from driver_realsense import IdealScene, RgbdConfig
from driver_realsense.firmware_twin import FirmwareTwin


class CachedScene:
    """A robot_models Scene whose look returns one precomputed view (as tests/test_twin_cpu_budget.py)."""

    def __init__(self, width: int, height: int):
        from robot_models.sensors.camera_model import SceneView

        generator = np.random.default_rng(0)
        rows = np.arange(height)[:, None] * np.ones((1, width))
        self.view = SceneView(radiance=generator.random((height, width, 3)) * 0.2, depth_m=0.5 + rows / height)

    def look(self, camera, camera_pose=None):
        return self.view


def load_average() -> list[float]:
    return [round(value, 1) for value in os.getloadavg()]


def develop_cost(scene_name: str, *, batches: int, frames: int) -> dict:
    config = RgbdConfig().manual()
    color = config.color
    scene = CachedScene(color.width, color.height) if scene_name == "cached" else IdealScene(depth_m=0.5)
    twin = FirmwareTwin(scene, seed=0)
    twin.start(config)
    held = twin.state.config
    for _ in range(2):  # warm: first-touch allocations, the noise worker
        twin._develop(held, twin.scene, timestamp_s=0.0)
    cpu_ms, wall_ms = [], []
    load_before = load_average()
    for _ in range(batches):
        cpu, wall = time.process_time(), time.perf_counter()
        for _ in range(frames):
            twin._develop(held, twin.scene, timestamp_s=0.0)
        cpu_ms.append(1e3 * (time.process_time() - cpu) / frames)
        wall_ms.append(1e3 * (time.perf_counter() - wall) / frames)
    twin.stop()
    median_wall = statistics.median(wall_ms)
    return {"scene": scene_name, "frames": batches * frames,
            "cpu_ms_median": round(statistics.median(cpu_ms), 2), "cpu_ms_best": round(min(cpu_ms), 2),
            "wall_ms_median": round(median_wall, 2), "wall_ms_best": round(min(wall_ms), 2),
            "unpaced_fps": round(1e3 / median_wall, 1), "load_before": load_before, "load_after": load_average()}


def capture_fps(*, seconds: float) -> dict:
    config = RgbdConfig().manual()
    twin = FirmwareTwin(IdealScene(depth_m=0.5), seed=0)
    twin.start(config)
    twin.capture()  # the first frame is due now; count from the second
    load_before = load_average()
    cpu, wall = time.process_time(), time.perf_counter()
    delivered = 0
    while time.perf_counter() - wall < seconds:
        twin.capture()
        delivered += 1
    elapsed = time.perf_counter() - wall
    used_cpu = time.process_time() - cpu
    twin.stop()
    return {"configured_fps": config.color.fps, "delivered_fps": round(delivered / elapsed, 1),
            "cpu_ms_per_frame": round(1e3 * used_cpu / delivered, 2), "seconds": round(elapsed, 2),
            "load_before": load_before, "load_after": load_average()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--batches", type=int, default=15)
    parser.add_argument("--frames", type=int, default=4)
    parser.add_argument("--seconds", type=float, default=5.0)
    arguments = parser.parse_args()
    report = {
        "develop": [develop_cost(name, batches=arguments.batches, frames=arguments.frames)
                    for name in ("cached", "ideal")],
        "capture": capture_fps(seconds=arguments.seconds),
        "cpu_count": os.cpu_count(),
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
