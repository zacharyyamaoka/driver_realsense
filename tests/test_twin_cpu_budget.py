"""A load-independent ruler for the firmware twin's frame rate: CPU time per frame, not wall time.

WHY (2026-12-10): the wall-clock frame-rate tests (test_contract.py::test_configured_frame_rate_is_delivered,
test_twin.py::test_frameset_rate_holds_under_long_manual_exposure) measured 6.7 fps at 30 configured on a box at load
50-70 and could not say whether the twin was slow or the machine was busy. They stay unchanged; these say which.

Two rulers. The one asked for, :func:`test_twin_cpu_per_frame_leaves_headroom_for_30fps`: per 640x480 frame, each
stage of the twin's pipeline (the capture thread; the noise worker, noise_ahead.py) <= 20 ms CPU and the process
<= 33.3 ms (one core's worth of a 30 fps interval). CPU time still swings with load (busy sibling hyperthreads, shared
caches and memory bandwidth inflate it: 26-48 ms for the same code at load 37-63), so beside it stays a ratio of two
costs timed in the same moment, the ISP against the floor it cannot go below:

- the ISP keeps every output byte (tests/test_isp_parity.py), so it draws exactly the normals and uniforms it always
  drew (~1.5 M a 640x480 frame, ~12 ms CPU at that load); those draws are its floor;
- ``ISP CPU / draws CPU`` was 1.73-2.60 before the fast ISP (ab057b1) and 1.28-1.56 after, so the budget is 1.7: the
  ISP's own processing must stay under 70 % of its unavoidable draws (3.7-7.0 ms CPU measured, the 8 ms target).

The 8 ms target for the whole twin frame is below that floor (the draws alone are 12-13 ms CPU at load ~170), so no
byte-identical twin meets it in total CPU; the capture thread does (7.4-9.3 ms) once the draws run on the worker.
"""

from __future__ import annotations

import os
import time

import numpy as np
import pytest

from driver_realsense import RgbdConfig
from driver_realsense.firmware_twin import FirmwareTwin, sensor_settings

ISP_OVER_DRAWS_BUDGET = 1.7  # ISP CPU / its noise draws CPU: 1.73-2.60 before the fast ISP, 1.28-1.56 after


class CachedScene:
    """A robot_models Scene whose look returns one precomputed view: the scene costs no CPU in this measurement."""

    def __init__(self, width: int, height: int):
        from robot_models.sensors.camera_model import SceneView

        generator = np.random.default_rng(0)
        rows = np.arange(height)[:, None] * np.ones((1, width))
        self.view = SceneView(radiance=generator.random((height, width, 3)) * 0.2, depth_m=0.5 + rows / height)

    def look(self, camera, camera_pose=None):
        return self.view


def _noise_draws(generator: np.random.Generator, width: int, height: int) -> None:
    """The random numbers one twin frame draws: colour read noise, depth noise, depth dropout."""

    generator.standard_normal(size=(height, width, 3))
    generator.standard_normal(size=(height, width))
    generator.random(size=(height, width))


def twin_cpu_ms_per_frame(config: RgbdConfig, *, batches: int = 15, frames: int = 3,
                         isp_module=None) -> dict[str, float]:
    """Per frame, each the best of ``batches``: the whole twin's CPU and wall ms (``FirmwareTwin._develop``), the ISP's
    CPU ms (``develop_color`` + ``depth_pipeline`` on that frame's sensor values, noise on) and the CPU ms of the noise
    draws alone.

    WHY the best batch, interleaved: on a loaded machine the best of several is the code's cost, the rest is its
    neighbours'; interleaving puts the ISP and its draws under the same load. ``_develop`` is the whole frame minus
    ``capture()``'s pacing sleep. CPU is ``process_time`` (every thread). ``isp_module`` swaps the ISP (the oracle).
    """

    from driver_realsense import isp

    isp_module = isp if isp_module is None else isp_module
    color = config.color
    twin = FirmwareTwin(CachedScene(color.width, color.height), seed=0)
    twin.start(config)
    held = twin.state.config
    optics = twin.optics(color.width, color.height)
    render = optics.render(twin.scene, sensor_settings(color.exposure, color.gain))
    sensor_linear = np.asarray(render.pixels, dtype=np.float32)
    ideal_depth = np.asarray(render.depth_m, dtype=np.float32)
    generator = np.random.default_rng(1)

    def isp_frame() -> None:
        isp_module.develop_color(sensor_linear, color, rng=generator)
        isp_module.depth_pipeline(ideal_depth, held.depth, optics.fx, rng=generator)

    twin._develop(held, twin.scene, timestamp_s=0.0)  # warm: first-touch allocations, caches
    isp_frame()
    best = dict.fromkeys(("twin_cpu_ms", "twin_wall_ms", "isp_cpu_ms", "draws_cpu_ms"), float("inf"))
    for _ in range(batches):
        for key, work in (("draws_cpu_ms", lambda: _noise_draws(generator, color.width, color.height)),
                          ("isp_cpu_ms", isp_frame)):
            cpu = time.process_time()
            for _ in range(frames):
                work()
            best[key] = min(best[key], 1e3 * (time.process_time() - cpu) / frames)
        cpu, wall = time.process_time(), time.perf_counter()
        for _ in range(frames):
            twin._develop(held, twin.scene, timestamp_s=0.0)
        best["twin_cpu_ms"] = min(best["twin_cpu_ms"], 1e3 * (time.process_time() - cpu) / frames)
        best["twin_wall_ms"] = min(best["twin_wall_ms"], 1e3 * (time.perf_counter() - wall) / frames)
    twin.stop()
    return best


def _described(measured: dict[str, float]) -> str:
    load = ", ".join(f"{value:.0f}" for value in os.getloadavg())
    return (f"twin {measured['twin_cpu_ms']:.1f} ms CPU / {measured['twin_wall_ms']:.1f} ms wall per 640x480 frame, "
            f"its ISP {measured['isp_cpu_ms']:.1f} ms CPU, of which noise draws {measured['draws_cpu_ms']:.1f} ms; "
            f"load {load}")


CONFIGS = [RgbdConfig().manual(), RgbdConfig().manual().with_color(exposure=1000.0)]


@pytest.mark.parametrize("config", CONFIGS, ids=["manual", "long-exposure"])
def test_isp_cpu_per_frame_is_near_its_noise_draws(config):
    measured = twin_cpu_ms_per_frame(config)
    ratio = measured["isp_cpu_ms"] / measured["draws_cpu_ms"]
    assert ratio <= ISP_OVER_DRAWS_BUDGET, (
        f"the ISP costs {ratio:.2f}x its noise draws (budget {ISP_OVER_DRAWS_BUDGET}x): {_described(measured)}")


# ---- the ruler asked for: CPU per frame leaves headroom for 30 fps ----------------------------------------------------
FRAME_INTERVAL_30FPS_MS = 1e3 / 30
STAGE_BUDGET_MS = 20.0  # each pipeline stage, per 640x480 frame: 13 ms headroom in a 33.3 ms frame interval


def twin_stage_cpu_ms(config: RgbdConfig, *, batches: int = 12, frames: int = 4) -> dict[str, float]:
    """Per 640x480 frame, the best of ``batches``: CPU on the capture thread (``thread_time``), CPU everywhere else in
    the process (``process_time`` minus that: the noise worker, numpy threads), their total, and wall time.

    WHY per thread: the twin is a two-stage pipeline (the next frame's noise is drawn on a worker while this frame is
    developed), so 30 fps needs each stage to fit one frame interval, and the two together to fit one core's.
    """

    color = config.color
    twin = FirmwareTwin(CachedScene(color.width, color.height), seed=0)
    twin.start(config)
    held = twin.state.config
    for _ in range(2):  # warm: first-touch allocations, the worker thread, the first frame's noise drawn in place
        twin._develop(held, twin.scene, timestamp_s=0.0)
    best = dict.fromkeys(("capture_thread_ms", "other_threads_ms", "process_ms", "wall_ms"), float("inf"))
    for _ in range(batches):
        process, thread, wall = time.process_time(), time.thread_time(), time.perf_counter()
        for _ in range(frames):
            twin._develop(held, twin.scene, timestamp_s=0.0)
        capture_thread = 1e3 * (time.thread_time() - thread) / frames
        whole = 1e3 * (time.process_time() - process) / frames
        for key, value in (("capture_thread_ms", capture_thread), ("other_threads_ms", whole - capture_thread),
                           ("process_ms", whole), ("wall_ms", 1e3 * (time.perf_counter() - wall) / frames)):
            best[key] = min(best[key], value)
    twin.stop()
    return best


@pytest.mark.parametrize("config", CONFIGS, ids=["manual", "long-exposure"])
def test_twin_cpu_per_frame_leaves_headroom_for_30fps(config):
    measured = twin_stage_cpu_ms(config)
    load = ", ".join(f"{value:.0f}" for value in os.getloadavg())
    described = (f"capture thread {measured['capture_thread_ms']:.1f} ms CPU, other threads "
                 f"{measured['other_threads_ms']:.1f} ms, process {measured['process_ms']:.1f} ms, wall "
                 f"{measured['wall_ms']:.1f} ms per 640x480 frame; load {load}")
    print(described)
    assert measured["capture_thread_ms"] <= STAGE_BUDGET_MS, described
    assert measured["other_threads_ms"] <= STAGE_BUDGET_MS, described
    assert measured["process_ms"] <= FRAME_INTERVAL_30FPS_MS, described
