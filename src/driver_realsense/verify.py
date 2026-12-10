"""Backend-agnostic verification helpers used by tests and the gallery."""

from __future__ import annotations

from .records import RgbdFrame


def settle(sensor, frames: int = 6, timeout_s: float = 5.0) -> RgbdFrame:
    """Discard in-flight frames so new option values are in effect.

    A UVC camera has frames in the pipe that predate an option write; the
    twin mirrors the real backend closely enough that a shared settle count
    keeps sweep code identical.  Returns the last discarded frame.
    """

    frame = None
    for _ in range(max(1, frames)):
        frame = sensor.capture(timeout_s=timeout_s)
    assert frame is not None
    return frame


def measure_fps(sensor, frames: int = 20, warmup: int = 5, timeout_s: float = 5.0) -> float:
    """Wall-clock delivered frame rate over ``frames`` captures."""

    import time

    for _ in range(warmup):
        sensor.capture(timeout_s=timeout_s)
    start = time.monotonic()
    for _ in range(frames):
        sensor.capture(timeout_s=timeout_s)
    elapsed = time.monotonic() - start
    return frames / elapsed
