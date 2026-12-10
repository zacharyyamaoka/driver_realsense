"""One gate for every real-hardware test: ``DRIVER_REALSENSE_REAL=1`` or the real half is skipped.

WHY an explicit opt-in (lift to driver_realsense, 2026-12-10): RealSense cameras on this machine feed live pick
pipelines, and even enumerating them (``rs.context().query_devices()``) has collided with a pick's look before
("Device or resource busy", 2026-11-16). So without the flag the SDK is never asked anything: the device list is
empty and the real half skips. With the flag, the first connected camera (or ``DRIVER_REALSENSE_SERIAL``) is used.
"""

from __future__ import annotations

import os

REAL_ENABLED = os.environ.get("DRIVER_REALSENSE_REAL") == "1"


def real_serials() -> tuple[str, ...]:
    if not REAL_ENABLED:
        return ()
    wanted = os.environ.get("DRIVER_REALSENSE_SERIAL")
    if wanted:
        return (wanted,)
    from driver_realsense import find_device_serials

    return find_device_serials()


DEVICE_SERIALS = real_serials()
SKIP_REASON = (
    "real half off: set DRIVER_REALSENSE_REAL=1 to run it on a connected camera"
    if not REAL_ENABLED
    else "DRIVER_REALSENSE_REAL=1 but no RealSense device connected"
)
