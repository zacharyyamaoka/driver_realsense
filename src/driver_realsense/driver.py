"""The base driver (docs/drivers.md, robotparts): one API, a real backend and a twin.

``RealSenseCamera`` (real.py, pyrealsense2) and ``FirmwareTwin`` (firmware_twin.py: the camera's option table and
onboard ISP loops over a model + scene) share these methods; :data:`DRIVER_METHODS` names them and the tests check both classes carry every one.

    camera = open_camera("firmware_twin")             # or open_camera("real", serial="…")
    camera.start(RealsenseConfig().manual())
    camera.conf_set("color.gain", 40)                # accept / reject / quantize as the device does
    frame = camera.capture()
"""

from __future__ import annotations

from typing import Any, Protocol

from .options import OptionSpec
from .records import CameraDescription, RgbdConfig, RgbdFrame

DRIVER_METHODS = (
    "start",
    "stop",
    "capture",
    "apply",
    "read_back",
    "hardware_reset",
    "conf_get",
    "conf_set",
    "conf_options",
    "description",
)


class RealsenseDriver(Protocol):
    """What every backend provides. ``model`` is the product word (``"D435"``, ``"D405"``…)."""

    serial: str
    model: str | None

    def start(self, config: RgbdConfig | None = None) -> None: ...
    def stop(self) -> None: ...
    def capture(self, timeout_s: float = 5.0) -> RgbdFrame: ...
    def apply(self, config: RgbdConfig) -> None: ...
    def read_back(self) -> RgbdConfig: ...
    def hardware_reset(self) -> None: ...
    def conf_get(self, option: str) -> float: ...
    def conf_set(self, option: str, value: float) -> float: ...
    def conf_options(self) -> dict[str, OptionSpec]: ...

    @property
    def description(self) -> CameraDescription: ...


BACKENDS = ("real", "firmware_twin")
BACKEND_ALIASES = {"twin": "firmware_twin"}  # WHY: the pass-1 backend word, kept so existing callers keep working


def open_camera(backend: str = "firmware_twin", *, serial: str | None = None, model: str | None = None,
                **twin_kwargs: Any) -> RealsenseDriver:
    """``backend="real"`` -> RealSenseCamera (needs the ``[real]`` extra and a camera); ``"firmware_twin"`` (alias
    ``"twin"``) -> :class:`~driver_realsense.firmware_twin.FirmwareTwin`.

    Nothing is opened until ``start()``; the real constructor only lists device serials when none is given.
    """

    backend = BACKEND_ALIASES.get(backend, backend)
    if backend == "real":
        from .real import RealSenseCamera

        return RealSenseCamera(serial, model=model)
    if backend == "firmware_twin":
        from .firmware_twin import FirmwareTwin

        if serial is not None:
            twin_kwargs["serial"] = serial
        return FirmwareTwin(model=model or "D435", **twin_kwargs)
    raise ValueError(f"backend must be one of {BACKENDS} (or the alias 'twin'), not {backend!r}")
