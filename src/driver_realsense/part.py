"""``RealSenseCameraPart``: robot_models' camera outside (``CAMERA_RGBD``: RgbdFrame out, CameraConfig) over any
backend of this driver (rung D3).

    from driver_realsense.part import RealSenseCameraPart
    camera = RealSenseCameraPart("front")                        # the firmware twin over the packaged sort cell
    camera.read()                                                # robot_msgs RgbdFrame (rgb8 + 32FC1 m)
    camera.configure(CameraConfig(exposure_time=0.010))          # CameraConfig, read back as the camera holds it
    camera.configure(CameraConfig(depth_enabled=False))          # depth off: restarts this camera's pipeline; read()
                                                                 # is then the colour Image alone
    camera.camera_info()                                         # robot_msgs CameraInfo

    twin = FirmwareTwin(IdealScene(depth_m=0.5))                 # or RealSenseCamera(serial): same calls
    camera = RealSenseCameraPart("front", twin)                  # any RealsenseDriver, started here if it is not

WHY a part outside (Zach, Daily Note 2026-11-29: "all cameras should look the same from the outside"; 2026-12-10, the
burger): this is what like_keras wraps (``robot_components.hardware.part_component``, examples/plot_02_like_keras_component.py)
and what robot_models' conformance suite holds to the contract (tests/test_driver_rulers.py), the same checks every
camera passes. The mapping is :mod:`driver_realsense.messages` (pure functions); this class only keeps the bookkeeping
``PartBase`` asks for. Same shape as package_template's driver ``CameraPart`` (556fb34).

A configure must read back as set, so a value the camera would snap to another one (white balance 3005 K -> 3000 K),
or a manual value an active auto loop would ignore, is refused here before anything is sent.

Tiers (robot_components' set_config contract, docs/peps/0005): ``settings()`` declares each CameraConfig field's tier in
``header.meta["apply"]`` (`TIERS`): the exposure / white-balance fields are librealsense options set while streaming
(live); ``frame_rate`` and ``depth_enabled`` choose the pipeline's streams, which librealsense fixes at
``pipeline.start`` (restart: this camera's pipeline only); ``color_enabled`` is fixed on (depth is aligned onto colour).
"""

from __future__ import annotations

import json
from dataclasses import fields, replace
from typing import Any

from robot_drivers import camera as camera_contract  # robot_models PEP 0014: the outsides moved
from robot_models.interfaces.base import PartBase
from robot_msgs.sensor import CameraConfig, CameraInfo, Image, RgbdFrame
from robot_msgs.std import Header

from . import messages
from .driver import RealsenseDriver, open_camera
from .firmware_twin import FirmwareTwin, quantize_config
from .records import RgbdConfig, SensorNotStartedError


def _streaming_config(driver: RealsenseDriver) -> RgbdConfig | None:
    """The config the driver streams now, or None when it is not started."""

    try:
        return driver.read_back()
    except SensorNotStartedError:
        return None


TIERS = {"exposure_time": "live", "white_balance": "live", "auto_exposure": "live", "auto_white_balance": "live",
         "frame_rate": "restart", "color_enabled": "fixed", "depth_enabled": "restart"}
"""How each CameraConfig field this part reports takes a change (module docstring)."""

# The CameraConfig field a RealsenseConfig field maps onto, so a refusal names the field the caller set
_CONFIG_FIELD = {("color", "exposure"): "exposure_time", ("color", "white_balance_k"): "white_balance",
                 ("color", "fps"): "frame_rate", ("color", "auto_exposure"): "auto_exposure",
                 ("color", "auto_white_balance"): "auto_white_balance", ("depth", "enabled"): "depth_enabled"}


class RealSenseCameraPart(PartBase):
    """``CAMERA_RGBD`` over a RealSense backend. ``driver``: any :class:`~driver_realsense.driver.RealsenseDriver`
    (default ``open_camera(backend, **options)``). ``config``: what the part starts the driver with and what a reset
    returns to (default: the driver's own if it already streams, else ``RealsenseConfig().manual()``)."""

    settings_type = CameraConfig
    kind = "rgbd"
    UTILITIES = camera_contract.UTILITIES

    def __init__(self, name: str, driver: RealsenseDriver | None = None, *, backend: str = "firmware_twin",
                 config: RgbdConfig | None = None, **options: Any) -> None:
        super().__init__(name)
        self.driver = driver if driver is not None else open_camera(backend, **options)
        self.simulated = isinstance(self.driver, FirmwareTwin)
        streaming = _streaming_config(self.driver)
        if config is None and streaming is not None:
            self.config = streaming
        else:
            self.config = quantize_config(config if config is not None else RgbdConfig().manual())
            self.driver.start(self.config)
        self.period_s = 1.0 / self.config.color.fps  # like_keras places the component at this rate

    # ---- the model inside (the firmware twin only)
    # WHY (2026-12-12, Zach): a twin must move its own model. robot_drivers' CameraTwin is a camera outside that shows
    # the robot_models model inside it as `model`; the ruler (DriverRulers.test_the_twin_moves_its_model) doubles the
    # exposure through `configure` and needs this very model to render brighter, and `read()` to develop its frame.
    # WHY on the part, not `driver.model`: a backend's `model` is its product word ("D435"), real and twin alike.
    def _twin_inner(self) -> Any:
        if not self.simulated:
            raise AttributeError(f"{self.name!r} runs on a real RealSense: no robot_models model inside")
        color = self.driver.read_back().color
        return self.driver.inner_model(color.width, color.height)

    @property
    def model(self) -> Any:
        """The firmware twin's physics: the stepped ``camera_model`` sensor every frame is rendered by
        (:meth:`FirmwareTwin.sensor_model`), the object itself. A real camera's part has no ``model``: its inside is
        the metal."""
        return self._twin_inner().model

    @property
    def inner(self) -> Any:
        """How the twin pushes on :attr:`model` (robot_models ``InnerModel``): ``read()`` is the sensor's last frame."""
        return self._twin_inner()

    # ---- the stream
    def _read(self) -> RgbdFrame | Image:
        """The RgbdFrame, or the colour Image alone while the depth stream is off (``depth_enabled`` False)."""
        return messages.to_rgbd_frame(self.driver.capture(), frame_id=f"{self.name}_optical")

    def camera_info(self) -> CameraInfo:
        intrinsics = self.driver.description.color_intrinsics
        k = [[intrinsics.fx, 0.0, intrinsics.ppx], [0.0, intrinsics.fy, intrinsics.ppy], [0.0, 0.0, 1.0]]
        lens = {"d": list(intrinsics.coeffs)} if any(intrinsics.coeffs) else {}
        return CameraInfo(width=intrinsics.width, height=intrinsics.height, k=k,
                          header=Header(frame_id=f"{self.name}_optical"), **lens)

    # ---- settings
    def _settings(self) -> CameraConfig:
        config = messages.to_camera_settings(self.driver.read_back(), frame_id=self.name)
        return replace(config, header=replace(config.header, meta={**config.header.meta, "apply": json.dumps(TIERS)}))

    def _apply(self, changes: dict[str, Any]) -> None:
        current = self.driver.read_back()
        try:
            wanted = messages.from_camera_settings(CameraConfig(**changes), current)
        except ValueError as error:  # out of the option's range (RealsenseConfig refuses it), or colour off
            raise ValueError(f"{self.name!r}: {error}") from None
        held = quantize_config(wanted)
        for section_name in ("color", "depth"):
            asked, kept = getattr(wanted, section_name), getattr(held, section_name)
            for item in fields(asked):
                if getattr(asked, item.name) != getattr(kept, item.name):
                    named = _CONFIG_FIELD.get((section_name, item.name), f"{section_name}.{item.name}")
                    raise ValueError(f"{self.name!r}: {named}: {section_name}.{item.name}={getattr(asked, item.name):g} "
                                     f"would be held as {getattr(kept, item.name):g} (the camera snaps it)")
        if "exposure_time" in changes and wanted.color.auto_exposure:
            raise ValueError(f"{self.name!r}: auto exposure is on, so the camera ignores a manual exposure_time; "
                             "set auto_exposure=False with it")
        if "white_balance" in changes and wanted.color.auto_white_balance:
            raise ValueError(f"{self.name!r}: auto white balance is on, so the camera ignores a manual white_balance; "
                             "set auto_white_balance=False with it")
        self.driver.apply(wanted)

    # ---- utilities
    def _reset(self) -> None:
        self.driver.hardware_reset()
        self.driver.start(self.config)

    def _identify(self) -> dict[str, Any]:
        frame = self.read()
        return {"kind": self.kind, "stamp": float(frame.header.stamp), "width": int(frame.color.width),
                "height": int(frame.color.height), "mean_level": round(float(frame.color.data.mean()), 2)}

    def _close(self) -> None:
        try:
            self.driver.stop()
        except SensorNotStartedError:
            pass


__all__ = ["RealSenseCameraPart"]
