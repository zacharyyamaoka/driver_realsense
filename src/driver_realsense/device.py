"""A REAL RealSense without a stream: which camera is which, and its options read and set while it is idle.

    from driver_realsense.device import list_devices, select_device, open_device

    list_devices()                                   # every RealSense: RealSense serial, USB serial, USB port, model
    select_device("usb:8086:0b07:042222070792B")     # the host's device id (or a serial, a port) -> one camera
    camera = open_device("042222070792")             # its sensors, open with NO pipeline
    camera.conf_options()                            # the device's own ranges, steps, defaults
    camera.conf_set("color.gain", 40)                # refuses out of range / read-only, snaps to the step, reads back
    open_camera("real", serial=select_device(usb_id).serial)   # the streaming camera, by the same selection

**Idle, not briefly streaming.** ``open_device`` reaches the sensors through ``rs.context().query_devices()`` and
``device.first_depth_sensor()`` / ``first_color_sensor()``; it never builds an ``rs.config`` or starts an
``rs.pipeline``. WHY that is enough: librealsense powers a UVC device for the length of each control transfer
(``uvc_sensor::invoke_powered``), so ``get_option`` / ``set_option`` / ``get_option_range`` answer on a sensor nobody
streams; realsense-viewer shows and edits a camera's controls before its stream starts for the same reason. A short
stream would hold the camera (the rack recorder refuses to start while anyone holds a RealSense node) and would push
``RgbdConfig`` over what the person asked for. NOT YET RUN on a camera (hardware off 2026-12-10); the parked check is
the real half of ``tests/test_real_config.py`` (``DRIVER_REALSENSE_REAL=1``). If a model's firmware refuses an idle
read, that option comes back from :meth:`RealSenseDevice.read_options` with its error, never a crash, and the check
names it.

**What an idle write means.** The camera keeps the value in RAM until a power cycle or ``hardware_reset()``. The next
``RealSenseCamera.start(config)`` pushes its full ``RgbdConfig`` (real.py ``_push_options``) and replaces any option
that config names; options it does not name (``backlight_compensation``...) keep the idle write.

**Which camera is which.** A D4xx has two serials: the USB descriptor's (what sysfs and the host's
``usb:8086:<pid>:<USB serial>`` device id carry) and the RealSense serial (``camera_info.serial_number``, what
``RealSenseCamera(serial)`` takes). They are paired only through the SDK's ``physical_port`` (the sysfs path of the
camera's video node, which names its USB port) and that port's sysfs ``serial`` file: never by elimination. A camera
whose port cannot be read keeps an empty USB serial and port, and is selectable only by its RealSense serial.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .options import OptionError, OptionSpec, canonical_model
from .real import _load_pyrealsense2, _SensorOptions

SYS_ROOT = Path("/sys")
INTEL_VENDOR_ID = "8086"
# A USB device like 6-2 or 7-1.1.3, never an interface (6-2:1.0).
PORT_NAME = re.compile(r"^\d+-[\d.]+$")
INFO_FIELDS = ("name", "serial_number", "firmware_version", "usb_type_descriptor", "physical_port", "product_id",
               "product_line")


class DeviceNotFoundError(LookupError):
    """No connected RealSense answers to the id."""


class DeviceAmbiguousError(LookupError):
    """More than one connected RealSense answers to the id."""


def port_from_physical_port(text: str) -> str | None:
    """The USB port in a path: ``/sys/devices/.../usb6/6-2/6-2:1.0/video4linux/video0`` -> 6-2."""

    ports = [segment for segment in re.split(r"[/\\]", text or "") if PORT_NAME.match(segment)]
    if ports:
        return ports[-1]
    found = re.search(r"usb-(\d+-[\d.]+)", text or "")  # a host tree path: host/usb-6-2/d405-...
    return found[1] if found else None


@dataclass(frozen=True)
class RealSenseDeviceInfo:
    """One connected RealSense, as the SDK names it and as the USB bus names it."""

    serial: str  # the RealSense serial (camera_info.serial_number): RealSenseCamera(serial) takes this
    usb_serial: str  # the USB descriptor serial (sysfs), "" when the port could not be read
    usb_port: str  # "6-2", "" when the SDK's physical_port names none
    product_id: str  # "0b07", lower case
    product_line: str  # "D400"
    name: str  # "Intel RealSense D435"
    model: str  # "D435"
    firmware_version: str
    usb_type: str  # "3.2"
    physical_port: str
    vendor_id: str = INTEL_VENDOR_ID

    @property
    def hardware_id(self) -> str:
        """The host's device id (diagnostics' ``hardware_id``): ``usb:8086:<pid>:<USB serial>``, else ``...@<port>``."""

        if self.usb_serial:
            return f"usb:{self.vendor_id}:{self.product_id}:{self.usb_serial}"
        if self.usb_port:
            return f"usb:{self.vendor_id}:{self.product_id}@{self.usb_port}"
        return ""

    def answers_to(self, device: str) -> bool:
        """Whether ``device`` names this camera: a RealSense or USB serial, a hardware id, a port or a host path."""

        device = device.strip()
        if not device:
            return False
        if device == self.serial or (self.usb_serial and device == self.usb_serial):
            return True
        if self.hardware_id and device.lower() == self.hardware_id.lower():
            return True
        found = re.fullmatch(r"usb:([0-9a-fA-F]{4}):([0-9a-fA-F]{4})(?::([^@]+))?(?:@(.+))?", device)
        if found:
            vendor, product, serial, port = found.groups()
            if (vendor.lower(), product.lower()) != (self.vendor_id, self.product_id):
                return False
            if serial is not None:
                return bool(self.usb_serial) and serial == self.usb_serial
            return bool(self.usb_port) and port == self.usb_port
        port = device if PORT_NAME.match(device) else port_from_physical_port(device) if "/" in device else None
        return bool(port and self.usb_port and port == self.usb_port)


def _read(path: Path) -> str:
    try:
        return path.read_text().strip()
    except OSError:
        return ""


def _info(rs: Any, device: Any, name: str) -> str:
    key = getattr(rs.camera_info, name, None)
    try:
        return str(device.get_info(key)) if key is not None and device.supports(key) else ""
    except RuntimeError:
        return ""  # one unreadable field must not hide the rest


def describe_device(rs: Any, device: Any, *, sys_root: Path = SYS_ROOT) -> RealSenseDeviceInfo:
    """One SDK device as :class:`RealSenseDeviceInfo` (``camera_info`` only, plus the port's sysfs files)."""

    info = {name: _info(rs, device, name) for name in INFO_FIELDS}
    port = port_from_physical_port(info["physical_port"]) or ""
    usb_dir = Path(sys_root) / "bus" / "usb" / "devices" / port
    usb_serial = _read(usb_dir / "serial") if port else ""
    vendor = (_read(usb_dir / "idVendor") if port else "") or INTEL_VENDOR_ID
    name = info["name"]
    return RealSenseDeviceInfo(
        serial=info["serial_number"],
        usb_serial=usb_serial,
        usb_port=port,
        product_id=(info["product_id"] or (_read(usb_dir / "idProduct") if port else "")).lower(),
        product_line=info["product_line"],
        name=name,
        model=canonical_model(name) if name else "",
        firmware_version=info["firmware_version"],
        usb_type=info["usb_type_descriptor"],
        physical_port=info["physical_port"],
        vendor_id=vendor.lower(),
    )


def _devices(rs: Any, sys_root: Path) -> list[tuple[RealSenseDeviceInfo, Any]]:
    return [(describe_device(rs, device, sys_root=sys_root), device) for device in rs.context().query_devices()]


def list_devices(*, rs: Any | None = None, sys_root: Path = SYS_ROOT) -> tuple[RealSenseDeviceInfo, ...]:
    """Every RealSense the SDK lists, each with both serials, its USB port and its product line. Opens no stream."""

    rs = rs if rs is not None else _load_pyrealsense2()
    return tuple(info for info, _ in _devices(rs, sys_root))


def _select(device: str, rs: Any, sys_root: Path) -> tuple[RealSenseDeviceInfo, Any]:
    found = _devices(rs, sys_root)
    matches = [(info, handle) for info, handle in found if info.answers_to(device)]
    if not matches:
        listed = ", ".join(f"{info.serial} (USB {info.usb_serial or '?'} on {info.usb_port or '?'})" for info, _ in found)
        raise DeviceNotFoundError(f"no connected RealSense answers to {device!r}; connected: {listed or 'none'}")
    if len(matches) > 1:
        raise DeviceAmbiguousError(f"{device!r} names {len(matches)} cameras: {[info.serial for info, _ in matches]}")
    return matches[0]


def select_device(device: str, *, rs: Any | None = None, sys_root: Path = SYS_ROOT) -> RealSenseDeviceInfo:
    """The one connected camera ``device`` names: its RealSense serial, USB serial, ``usb:8086:<pid>:<USB serial>``,
    ``usb:8086:<pid>@<port>``, USB port (``6-2``) or a host tree path (``host/usb-6-2/...``). Raises
    :class:`DeviceNotFoundError` / :class:`DeviceAmbiguousError`."""

    rs = rs if rs is not None else _load_pyrealsense2()
    return _select(device, rs, sys_root)[0]


def open_device(device: str, *, rs: Any | None = None, sys_root: Path = SYS_ROOT) -> RealSenseDevice:
    """:class:`RealSenseDevice` for the camera ``device`` names (as :func:`select_device`). Starts no stream."""

    rs = rs if rs is not None else _load_pyrealsense2()
    info, handle = _select(device, rs, sys_root)
    return RealSenseDevice(handle, rs=rs, info=info)


@dataclass(frozen=True)
class OptionReading:
    """One option as an idle read found it: ``spec`` and ``value``, or ``error`` (the SDK's refusal)."""

    key: str  # "color.gain", "stereo.exposure"
    spec: OptionSpec | None
    value: float | None
    error: str = ""


class RealSenseDevice(_SensorOptions):
    """A connected RealSense's sensors, opened without a stream: ``conf_options`` / ``conf_get`` / ``conf_set``
    (the same methods and refusals as ``RealSenseCamera``), ``conf_reset`` and ``read_options``."""

    def __init__(self, device: Any, *, rs: Any | None = None, info: RealSenseDeviceInfo | None = None,
                 sys_root: Path = SYS_ROOT):
        self._rs = rs if rs is not None else _load_pyrealsense2()
        self._device = device
        self.info = info if info is not None else describe_device(self._rs, device, sys_root=sys_root)
        self.serial = self.info.serial
        self.model = self.info.model or None
        self._depth_sensor = device.first_depth_sensor()
        try:
            self._color_sensor = device.first_color_sensor()
        except RuntimeError:
            # a D405 streams colour from its one stereo module: no separate colour sensor (as real.py)
            self._color_sensor = self._depth_sensor

    def _require_sensors(self) -> None:
        return None  # WHY nothing: the sensors are open without a stream (module docstring)

    def _physical_sensors(self) -> list[tuple[str, Any]]:
        if self._color_sensor is self._depth_sensor:
            return [("stereo", self._depth_sensor)]
        return [("depth", self._depth_sensor), ("color", self._color_sensor)]

    def read_options(self) -> tuple[OptionReading, ...]:
        """Every option of every sensor with its value; an option the SDK will not read comes back with its error."""

        source = f"device {self.serial} ({self._camera_info('firmware_version') or '?'}), read idle (no stream)"
        readings = []
        for physical, sensor in self._physical_sensors():
            for rs_option in sensor.get_supported_options():
                key = f"{physical}.{rs_option.name}"
                try:
                    rng = sensor.get_option_range(rs_option)
                    spec = OptionSpec(physical, rs_option.name, float(rng.min), float(rng.max), float(rng.step),
                                      float(rng.default), read_only=bool(sensor.is_option_read_only(rs_option)),
                                      verified=True, source=source)
                except RuntimeError as error:
                    readings.append(OptionReading(key, None, None, f"{type(error).__name__}: {error}"))
                    continue
                # WHY the spec is kept when only the value fails: whether it is read-only (telemetry such as the D405's
                # asic_temperature, unreadable idle) decides whether diagnostics warns (configuration_records)
                try:
                    readings.append(OptionReading(key, spec, float(sensor.get_option(rs_option))))
                except RuntimeError as error:
                    readings.append(OptionReading(key, spec, None, f"{type(error).__name__}: {error}"))
        return tuple(readings)

    def conf_reset(self, option: str | None = None) -> float | None:
        """Put ``option`` (or, with None, every writable option) back to the device's own default; returns the value
        now held for one option. What a power cycle would do, without one."""

        if option is not None:
            qualified, sensor, rs_option = self._resolve(option)
            return self.conf_set(qualified, float(sensor.get_option_range(rs_option).default))
        for key, spec in self.conf_options().items():
            if not spec.read_only:
                try:
                    self.conf_set(key, spec.default)
                except OptionError:
                    continue  # a default the device itself refuses stays as it is
        return None


__all__ = ["DeviceAmbiguousError", "DeviceNotFoundError", "OptionReading", "RealSenseDevice", "RealSenseDeviceInfo",
           "describe_device", "list_devices", "open_device", "port_from_physical_port", "select_device"]
