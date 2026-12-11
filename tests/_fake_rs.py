"""A fake ``pyrealsense2`` with sensors and options, for the idle-config tests. Nothing here can stream.

It mirrors the slice of the SDK the driver touches on an idle camera, with the SDK's own spellings:
``rs.context().query_devices()``, ``device.supports / get_info / first_depth_sensor / first_color_sensor /
query_sensors``, ``sensor.supports / get_option / set_option / get_option_range / is_option_read_only /
get_supported_options``, ``rs.option.<name>`` objects with a ``.name`` and ``rs.camera_info.<field>``.

Its ``set_option`` is stricter than a camera on purpose: an out-of-range value raises ``RuntimeError`` (librealsense
does: "out of range value for argument") and so does an OFF-STEP value, so a test proves the driver snaps to the step
itself before it writes. ``rs.pipeline`` exists only to count and refuse: a test asserts it was never called.

Ranges: the D435 rows the driver's own option table marks verified (options.py, live D435 044322072026 fw 5.15.1),
laser_power's 30 mW step included; the D405 rows are its one stereo module (no separate colour sensor).
"""

from __future__ import annotations

from types import SimpleNamespace

from driver_realsense import diagnostics


class Range:
    def __init__(self, minimum, maximum, step, default):
        self.min, self.max, self.step, self.default = float(minimum), float(maximum), float(step), float(default)


class Option:
    """``rs.option.gain``: hashable, with the SDK's ``.name``."""

    def __init__(self, name: str):
        self.name = name

    def __repr__(self) -> str:
        return f"option.{self.name}"


# (min, max, step, default, read_only)
D435_COLOR = {
    "enable_auto_exposure": (0, 1, 1, 1, False),
    "exposure": (1, 10000, 1, 166, False),
    "gain": (0, 128, 1, 64, False),
    "white_balance": (2800, 6500, 10, 4600, False),
}
D435_DEPTH = {
    "enable_auto_exposure": (0, 1, 1, 1, False),
    "exposure": (1, 165000, 1, 8500, False),
    "gain": (16, 248, 1, 16, False),
    "laser_power": (0, 360, 30, 150, False),
    "emitter_enabled": (0, 1, 1, 1, False),
    "asic_temperature": (-40, 125, 0, 0, True),
}
D405_STEREO = {
    "enable_auto_exposure": (0, 1, 1, 1, False),
    "exposure": (1, 165000, 1, 33000, False),
    "gain": (16, 248, 1, 16, False),
    "asic_temperature": (-40, 125, 0, 0, True),
}
OPTION_NAMES = sorted({*D435_COLOR, *D435_DEPTH, *D405_STEREO})


class FakeSensor:
    def __init__(self, name: str, rows: dict, *, options, fail_get: tuple[str, ...] = ()):
        self.sensor_name = name
        self.rows = dict(rows)
        self.values = {key: float(row[3]) for key, row in rows.items()}
        self.options = options
        self.fail_get = set(fail_get)
        self.writes: list[tuple[str, float]] = []

    def supports(self, option) -> bool:
        return getattr(option, "name", None) in self.rows

    def _row(self, option):
        if not self.supports(option):
            raise RuntimeError(f"object doesn't support option #{option}")
        return self.rows[option.name]

    def get_option(self, option) -> float:
        self._row(option)
        if option.name in self.fail_get:
            raise RuntimeError(f"get_option({option.name}) failed: xioctl(VIDIOC_G_CTRL) failed")
        return self.values[option.name]

    def set_option(self, option, value) -> None:
        minimum, maximum, step, _default, read_only = self._row(option)
        if read_only:
            raise RuntimeError(f"option {option.name} is read-only")
        value = float(value)
        if not minimum <= value <= maximum:
            raise RuntimeError(f"out of range value for argument \"value\" ({value})")
        if step > 0 and abs(((value - minimum) / step) - round((value - minimum) / step)) > 1e-9:
            raise RuntimeError(f"value {value} is not on the {step} step")
        self.values[option.name] = value
        self.writes.append((option.name, value))

    def get_option_range(self, option) -> Range:
        minimum, maximum, step, default, _ = self._row(option)
        return Range(minimum, maximum, step, default)

    def is_option_read_only(self, option) -> bool:
        return bool(self._row(option)[4])

    def get_supported_options(self) -> list[Option]:
        return [getattr(self.options, name) for name in self.rows]

    def supports_info(self, _key) -> bool:  # pragma: no cover - not used by the driver
        return False


class FakeRsDevice:
    def __init__(self, sensors: list[FakeSensor], *, color: FakeSensor | None, **info):
        self.info = info
        self.sensors = sensors
        self.color = color
        self.resets = 0

    def supports(self, key) -> bool:
        return key in self.info

    def get_info(self, key):
        return self.info[key]

    def first_depth_sensor(self) -> FakeSensor:
        return self.sensors[0]

    def first_color_sensor(self) -> FakeSensor:
        if self.color is None:
            raise RuntimeError("Could not find requested sensor type!")
        return self.color

    def query_sensors(self) -> list[FakeSensor]:
        return list(self.sensors)

    def hardware_reset(self) -> None:
        self.resets += 1


class FakeRs:
    """``pyrealsense2`` with devices that have sensors. ``pipelines`` counts any attempt to stream (it must stay 0)."""

    __version__ = "2.58.3"

    def __init__(self, devices=()):
        self.devices = list(devices)
        self.camera_info = SimpleNamespace(**{name: name for name in diagnostics.SDK_FIELDS})
        self.option = SimpleNamespace(**{name: Option(name) for name in OPTION_NAMES})
        self.loads = self.contexts = self.queries = self.pipelines = 0

    def load(self):
        self.loads += 1
        return self

    def context(self):
        self.contexts += 1
        sdk = self

        class Context:
            def query_devices(self):
                sdk.queries += 1
                return list(sdk.devices)

        return Context()

    def pipeline(self, *_args, **_kwargs):
        self.pipelines += 1
        raise AssertionError("a stream was started: idle config must never start the pipeline")

    def config(self):
        self.pipelines += 1
        raise AssertionError("a stream config was built: idle config must never start the pipeline")


def d435(sdk: FakeRs, serial: str, physical_port: str, *, fail_get=(), **extra) -> FakeRsDevice:
    color = FakeSensor("RGB Camera", D435_COLOR, options=sdk.option, fail_get=fail_get)
    depth = FakeSensor("Stereo Module", D435_DEPTH, options=sdk.option, fail_get=fail_get)
    info = dict(name="Intel RealSense D435", serial_number=serial, firmware_version="5.15.1",
                recommended_firmware_version="5.15.1", usb_type_descriptor="3.2", physical_port=physical_port,
                product_id="0B07", product_line="D400", connection_type="USB")
    info.update(extra)
    return FakeRsDevice([depth, color], color=color, **info)


def d405(sdk: FakeRs, serial: str, physical_port: str, *, fail_get=(), **extra) -> FakeRsDevice:
    stereo = FakeSensor("Stereo Module", D405_STEREO, options=sdk.option, fail_get=fail_get)
    info = dict(name="Intel RealSense D405", serial_number=serial, firmware_version="5.17.0.10",
                recommended_firmware_version="5.17.0.10", usb_type_descriptor="3.2", physical_port=physical_port,
                product_id="0B5B", product_line="D400", connection_type="USB")
    info.update(extra)
    return FakeRsDevice([stereo], color=None, **info)
