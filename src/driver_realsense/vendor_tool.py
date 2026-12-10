"""Read the vendor's own tool, ``rs-enumerate-devices``, so rung D1 can hold the driver to it (never to our own code).

    rs-enumerate-devices -s      # one row per camera: name, serial, firmware
    rs-enumerate-devices -o      # per sensor: every supported option with min ... max, step, default

The parsers are pure (text in, data out). WHY the format is written down here and tested on a written sample: no
captured output of either command exists on this machine and no camera may be opened from this lane, so the sample
follows librealsense ``tools/enumerate-devices/rs-enumerate-devices.cpp`` as recalled (2.5x). The gated D1 test runs
the real command; if the parser misreads real output, that test fails loudly (nothing parsed = FAIL, never a pass).
"""

from __future__ import annotations

import re
import subprocess
from dataclasses import dataclass

TOOL = "rs-enumerate-devices"
# Sensor names as the SDK prints them -> this driver's physical sensor words.
SENSORS = {"stereo module": "depth", "rgb camera": "color"}
_OPTION = re.compile(
    r"^\s+(?P<name>[A-Za-z][\w /-]*?)\s*:\s*(?P<min>-?[\d.eE+-]+)\s*\.\.\.\s*(?P<max>-?[\d.eE+-]+)"
    r"\s+(?P<step>-?[\d.eE+-]+)\s+(?P<default>-?[\d.eE+-]+)\s*$"
)


@dataclass(frozen=True)
class ToolDevice:
    name: str
    serial: str
    firmware: str


@dataclass(frozen=True)
class ToolOption:
    sensor: str  # "depth" / "color" / the SDK's sensor name lower-cased when unknown
    name: str  # rs.option spelling: "Laser Power" -> "laser_power"
    minimum: float
    maximum: float
    step: float
    default: float


def option_word(label: str) -> str:
    """``"Enable Auto Exposure"`` -> ``"enable_auto_exposure"`` (the rs.option enum spelling)."""

    return re.sub(r"[^a-z0-9]+", "_", label.strip().lower()).strip("_")


def parse_short(text: str) -> list[ToolDevice]:
    """``rs-enumerate-devices -s`` -> one ToolDevice per row under the ``Device Name / Serial Number`` header."""

    devices: list[ToolDevice] = []
    lines = text.splitlines()
    for index, line in enumerate(lines):
        if line.strip().startswith("Device Name") and "Serial Number" in line:
            for row in lines[index + 1:]:
                cells = [cell for cell in re.split(r"\s{2,}", row.strip()) if cell]
                if len(cells) < 3:
                    break
                devices.append(ToolDevice(cells[0], cells[1], cells[2]))
            break
    return devices


def parse_options(text: str) -> dict[str, ToolOption]:
    """``rs-enumerate-devices -o`` -> ``{"depth.laser_power": ToolOption, ...}``."""

    found: dict[str, ToolOption] = {}
    sensor = ""
    for line in text.splitlines():
        header = re.match(r"^\s*Options for (.+?)\s*$", line)
        if header:
            label = header.group(1).strip().lower()
            sensor = SENSORS.get(label, label)
            continue
        match = _OPTION.match(line)
        if match and sensor:
            name = option_word(match.group("name"))
            found[f"{sensor}.{name}"] = ToolOption(
                sensor, name, *(float(match.group(key)) for key in ("min", "max", "step", "default")))
    return found


def run(*args: str, timeout_s: float = 60.0) -> str:
    """Run the vendor tool and return stdout. It opens every RealSense (no stream): call only behind the real gate."""

    completed = subprocess.run([TOOL, *args], capture_output=True, text=True, timeout=timeout_s, check=True)
    return completed.stdout
