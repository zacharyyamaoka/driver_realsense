"""Which RealSense cameras are there, over any transport, without touching one: ``MATCHES`` and ``discover()``.

WHY robot_msgs ``DeviceAddress`` (Zach, 2026-12-10: "also support ethernet, etc different types"): a D435 on USB and a
D555 over PoE are both devices this driver claims, and RobotDx keys every device by ``address_key``.

- **USB (D4xx):** ``Usb(0x8086, <pid>)`` for each Intel RealSense product id in the vendor's own udev rules
  (``USB_PRODUCT_IDS_SOURCE``). Read from sysfs only: ``idVendor`` / ``idProduct`` / ``serial`` files, never the SDK,
  a ``/dev`` node or a stream. RealSense's own vendor id 0x38E5 (the D500 family over USB; the vendor's rules say it
  is RealSense-exclusive) is claimed whole, ``Usb(0x38E5)`` (any product; robot_msgs >= 0.29 key ``usb:38e5:*``).
- **Ethernet (D555 PoE):** nothing on the wire names a RealSense without talking to it (librealsense finds a D555
  over DDS multicast, which is active), so a networked camera is *declared*: ``discover(ethernet_hosts=...)`` or
  ``REALSENSE_ETHERNET="host[:port], ..."``. The vendor's active check is ``rs-enumerate-devices --eth-only -s``.
"""

from __future__ import annotations

import os
from collections.abc import Iterable
from pathlib import Path

from robot_msgs.control import DeviceAddress, Ethernet, Usb

INTEL_VENDOR_ID = 0x8086
REALSENSE_VENDOR_ID = 0x38E5
SYSFS_USB_DEVICES = Path("/sys/bus/usb/devices")
ETHERNET_ENV = "REALSENSE_ETHERNET"

USB_PRODUCT_IDS_SOURCE = (
    "librealsense2-udev-rules 2.59.1 (/lib/udev/rules.d/60-librealsense2-udev-rules.rules, read 2026-12-10): "
    "the 'Device rules for Intel RealSense devices' block, 0ad1..1156"
)
# WHY these and not 8086:*: Intel's vendor id covers NICs, hubs and Bluetooth too. Every id below is in the vendor's
# udev rules (a test re-reads the file). Left out on purpose: the legacy R200/F200/SR300 ids before 0ad1, the
# recovery (DFU) ids, and 0b0d / 0b3d / 0b64, which this package's diagnostics names L515 (0b64) and recalls as the
# L500 line (0b0d, 0b3d; not read from a file) — not D4xx, and librealsense 2.58 no longer drives them.
REALSENSE_D4XX_PRODUCT_IDS: tuple[int, ...] = (
    0x0AD1, 0x0AD2, 0x0AD3, 0x0AD4, 0x0AD5, 0x0AD6, 0x0AF2, 0x0AF6, 0x0AFE, 0x0AFF, 0x0B00, 0x0B01, 0x0B03, 0x0B07,
    0x0B0C, 0x0B3A, 0x0B48, 0x0B49, 0x0B4B, 0x0B4D, 0x0B52, 0x0B56, 0x0B5B, 0x0B5C, 0x0B68, 0x0B6A, 0x0B6B, 0x1155,
    0x1156,
)
# The product word for the ids this package has seen named (diagnostics.KNOWN_MODELS); every other id stays unnamed
# until a device or the SDK names it.
USB_MODELS = {0x0B07: "D435", 0x0B3A: "D435I", 0x0B5B: "D405", 0x0B5C: "D455"}

MATCHES: tuple[DeviceAddress, ...] = (
    *(Usb(INTEL_VENDOR_ID, product_id) for product_id in REALSENSE_D4XX_PRODUCT_IDS),
    # WHY the whole vendor: 0x38E5 is RealSense-exclusive (the vendor's udev rules), so any product of it is ours.
    Usb(REALSENSE_VENDOR_ID),
    # WHY a bare Ethernet(): an IP camera is claimed by declaration (see module doc), so the pattern is any host.
    Ethernet(),
)


def model_of(address: DeviceAddress) -> str | None:
    """The model word for a USB address whose product id names one; None when unknown or not USB."""

    if isinstance(address, Usb) and address.vendor_id == INTEL_VENDOR_ID:
        return USB_MODELS.get(address.product_id)
    return None


def _read(path: Path) -> str | None:
    try:
        return path.read_text().strip() or None
    except OSError:
        return None


def _usb(sysfs_root: Path) -> list[Usb]:
    found: list[Usb] = []
    try:
        folders = sorted(sysfs_root.iterdir())
    except OSError:
        return found
    for folder in folders:
        if ":" in folder.name:  # an interface (6-1:1.0), not a device
            continue
        vendor, product = _read(folder / "idVendor"), _read(folder / "idProduct")
        if vendor is None or product is None:
            continue
        try:
            vendor_id, product_id = int(vendor, 16), int(product, 16)
        except ValueError:
            continue
        ours = (vendor_id == INTEL_VENDOR_ID and product_id in REALSENSE_D4XX_PRODUCT_IDS) or (
            vendor_id == REALSENSE_VENDOR_ID)
        if not ours:
            continue
        serial = _read(folder / "serial")
        if serial is not None and ("@" in serial or any(ch.isspace() for ch in serial)):
            serial = None  # robot_msgs keys cannot carry it; the port path still names the device
        found.append(Usb(vendor_id, product_id, serial=serial, port_path=folder.name))
    return found


def _ethernet(hosts: Iterable[str]) -> list[Ethernet]:
    found: list[Ethernet] = []
    for entry in hosts:
        entry = entry.strip()
        if not entry:
            continue
        host, colon, port = entry.rpartition(":") if entry.count(":") == 1 else (entry, "", "")
        found.append(Ethernet(host=host, port=int(port)) if colon else Ethernet(host=entry))
    return found


def discover(*, sysfs_root: Path = SYSFS_USB_DEVICES, ethernet_hosts: Iterable[str] | None = None) -> list[DeviceAddress]:
    """Every RealSense this machine can see, passively: USB from sysfs, Ethernet from the declared hosts.

    ``ethernet_hosts`` None reads ``REALSENSE_ETHERNET`` (comma-separated ``host`` or ``host:port``; an IPv6 host
    needs its own declaration path, not this list). Opens nothing: no SDK, no ``/dev`` node, no socket.
    """

    if ethernet_hosts is None:
        ethernet_hosts = os.environ.get(ETHERNET_ENV, "").split(",")
    return [*_usb(Path(sysfs_root)), *_ethernet(ethernet_hosts)]


__all__ = ["MATCHES", "REALSENSE_D4XX_PRODUCT_IDS", "USB_MODELS", "discover", "model_of"]
