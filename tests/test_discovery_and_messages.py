"""Passive discovery over USB and Ethernet, and the robot_msgs / robot_models types at the driver's edge (rung D1).

Discovery is read from a fake sysfs tree here: nothing opens a camera, a /dev node or a socket.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from robot_msgs.control import Ethernet, Usb, address_key, matches
from robot_msgs.sensor import CameraSettings

from driver_realsense import RealsenseConfig, discovery, messages
from driver_realsense.records import RgbdFrame


def usb_device(root: Path, port: str, vendor: str, product: str, serial: str | None = None) -> None:
    folder = root / port
    folder.mkdir(parents=True)
    (folder / "idVendor").write_text(vendor + "\n")
    (folder / "idProduct").write_text(product + "\n")
    if serial is not None:
        (folder / "serial").write_text(serial + "\n")


@pytest.fixture
def sysfs(tmp_path):
    root = tmp_path / "usb_devices"
    usb_device(root, "6-1", "8086", "0b07", "044322072026")  # D435
    usb_device(root, "4-2.1", "8086", "0b5b", "219323070276")  # D405 (its USB serial)
    usb_device(root, "1-2", "0483", "5740", "272813EF")  # an fdcanusb: not ours
    usb_device(root, "3-1", "8086", "1234")  # an Intel device that is no RealSense
    usb_device(root, "5-3", "38e5", "0c01", "D555X")  # RealSense's own vendor id (D500 family over USB)
    (root / "6-1:1.0").mkdir()  # an interface folder: never a device
    return root


def test_matches_are_robot_msgs_addresses_for_every_transport():
    assert all(isinstance(pattern, (Usb, Ethernet)) for pattern in discovery.MATCHES)
    assert Usb(0x8086, 0x0B07) in discovery.MATCHES and Usb(0x8086, 0x0B5B) in discovery.MATCHES
    assert any(isinstance(pattern, Ethernet) for pattern in discovery.MATCHES)  # D555 PoE
    assert Usb(0x38E5) in discovery.MATCHES  # the RealSense vendor id, any product (robot_msgs 0.29 wildcard)
    assert any(matches(pattern, Usb(0x38E5, 0x1234)) for pattern in discovery.MATCHES)


def test_every_usb_match_is_in_the_vendors_own_udev_rules():
    assert discovery.USB_PRODUCT_IDS_SOURCE.startswith("librealsense2-udev-rules")
    rules = Path("/lib/udev/rules.d/60-librealsense2-udev-rules.rules")
    if not rules.is_file():
        pytest.skip("librealsense2-udev-rules not installed here")
    text = rules.read_text()
    for pattern in discovery.MATCHES:
        if isinstance(pattern, Usb) and pattern.product_id is None:  # a whole vendor: its id must be in the rules
            assert f'ATTRS{{idVendor}}=="{pattern.vendor_id:04x}"' in text, hex(pattern.vendor_id)
        elif isinstance(pattern, Usb):
            assert f'ATTRS{{idProduct}}=="{pattern.product_id:04x}"' in text, hex(pattern.product_id)


def test_discover_lists_realsense_usb_devices_passively(sysfs):
    found = discovery.discover(sysfs_root=sysfs, ethernet_hosts=())
    keys = sorted(address_key(address) for address in found)
    assert keys == ["usb:38e5:0c01:D555X@5-3", "usb:8086:0b07:044322072026@6-1", "usb:8086:0b5b:219323070276@4-2.1"]
    for address in found:
        if address.vendor_id == 0x8086:
            assert any(matches(pattern, address) for pattern in discovery.MATCHES)


def test_discover_takes_declared_ethernet_cameras_without_contacting_them(sysfs, monkeypatch):
    monkeypatch.setenv("REALSENSE_ETHERNET", "192.168.11.55, d555-lab.local:50051")
    found = discovery.discover(sysfs_root=sysfs)
    ethernet = [address_key(address) for address in found if isinstance(address, Ethernet)]
    assert ethernet == ["eth:192.168.11.55", "eth:d555-lab.local:50051"]


def test_discover_on_a_machine_without_usb_sysfs_is_empty(tmp_path):
    assert discovery.discover(sysfs_root=tmp_path / "missing", ethernet_hosts=()) == []


def test_model_of_names_only_what_is_known():
    assert discovery.model_of(Usb(0x8086, 0x0B07)) == "D435"
    assert discovery.model_of(Usb(0x8086, 0x0AD1)) is None


# ---- robot_msgs <-> this driver's types, and back ----------------------------------------------------------------
def test_config_to_camera_settings_and_back_is_exact():
    config = RealsenseConfig().manual().with_color(exposure=250, gain=32, white_balance_k=3000, gamma=200, fps=15)
    settings = messages.to_camera_settings(config)
    assert isinstance(settings, CameraSettings)
    assert settings.exposure_time == pytest.approx(0.025)  # 250 x 100 us, in seconds (SI)
    assert settings.white_balance == 3000 and settings.frame_rate == 15 and settings.auto_exposure is False
    assert settings.gain is None and settings.header.meta["realsense.color.gain"] == "32.0"  # no dB mapping is known
    assert messages.from_camera_settings(settings, RealsenseConfig()) == config


def test_camera_settings_with_only_some_fields_change_only_those():
    base = RealsenseConfig().manual()
    changed = messages.from_camera_settings(CameraSettings(exposure_time=0.008), base)
    assert changed == base.with_color(exposure=80.0)


def test_frame_to_robot_models_rgbd_frame():
    pytest.importorskip("robot_models")
    from robot_models.interfaces import RgbdFrame as ModelsRgbdFrame

    frame = RgbdFrame(rgb=np.zeros((4, 6, 3), np.uint8), depth_m=np.ones((4, 6), np.float32), timestamp_s=2.5,
                      frame_number=7, actual_exposure=166.0)
    out = messages.to_rgbd_frame(frame, frame_id="overhead_optical")
    assert isinstance(out, ModelsRgbdFrame)
    assert out.color.encoding == "rgb8" and out.depth.encoding == "32FC1" and out.header.stamp == 2.5
    assert out.header.frame_id == "overhead_optical" and out.header.meta["frame_number"] == "7"
    back = messages.from_rgbd_frame(out)
    assert np.array_equal(back.rgb, frame.rgb) and np.array_equal(back.depth_m, frame.depth_m)
    assert back.timestamp_s == 2.5 and back.frame_number == 7


def test_the_outside_is_robot_models_camera_rgbd():
    pytest.importorskip("robot_models")
    from robot_models.interfaces import CAMERA_RGBD

    assert messages.contract() is CAMERA_RGBD
