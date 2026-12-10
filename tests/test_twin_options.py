"""The twin's option table beyond the D435 contract: other models, the table's own rules, and its provenance."""

from __future__ import annotations

import numpy as np
import pytest

from driver_realsense import (
    DRIVER_METHODS,
    OptionAmbiguousError,
    OptionNotSupportedError,
    OptionOutOfRangeError,
    RealSenseCamera,
    RealSenseDigitalTwin,
    RealsenseConfig,
    RgbdConfig,
    open_camera,
    unverified_rows,
)
from driver_realsense.options import MODELS, OptionTable, canonical_model, model_options, quantize_checked

MANUAL = RealsenseConfig().manual()


class FlatScene:
    """A grey wall 1 m away: enough for the option table, no renderer (a robot_models Scene)."""

    def look(self, camera, camera_pose=None):
        from robot_models.sensors.camera_model import SceneView

        shape = (camera.height, camera.width)
        return SceneView(radiance=np.full((*shape, 3), (128 / 255) ** 2.2), depth_m=np.full(shape, 1.0))

    def default_camera(self, width, height, **others):
        from robot_models.sensors.camera_model import PinholeCameraModel

        return PinholeCameraModel(width, height, 600.0, 600.0, width / 2, height / 2, **others)


def twin(model="D435"):
    return RealSenseDigitalTwin(FlatScene(), model=model)


def test_both_backends_carry_every_driver_method():
    for name in DRIVER_METHODS:
        assert hasattr(RealSenseCamera, name), name
        assert hasattr(RealSenseDigitalTwin, name), name


def test_realsense_config_is_the_rgbd_config():
    assert RealsenseConfig is RgbdConfig


def test_open_camera_twin_and_refusal():
    camera = open_camera("twin", scene=FlatScene(), model="D405")
    assert isinstance(camera, RealSenseDigitalTwin) and camera.model == "D405"
    with pytest.raises(ValueError):
        open_camera("simulated")


def test_model_words_and_aliases():
    assert canonical_model("Intel RealSense D435I") == "D435I"
    assert canonical_model("d405") == "D405"
    assert model_options("D435IF") is MODELS["D435"]
    with pytest.raises(ValueError):
        RealSenseDigitalTwin(FlatScene(), model="D455")  # not modelled yet: refused, never silently a D435


def test_d435_alias_twin_reports_its_own_model_word():
    camera = twin("D435i")
    camera.start(MANUAL)
    assert camera.model == "D435I"
    assert camera.description.kind == "digital-twin-d435i"
    assert camera.conf_get("laser_power") == 150.0


def test_d405_has_no_projector_and_one_shared_exposure():
    camera = twin("D405")
    camera.start(MANUAL.with_color(exposure=166.0).with_depth(exposure_us=8500.0))
    with pytest.raises(OptionNotSupportedError):
        camera.conf_get("laser_power")
    with pytest.raises(OptionNotSupportedError):
        camera.conf_set("depth.emitter_enabled", 0)
    # one module: the colour push then the depth push land on the same option, depth last (the real push order)
    assert camera.conf_get("exposure") == 8500.0
    assert camera.conf_get("color.exposure") == camera.conf_get("depth.exposure") == 8500.0
    camera.conf_set("color.gain", 40)
    assert camera.conf_get("depth.gain") == 40.0
    assert camera.conf_get("gain") == 40.0  # a bare name is unique on a one-module camera


def test_d435_bare_name_on_two_sensors_is_ambiguous():
    camera = twin()
    camera.start(MANUAL)
    with pytest.raises(OptionAmbiguousError):
        camera.conf_set("gain", 40)


def test_every_d405_row_is_flagged_unverified_with_a_source():
    rows = MODELS["D405"].rows
    assert rows and all(not row.verified for row in rows)
    assert all(row.source for row in unverified_rows())


def test_verified_rows_are_the_live_d435_numbers():
    verified = {f"{row.sensor}.{row.name}": row for row in MODELS["D435"].rows if row.verified}
    assert verified["color.white_balance"].step == 10.0
    assert verified["depth.laser_power"].step == 30.0
    assert (verified["color.exposure"].minimum, verified["color.exposure"].maximum) == (1.0, 10000.0)


def test_redundant_manual_ae_write_resets_colour_exposure():
    # measured 2026-11-10 (fw 5.15.1): a redundant enable_auto_exposure=0 resets exposure to 166
    camera = twin()
    camera.start(MANUAL.with_color(exposure=400.0))
    assert camera.conf_get("color.exposure") == 400.0
    camera.conf_set("color.enable_auto_exposure", 0)
    assert camera.conf_get("color.exposure") == 166.0
    assert camera.read_back().color.exposure == 166.0


def test_start_under_auto_does_not_write_manual_values():
    camera = twin()
    camera.start(MANUAL.with_color(exposure=400.0, gain=20.0))
    camera.apply(RgbdConfig().with_color(exposure=50.0, gain=100.0))  # AE on: exposure/gain are AE's
    assert camera.conf_get("color.enable_auto_exposure") == 1.0
    assert camera.conf_get("color.exposure") == 400.0
    assert camera.conf_get("color.gain") == 20.0


def test_conf_set_reaches_the_image():
    camera = twin()
    camera.start(MANUAL.with_color(exposure=100.0, gain=16.0))
    dark = camera.capture().mean_luma
    camera.conf_set("color.gain", 128)
    bright = camera.capture().mean_luma
    assert bright > dark * 1.15


def test_quantize_checked_rules():
    assert quantize_checked("x", 3005, 2800, 6500, 10) == 3000.0
    assert quantize_checked("x", 0.0010004, 0.000001, 0.01, 0.000001) == 0.001
    with pytest.raises(OptionOutOfRangeError):
        quantize_checked("x", "abc", 0, 1, 1)
    with pytest.raises(OptionOutOfRangeError):
        quantize_checked("x", float("inf"), 0, 1, 1)


def test_table_reset_restores_defaults():
    table = OptionTable("D435")
    table.set("color.gain", 10)
    table.set("depth.laser_power", 0)
    table.reset()
    assert table.get("color.gain") == 64.0 and table.get("depth.laser_power") == 150.0
