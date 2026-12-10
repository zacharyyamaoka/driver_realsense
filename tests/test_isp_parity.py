"""The fast ISP keeps every output byte: new ``isp`` vs the frozen oracle ``tests/_isp_reference.py`` (ab057b1).

WHY byte-identical (2026-12-10, the twin's frame-rate fix): the ISP was made fast by removing passes, temporaries and
float64 round trips, never by changing a value. A recorded replay, a seeded twin frame or a tuned threshold downstream
must not move, so every comparison here is ``array_equal`` on the output bytes, not a tolerance.
"""

from __future__ import annotations

import itertools
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _isp_reference as reference  # noqa: E402

from driver_realsense import firmware_twin as fw  # noqa: E402
from driver_realsense import isp  # noqa: E402
from driver_realsense.firmware_twin import FirmwareTwin  # noqa: E402
from driver_realsense.records import ColorConfig, DepthConfig, RgbdConfig  # noqa: E402

HEIGHT, WIDTH = 120, 160  # a small frame keeps the sweep fast; one full 640x480 case below covers the real size


def sensor_image(height: int = HEIGHT, width: int = WIDTH, seed: int = 7) -> np.ndarray:
    """Linear sensor values with texture, a gradient, true black and over-full-scale highlights (clipping paths)."""

    generator = np.random.default_rng(seed)
    rows, cols = np.mgrid[0:height, 0:width]
    ramp = ((rows + cols) / float(height + width))[..., None] * np.array([1.2, 0.9, 0.6])
    texture = generator.random((height, width, 3)) * 0.5
    image = (ramp + texture).astype(np.float32)
    image[: height // 8] = 0.0                    # black band
    image[-height // 8:] *= np.float32(1.8)       # blown highlights
    return image


def depth_image(height: int = HEIGHT, width: int = WIDTH, seed: int = 11) -> np.ndarray:
    """Ideal depth spanning too-near, valid, too-far, NaN and inf."""

    generator = np.random.default_rng(seed)
    depth = generator.uniform(0.05, 12.0, size=(height, width))
    depth[0, :10] = np.nan
    depth[1, :10] = np.inf
    depth[2, :10] = -np.inf
    return depth


COLOR_SWEEP = [
    ColorConfig(auto_exposure=False, auto_white_balance=False),
    *[ColorConfig(auto_exposure=False, auto_white_balance=False, gain=gain) for gain in (0.0, 16.0, 64.0, 128.0)],
    *[ColorConfig(auto_exposure=False, auto_white_balance=False, white_balance_k=k) for k in (2800.0, 3700.0, 6500.0)],
    *[ColorConfig(auto_exposure=False, auto_white_balance=False, brightness=b) for b in (-64.0, 20.0, 64.0)],
    *[ColorConfig(auto_exposure=False, auto_white_balance=False, contrast=c) for c in (0.0, 30.0, 100.0)],
    *[ColorConfig(auto_exposure=False, auto_white_balance=False, gamma=g) for g in (100.0, 220.0, 500.0)],
    *[ColorConfig(auto_exposure=False, auto_white_balance=False, saturation=s) for s in (0.0, 30.0, 100.0)],
    *[ColorConfig(auto_exposure=False, auto_white_balance=False, sharpness=s) for s in (0.0, 49.0, 51.0, 100.0)],
    *[ColorConfig(auto_exposure=False, auto_white_balance=False, hue_deg=h) for h in (-180.0, -40.0, 45.0, 180.0)],
    ColorConfig(auto_exposure=False, auto_white_balance=False, gain=96.0, white_balance_k=3200.0, brightness=-20.0,
                contrast=70.0, gamma=400.0, saturation=90.0, sharpness=80.0, hue_deg=30.0),
    ColorConfig(),  # the autos on: develop_color ignores them, the twin's loops do not (twin sweep below)
]
EXPOSURES = (None, 1.0, 40.0, 166.0, 1000.0, 10000.0)

DEPTH_SWEEP = [
    DepthConfig(),
    DepthConfig(emitter_enabled=False),
    *[DepthConfig(laser_power=power) for power in (0.0, 30.0, 150.0, 360.0)],
]


def _same(new: np.ndarray, old: np.ndarray) -> None:
    assert new.dtype == old.dtype and new.shape == old.shape
    differ = np.count_nonzero(new.view(np.uint8) != old.view(np.uint8))
    assert differ == 0, f"{differ} bytes differ (dtype {new.dtype})"


@pytest.mark.parametrize("controls", COLOR_SWEEP, ids=lambda c: repr(c)[12:80])
@pytest.mark.parametrize("noisy", [False, True], ids=["clean", "noisy"])
def test_develop_color_is_byte_identical(controls, noisy):
    image = sensor_image()
    for white_balance_k in (None, 2800.0, 5110.0):
        new_rng, old_rng = (np.random.default_rng(3), np.random.default_rng(3)) if noisy else (None, None)
        new = isp.develop_color(image, controls, white_balance_k=white_balance_k, rng=new_rng)
        old = reference.develop_color(image, controls, white_balance_k=white_balance_k, rng=old_rng)
        _same(new, old)
        if noisy:  # the noise generator is left where the old code left it: the next frame's noise is the same too
            assert new_rng.bit_generator.state == old_rng.bit_generator.state


def test_develop_color_does_not_write_its_input():
    image = sensor_image()
    before = image.copy()
    isp.develop_color(image, ColorConfig(sharpness=90.0), rng=np.random.default_rng(0))
    _same(image, before)


@pytest.mark.parametrize("exposure", EXPOSURES)
@pytest.mark.parametrize("controls", COLOR_SWEEP[:6] + COLOR_SWEEP[-2:], ids=lambda c: repr(c)[12:80])
def test_color_pipeline_is_byte_identical(controls, exposure):
    radiance = sensor_image(seed=5) * np.float32(0.7)
    new = isp.color_pipeline(radiance, controls, exposure=exposure, rng=np.random.default_rng(1))
    old = reference.color_pipeline(radiance, controls, exposure=exposure, rng=np.random.default_rng(1))
    _same(new, old)


@pytest.mark.parametrize("controls", DEPTH_SWEEP, ids=lambda c: repr(c)[12:70])
@pytest.mark.parametrize("noisy", [False, True], ids=["clean", "noisy"])
@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_depth_pipeline_is_byte_identical(controls, noisy, dtype):
    depth = depth_image().astype(dtype)
    before = depth.copy()
    for fx in (383.7, 615.0, 1380.25):
        new_rng, old_rng = (np.random.default_rng(9), np.random.default_rng(9)) if noisy else (None, None)
        new = isp.depth_pipeline(depth, controls, fx, rng=new_rng)
        old = reference.depth_pipeline(depth, controls, fx, rng=old_rng)
        _same(new, old)
        if noisy:
            assert new_rng.bit_generator.state == old_rng.bit_generator.state
    _same(depth, before)  # never writes its input


def test_full_frame_develop_and_depth_are_byte_identical():
    image, depth = sensor_image(480, 640), depth_image(480, 640).astype(np.float32)
    controls = ColorConfig(auto_exposure=False, auto_white_balance=False, sharpness=70.0, hue_deg=10.0)
    _same(isp.develop_color(image, controls, rng=np.random.default_rng(2)),
          reference.develop_color(image, controls, rng=np.random.default_rng(2)))
    _same(isp.depth_pipeline(depth, DepthConfig(), 615.0, rng=np.random.default_rng(2)),
          reference.depth_pipeline(depth, DepthConfig(), 615.0, rng=np.random.default_rng(2)))


def test_the_onboard_loops_meter_identically():
    for seed, scale in itertools.product((0, 1, 2), (0.02, 0.3, 1.5)):
        image = sensor_image(seed=seed) * np.float32(scale)
        assert isp.estimate_white_balance_k(image) == reference.estimate_white_balance_k(image)
        assert isp.mean_linear_luma(image) == reference.mean_linear_luma(image)
        for exposure, fps in ((166.0, 30), (3.0, 6), (9000.0, 90)):
            assert (isp.auto_exposure_step(exposure, isp.mean_linear_luma(image), fps)
                    == reference.auto_exposure_step(exposure, reference.mean_linear_luma(image), fps))
    for kelvin in np.arange(2800.0, 6501.0, 10.0):
        _same(isp.white_balance_gains(float(kelvin)), reference.white_balance_gains(float(kelvin)))
    for hue, saturation in itertools.product((-180.0, -3.0, 0.0, 77.0), (0.0, 64.0, 100.0)):
        _same(isp.hue_saturation_matrix(hue, saturation), reference.hue_saturation_matrix(hue, saturation))
    image8 = (sensor_image().clip(0, 1) * 255).astype(np.uint8)
    _same(isp.decode_srgb(image8), reference.decode_srgb(image8))


# ---- the whole twin frame, through capture(): sensor stage, AE/AWB loops, ISP ---------------------------------------
class TexturedScene:
    """A deterministic robot_models Scene: a fixed texture over a tilted plane (no renderer, no GL)."""

    def look(self, camera, camera_pose=None):
        from robot_models.sensors.camera_model import SceneView

        generator = np.random.default_rng(camera.width)
        rows, cols = np.mgrid[0:camera.height, 0:camera.width]
        radiance = generator.random((camera.height, camera.width, 3)) * 0.3 + (cols / camera.width)[..., None] * 0.4
        return SceneView(radiance=radiance, depth_m=0.4 + 2.0 * rows / camera.height)


TWIN_SWEEP = [
    RgbdConfig().manual(),
    RgbdConfig().manual().with_color(exposure=1000.0, gain=100.0, white_balance_k=3000.0, sharpness=75.0),
    RgbdConfig().manual().with_color(width=1280, height=720).with_depth(emitter_enabled=False),
    RgbdConfig(),                                                     # AE + AWB on
    RgbdConfig().manual().with_color(auto_exposure=True),             # AE only
    RgbdConfig().manual().with_color(auto_white_balance=True),        # AWB only
]


def _frames(config: RgbdConfig, isp_module, monkeypatch, frames: int = 6):
    monkeypatch.setattr(fw, "isp", isp_module)
    twin = FirmwareTwin(TexturedScene(), seed=4)
    twin.start(config)
    captured = [twin.capture() for _ in range(frames)]
    readback = twin.read_back()
    twin.stop()
    monkeypatch.undo()
    return captured, readback


@pytest.mark.parametrize("config", TWIN_SWEEP, ids=["manual", "long-exposure", "1280x720", "ae+awb", "ae", "awb"])
def test_twin_frames_are_byte_identical(config, monkeypatch):
    new, new_readback = _frames(config, isp, monkeypatch)
    old, old_readback = _frames(config, reference, monkeypatch)
    for after, before in zip(new, old):
        _same(after.rgb, before.rgb)
        _same(after.depth_m, before.depth_m)
        assert (after.actual_exposure, after.actual_gain) == (before.actual_exposure, before.actual_gain)
    assert new_readback == old_readback


def test_the_oracle_is_the_code_this_test_froze():
    """A ruler that can fail: the oracle is not the module under test, and it is the ab057b1 code (its source hash)."""

    import hashlib

    assert reference is not isp
    body = Path(reference.__file__).read_text().split('# A modeled D435 image pipeline', 1)[1]
    assert hashlib.sha256(body.encode()).hexdigest()[:16] == ORACLE_BODY_SHA256_16


ORACLE_BODY_SHA256_16 = "694add082925f4c2"




# ---- noise drawn ahead (off the capture thread) is the stream the ISP would have drawn in place ---------------------
def test_noise_drawn_ahead_is_the_stream_drawn_in_place():
    """Oracle: a plain generator from the same seed, the frozen reference ISP, frame after frame, across a stop and a
    resolution change; and after the last stop the twin's generator stands exactly where the in-place stream ends.

    WHY (2026-12-10): the twin draws the next frame's read noise on a worker thread while the current frame is
    developed; a seeded twin must still give the bytes, and leave the generator, that drawing in place gives.
    """

    from driver_realsense.firmware_twin import sensor_settings

    scene = TexturedScene()
    twin = FirmwareTwin(scene, seed=4)
    oracle = np.random.default_rng(4)
    small = RgbdConfig().manual().with_color(sharpness=75.0)
    wide = RgbdConfig().manual().with_color(width=1280, height=720, gain=100.0)
    for config, frames in ((small, 3), (wide, 2), (small, 2)):
        twin.start(config)
        held = twin.state.config
        optics = twin.optics(held.color.width, held.color.height)
        for _ in range(frames):
            frame = twin.capture()
            render = optics.render(scene, sensor_settings(held.color.exposure, held.color.gain))
            sensor_linear = np.asarray(render.pixels, dtype=np.float32)
            _same(frame.rgb, reference.develop_color(sensor_linear, held.color, rng=oracle))
            _same(frame.depth_m, reference.depth_pipeline(render.depth_m, held.depth, optics.fx, rng=oracle))
        twin.stop()
    assert twin._rng.bit_generator.state == oracle.bit_generator.state
