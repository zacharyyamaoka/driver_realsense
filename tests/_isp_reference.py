"""FROZEN copy of src/driver_realsense/isp.py at ab057b1 (2026-12-10): the parity oracle for the fast ISP.

WHY frozen and live rather than golden hashes: the fast ISP must keep every output byte (tests/test_isp_parity.py),
and pow/matmul round per CPU (SIMD dispatch), so recorded hashes would fail on another machine while this oracle runs
on the same machine as the code under test. Never edit it to make a parity test pass; the module docstring that
follows is the original one.
"""

# A modeled D435 image pipeline: pure functions from controls to pixels.
#
# This is the twin's counterpart of the RGB sensor's ISP and the stereo
# ASIC.  It is calibrated to be *directionally and proportionally* faithful,
# not radiometrically exact: at the D435 default control values the pipeline
# is close to identity on the renderer's output, and every control moves the
# image the same way the real camera moves (verified side by side in
# ``examples/capture_gallery.py``).
#
# The color model works in linear light.  The renderer's 8-bit output is
# treated as the scene radiance a D435 would capture at its default manual
# exposure (166 units) and gain (64) under a neutral ~4600 K illuminant:
#
#     linear -> exposure * gain -> white balance -> sensor noise
#            -> gamma encode -> brightness/contrast -> hue/saturation
#            -> sharpness -> quantize
#
# The depth model converts ideal rendered depth into D435-like output using
# the stereo-error law sigma(z) = subpixel * z^2 / (fx * baseline), with the
# subpixel error and dropout probability driven by emitter/laser settings.
#

from __future__ import annotations

import math

import numpy as np

from driver_realsense.records import (
    D435_MAX_DEPTH_M,
    D435_MIN_DEPTH_M,
    D435_STEREO_BASELINE_M,
    ColorConfig,
    DepthConfig,
)

COLOR_REFERENCE_EXPOSURE = 166.0
COLOR_REFERENCE_GAIN = 64.0
COLOR_REFERENCE_WHITE_BALANCE_K = 4600.0
COLOR_EXPOSURE_UNIT_S = 100e-6
SRGB_DECODE_GAMMA = 2.2

AUTO_EXPOSURE_TARGET_LUMA = 0.18
AUTO_EXPOSURE_GAIN_PER_FRAME = 0.6

BASE_SUBPIXEL_ERROR = 0.08
NO_EMITTER_SUBPIXEL_ERROR = 0.16
BASE_DROPOUT_FRACTION = 0.004
NO_EMITTER_DROPOUT_FRACTION = 0.12

_LUMA_WEIGHTS = np.array([0.299, 0.587, 0.114])

# RGB <-> YIQ (NTSC) matrices used for the hue/saturation stage.
_RGB_TO_YIQ = np.array(
    [
        [0.299, 0.587, 0.114],
        [0.596, -0.274, -0.322],
        [0.211, -0.523, 0.312],
    ]
)
_YIQ_TO_RGB = np.linalg.inv(_RGB_TO_YIQ)


def blackbody_rgb(kelvin: float) -> np.ndarray:
    """Approximate normalized linear RGB of a blackbody illuminant.

    Tanner Helland's fit, converted to linear light and normalized to unit
    luma.  Only the 2800-6500 K span the D435 exposes matters here.
    """

    t = float(kelvin) / 100.0
    if t <= 66.0:
        red = 255.0
        green = 99.4708025861 * math.log(t) - 161.1195681661
    else:
        red = 329.698727446 * ((t - 60.0) ** -0.1332047592)
        green = 288.1221695283 * ((t - 60.0) ** -0.0755148492)
    if t >= 66.0:
        blue = 255.0
    elif t <= 19.0:
        blue = 0.0
    else:
        blue = 138.5177312231 * math.log(t - 10.0) - 305.0447927307
    srgb = np.clip(np.array([red, green, blue]) / 255.0, 1e-4, 1.0)
    linear = srgb**SRGB_DECODE_GAMMA
    return linear / float(linear @ _LUMA_WEIGHTS)


def white_balance_gains(white_balance_k: float) -> np.ndarray:
    """Per-channel linear gains for a white-balance *setting* of ``K``.

    The setting tells the ISP which illuminant to correct for (von Kries).
    Gains are normalized so the reference 4600 K setting is identity: a low
    setting (2800 K) boosts blue — on a neutrally lit scene the image goes
    blue, exactly as the real camera behaves when told the light is warmer
    than it actually is.
    """

    correction = blackbody_rgb(COLOR_REFERENCE_WHITE_BALANCE_K) / blackbody_rgb(white_balance_k)
    return correction / float(correction @ _LUMA_WEIGHTS)


def estimate_white_balance_k(linear_rgb: np.ndarray) -> float:
    """Gray-world AWB: the setting whose gains best neutralize the image."""

    means = np.maximum(linear_rgb.reshape(-1, 3).mean(axis=0), 1e-6)
    needed = float(means @ _LUMA_WEIGHTS) / means
    needed = needed / float(needed @ _LUMA_WEIGHTS)
    candidates = np.arange(2800.0, 6500.0 + 1.0, 10.0)
    errors = [
        float(np.sum((white_balance_gains(kelvin) - needed) ** 2)) for kelvin in candidates
    ]
    return float(candidates[int(np.argmin(errors))])


def _small_blur(image: np.ndarray) -> np.ndarray:
    """Separable [1 2 1]/4 blur with edge padding; no SciPy dependency."""

    padded = np.pad(image, ((1, 1), (0, 0), (0, 0)), mode="edge")
    image = (padded[:-2] + 2.0 * padded[1:-1] + padded[2:]) / 4.0
    padded = np.pad(image, ((0, 0), (1, 1), (0, 0)), mode="edge")
    return (padded[:, :-2] + 2.0 * padded[:, 1:-1] + padded[:, 2:]) / 4.0


def hue_saturation_matrix(hue_deg: float, saturation: float) -> np.ndarray:
    """Composite RGB matrix rotating hue and scaling chroma in YIQ space."""

    theta = math.radians(hue_deg)
    scale = saturation / 64.0
    chroma = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, scale * math.cos(theta), -scale * math.sin(theta)],
            [0.0, scale * math.sin(theta), scale * math.cos(theta)],
        ]
    )
    return _YIQ_TO_RGB @ chroma @ _RGB_TO_YIQ


def color_pipeline(
    scene_linear_rgb: np.ndarray,
    controls: ColorConfig,
    *,
    exposure: float | None = None,
    white_balance_k: float | None = None,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Apply the modeled sensor + RGB ISP to scene radiance at the reference point; returns HxWx3 uint8.

    ``exposure``/``white_balance_k`` override the config values so the
    auto-exposure and auto-white-balance loops can feed their converged
    values through the same pure pipeline.

    The firmware twin does not call this: its sensor stage is robot_models' camera model
    (``PinholeCameraModel.render``, physics), and it develops the result with :func:`develop_color`
    (the firmware). This composition stays the ISP's own reference, as one pure function.
    """

    exposure = controls.exposure if exposure is None else exposure
    linear = scene_linear_rgb.astype(np.float32, copy=True)

    # Sensor: integration time and analog gain scale linear radiance.
    gain_factor = controls.gain / COLOR_REFERENCE_GAIN
    linear *= (exposure / COLOR_REFERENCE_EXPOSURE) * gain_factor
    return develop_color(linear, controls, white_balance_k=white_balance_k, rng=rng)


def develop_color(
    sensor_linear_rgb: np.ndarray,
    controls: ColorConfig,
    *,
    white_balance_k: float | None = None,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """The ISP after the sensor: white balance, read/shot noise, gamma, proc-amp, hue/saturation, sharpness, 8 bit.

    ``sensor_linear_rgb`` is what the sensor integrated (linear, exposure and analog gain already in it), as
    robot_models' camera model renders it. WHY the split (Zach, 2026-12-10: "a twin copies software, a model
    approximates physics"): integration time x radiance is physics (robot_models); everything here is the camera's
    own processing, so it stays in the firmware twin.
    """

    white_balance_k = controls.white_balance_k if white_balance_k is None else white_balance_k
    linear = np.asarray(sensor_linear_rgb, dtype=np.float32).copy()
    gain_factor = controls.gain / COLOR_REFERENCE_GAIN

    # ISP white balance (von Kries gains for the configured illuminant).
    linear *= white_balance_gains(white_balance_k).astype(np.float32)

    # Read noise grows with analog gain; shot-like noise grows with signal.
    if rng is not None:
        sigma = 0.002 + 0.010 * max(gain_factor - 1.0, 0.0)
        noise = rng.normal(0.0, 1.0, size=linear.shape).astype(np.float32)
        linear += noise * (sigma + 0.004 * np.sqrt(np.clip(linear, 0.0, None)))

    linear = np.clip(linear, 0.0, 1.0)

    # Gamma encode.  The UVC gamma control is gamma*100 with default 300;
    # relative to the default it bends mids brighter (500) or darker (100).
    exponent = (1.0 / SRGB_DECODE_GAMMA) * (300.0 / controls.gamma)
    encoded = linear**exponent

    # Proc-amp stages operate on the encoded image, like the UVC unit.
    encoded += controls.brightness / 256.0
    encoded = 0.5 + (encoded - 0.5) * (controls.contrast / 50.0)

    matrix = hue_saturation_matrix(controls.hue_deg, controls.saturation).astype(np.float32)
    encoded = encoded @ matrix.T

    amount = (controls.sharpness - 50.0) / 50.0
    if abs(amount) > 1e-6:
        blurred = _small_blur(encoded)
        encoded = blurred + (1.0 + amount) * (encoded - blurred)

    return (np.clip(encoded, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)


def auto_exposure_step(current_exposure: float, mean_linear_luma: float, fps: int) -> float:
    """One converging AE update, capped so the frame rate is never sacrificed.

    Mirrors the D435's default ``auto_exposure_priority=0`` behavior: the
    chosen integration time never exceeds the frame interval.
    """

    measured = max(mean_linear_luma, 1e-5)
    ratio = AUTO_EXPOSURE_TARGET_LUMA / measured
    step = ratio**AUTO_EXPOSURE_GAIN_PER_FRAME
    frame_budget = (1.0 / fps) / COLOR_EXPOSURE_UNIT_S
    return float(np.clip(current_exposure * step, 1.0, min(10000.0, frame_budget)))


def depth_pipeline(
    ideal_depth_m: np.ndarray,
    controls: DepthConfig,
    intrinsics_fx: float,
    *,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Convert ideal rendered depth into D435-like measured depth.

    Applies the sensor's validity range, a z^2 stereo noise law, speckle
    dropout that grows as projector assistance shrinks, and quantization to
    the device depth unit.  Returns float32 meters with 0.0 for no-data.
    """

    depth = ideal_depth_m.astype(np.float32, copy=True)
    invalid = (depth < D435_MIN_DEPTH_M) | (depth > D435_MAX_DEPTH_M) | ~np.isfinite(depth)

    if controls.emitter_enabled and controls.laser_power > 0.0:
        assist = controls.laser_power / 150.0
        subpixel = BASE_SUBPIXEL_ERROR / math.sqrt(assist)
        dropout_span = NO_EMITTER_DROPOUT_FRACTION - BASE_DROPOUT_FRACTION
        dropout = BASE_DROPOUT_FRACTION + dropout_span * max(0.0, 1.0 - assist)
    else:
        subpixel = NO_EMITTER_SUBPIXEL_ERROR
        dropout = NO_EMITTER_DROPOUT_FRACTION

    if rng is not None:
        sigma = subpixel * depth**2 / (intrinsics_fx * D435_STEREO_BASELINE_M)
        depth += rng.normal(0.0, 1.0, size=depth.shape).astype(np.float32) * sigma
        invalid |= rng.random(size=depth.shape) < dropout

    quantum = np.float32(0.001)
    depth = np.round(depth / quantum) * quantum
    depth[invalid] = 0.0
    return np.clip(depth, 0.0, D435_MAX_DEPTH_M).astype(np.float32)


def decode_srgb(rgb_uint8: np.ndarray) -> np.ndarray:
    """Renderer output (8-bit, display-encoded) to linear scene radiance."""

    return (rgb_uint8.astype(np.float32) / 255.0) ** SRGB_DECODE_GAMMA


def mean_linear_luma(linear_rgb: np.ndarray) -> float:
    return float(np.mean(linear_rgb @ _LUMA_WEIGHTS.astype(np.float32)))
