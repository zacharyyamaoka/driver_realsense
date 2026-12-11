"""A modeled D435 image pipeline: pure functions from controls to pixels.

This is the twin's counterpart of the RGB sensor's ISP and the stereo
ASIC.  It is calibrated to be *directionally and proportionally* faithful,
not radiometrically exact: at the D435 default control values the pipeline
is close to identity on the renderer's output, and every control moves the
image the same way the real camera moves (verified side by side in
``examples/capture_gallery.py``).

The color model works in linear light.  The renderer's 8-bit output is
treated as the scene radiance a D435 would capture at its default manual
exposure (166 units) and gain (64) under a neutral ~4600 K illuminant:

    linear -> exposure * gain -> white balance -> sensor noise
           -> gamma encode -> brightness/contrast -> hue/saturation
           -> sharpness -> quantize

The depth model converts ideal rendered depth into D435-like output using
the stereo-error law sigma(z) = subpixel * z^2 / (fx * baseline), with the
subpixel error and dropout probability driven by emitter/laser settings.
"""

from __future__ import annotations

import functools
import math

import numpy as np

from .records import (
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
    squared = np.square(_white_balance_table() - needed)
    # WHY summed column by column, left to right: the same rounding as np.sum over each 3-vector (the per-candidate
    # loop this replaced), so the argmin, and every AWB frame, is unchanged (tests/test_isp_parity.py).
    errors = (squared[:, 0] + squared[:, 1]) + squared[:, 2]
    return float(_WHITE_BALANCE_CANDIDATES_K[int(np.argmin(errors))])


_WHITE_BALANCE_CANDIDATES_K = np.arange(2800.0, 6500.0 + 1.0, 10.0)


@functools.cache
def _white_balance_table() -> np.ndarray:
    """``white_balance_gains`` of every AWB candidate (371 x 3), computed once: the AWB loop ran 371 Python
    blackbody fits per frame before."""

    table = np.array([white_balance_gains(float(kelvin)) for kelvin in _WHITE_BALANCE_CANDIDATES_K])
    table.flags.writeable = False
    return table


def _small_blur(image: np.ndarray) -> np.ndarray:
    """Separable [1 2 1]/4 blur with edge padding; no SciPy dependency.

    The same arithmetic as the padded form ``(above + 2 * centre + below) / 4`` per axis, in that order, without a
    padded copy per axis (edge padding = the edge row or column counted as its own neighbour).
    """

    vertical = np.multiply(image, 2.0)
    vertical[1:] += image[:-1]
    vertical[:1] += image[:1]
    vertical[:-1] += image[1:]
    vertical[-1:] += image[-1:]
    vertical /= 4.0
    blurred = np.multiply(vertical, 2.0)
    blurred[:, 1:] += vertical[:, :-1]
    blurred[:, :1] += vertical[:, :1]
    blurred[:, :-1] += vertical[:, 1:]
    blurred[:, -1:] += vertical[:, -1:]
    blurred /= 4.0
    return blurred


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

    The firmware twin does not call this: its sensor stage is robot_models' camera model behind the
    ``camera_model`` inner seam (physics), and it develops the frame it reads with :func:`develop_color`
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
    gain_factor = controls.gain / COLOR_REFERENCE_GAIN
    # WHY every stage writes in place (out=), in float32 (2026-12-10, the twin ran 6.7 fps at 30 configured): the
    # stages are the same float32 operations in the same order as before, so every output byte is unchanged
    # (tests/test_isp_parity.py against the frozen tests/_isp_reference.py); only temporaries and copies are gone.
    # No lookup table for the gamma: it would move pixels by one code at rounding edges.
    sensor = np.asarray(sensor_linear_rgb)
    if sensor.dtype != np.float32:
        sensor = sensor.astype(np.float32)

    gains = white_balance_gains(white_balance_k).astype(np.float32)
    sigma = 0.002 + 0.010 * max(gain_factor - 1.0, 0.0)
    exponent = (1.0 / SRGB_DECODE_GAMMA) * (300.0 / controls.gamma)
    matrix = hue_saturation_matrix(controls.hue_deg, controls.saturation).astype(np.float32)
    amount = (controls.sharpness - 50.0) / 50.0
    sharpen = abs(amount) > 1e-6

    # WHY in row blocks of ~16k pixels: every stage up to the hue matrix is per pixel, so running them block by block
    # keeps the working set in the core's cache instead of streaming eight full-frame passes through memory; the noise
    # is drawn block by block from the same stream in the same (C) order, so the draws are the same.
    output = np.empty(sensor.shape, dtype=np.uint8)
    rows = max(1, _BLOCK_PIXELS * 3 // max(1, sensor[0].size)) if sensor.ndim > 1 else len(sensor)
    # WHY a whole encoded frame only to sharpen (the blur needs every neighbour): otherwise each block is encoded into
    # one block-sized array and quantized straight out of it, the same operations on the same values.
    encoded = np.empty(sensor.shape if sharpen else (rows, *sensor.shape[1:]), dtype=np.float32)
    # WHY the gains tiled along a row: numpy broadcasts a 3-vector over a last axis of 3 about 20x slower than it
    # multiplies a contiguous row; each pixel still gets the same single float32 product, so no byte moves.
    pixel_rows = sensor.ndim == 3 and sensor.shape[-1] == 3
    row_gains = np.tile(gains, sensor.shape[1]) if pixel_rows else gains
    linear = np.empty((rows, *sensor.shape[1:]), dtype=np.float32)
    scratch = np.empty_like(linear)
    noise = np.empty(linear.shape, dtype=np.float64) if rng is not None else None
    drawn_ahead = getattr(rng, "take_normals", None)  # noise_ahead.DrawnNoise: hands out a view, no copy
    for top in range(0, len(sensor), rows):
        count = min(rows, len(sensor) - top)
        block, spare = linear[:count], scratch[:count]

        # ISP white balance (von Kries gains for the configured illuminant). Never writes the input.
        if pixel_rows:
            np.multiply(sensor[top:top + count].reshape(count, -1), row_gains, out=block.reshape(count, -1))
        else:
            np.multiply(sensor[top:top + count], gains, out=block)

        # Read noise grows with analog gain; shot-like noise grows with signal.
        if noise is not None:
            np.maximum(block, 0.0, out=spare)  # clip(linear, 0, None)
            np.sqrt(spare, out=spare)
            np.multiply(spare, 0.004, out=spare)
            np.add(spare, sigma, out=spare)
            # WHY standard_normal, then a float32 cast: rng.normal(0, 1) is 0 + 1 * standard_normal, the same draws
            # from the same stream, so the generator ends where it always did and the next frame's noise is too.
            # The cast happens inside the multiply (dtype=float32: each draw rounded to float32, then the float32
            # product), the same value as casting a copy first.
            if drawn_ahead is not None:
                draws = drawn_ahead(noise[:count].size).reshape(noise[:count].shape)
            else:
                draws = noise[:count]
                rng.standard_normal(out=draws)
            np.multiply(draws, spare, out=spare, dtype=np.float32)
            np.add(block, spare, out=block)

        np.clip(block, 0.0, 1.0, out=block)

        # Gamma encode.  The UVC gamma control is gamma*100 with default 300;
        # relative to the default it bends mids brighter (500) or darker (100).
        gamma_encoded = _power(block, exponent)

        # Proc-amp stages operate on the encoded image, like the UVC unit.
        if controls.brightness != 0.0:  # x + 0 is x: skipping it changes no byte
            np.add(gamma_encoded, controls.brightness / 256.0, out=gamma_encoded)
        np.subtract(gamma_encoded, 0.5, out=gamma_encoded)
        if controls.contrast != 50.0:  # x * 1 is x
            np.multiply(gamma_encoded, controls.contrast / 50.0, out=gamma_encoded)
        np.add(gamma_encoded, 0.5, out=gamma_encoded)

        target = encoded[top:top + count] if sharpen else encoded[:count]
        np.matmul(gamma_encoded, matrix.T, out=target)
        if not sharpen:
            _quantize_into(target, output[top:top + count])

    if sharpen:  # spatial: needs whole-frame neighbours
        blurred = _small_blur(encoded)
        np.subtract(encoded, blurred, out=encoded)
        np.multiply(encoded, 1.0 + amount, out=encoded)
        np.add(blurred, encoded, out=encoded)
        _quantize_into(encoded, output)
    return output


_BLOCK_PIXELS = 16384


def _quantize_into(encoded: np.ndarray, output: np.ndarray) -> None:
    """``(clip(encoded, 0, 1) * 255 + 0.5)`` truncated to uint8, written into ``output`` (``encoded`` is consumed)."""

    np.clip(encoded, 0.0, 1.0, out=encoded)
    np.multiply(encoded, 255.0, out=encoded)
    np.add(encoded, 0.5, out=encoded)
    np.copyto(output, encoded, casting="unsafe")  # the same float -> uint8 cast as astype(np.uint8)


def _power(base: np.ndarray, exponent: float) -> np.ndarray:
    """``base ** exponent``, in place where that is byte for byte what the ``**`` operator gives.

    WHY the special exponents keep ``**``: numpy maps ``** 0.5`` / ``** 2`` / ``** 1`` / ``** -1`` / ``** 0`` to
    sqrt / square / copy / reciprocal / ones, which round differently from ``np.power``.
    """

    if exponent in (-1.0, 0.0, 0.5, 1.0, 2.0):
        return base**exponent
    return np.power(base, exponent, out=base)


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

    # WHY in place, float32, the same operations in the same order (2026-12-10): byte-identical to the
    # allocate-per-stage form it replaced (tests/test_isp_parity.py); the bounds compare in float32 as before.
    depth = np.array(ideal_depth_m, dtype=np.float32)  # a copy: the input is never written
    invalid = np.less(depth, D435_MIN_DEPTH_M)
    invalid |= np.greater(depth, D435_MAX_DEPTH_M)
    invalid |= ~np.isfinite(depth)

    if controls.emitter_enabled and controls.laser_power > 0.0:
        assist = controls.laser_power / 150.0
        subpixel = BASE_SUBPIXEL_ERROR / math.sqrt(assist)
        dropout_span = NO_EMITTER_DROPOUT_FRACTION - BASE_DROPOUT_FRACTION
        dropout = BASE_DROPOUT_FRACTION + dropout_span * max(0.0, 1.0 - assist)
    else:
        subpixel = NO_EMITTER_SUBPIXEL_ERROR
        dropout = NO_EMITTER_DROPOUT_FRACTION

    if rng is not None:
        sigma = np.square(depth)
        np.multiply(sigma, subpixel, out=sigma)
        np.divide(sigma, intrinsics_fx * D435_STEREO_BASELINE_M, out=sigma)
        normals = rng.standard_normal(size=depth.shape)  # = rng.normal(0, 1): the same draws
        np.multiply(normals, sigma, out=sigma, dtype=np.float32)  # each draw rounded to float32 first, as before
        np.add(depth, sigma, out=depth)
        invalid |= rng.random(size=depth.shape) < dropout

    quantum = np.float32(0.001)
    np.divide(depth, quantum, out=depth)
    np.round(depth, out=depth)
    np.multiply(depth, quantum, out=depth)
    np.copyto(depth, 0.0, where=invalid)
    return np.clip(depth, 0.0, D435_MAX_DEPTH_M, out=depth)


def decode_srgb(rgb_uint8: np.ndarray) -> np.ndarray:
    """Renderer output (8-bit, display-encoded) to linear scene radiance."""

    return (rgb_uint8.astype(np.float32) / 255.0) ** SRGB_DECODE_GAMMA


def mean_linear_luma(linear_rgb: np.ndarray) -> float:
    return float(np.mean(linear_rgb @ _LUMA_WEIGHTS.astype(np.float32)))
