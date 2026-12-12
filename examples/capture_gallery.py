#!/usr/bin/env python3
"""Sweep every camera control on the real D435 and its digital twin.

Produces ``out/gallery/index.html`` — a self-contained side-by-side gallery
(every image embedded as a data URI) plus the raw PNGs next to it.  Each
sweep varies exactly one control; the real camera and the twin receive the
*same* ``RgbdConfig`` values, so matching trends across the two rows are
the twin's fidelity evidence.

Run from the package root:

    cd ~/driver_realsense
    uv run --extra test examples/capture_gallery.py            # both cameras
    uv run --extra test examples/capture_gallery.py --twin-only
"""

from __future__ import annotations

import argparse
import base64
import datetime as dt
import html
import io
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from driver_realsense import (
    RealSenseCamera,
    RealSenseDigitalTwin,
    RgbdConfig,
    find_device_serials,
    measure_fps,
    settle,
)

OUT_DIR = Path(__file__).resolve().parents[1] / "out" / "gallery"

MANUAL = RgbdConfig().manual()
# Visual baseline for the image-control sweeps: bright enough that a dim
# indoor scene stays legible on the real camera.
BASE = MANUAL.with_color(exposure=450.0)


@dataclass(frozen=True)
class Cell:
    label: str
    config: RgbdConfig
    show_depth: bool = False


@dataclass(frozen=True)
class Sweep:
    title: str
    what_to_look_for: str
    cells: tuple[Cell, ...]


def color_cells(field: str, values, config=BASE, fmt="{:g}"):
    return tuple(
        Cell(fmt.format(value), config.with_color(**{field: value})) for value in values
    )


SWEEPS: tuple[Sweep, ...] = (
    Sweep(
        "Auto exposure + auto white balance",
        "Both cameras pick their own exposure/WB. The read-back table below "
        "records what each auto algorithm chose.",
        (Cell("auto", RgbdConfig()),),
    ),
    Sweep(
        "Exposure (device units, manual)",
        "Brightness rises monotonically; 700 keeps brightening past the "
        "33 ms frame budget on both cameras.",
        color_cells("exposure", (20.0, 80.0, 166.0, 333.0, 700.0), MANUAL),
    ),
    Sweep(
        "Gain (at exposure 80)",
        "Same brightening as exposure, but bought with amplification — "
        "noise rises with it.",
        color_cells("gain", (0.0, 32.0, 64.0, 128.0), MANUAL.with_color(exposure=80.0)),
    ),
    Sweep(
        "White balance (K, manual)",
        "Low Kelvin corrects for warm light that is not there, so the image "
        "goes blue; high Kelvin goes warm. Neutral near 4600 K.",
        color_cells("white_balance_k", (2800.0, 3500.0, 4600.0, 5800.0, 6500.0)),
    ),
    Sweep(
        "Brightness",
        "A flat offset on the encoded image; blacks lift or crush.",
        color_cells("brightness", (-50.0, 0.0, 50.0)),
    ),
    Sweep(
        "Contrast",
        "Stretch around mid-gray: 10 is flat, 90 crushes shadows and "
        "blows highlights.",
        color_cells("contrast", (10.0, 50.0, 90.0)),
    ),
    Sweep(
        "Gamma",
        "The UVC gamma control: 150 darkens mids, 500 lifts them.",
        color_cells("gamma", (150.0, 300.0, 500.0)),
    ),
    Sweep(
        "Saturation",
        "0 is grayscale, 100 exaggerates every color.",
        color_cells("saturation", (0.0, 30.0, 64.0, 100.0)),
    ),
    Sweep(
        "Hue (degrees)",
        "Chroma rotation — colors trade places while luma holds.",
        color_cells("hue_deg", (-90.0, 0.0, 90.0)),
    ),
    Sweep(
        "Sharpness",
        "0 softens, 100 halos edges. Subtle at this scale.",
        color_cells("sharpness", (0.0, 50.0, 100.0)),
    ),
    Sweep(
        "Depth: laser power",
        "The projector helps stereo matching; less power means more "
        "dropout (black) and noisier surfaces. Depth is colormapped "
        "0.25-4 m; black is no-data.",
        tuple(
            Cell(f"{power:g}", BASE.with_depth(laser_power=power), show_depth=True)
            for power in (30.0, 150.0, 360.0)
        ),
    ),
    Sweep(
        "Depth: emitter off / on",
        "Projector off leaves only ambient texture for stereo; smooth "
        "surfaces lose coverage.",
        (
            Cell("off", BASE.with_depth(emitter_enabled=False), show_depth=True),
            Cell("on", BASE.with_depth(emitter_enabled=True), show_depth=True),
        ),
    ),
)

VERIFY_CONFIG = MANUAL.with_color(
    exposure=250.0, gain=32.0, white_balance_k=3000.0, brightness=20.0, contrast=70.0
).with_depth(exposure_us=12000.0, gain=48.0, laser_power=300.0, emitter_enabled=False)

VERIFY_FIELDS = (
    ("color", "exposure"),
    ("color", "gain"),
    ("color", "white_balance_k"),
    ("color", "brightness"),
    ("color", "contrast"),
    ("color", "fps"),
    ("depth", "exposure_us"),
    ("depth", "gain"),
    ("depth", "laser_power"),
    ("depth", "emitter_enabled"),
)


def depth_to_colormap(depth_m: np.ndarray, near: float = 0.25, far: float = 4.0) -> np.ndarray:
    """Jet-style colormap on metric depth; invalid (0) pixels stay black."""

    t = (np.clip(depth_m, near, far) - near) / (far - near)
    channels = [
        np.clip(1.5 - np.abs(4.0 * t - shift), 0.0, 1.0) for shift in (3.0, 2.0, 1.0)
    ]
    rgb = (np.stack(channels, axis=-1) * 255.0).astype(np.uint8)
    rgb[depth_m <= 0.0] = 0
    return rgb


def png_bytes(rgb: np.ndarray) -> bytes:
    import imageio.v2 as imageio

    buffer = io.BytesIO()
    imageio.imwrite(buffer, rgb, format="png")
    return buffer.getvalue()


def data_uri(payload: bytes, mime: str = "image/png") -> str:
    return f"data:{mime};base64,{base64.b64encode(payload).decode()}"


def gif_bytes(frames: list[np.ndarray], fps: float) -> bytes:
    import imageio.v2 as imageio

    buffer = io.BytesIO()
    imageio.mimwrite(buffer, frames, format="gif", fps=fps, loop=0)
    return buffer.getvalue()


def capture_cell(sensor, cell: Cell, out_stem: Path) -> dict:
    sensor.apply(cell.config)
    frame = settle(sensor, frames=8)
    rgb = np.asarray(frame.rgb)
    (out_stem.with_suffix(".png")).write_bytes(png_bytes(rgb))
    result = {
        "label": cell.label,
        # Full resolution goes to disk; the self-contained page embeds a
        # half-res copy so ~80 cells stay openable (46 MB -> ~12 MB).
        "rgb": data_uri(png_bytes(rgb[::2, ::2])),
        "luma": frame.mean_luma,
        "depth": None,
        "valid": None,
    }
    if cell.show_depth:
        depth_rgb = depth_to_colormap(np.asarray(frame.depth_m))
        Path(f"{out_stem}_depth.png").write_bytes(png_bytes(depth_rgb))
        result["depth"] = data_uri(png_bytes(depth_rgb[::2, ::2]))
        result["valid"] = frame.valid_depth_fraction
    return result


def capture_live_gif(sensor, out_path: Path, frames: int = 24) -> str:
    sensor.apply(RgbdConfig())
    settle(sensor, frames=10)
    small = []
    for _ in range(frames):
        frame = sensor.capture()
        small.append(np.asarray(frame.rgb[::2, ::2]))
    payload = gif_bytes(small, fps=12.0)
    out_path.write_bytes(payload)
    return data_uri(payload, "image/gif")


def slug(text: str) -> str:
    text = text.replace("-", "neg")
    return "".join(ch if ch.isalnum() else "_" for ch in text.lower()).strip("_")


def run_camera(name: str, sensor) -> dict:
    # Rate is measured at the nominal manual exposure, inside the 33 ms
    # frame budget, so the headline number reflects the configured 30 fps.
    sensor.start(MANUAL)
    fps = measure_fps(sensor, frames=15, warmup=5)
    sensor.apply(BASE)
    sweeps: dict[str, list[dict]] = {}
    for sweep in SWEEPS:
        cells = []
        for cell in sweep.cells:
            stem = OUT_DIR / f"{name}_{slug(sweep.title)}_{slug(cell.label)}"
            cells.append(capture_cell(sensor, cell, stem))
        sweeps[sweep.title] = cells

    sensor.apply(VERIFY_CONFIG)
    settle(sensor, frames=4)
    actual = sensor.read_back()
    verify = []
    for section, field in VERIFY_FIELDS:
        requested = getattr(getattr(VERIFY_CONFIG, section), field)
        observed = getattr(getattr(actual, section), field)
        verify.append((f"{section}.{field}", requested, observed))

    live = capture_live_gif(sensor, OUT_DIR / f"{name}_live.gif")
    description = sensor.description
    sensor.stop()
    return {
        "name": name,
        "description": description,
        "fps": fps,
        "sweeps": sweeps,
        "verify": verify,
        "live": live,
    }


def render_html(columns: list[dict], suite_note: str) -> str:
    escape = html.escape
    parts: list[str] = []
    parts.append(
        "<style>"
        ":root{color-scheme:light}"
        "body{font:13px/1.45 -apple-system,'Segoe UI',sans-serif;color:#1a1d21;"
        "margin:24px auto;max-width:1200px;padding:0 16px;background:#fbfbfc}"
        "h1{font-size:19px;margin:0 0 4px}h2{font-size:15px;margin:28px 0 2px}"
        ".sub{color:#5c6470;margin:0 0 10px}"
        ".hint{color:#5c6470;font-size:12px;margin:2px 0 8px}"
        "table{border-collapse:collapse}"
        "td,th{border:1px solid #d9dde3;padding:4px 8px;text-align:left;"
        "vertical-align:top;font-size:12px}"
        "th{background:#f1f3f5;font-weight:600}"
        ".cells td{padding:4px}.cells img{display:block;width:236px;height:auto}"
        ".cap{color:#5c6470;font-size:11px;margin-top:2px}"
        ".rowlab{writing-mode:vertical-rl;transform:rotate(180deg);"
        "text-align:center;font-weight:600;background:#f1f3f5;font-size:11px}"
        ".ok{color:#1a7f37;font-weight:600}.bad{color:#b42318;font-weight:600}"
        ".wrap{overflow-x:auto}"
        "code{background:#eef0f3;padding:0 3px;border-radius:3px}"
        "</style>"
    )
    parts.append("<h1>Intel RGBD sensor — real D435 vs digital twin</h1>")
    identity_bits = []
    for column in columns:
        description = column["description"]
        extra = f", fw {escape(str(description.firmware))}, USB {escape(str(description.usb_type))}" if description.firmware else ""
        identity_bits.append(
            f"<b>{escape(column['name'])}</b>: {escape(description.kind)} <code>{escape(description.serial)}</code>{extra}, "
            f"measured {column['fps']:.1f} fps at configured 30"
        )
    stamp = dt.datetime.now().strftime("%Y-%m-%d %H:%M")
    parts.append(
        f"<p class='sub'>{' &nbsp;·&nbsp; '.join(identity_bits)}</p>"
        f"<p class='sub'>One <code>RgbdConfig</code> drives both backends; every sweep "
        f"changes exactly one control. {escape(suite_note)} Generated {stamp} by "
        f"<code>examples/capture_gallery.py</code>.</p>"
    )

    parts.append("<h2>Live streams (auto settings)</h2>")
    parts.append(
        "<p class='hint'>Proof both are streaming, not stills: the twin's carousel "
        "spins; the real scene shows whatever the camera points at.</p>"
    )
    parts.append("<div class='wrap'><table class='cells'><tr>")
    for column in columns:
        parts.append(
            f"<td><img src='{column['live']}' alt='live'>"
            f"<div class='cap'>{escape(column['name'])} — live</div></td>"
        )
    parts.append("</tr></table></div>")

    for sweep in SWEEPS:
        parts.append(f"<h2>{escape(sweep.title)}</h2>")
        parts.append(f"<p class='hint'>{escape(sweep.what_to_look_for)}</p>")
        parts.append("<div class='wrap'><table class='cells'>")
        for column in columns:
            cells = column["sweeps"][sweep.title]
            parts.append(f"<tr><td class='rowlab'>{escape(column['name'])}</td>")
            for cell in cells:
                caption = f"{escape(sweep.title.split(' (')[0].split(':')[-1].strip())} " \
                          f"{escape(cell['label'])} — luma {cell['luma']:.3f}"
                parts.append(f"<td><img src='{cell['rgb']}' alt=''>"
                             f"<div class='cap'>{caption}</div></td>")
            parts.append("</tr>")
            if any(cell["depth"] for cell in cells):
                parts.append(f"<tr><td class='rowlab'>{escape(column['name'])} depth</td>")
                for cell in cells:
                    parts.append(
                        f"<td><img src='{cell['depth']}' alt=''>"
                        f"<div class='cap'>valid {cell['valid'] * 100.0:.1f}%</div></td>"
                    )
                parts.append("</tr>")
        parts.append("</table></div>")

    parts.append("<h2>Settings verification — requested vs read back</h2>")
    parts.append(
        "<p class='hint'>One combined manual configuration pushed to both cameras, "
        "then read back from the device/twin state. Matching values prove the "
        "settings are honored, not just stored.</p>"
    )
    parts.append("<div class='wrap'><table><tr><th>option</th><th>requested</th>")
    for column in columns:
        parts.append(f"<th>{escape(column['name'])} read-back</th>")
    parts.append("</tr>")
    for index, (field, requested, _) in enumerate(columns[0]["verify"]):
        parts.append(f"<tr><td><code>{escape(field)}</code></td><td>{escape(str(requested))}</td>")
        for column in columns:
            observed = column["verify"][index][2]
            match = "ok" if observed == requested else "bad"
            parts.append(f"<td class='{match}'>{escape(str(observed))}</td>")
        parts.append("</tr>")
    parts.append("</table></div>")
    return "".join(parts)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--twin-only", action="store_true", help="skip the physical camera")
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    columns: list[dict] = []

    serials = () if args.twin_only else find_device_serials()
    if serials:
        print(f"real D435 {serials[0]}: sweeping...", flush=True)
        columns.append(run_camera("REAL", RealSenseCamera(serials[0])))
    else:
        print("no physical camera; twin only", flush=True)

    print("digital twin: sweeping...", flush=True)
    columns.append(run_camera("TWIN", RealSenseDigitalTwin()))

    suite_note = "Backed by the shared contract test suite in tests/test_contract.py."
    index = OUT_DIR / "index.html"
    index.write_text(render_html(columns, suite_note), encoding="utf-8")
    print(f"gallery: {index}")
    for column in columns:
        mismatches = [row for row in column["verify"] if row[1] != row[2]]
        status = "all match" if not mismatches else f"MISMATCH {mismatches}"
        print(f"  {column['name']}: fps {column['fps']:.1f}, read-back {status}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
