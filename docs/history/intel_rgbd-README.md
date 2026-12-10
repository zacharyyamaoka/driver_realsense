# intel_rgbd

> History, as lifted from bam_ws. One edit since: the bam_ws shared camera package's name is written out
> in words (2026-12-10), so a search for the dropped dependency finds nothing live in this repo.

One RGBD sensor contract with two edges:

- `RealSenseCamera` drives a physical Intel RealSense D435 through
  `pyrealsense2`.
- `RealSenseDigitalTwin` drives a modeled D435 ISP + stereo pipeline over a
  rendered scene (a packaged MuJoCo sort cell by default, or anything that
  implements the four-method `SceneSource` protocol).

Both accept the same `RgbdConfig`, emit the same aligned `RgbdFrame`, report
actual device state through `read_back()`, and recover through
`hardware_reset()`.  A shared contract test suite runs the *same assertions*
against both backends — that suite is the operational definition of "the twin
functions basically the same".

```text
              RgbdConfig (native D435 option units)
        ├───────────────────────────────┐
        ▼                               ▼
 RealSenseCamera              RealSenseDigitalTwin
        │                               │
 pyrealsense2 + D435          modeled ISP over a SceneSource
        │                               │   (MuJoCo sort cell by default)
        └──── RgbdFrame (rgb u8 + depth_m f32, aligned) ────┘
                     read_back() -> RgbdConfig
```

## Configuration surface

Every field uses the real camera's native scale, so one config drives both
backends and `read_back()` is comparable across them:

```python
from intel_rgbd import RgbdConfig, RealSenseCamera, RealSenseDigitalTwin

config = (
    RgbdConfig()                     # 640x480@30 color, 848x480@30 depth
    .manual()                        # auto-exposure / auto-WB off
    .with_color(exposure=250.0,      # device units (~100 us each)
                gain=32.0,           # [0..128]
                white_balance_k=3000.0,
                brightness=20.0, contrast=70.0, gamma=300.0,
                saturation=64.0, sharpness=50.0, hue_deg=0.0)
    .with_depth(exposure_us=12000.0, gain=48.0,
                laser_power=300.0, emitter_enabled=True)
)

sensor = RealSenseCamera()           # or RealSenseDigitalTwin()
sensor.start(config)                 # pushes the FULL config (see below)
frame = sensor.capture()             # RgbdFrame: rgb, depth_m, timestamps
actual = sensor.read_back()          # RgbdConfig read from the device
sensor.hardware_reset()              # power cycle; start() again to resume
```

Auto modes: with `auto_exposure=True` / `auto_white_balance=True` the manual
values are ignored and the algorithm's converged choice is what you observe
(twin `read_back()` reports it live; the real firmware exposes the color AE
value only through frame metadata, and only in manual mode — see quirks).

## Measured hardware truths this package encodes

All measured on the live D435 (serial 044322072026, fw 5.15.1, USB 3.2)
rather than taken from documentation:

- **`hardware_reset()` reverts every option to firmware defaults** (exposure
  250 → 166, auto-exposure back on) and drops the stream for ~2 s.  Both
  backends therefore require `start()` after a reset, and `start()` always
  pushes the complete configuration — never a partial diff.
- **Writing `laser_power` re-enables the emitter**, so the real backend
  writes `emitter_enabled` last.
- **Under color auto-exposure this firmware attaches no `actual_exposure`
  frame metadata**; in manual mode the metadata faithfully echoes the set
  value.  Pinned in `tests/test_real.py` so an SDK/firmware change is
  noticed.
- **Manual exposure keeps brightening past the frame budget** (700 units ≈
  70 ms at 30 fps: the color sensor internally drops to ~14 fps and keeps
  integrating) while **aligned framesets keep arriving at the configured
  rate**, paced by the depth stream.  The twin reproduces the frameset-level
  behavior: rate holds, brightness keeps scaling.
- **A redundant `enable_auto_exposure = 0` resets colour exposure to 166**
  (measured 2026-11-10 at 1920x1080@15), and racing the exposure write that follows it freezes
  the frames' `actual_exposure` metadata at 166 while the pixels use the new value.  Option
  pushes therefore skip any value the device already holds (`tests/test_push_options.py`).
- **Under colour AE / AWB the option read-back is stale**: it reports the last manual
  exposure, gain and white balance, never the auto choice (no frame metadata either), so an
  auto value cannot be read and copied.  `bam_camera_calibration` locks values by search instead.
- **Colour gain is roughly linear from 0 to 128** at fixed exposure (mean luma 0.024 → 0.090 at
  exposure 166), and relative noise does not worsen with gain (σ/μ 0.13 → 0.11): trading
  exposure for gain is cheap on this sensor.
- Option grids: white balance snaps to 10 K, laser power to 30, everything
  else to 1.  Both backends quantize identically, so `read_back()` equality
  is exact.

## The twin's model (deliberate boundary)

Modeled, directionally and proportionally faithful (side-by-side evidence in
`out/gallery/index.html`):

- exposure/gain scaling in linear light, with gain-dependent noise;
- von Kries white balance around the 4600 K neutral, gray-world AWB;
- a converging AE loop capped at the frame budget (`auto_exposure_priority=0`
  behavior);
- UVC proc-amp stages: brightness, contrast, gamma, saturation, hue,
  sharpness — in the encoded domain, like the camera's ISP;
- stereo depth: z² noise law on the 50 mm baseline, speckle dropout that
  grows as projector assistance shrinks, 0.28–10 m validity window,
  millimeter quantization, 0 = no-data.

Deliberately excluded: radiometric absolute calibration (the twin's scene
has its own illumination), demosaic/CCM detail, rolling-shutter effects,
multi-camera sync, IMU (D435 has none), and the RGB sensor's exact
metering window.  The scene is swappable — point `RealSenseDigitalTwin` at
any `SceneSource` (e.g. a bam_sim world) without touching the ISP model.

## A calibrated camera on a shared clock

```python
from <bam_ws shared camera package>.model import CameraModel
from intel_rgbd import RealSenseDigitalTwin, RgbdConfig, WorldSnapshot
from intel_rgbd.mujoco_scene import MuJoCoRgbdScene

scene = MuJoCoRgbdScene(cell_path, camera_model=CameraModel(...))   # K and optical-frame mount
twin = RealSenseDigitalTwin(scene)
twin.start(RgbdConfig().manual().with_color(width=model.width, height=model.height))
frame = twin.capture_snapshot(WorldSnapshot(time_s=exposure_s, qpos=plant.data.qpos))
```

- The `ColorConfig` size must equal the `CameraModel`'s: the default 640x480 against a 1920x1080
  model raises a `ValueError` that says so. To stream a smaller size, build the scene with
  `model.scaled_to(...)` yourself (the D435's real intrinsics differ per mode, so the twin does not
  guess a rescale).
- `capture_snapshot` draws the world it is handed and stamps the frame with its time: no sleep, no
  physics step, the scene's own `MjData` untouched. `capture()` stays for live, paced use.
- With `camera_model=` the scene renders through the bam_ws shared camera package's `PoseRenderer` (the measured
  principal-point rule, colour multisampled, depth single-sample); pixels match it to 1 LSB / 1e-6 m.
- The scene's own MJCF camera reports `ppx = (W-1)/2`, `ppy = (H-1)/2`, the pixel it renders.
- `Intrinsics` carries `model`/`coeffs`; `Intrinsics.from_realsense(rs_intrinsics)` copies the SDK's values exactly.

## Verify

```bash
cd ~/bam_ws/src/core/mdp/agent/sensors/intel_rgbd
uv sync --extra test
uv run --extra test pytest            # 70 tests; real-camera half skips if unplugged
uv run --extra test examples/capture_gallery.py   # rebuild out/gallery/index.html
```

`tests/test_contract.py` is the shared suite (resolution, delivered fps,
exact read-back of every option, exposure/gain/WB image effects, AE
behavior, depth validity, reset recovery).  `tests/test_twin.py` and
`tests/test_real.py` hold the backend-specific halves.  The gallery sweeps
every control on both cameras and embeds the read-back verification table.
