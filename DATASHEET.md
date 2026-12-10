# DATASHEET — `intel_rgbd`

**One RGBD sensor contract with two edges: a physical Intel RealSense D435,
and a digital twin (modeled ISP + stereo pipeline over a rendered MuJoCo
scene).** Swap which one you construct; configuration, frames, read-back,
and hardware reset do not change.

| | |
|---|---|
| Distribution | `intel-rgbd` 0.1.0 |
| Import | `from intel_rgbd import RgbdConfig, RgbdFrame, RealSenseCamera, RealSenseDigitalTwin` |
| Source root | `src/intel_rgbd/` |
| Python | ≥ 3.10 |
| Runtime deps | `numpy` |
| Optional `[real]` / `[sim]` / `[test]` | `pyrealsense2` / `mujoco` / both + pytest + imageio |
| Config units | **native D435 option scales** (color exposure in ~100 µs device units, depth exposure in µs, WB in Kelvin) — one config drives hardware and twin |
| Frame contract | `rgb` HxWx3 uint8 + `depth_m` HxW float32 meters, pixel-aligned, 0.0 = no depth data |
| Reference device | D435 serial 044322072026, fw 5.15.1, USB 3.2 (option ranges/defaults/quirks measured live 2026-07-28) |

```text
              RgbdConfig (native D435 option units)
        ├───────────────────────────────┐
        ▼                               ▼
 RealSenseCamera              RealSenseDigitalTwin
   pyrealsense2 + D435          modeled ISP over a model + scene
        └──── RgbdFrame (aligned rgb + depth_m) ────┘
                  read_back() -> RgbdConfig
```

---

## 1. Inputs / Outputs — the black box

### `RgbdConfig` — input

| Section | Field | Range (D435) | Default | Meaning |
|---|---|---|---|---|
| color | `width, height, fps` | listed UVC profiles | 640×480 @ 30 | RGB stream shape; depth is aligned onto this grid |
| color | `auto_exposure` | bool | True | AE owns exposure/gain when on |
| color | `exposure` | 1..10000 | 166 | integration time, ~100 µs units; > frame budget keeps brightening while framesets hold rate |
| color | `gain` | 0..128 | 64 | analog/digital gain; twin adds matching noise |
| color | `auto_white_balance` | bool | True | AWB owns WB when on |
| color | `white_balance_k` | 2800..6500 step 10 | 4600 | illuminant to correct for; low = blue cast, high = warm |
| color | `brightness` | −64..64 | 0 | offset in encoded domain |
| color | `contrast` | 0..100 | 50 | stretch around mid-gray |
| color | `gamma` | 100..500 | 300 | UVC gamma×100; higher = brighter mids |
| color | `saturation` | 0..100 | 64 | 0 = grayscale |
| color | `sharpness` | 0..100 | 50 | unsharp/soften |
| color | `hue_deg` | −180..180 | 0 | chroma rotation |
| depth | `width, height, fps` | listed profiles | 848×480 @ 30 | stereo stream (before alignment) |
| depth | `auto_exposure` | bool | True | stereo-module AE |
| depth | `exposure_us` | 1..165000 | 8500 | IR imager integration, µs |
| depth | `gain` | 16..248 | 16 | IR gain |
| depth | `laser_power` | 0..360 step 30 | 150 | projector power; less = more dropout/noise |
| depth | `emitter_enabled` | bool | True | projector on/off (written last: writing laser power re-enables it) |

Helpers: `RgbdConfig().manual()` turns every auto off; `.with_color(...)` /
`.with_depth(...)` return modified copies.

### `RgbdFrame` — output

| Field | Type | Unit | Meaning |
|---|---|---|---|
| `rgb` | HxWx3 uint8, read-only | — | color image at the color stream size |
| `depth_m` | HxW float32, read-only | m | metric depth aligned to `rgb`; 0.0 = no data |
| `timestamp_s` | float | s | backend clock (D435 global time / monotonic) |
| `frame_number` | int | — | monotone counter |
| `actual_exposure` | float \| None | device units | per-frame device report; real fw provides it only in manual mode, the twin always |
| `actual_gain` | float \| None | — | as above |
| `mean_luma` / `valid_depth_fraction` | float | — | derived metrics used by tests and the gallery |

### Sensor interface (both backends)

| Method | Behavior |
|---|---|
| `start(config)` | opens the stream and pushes the **entire** config (options never survive a reset) |
| `capture(timeout_s)` | blocks until the next aligned frameset; delivered rate == configured fps |
| `apply(config)` | live option change; a stream-shape change restarts the stream |
| `read_back()` | actual current option values from the device/twin, in `RgbdConfig` shape |
| `hardware_reset()` | power cycle: stream drops, options revert to defaults, blocks until re-enumeration; `start()` again |
| `description` | `CameraDescription` — kind, serial, firmware, USB type, depth scale, color intrinsics |

Errors: `SensorNotStartedError`, `CaptureTimeoutError`,
`RealSenseDependencyError` (missing optional `pyrealsense2`).

---

## 2. Tests — what each file proves

Run: `uv sync --extra test && uv run --extra test pytest` (26 s with camera).

| File | Count | Proves |
|---|---|---|
| `test_contract.py` | 13 × 2 backends | **The shared contract**: resolution/alignment, delivered ≈ configured fps, exact read-back of every option, off-grid quantization, exposure↓ darkens / gain↑ brightens / WB shifts B-R ratio, exposure keeps scaling past the frame budget, AE behavioral check, depth metric+valid, capture-before-start raises, hardware reset recovers (runs a real USB power cycle) |
| `test_isp.py` | 13 | pure model: WB gain identity/direction, gray-world AWB recovery, gamma/brightness/contrast/saturation directions, exposure↔gain equivalence, AE convergence + frame-budget cap, depth range/quantization/noise/dropout laws |
| `test_records.py` | 17 | live-verified defaults, range validation, immutability/ownership |
| `test_twin.py` | 8 | AE converges, AWB near-neutral on the neutral scene, seeded determinism, emitter-off coverage loss, frameset rate under long exposure, apply-restart on shape change, intrinsics from fovy |
| `test_real.py` | 3 | manual-mode metadata echoes set exposure; device identity/intrinsics/depth scale; pinned fw 5.15.1 quirk (no AE metadata) |

**70 passing** (real half skips when unplugged).

---

## 3. Examples — what you can see

| Command | What you see |
|---|---|
| `uv run --extra test examples/capture_gallery.py` | rebuilds `out/gallery/` — full-control sweep on BOTH cameras: live GIFs, exposure/gain/WB/brightness/contrast/gamma/saturation/hue/sharpness rows, depth laser-power and emitter rows with valid-%, and the requested-vs-read-back verification table (all green) |
| `out/gallery/index.html` | the self-contained side-by-side gallery (open in a browser) |

---

## 4. Boundaries

- Depth is **always aligned to color**; there is no unaligned mode.
- The twin is **directionally/proportionally** faithful, not radiometrically
  absolute — its scene has its own illumination.  Same knob, same direction,
  comparable magnitude (gallery is the evidence).
- No IMU (D435 has none), no multi-camera sync, no rolling-shutter model,
  no demosaic/CCM detail.
- The MuJoCo scene is a default, not a dependency: any robot_models `Scene`
  (`look(camera, camera_pose)`) plugs into the twin unchanged, under any
  robot_models `PinholeCameraModel` (2026-12-10: was `SceneSource`; see
  docs/peps/0003's amendment).
- `pyrealsense2` and `mujoco` are both optional extras; the records and ISP
  model import with numpy alone.
