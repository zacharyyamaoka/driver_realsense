# Contract

What goes in, what comes out, and what it refuses. Anything a caller may rely on is written here; anything not
written here may change.

```mermaid
flowchart LR
  given([RealsenseConfig<br/>conf_set option, value]) --> driver[driver_realsense<br/>RealSenseCamera or FirmwareTwin]
  driver --> frame([RgbdFrame: rgb uint8 + depth_m float32 metres<br/>read_back, conf_get, conf_options])
  driver -.-> refused{{refuses: SensorNotStartedError, OptionOutOfRangeError,<br/>OptionReadOnlyError, OptionNotSupportedError, OptionAmbiguousError}}
```

## In

- `RealsenseConfig` (the same class as `RgbdConfig`): colour + depth stream shapes and every modelled option, in the
  camera's native units (colour exposure in ~100 µs device units, depth exposure in µs, white balance in K).
- `conf_set(option, value)`: one sensor option by librealsense name. `"color.<name>"`, `"depth.<name>"` (or
  `"stereo.<name>"` on a D405), or a bare name that only one sensor has (`"laser_power"`).
- Backend: `RealSenseCamera(serial=None, *, model=None)` or `FirmwareTwin(scene=None, *, model=None, product="D435",
  serial, seed)` (`scene`: a robot_models `Scene`; `model`: a robot_models `PinholeCameraModel`, the optics; a word
  passed as `model` is still read as the product); `open_camera("real" | "firmware_twin", ...)` picks one.
- Outside: `RealSenseCameraPart(name, driver=None, *, backend, config)`, robot_models' `CAMERA_RGBD` (RgbdFrame out,
  CameraConfig in and back, `camera_info()`, utilities check_comms / reset / identify).

## Out

- `capture()` → `RgbdFrame`: `rgb` HxWx3 uint8 and `depth_m` HxW float32 metres, pixel-aligned (0.0 = no depth).
- `read_back()` → the config the device holds; `conf_get(option)` → the value one option holds;
  `conf_options()` → every option with min / max / step / default / read-only (the twin: its table, flagged
  verified or not; the real camera: the device's own ranges).
- `conf_set` returns the value now held, after snapping to the option's step.
- dora node: `rgb` (`encoding=rgb8`), `depth` (uint16 mm, `encoding=mono16`, `primitive=depth`), `state` 2 Hz,
  `health` 1 Hz, `reply` per command (`realsense-net/1`).

## Refuses (and says why)

| Refusal | When | Both backends |
|---|---|---|
| `SensorNotStartedError` | `capture` / `read_back` / `conf_*` before `start()` or after `hardware_reset()` | yes |
| `OptionOutOfRangeError` | value outside [min, max], or not finite. Never clamped. | yes |
| `OptionReadOnlyError` | a read-only option (temperatures) | yes |
| `OptionNotSupportedError` | the model has no such option (a D405 has no `laser_power`) | yes |
| `OptionAmbiguousError` | a bare name on two sensors (`"exposure"` on a D435) | yes |

Coupled options move together, as measured on the D435 (fw 5.15.1): writing `laser_power` sets `emitter_enabled`
to 1; a redundant `color.enable_auto_exposure = 0` resets colour `exposure` to 166; a hardware reset reverts every
option to its default.
