# API: state, configuration, logs, utilities

Moved here from the README (Zach, 2026-12-11: "really slim it down... most of the stuff should be in the documentation"). The docs home includes the marked section; the generated reference is on the [Reference](index.md) page.

<!-- --8<-- [start:api] -->
Every part has the same four things (Zach, 2026-12-10: "each thing will have a state, and configuration, and logs and
utilities"). Same calls on `RealSenseCamera` and `FirmwareTwin`.

## State

- `capture() -> RgbdFrame` (aligned `rgb` uint8 + `depth_m` float32 m, `actual_exposure`, `actual_gain`);
  `capture_snapshot(WorldSnapshot)` on the twin (someone else's clock).
- `read_back() -> RealsenseConfig`: what the device actually holds (auto loops report what they chose).
- `description`: kind, serial, firmware, USB link, colour intrinsics. Firmware twin: `FirmwareTwin.state`
  (`FirmwareState`). Passive: `discover() -> list[DeviceAddress]`.

## Configuration

- `start(config)` / `apply(config)` with `RealsenseConfig` (native D435 units); `conf_get` / `conf_set` /
  `conf_options` per option, accept / reject / snap as librealsense does (docs/peps/0002).
- As data: `step(state, ConfSet("color.gain", 40))`. As robot_msgs: `messages.to_camera_settings` /
  `from_camera_settings` (robot_msgs `CameraConfig`).
- Streams switch live (docs/peps/0005): `DepthConfig.enabled` / CameraConfig `depth_enabled=False` restarts only this
  camera's pipeline without depth (frames carry no depth; the part reads the colour Image alone); colour always streams.
  The plug-in owner (`idle.IdleRealSenseCamera`) is idle until a set_config turns `color_enabled` (and `depth_enabled`)
  on. Each CameraConfig field's tier (live / restart / fixed) is in `settings().header.meta["apply"]`.
  `tools/live_stream_switch.py` drives it on a running owner over its attach socket.

## Logs

- RobotDx records (`python -m driver_realsense.diagnostics diagnose`): identity, firmware vs recommended, USB link,
  setup checks, one row per stream; JSON lines (`diagnostics-record/0`).
- Conf sessions (`replay.record`, `tools/record_conf_session.py`): every write with the camera's reply, as JSON lines.
- Depth captures (`depth_capture.record_depth_capture`).

## Utilities

- RobotDx actions: `check_comms`, `check_firmware`, `update_firmware`, `calibrate`, `reboot`, and `open_console`
  (the vendor's `realsense-viewer`, run only while no other process holds a RealSense: the `camera_free` gate).
- `hardware_reset()`; `verify.measure_fps` / `settle`; `vendor_tool` (reads `rs-enumerate-devices`).
<!-- --8<-- [end:api] -->
