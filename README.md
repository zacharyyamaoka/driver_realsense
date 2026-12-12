# driver-realsense

<!-- WHY this README is light (Zach, 2026-12-10): it is the repo's map of content — what it is, how to start, where
everything else lives. Its links go to the published docs pages, so they work on GitHub and on the docs home
alike. The depth lives in docs/ (single source of truth); the docs home includes the marked sections
below verbatim (pymdownx.snippets), so they are written once. Headings are the package standard: keep them. -->

<!-- --8<-- [start:overview] -->
**RealsenseConfig in → aligned RGB + metric depth frames out, from a real Intel RealSense D4xx or its digital twin**

The Intel RealSense RGBD driver: a real pyrealsense2 backend and a **firmware twin** (the camera's onboard option table and ISP loops, as frozen data and a pure `step`) behind one API, over robot_models' physics (a camera **model** and the **scene** in front of it), robot_models' `CAMERA_RGBD` outside on top (`RealSenseCameraPart`), with passive USB + Ethernet discovery, a RobotDx diagnostics plugin and a dora-rs wrapper.

📖 **[Docs](https://zacharyyamaoka.github.io/driver_realsense/)** · [Gallery](https://zacharyyamaoka.github.io/driver_realsense/gallery/) · [Contract](https://zacharyyamaoka.github.io/driver_realsense/explanation/contract/) · [Decisions](https://zacharyyamaoka.github.io/driver_realsense/peps/)
<!-- --8<-- [end:overview] -->

## Install

<!-- --8<-- [start:install] -->
```bash
uv sync --project /home/bam/driver_realsense --extra sim            # the twin's MuJoCo scene (robot_models[mujoco])
uv sync --project /home/bam/driver_realsense --extra real           # the real camera (pyrealsense2==2.58.3.10794)
```
<!-- --8<-- [end:install] -->

## Quick start

<!-- --8<-- [start:quickstart] -->
```python
from driver_realsense import FirmwareTwin, OptionOutOfRangeError, RealsenseConfig

camera = FirmwareTwin(model="D435")  # or RealSenseCamera(): same calls
camera.start(RealsenseConfig().manual().with_color(exposure=250))
print("white balance 3005 K ->", camera.conf_set("color.white_balance", 3005))
print("laser power 200 ->", camera.conf_set("laser_power", 200))
try:
    camera.conf_set("color.gain", 500)
except OptionOutOfRangeError as error:
    print("refused:", error)
frame = camera.capture()
print("frame", frame.rgb.shape, frame.depth_m.dtype, "luma", round(frame.mean_luma, 3))
camera.stop()
```

Output (run 2026-12-10 in the device-free sandbox):

```text
white balance 3005 K -> 3000.0
laser power 200 -> 210.0
refused: color.gain: 500 is outside [0, 128]
frame (480, 640, 3) float32 luma 0.34
```
<!-- --8<-- [end:quickstart] -->

## Scope

<!-- --8<-- [start:scope] -->
**The burger** (robot_models PEP 0008: "a twin copies software, a model approximates physics"). Two contracts, both
robot_msgs messages: the outside one every camera shares, and the inner one between the firmware twin and the physics
model, so a model can be swapped in or out and the twin does not care (Zach, 2026-12-10).

```mermaid
flowchart TB
  user["your code · like_keras · RobotDx"]
  outside{{"OUTSIDE contract: robot_models CAMERA_RGBD<br/>configure CameraSettings · read RgbdFrame (rgb8 + depth m)"}}
  part["RealSenseCameraPart (part.py)"]
  real["RealSenseCamera<br/>pyrealsense2 → the real D4xx"]
  twin["FirmwareTwin: a copy of the camera's software<br/>option table · AE / AWB · colour ISP · depth pipeline"]
  inner{{"INNER contract: robot_models camera_model signature<br/>sensor(CameraSettings, pose, dt_s) → RgbdFrame (32FC3 linear + 32FC1 m)<br/>optics CameraInfo"}}
  model["robot_models physics: PinholeCameraModel + Scene<br/>IdealScene · MujocoScene over a MujocoWorld"]
  user --> outside --> part
  part --> real
  part --> twin --> inner --> model
```

**In scope:**

- One base-driver API over a real Intel RealSense D4xx (`RealSenseCamera`, pyrealsense2) and its firmware twin
  (`FirmwareTwin`, pass-1 name `RealSenseDigitalTwin`: the option table and the onboard AE/AWB loops + ISP model):
  `start`, `capture`, `apply`, `read_back`, `hardware_reset`, and the generic `conf_get(option)` /
  `conf_set(option, value)` / `conf_options()`. `open_camera("real" | "firmware_twin")` (`"twin"` still accepted).
- The twin's physics is robot_models' (its PEP 0008: "a twin copies software, a model approximates physics"):
  `FirmwareTwin(scene=..., model=..., product="D435")`. `model` is a robot_models `PinholeCameraModel` (intrinsics,
  distortion, exposure response; default the scene's own lens at the D435's response), `scene` a robot_models `Scene`
  (`IdealScene`, or `MujocoScene` over a shared `MujocoWorld`; default the packaged sort cell,
  `mujoco_scene.OwnedMujocoScene`). The twin reaches them only through robot_models' **inner seam**, the
  `camera_model` signature (robot_models PEP 0011 and 0013): each frame it calls a stepped camera model,
  `sensor(settings, pose, dt_s=1/fps)`, with the robot_msgs `CameraSettings` the firmware chose and pose `None` (the
  scene's own mount) as two ports, and gets a robot_msgs `RgbdFrame` (linear float colour, metric depth); the ISP
  develops it. The model is `FirmwareTwin.sensor_model(width, height)`, a `sensor_model.PinholeSensor`
  (robot_models' `SteppedCamera` over the twin's whole pinhole, exposure response included); a new stream size
  builds it at the new optics. `FirmwareTwin.model_part` is the same physics as a `CAMERA_MODEL` part, for its
  rulers. `model="D435"` (a word) is still read as the product. A calibration streams at its own size or at a
  resize of its frame (same aspect: 1280x720 / 640x360 of a 1920x1080 K), as robot_models' `scaled_to` readout; any
  other size is refused, naming the `ColorConfig` to set.
- The `CAMERA_RGBD` outside (`part.py`, `RealSenseCameraPart`, robot_models `PartBase`) over any backend: what
  like_keras wraps (`robot_components.hardware.part_component`) and what robot_models' conformance suite and shared driver
  rulers judge (`tests/test_driver_rulers.py`).
- The contract as data (`firmware_twin.py`): frozen `FirmwareState`, commands `ConfGet` / `ConfSet` / `Start` /
  `Apply` / `Stop` / `HardwareReset`, `Reply(value | Fault)`, and the pure `step(state, command) -> (state, reply)`;
  the classes are thin I/O shells over it. Standard types at the edge (`messages.py`): robot_msgs `CameraSettings`,
  robot_models `RgbdFrame`, the `CAMERA_RGBD` outside.
- Passive discovery (`discovery.py`): `MATCHES` and `discover()` as robot_msgs `DeviceAddress` (USB D4xx from sysfs,
  Ethernet D555 by declaration).
- The option table (`options.py`): range, step, default, read-only and coupling per sensor per model. The twin
  accepts, rejects and quantizes from it; the real backend applies the same rule to the device's own ranges.
- The dora-rs wrapper (`dora_node.py` Service + thin loop, `protocol.py`, `gateway.py`, `cli.py`, `dataflow.yml`):
  `rgb` / `depth` images with dora-hub metadata, `state`, `health`, `reply`.
- The RobotDx diagnostics plugin (`diagnostics.py`, plugin id `intel_rgbd`, its declaration in
  `robotdx/intel_rgbd.toml`), the conf-session recorder + replay (`replay.py`) and the depth-capture recorder.

**Models covered:**

| Model | Real backend | Twin option table | Twin image model |
|---|---|---|---|
| D435 | yes (the measured device: fw 5.15.1) | verified rows + unverified extras | D435 ISP |
| D435i / D435f / D435if | yes (generic over device ranges) | alias of the D435 table (alias unverified) | D435 ISP |
| D405 | generic, untested on hardware (colour options assumed on its one stereo module) | own table, every row unverified; no projector options | D435 ISP |
| D415 / D455 / D456 / D457 | generic, untested | refused (`ValueError`) until a table exists | — |

**Out of scope, and where to look instead:**

- The camera model (optics, distortion, exposure response) and every scene: robot_models (`sensors.camera_model`,
  `mujoco_world`). This driver keeps only the sort cell file, its owned clock and a calibrated mount.
- Which part a camera is, its datasheet specs: robotparts `parts/realsense-*` (this driver never imports robotparts).
- Point clouds, filters, multi-camera sync, IMU streams.
- Physics: ray casting, OpenGL, lighting: robot_models (`MujocoScene` >= 0.7.0 is unlit albedo, drawn by OpenGL when
  a context can be made, e.g. `MUJOCO_GL=egl`, else by a threaded CPU ray cast; `backend=` picks one; a shaded render
  is robot_models' later work, behind the same `Scene`).
<!-- --8<-- [end:scope] -->

## API

<!-- --8<-- [start:api] -->
Every part has the same four things (Zach, 2026-12-10: "each thing will have a state, and configuration, and logs and
utilities"). Same calls on `RealSenseCamera` and `FirmwareTwin`.

### State

- `capture() -> RgbdFrame` (aligned `rgb` uint8 + `depth_m` float32 m, `actual_exposure`, `actual_gain`);
  `capture_snapshot(WorldSnapshot)` on the twin (someone else's clock).
- `read_back() -> RealsenseConfig`: what the device actually holds (auto loops report what they chose).
- `description`: kind, serial, firmware, USB link, colour intrinsics. Firmware twin: `FirmwareTwin.state`
  (`FirmwareState`). Passive: `discover() -> list[DeviceAddress]`.

### Configuration

- `start(config)` / `apply(config)` with `RealsenseConfig` (native D435 units); `conf_get` / `conf_set` /
  `conf_options` per option, accept / reject / snap as librealsense does (docs/peps/0002).
- As data: `step(state, ConfSet("color.gain", 40))`. As robot_msgs: `messages.to_camera_settings` /
  `from_camera_settings` (robot_msgs `CameraConfig`).
- Streams switch live (docs/peps/0005): `DepthConfig.enabled` / CameraConfig `depth_enabled=False` restarts only this
  camera's pipeline without depth (frames carry no depth; the part reads the colour Image alone); colour always streams.
  The plug-in owner (`idle.IdleRealSenseCamera`) is idle until a set_config turns `color_enabled` (and `depth_enabled`)
  on. Each CameraConfig field's tier (live / restart / fixed) is in `settings().header.meta["apply"]`.
  `tools/live_stream_switch.py` drives it on a running owner over its attach socket.

### Logs

- RobotDx records (`python -m driver_realsense.diagnostics diagnose`): identity, firmware vs recommended, USB link,
  setup checks, one row per stream; JSON lines (`diagnostics-record/0`).
- Conf sessions (`replay.record`, `tools/record_conf_session.py`): every write with the camera's reply, as JSON lines.
- Depth captures (`depth_capture.record_depth_capture`).

### Utilities

- RobotDx actions: `check_comms`, `check_firmware`, `update_firmware`, `calibrate`, `reboot`, and `open_console`
  (the vendor's `realsense-viewer`, run only while no other process holds a RealSense: the `camera_free` gate).
- `hardware_reset()`; `verify.measure_fps` / `settle`; `vendor_tool` (reads `rs-enumerate-devices`).
<!-- --8<-- [end:api] -->

## Success ladder

<!-- --8<-- [start:ladder] -->
Each rung's oracle is never this package's own code. Order from Zach's daily note, 2026-12-10 ("So we build this first
as robotdx builds ontop of that").

| Rung | What passes | Oracle | Status |
|---|---|---|---|
| D0 vendor only | `examples/00_vendor_only.py`: pyrealsense2 alone lists, sets an option, reads it back, takes a frame | the SDK | written, not run on hardware |
| D1 our driver | the real driver reads what `rs-enumerate-devices -s / -o` reads (`tests/test_vendor_tool.py`, gated `DRIVER_REALSENSE_REAL=1`); robot_msgs `CameraSettings` / robot_models `RgbdFrame` <-> driver types and back, exactly (`tests/test_discovery_and_messages.py`) | the vendor tool; robot_msgs / robot_models types | round trips green; vendor comparison written, not run on hardware (the `-o` parser is tested on a written sample only) |
| D2 firmware twin | a recorded real session replays with every accept / reject / clamp and read-back identical; physics not compared (`replay.py`, `tests/test_replay.py`; also through robot_models' shared rulers, `tests/test_driver_rulers.py`, with a doctored recording held red) | the real camera's recorded replies (`docs/evidence/`) | green on the one real recording on disk (rack D435, fw 5.15.1: start, apply, read-back of 10 fields; no rejects or clamps in it). Recorder `tools/record_conf_session.py` ready, not run |
| D3 like_keras component | `RealSenseCameraPart` (robot_models `CAMERA_RGBD` outside) passes robot_models' conformance suite on the firmware twin, and a twin that ignores its commands fails it (`tests/test_driver_rulers.py`, robot_models `DriverRulers`); `robot_components.hardware.part_component` wraps it and an exposure change 25 ms -> 10 ms through the `configure` port darkens the frame (colour mean 214 -> 144) at the same scene and depth (0.5000 m) (`examples/plot_02_like_keras_component.py`, `tests/test_like_keras_example.py`) | robot_models' conformance suite; like_keras | green on the firmware twin (sandbox, 2026-12-10); not run on a real camera; robotparts PEP 0010's own gates not run |
| D3b inner seam | the firmware twin reaches its physics only through robot_models' `camera_model` signature (`FirmwareTwin.sensor_model`, a stepped `PinholeSensor`: `CameraSettings` + pose in as two ports, robot_msgs `RgbdFrame` out, `CameraInfo` optics; no `CameraCommand`); it passes robot_models' model rulers (`ModelCase` / `run_model_case`) and one that ignores its exposure fails them (`tests/test_stepped_sensor.py`); the same physics as a `CAMERA_MODEL` part passes that part's conformance and, made to ignore its commands, fails it (`DriverSpec(inner=...)`, `tests/test_driver_rulers.py`); every frame byte-identical to the direct-render path and to the part (`tests/test_inner_seam.py`, `tests/test_stepped_sensor.py`, `tests/test_isp_parity.py` unedited) | robot_models' model rulers and conformance suite; the direct `PinholeCameraModel.render` path | green (sandbox, 2026-12-10, robot_models 0.9.0 @ 241e248, robot_msgs 0.34.0 @ c55e861); frame cost unchanged within noise (below) |
| D4 RobotDx | plug it in and every tab fills: State, Config, Log, Utilities (+ a Command tab) | the RobotDx page | plugin records parse with io-diagnostics' contract and its loader accepts `robotdx/intel_rgbd.toml` (fixtures); io-diagnostics plugins.d runs it since ba04407; not seen live (no RealSense on this machine); Config / Command tabs not wired |
<!-- --8<-- [end:ladder] -->

**Twin frame rate (robot_models 0.7.0 + the fast ISP, 2026-12-10):** the scene is ~3.5 ms a 640x480 frame on the GPU
(OpenGL) and ~9-10 ms on the sandbox's CPU ray cast. The ISP keeps every output byte (`tests/test_isp_parity.py`)
and now costs 16-21 ms CPU a frame at load 41-63 (was 18-35), of which 10-15 ms are the noise draws a byte-identical
ISP must make; the whole frame is 24-39 ms process CPU (was 36-48) and runs 25-30 fps wall at 30 configured (load
52-59). The 30 fps pacing tests are wall-clock, so they still miss on a box at load 60+; the load-independent ruler
is `tests/test_twin_cpu_budget.py` (ISP CPU against its noise draws). The scene tests have two rulers: the ray oracle
(exact, per pixel) and MuJoCo's own renderer (`tests/_gl_oracle.py`, both backends, skipped without GL).

**Inner seam (robot_models 0.8.0, 2026-12-10):** interleaved in one process, so both run under the same load
(`tools/bench_twin_fps.py` is the standalone ruler), per 640x480 frame, median of 25 batches of 4: direct render
17.0-23.7 ms CPU / 9.7-12.5 ms wall, through `CAMERA_MODEL` 17.0-22.0 ms CPU / 9.8-11.7 ms wall (best-of-25 within
0.1-0.7 ms CPU), load average 45-48 on 24 threads. `capture()` delivered 30.0 fps at 30 configured, before (load 29)
and after (load 57).

**Stepped signature (robot_models 0.9.0, 2026-12-10, later):** the twin calls `PinholeSensor(settings, None, dt_s)`
instead of commanding the part. Interleaved in one process at load 33, per 640x480 frame (cached scene, median /
best of 40 batches of 4): the physics call 2.98 / 1.29 ms CPU stepped vs 3.05 / 1.92 through the part; the whole
frame 22.5 / 17.6 ms CPU, 14.6 / 10.8 ms wall stepped vs 22.4 / 19.3, 15.0 / 11.6 through the part: within noise.
`tools/bench_twin_fps.py` standalone (25 batches), before -> after at load 35 -> 32: develop 16.6 -> 18.7 ms CPU
median (cached; best 15.1 -> 16.8), 20.4 -> 21.1 (test card); `capture()` 29.8 -> 30.1 fps at 30 configured.

**Left:** a real probe recording (rejects + clamps) for D2; D0/D1/D3 on a camera; the scene is unlit albedo, not a
shaded render; a 640x480 stream over a 16:9 calibration is refused (the real D435 crops; robot_models' `scaled_to`
only resizes); D555 over Ethernet untested (no device); diagnostics still claims `usb 8086:0b*` while `discover()` is wider;
RobotDx reads the device directly (`TODO(robotdx-via-like_keras)`); the Command tab.

## Docs

<!-- --8<-- [start:docs-map] -->
| | |
|---|---|
| [Tutorial](https://zacharyyamaoka.github.io/driver_realsense/tutorial/) | learn it by doing, simple → complex (the gallery, in order) |
| [How-to](https://zacharyyamaoka.github.io/driver_realsense/how-to/) | recipes for one goal each |
| [Reference](https://zacharyyamaoka.github.io/driver_realsense/reference/) | the API, generated from the code |
| [Explanation](https://zacharyyamaoka.github.io/driver_realsense/explanation/) | why: the [contract](https://zacharyyamaoka.github.io/driver_realsense/explanation/contract/), the [decisions](https://zacharyyamaoka.github.io/driver_realsense/peps/) |
<!-- --8<-- [end:docs-map] -->

## Decisions

One record per real decision, in [`docs/peps/`](docs/peps/) (newest first; all of them on the
[docs site](https://zacharyyamaoka.github.io/driver_realsense/peps/)).

<!-- package-graph:decisions — generated from docs/peps frontmatter by tools/package_graph.py -->
- [0004 · A plug-in owner serves an idle camera: an empty frame, options read idle, no stream](docs/peps/0004-a-plug-in-owner-serves-an-idle-camera.md) — accepted, 2026-12-11
- [0003 · The twin is a firmware twin with a pure step core; its physics is a model + scene owned by robot_models](docs/peps/0003-firmware-twin-pure-core-plant-plug.md) — accepted, 2026-12-10
- [0002 · conf_set snaps to the step host-side and refuses out-of-range, on both backends](docs/peps/0002-conf-set-snaps-host-side-and-refuses-out-of-range.md) — accepted, 2026-12-10
<!-- /package-graph:decisions -->

## Built on

<!-- --8<-- [start:built-on] -->
<!-- package-graph:built-on — generated from package.toml by tools/package_graph.py; edit package.toml -->
| Part | Kind | Used for |
|---|---|---|
| [pyrealsense2](https://github.com/IntelRealSense/librealsense) | stock | the real camera (pinned 2.58.3.10794) |
| [robot_models](https://github.com/zacharyyamaoka/robot_models) | ours | the twin's physics behind the CAMERA_MODEL inner seam (PinholeCameraModel, Scene, MujocoWorld) and the CAMERA_RGBD outside |
| [mujoco](https://mujoco.org/) | stock | the twin's MuJoCo sort cell, through robot_models' MujocoWorld |
| [dora-rs](https://dora-rs.ai/) | stock | the always-on network node (0.5.0) |
| [numpy](https://numpy.org/) | stock | frames and the ISP model |
<!-- /package-graph:built-on -->
<!-- --8<-- [end:built-on] -->

## Used by

<!-- --8<-- [start:used-by] -->
<!-- package-graph:used-by — generated from the other packages' built_on by tools/package_graph.py; never hand-edit -->
_No package under the scanned roots lists this one in its `built_on` yet._
<!-- /package-graph:used-by -->
<!-- --8<-- [end:used-by] -->

## License

MIT
