# Success ladder

Where this driver stands, rung by rung. Moved here from the README (Zach, 2026-12-11: "really slim it down... most of the stuff should be in the documentation"). The docs home includes the marked section.

```mermaid
flowchart LR
  D0[D0 vendor only<br/>pyrealsense2 alone] --> D1[D1 our driver<br/>vs rs-enumerate-devices] --> D2[D2 firmware twin<br/>replays a recorded session] --> D3[D3 like_keras component<br/>conformance suite] --> D3b[D3b inner seam<br/>camera_model rulers] --> D4[D4 RobotDx<br/>every tab fills]
```

<!-- --8<-- [start:ladder] -->
Each rung's oracle is never this package's own code. Order from Zach's daily note, 2026-12-10 ("So we build this first
as robotdx builds ontop of that").

| Rung | What passes | Oracle | Status |
|---|---|---|---|
| D0 vendor only | `examples/00_vendor_only.py`: pyrealsense2 alone lists, sets an option, reads it back, takes a frame | the SDK | written, not run on hardware |
| D1 our driver | the real driver reads what `rs-enumerate-devices -s / -o` reads (`tests/test_vendor_tool.py`, gated `DRIVER_REALSENSE_REAL=1`); robot_msgs `CameraConfig` / robot_models `RgbdFrame` <-> driver types and back, exactly (`tests/test_discovery_and_messages.py`) | the vendor tool; robot_msgs / robot_models types | round trips green; vendor comparison written, not run on hardware (the `-o` parser is tested on a written sample only) |
| D2 firmware twin | a recorded real session replays with every accept / reject / clamp and read-back identical; physics not compared (`replay.py`, `tests/test_replay.py`; also through robot_models' shared rulers, `tests/test_driver_rulers.py`, with a doctored recording held red) | the real camera's recorded replies (`docs/evidence/`) | green on the one real recording on disk (rack D435, fw 5.15.1: start, apply, read-back of 10 fields; no rejects or clamps in it). Recorder `tools/record_conf_session.py` ready, not run |
| D3 like_keras component | `RealSenseCameraPart` (robot_models `CAMERA_RGBD` outside) passes robot_models' conformance suite on the firmware twin, and a twin that ignores its commands fails it (`tests/test_driver_rulers.py`, robot_models `DriverRulers`); `robot_components.hardware.part_component` wraps it and an exposure change 25 ms -> 10 ms through the `configure` port darkens the frame (colour mean 214 -> 144) at the same scene and depth (0.5000 m) (`examples/plot_02_like_keras_component.py`, `tests/test_like_keras_example.py`) | robot_models' conformance suite; like_keras | green on the firmware twin (sandbox, 2026-12-10); not run on a real camera; robotparts PEP 0010's own gates not run |
| D3b inner seam | the firmware twin reaches its physics only through robot_models' `camera_model` signature (`FirmwareTwin.sensor_model`, a stepped `PinholeSensor`: `CameraConfig` + pose in as two ports, robot_msgs `RgbdFrame` out, `CameraInfo` optics; no `CameraCommand`); it passes robot_models' model rulers (`ModelCase` / `run_model_case`) and one that ignores its exposure fails them (`tests/test_stepped_sensor.py`); the same physics as a `CAMERA_MODEL` part passes that part's conformance and, made to ignore its commands, fails it (`DriverSpec(inner=...)`, `tests/test_driver_rulers.py`); every frame byte-identical to the direct-render path and to the part (`tests/test_inner_seam.py`, `tests/test_stepped_sensor.py`, `tests/test_isp_parity.py` unedited) | robot_models' model rulers and conformance suite; the direct `PinholeCameraModel.render` path | green (sandbox, 2026-12-10, robot_models 0.9.0 @ 241e248, robot_msgs 0.34.0 @ c55e861); frame cost unchanged within noise (below). **2026-12-12 (robot_drivers @ 567d8d1):** the part shows the sensor it renders through as `RealSenseCameraPart.model` (the very `PinholeSensor`) and the adapter that pushes on it as `inner` (robot_models `InnerModel`, `FirmwareTwin.inner_model`; a real part has neither, `tests/test_inner_seam.py`); robot_drivers' `test_the_twin_moves_its_model` is **red**: the model renders 2x brighter at 2x exposure, but the developed rgb8 frame correlates 0.90 / 0.96 with it at 0.5 / 1 ms (the ruler wants 0.99): the ISP's gamma and read/shot noise on the dim test card |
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
