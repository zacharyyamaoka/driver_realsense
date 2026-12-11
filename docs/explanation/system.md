# System

The parts and how data flows through them, at a glance. Drawn by hand; keep it true.

<!-- --8<-- [start:diagram] -->
```mermaid
flowchart LR
  config([RealsenseConfig / ConfSet]) --> driver{{one API: start, capture, conf_get / conf_set}}
  driver --> real[RealSenseCamera<br/>pyrealsense2]
  driver --> fw[FirmwareTwin<br/>step: option table, couplings, refusals<br/>auto_step: onboard AE / AWB<br/>isp: develop pixels]
  fw -- "inner seam: camera_model signature<br/>sensor(CameraSettings, pose, dt_s)" --> physics[(robot_models physics<br/>model: PinholeCameraModel<br/>scene: IdealScene / MujocoScene over a MujocoWorld)]
  physics -. "robot_msgs RgbdFrame<br/>linear colour 32FC3 + depth 32FC1" .-> fw
  part[RealSenseCameraPart<br/>robot_models CAMERA_RGBD outside] --> driver
  lk[like_keras part_component · RobotDx · your code] --> part
  real --> frame([RgbdFrame + Reply])
  fw --> frame
  frame --> edge[messages.py<br/>robot_msgs CameraSettings<br/>robot_models RgbdFrame]
  sysfs[(sysfs / declared hosts)] -.-> discover[discover: Usb / Ethernet DeviceAddress]
  real -.-> dx[diagnostics.py: RobotDx plugin intel_rgbd<br/>robotdx/intel_rgbd.toml]
  recorded[(docs/evidence: real conf sessions)] -.replay.-> fw
```
<!-- --8<-- [end:diagram] -->

## The parts

| Part | Job | Code |
|---|---|---|
| Firmware twin | what runs on the camera: option table, couplings, refusals, AE/AWB, ISP; a pure `step` + a thin class | `src/driver_realsense/firmware_twin.py`, `options.py`, `isp.py` |
| Model + scene | the twin's physics, robot_models': the optics (`PinholeCameraModel`) and what is in front of the lens (`IdealScene`, `MujocoScene`); here only the packaged sort cell and its owned clock | robot_models `sensors.camera_model`, `mujoco_world`; `src/driver_realsense/mujoco_scene.py` |
| Outside | robot_models `CAMERA_RGBD` over any backend (rung D3) | `src/driver_realsense/part.py` |
| Real driver | the camera through pyrealsense2, same API | `src/driver_realsense/real.py` |
| Messages | driver types <-> robot_msgs / robot_models, and back | `src/driver_realsense/messages.py` |
| Discovery | `MATCHES`, `discover()`: passive, USB + Ethernet | `src/driver_realsense/discovery.py` |
| Replay | record a real conf session, replay it on the twin, list differences (rung D2) | `src/driver_realsense/replay.py`, `tools/record_conf_session.py` |
| Vendor tool | parse `rs-enumerate-devices` (rung D1's oracle) | `src/driver_realsense/vendor_tool.py` |
| Diagnostics | the RobotDx plugin and its declaration | `src/driver_realsense/diagnostics.py`, `robotdx/intel_rgbd.toml` |
| dora | the always-on node | `dora_node.py`, `protocol.py`, `gateway.py`, `cli.py` |
