# Install

Moved here from the README (Zach, 2026-12-11: "really slim it down... most of the stuff should be in the documentation"). The README's quick start has the one pip line; these are a local checkout's extras.

```bash
uv sync --project /home/bam/driver_realsense --extra sim            # the twin's MuJoCo scene (robot_models[mujoco])
uv sync --project /home/bam/driver_realsense --extra real           # the real camera (pyrealsense2==2.58.3.10794)
```
