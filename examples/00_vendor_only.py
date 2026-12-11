"""D0: the vendor SDK alone, no wrapping. pyrealsense2 lists the cameras, sets one option, reads it back, and takes
one aligned colour + depth frame. Everything driver_realsense adds is measured against this.

    cd ~/driver_realsense && uv run --extra real python examples/00_vendor_only.py

Needs a RealSense plugged in and nothing else holding it; it puts back what it changed (auto-exposure, exposure).
The D0 rung runs it (robot-driver.toml [driver.vendor_only], ``robot-drivers status --run --hardware``).
Status: run on the real D405 (2026-12-11, fw 5.16.0.1): colour 848 x 480, depth at the centre 0.913 m, restored.
"""

import pyrealsense2 as rs

context = rs.context()
devices = list(context.query_devices())
for device in devices:
    print(device.get_info(rs.camera_info.name), device.get_info(rs.camera_info.serial_number),
          "fw", device.get_info(rs.camera_info.firmware_version))
if not devices:
    raise SystemExit("no RealSense connected")

pipeline = rs.pipeline()
config = rs.config()
config.enable_device(devices[0].get_info(rs.camera_info.serial_number))
# WHY one size for both (2026-12-11, the real D405): a D405 streams colour and depth from its one stereo module, so
# 640x480 colour beside 848x480 depth "Couldn't resolve requests"; 848x480 is a mode of both on every D4xx.
config.enable_stream(rs.stream.color, 848, 480, rs.format.rgb8, 30)
config.enable_stream(rs.stream.depth, 848, 480, rs.format.z16, 30)
profile = pipeline.start(config)
try:
    color_sensor = profile.get_device().first_color_sensor()
except RuntimeError:  # a D405 has no separate colour sensor: its colour options live on the stereo module
    color_sensor = profile.get_device().first_depth_sensor()
# WHY restore in a finally (2026-12-11, its first run on the real D405): the driver's owner reads these settings, and a
# D0 that left auto-exposure off changed the camera for whoever came next.
before = {option: color_sensor.get_option(option) for option in (rs.option.enable_auto_exposure, rs.option.exposure)}
print("colour before: auto-exposure", before[rs.option.enable_auto_exposure], "exposure", before[rs.option.exposure])
try:
    color_sensor.set_option(rs.option.enable_auto_exposure, 0)
    color_sensor.set_option(rs.option.exposure, 250)
    print("colour exposure now", color_sensor.get_option(rs.option.exposure),
          "range", color_sensor.get_option_range(rs.option.exposure))

    align = rs.align(rs.stream.color)
    frames = align.process(pipeline.wait_for_frames(5000))
    depth = frames.get_depth_frame()
    color = frames.get_color_frame()
    scale = profile.get_device().first_depth_sensor().get_depth_scale()
    middle = (depth.get_width() // 2, depth.get_height() // 2)
    print("colour", color.get_width(), "x", color.get_height(),
          "| depth at the centre", round(depth.get_distance(*middle), 3), "m", "| depth scale", scale)
finally:
    # exposure first: writing it switches auto-exposure off, so auto-exposure is restored last
    color_sensor.set_option(rs.option.exposure, before[rs.option.exposure])
    color_sensor.set_option(rs.option.enable_auto_exposure, before[rs.option.enable_auto_exposure])
    after = {option: color_sensor.get_option(option) for option in before}
    print("colour restored: auto-exposure", after[rs.option.enable_auto_exposure], "exposure", after[rs.option.exposure])
    pipeline.stop()
if after != before:
    raise SystemExit(f"settings not restored: before {before}, after {after}")
