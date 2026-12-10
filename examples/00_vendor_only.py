"""D0: the vendor SDK alone, no wrapping. pyrealsense2 lists the cameras, sets one option, reads it back, and takes
one aligned colour + depth frame. Everything driver_realsense adds is measured against this.

    cd ~/driver_realsense && uv run --extra real python examples/00_vendor_only.py

Needs a RealSense plugged in and nothing else holding it. Status: written, not run on hardware.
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
config.enable_stream(rs.stream.color, 640, 480, rs.format.rgb8, 30)
config.enable_stream(rs.stream.depth, 848, 480, rs.format.z16, 30)
profile = pipeline.start(config)
try:
    color_sensor = profile.get_device().first_color_sensor()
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
    pipeline.stop()
