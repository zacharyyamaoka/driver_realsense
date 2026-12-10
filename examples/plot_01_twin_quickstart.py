"""
01 · The twin, configured like the camera
=========================================

Start the D435 twin, write options the way the real camera takes them (snapped to its step, refused out of range),
and take one aligned RGB + depth frame. Swap ``RealSenseDigitalTwin`` for ``RealSenseCamera`` and nothing else changes.
"""

from driver_realsense import OptionOutOfRangeError, RealSenseDigitalTwin, RealsenseConfig

camera = RealSenseDigitalTwin(model="D435")  # or RealSenseCamera(): same calls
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
