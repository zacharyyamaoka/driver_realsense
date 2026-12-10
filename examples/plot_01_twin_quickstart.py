"""
01 · The twin, configured like the camera
=========================================

Start the D435 twin, write options the way the real camera takes them (snapped to its step, refused out of range),
and take one aligned RGB + depth frame of the packaged sort cell. Swap ``FirmwareTwin`` for ``RealSenseCamera`` and
nothing else changes.
"""

# WHY a figure (Zach, /rate bad 2026-12-10: "please ensure that all the gallery thumbnails show something sensible"):
# the gallery card is this example's last figure, so it shows the frame the twin took.
import matplotlib.pyplot as plt
import numpy as np

from driver_realsense import FirmwareTwin, OptionOutOfRangeError, RealsenseConfig

plt.rcParams.update({"font.size": 12})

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

valid = frame.depth_m > 0
figure, (colour_axis, depth_axis) = plt.subplots(1, 2, figsize=(6.4, 4), constrained_layout=True)
colour_axis.imshow(frame.rgb)
colour_axis.set_title(f"colour, {frame.actual_exposure / 10:g} ms, WB 3000 K")
depth_shown = np.where(valid, frame.depth_m, np.nan)
depth_image = depth_axis.imshow(depth_shown, cmap="viridis")
depth_axis.set_title(f"depth ({valid.mean():.1%} valid)")
for axis in (colour_axis, depth_axis):
    axis.set_xlabel("u (px)")
colour_axis.set_ylabel("v (px)")
depth_axis.set_yticklabels([])
figure.colorbar(depth_image, ax=depth_axis, label="depth (m)", orientation="horizontal", shrink=0.9)
plt.show()
