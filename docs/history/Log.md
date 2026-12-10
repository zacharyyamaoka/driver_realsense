


# July 28 2026

Ok My goal here is to have both a simulated and actual real sense camera.

The digital twin for this camera I think is quite trivial no?...

Well it just needs to accept like the same configuration as the real camera...

TBD how that then gets translated to the simulator? I will leave that up to you.

I currently have a real sense camera pluged in to this computer.

Please make a "sensor component"

with both a real and digital twin that function basically the exact same. Show how you can set all the configurations, on both the real and simulated.

The final result I would like to see is a gallery, of both cameras at various settings

For example if you turn exposure very low. I would expect both cameras to be lower, etc. right. 

white balance, etc.

FOr tests:

Verify that your settings are being read as well, by confirmating frame rate, exposure, etc. are what you expect from the camera.

We also need to support a hardware reset option for the sensor in case something bad happens I think..?

---

> [!ai]- AI implementation note — July 28, 2026
> Built `intel_rgbd` as one sensor contract with two edges, following the `moteus_servo` twin pattern. One [`RgbdConfig`](https://github.com/zacharyyamaoka/driver_realsense/blob/main/src/driver_realsense/records.py) in **native D435 option units** drives both [`RealSenseCamera`](https://github.com/zacharyyamaoka/driver_realsense/blob/main/src/driver_realsense/real.py) (pyrealsense2) and [`RealSenseDigitalTwin`](https://github.com/zacharyyamaoka/driver_realsense/blob/main/src/driver_realsense/twin.py); both emit the same aligned [`RgbdFrame`](https://github.com/zacharyyamaoka/driver_realsense/blob/main/src/driver_realsense/records.py) (rgb uint8 + depth_m float32, `bam_sim` conventions), report actual device state via `read_back()`, and support `hardware_reset()`. "How the config translates to the simulator": the twin is a [pure modeled ISP](https://github.com/zacharyyamaoka/driver_realsense/blob/main/src/driver_realsense/isp.py) (exposure/gain in linear light + noise, von Kries white balance around 4600 K, gray-world AWB, converging AE capped at the frame budget, UVC proc-amp stages, and a z² stereo-noise + projector-dropout depth model) over a swappable `SceneSource` — default is a packaged [MuJoCo sort cell](https://github.com/zacharyyamaoka/driver_realsense/blob/main/src/driver_realsense/scenes/sort_cell.xml); a `bam_sim` world can plug in later without touching the ISP.
>
> **The requested gallery**: `out/gallery/index.html` — live GIFs of both cameras streaming, then side-by-side sweeps of exposure, gain, white balance, brightness, contrast, gamma, saturation, hue, sharpness, depth laser power, and emitter off/on, each cell annotated with measured luma / valid-depth %. Exposure very low → both dark (real luma 0.006, twin 0.100 at exposure 20, rising monotonically together); WB 2800 → both blue, 6500 → both warm. It ends with the requested-vs-read-back table: all values match on both cameras. Rebuild with `uv run --extra test examples/`[`capture_gallery.py`](https://github.com/zacharyyamaoka/driver_realsense/blob/main/examples/capture_gallery.py).
>
> **Tests (settings verified as read)**: [`tests/test_contract.py`](https://github.com/zacharyyamaoka/driver_realsense/blob/main/tests/test_contract.py) is a shared suite that runs the *same assertions* against twin and real hardware — configured 30 fps vs measured (30.0 both), exact read-back of every option (exposure 250, gain 32, WB 3000 K, laser 300…), quantization to the device grids, exposure/gain/WB image effects, and `hardware_reset()` recovery including the real USB power cycle (~2 s re-enumeration). **70 passed** total with the camera plugged in ([twin](https://github.com/zacharyyamaoka/driver_realsense/blob/main/tests/test_twin.py) / [real-only](https://github.com/zacharyyamaoka/driver_realsense/blob/main/tests/test_real.py) / [ISP](https://github.com/zacharyyamaoka/driver_realsense/blob/main/tests/test_isp.py) / [records](https://github.com/zacharyyamaoka/driver_realsense/blob/main/tests/test_records.py)).
>
> Hardware truths measured live and encoded (details in the [README](https://github.com/zacharyyamaoka/driver_realsense/blob/main/README.md), option ranges in [DATASHEET.md](https://github.com/zacharyyamaoka/driver_realsense/blob/main/DATASHEET.md)): a hardware reset **reverts all options to defaults**, so `start()` always pushes the full config; writing `laser_power` **re-enables the emitter** (so `emitter_enabled` is written last); fw 5.15.1 attaches `actual_exposure` frame metadata **only in manual mode**; and manual exposure past the 33 ms budget keeps brightening while aligned framesets hold 30 fps (the depth stream paces delivery).

