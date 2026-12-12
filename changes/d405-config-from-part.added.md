The plug-in owner (`from_device`, what `lk start usb:8086:...` runs) builds its stream config from the camera's
robotparts part: `from_device(device, part=)`, else `load_part` by the model sysfs reports. The stream's frame rate is
capped at the part's `frame_rate_max`, a stream beyond its resolution refuses at build, and every `settings()` read
carries the part's frame rate, resolution, depth range and field of view as `part.*` in `header.meta`. Without
robotparts in the env it streams the stock 640 x 480 @ 30 profile and says `part.id = ""`.
