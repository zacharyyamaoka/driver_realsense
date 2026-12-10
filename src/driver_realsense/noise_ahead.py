"""The next frame's sensor noise, drawn on a worker thread while this frame is developed.

WHY (2026-12-10, the twin ran 6.7 fps at 30 configured): the ISP's read, shot and stereo noise is ~1.2 M normals and
0.3 M uniforms per 640x480 frame, the largest single cost of a twin frame (about 13 ms CPU at load ~180), and it must
stay byte-identical, so it cannot get cheaper. It does not depend on the image, only on the frame's size, so it can be
drawn ahead, the way a camera pipelines its stages: the capture thread develops frame k while the worker draws frame
k + 1's noise. numpy's ``Generator`` releases the GIL while it fills an array, so the two really run side by side.

The stream is the one the ISP draws in place, in its order (colour normals, depth normals, dropout uniforms), so a
seeded twin gives the same bytes; :meth:`NoiseAhead.stop` rewinds the generator over a draw no frame used, so after a
stop it stands exactly where drawing in place leaves it (tests/test_isp_parity.py).
"""

from __future__ import annotations

import threading
from dataclasses import dataclass

import numpy as np

NORMALS_PER_PIXEL = 4  # 3 colour channels of read/shot noise + 1 stereo depth error
UNIFORMS_PER_PIXEL = 1  # depth dropout


class DrawnNoise:
    """One frame's noise, already drawn, served to the ISP through the slice of the ``Generator`` API it calls.

    The ISP takes it as its ``rng=``: ``standard_normal`` / ``normal`` hand out the drawn normals in order, ``random``
    the drawn uniforms. Asking for more than was drawn is a bug in the stream order, so it raises.
    """

    def __init__(self, normals: np.ndarray, uniforms: np.ndarray):
        self._normals, self._uniforms = normals, uniforms
        self._next_normal = self._next_uniform = 0

    @property
    def used_up(self) -> bool:
        return self._next_normal == self._normals.size and self._next_uniform == self._uniforms.size

    def _take_normals(self, count: int) -> np.ndarray:
        start, self._next_normal = self._next_normal, self._next_normal + count
        if self._next_normal > self._normals.size:
            raise RuntimeError(f"the ISP asked for {self._next_normal} normals; this frame drew {self._normals.size}")
        return self._normals[start:self._next_normal]

    def standard_normal(self, size=None, dtype=np.float64, out=None):
        if dtype is not np.float64 and np.dtype(dtype) != np.float64:
            raise TypeError("only float64 normals are drawn ahead (float32 normals are another stream)")
        if out is not None:
            np.copyto(out, self._take_normals(out.size).reshape(out.shape))
            return out
        shape = () if size is None else size
        return self._take_normals(int(np.prod(shape))).reshape(shape)

    def normal(self, loc=0.0, scale=1.0, size=None):
        return loc + scale * self.standard_normal(size=size)  # what Generator.normal computes from the same draws

    def random(self, size=None):
        shape = () if size is None else size
        count = int(np.prod(shape))
        start, self._next_uniform = self._next_uniform, self._next_uniform + count
        if self._next_uniform > self._uniforms.size:
            raise RuntimeError(f"the ISP asked for {self._next_uniform} uniforms; this frame drew {self._uniforms.size}")
        return self._uniforms[start:self._next_uniform].reshape(shape)


def draw_frame_noise(generator: np.random.Generator, height: int, width: int) -> DrawnNoise:
    """Draw one ``height`` x ``width`` frame's noise from ``generator``, in the ISP's order."""

    pixels = height * width
    normals = generator.standard_normal(size=pixels * NORMALS_PER_PIXEL)  # = the colour draw then the depth draw
    uniforms = generator.random(size=pixels * UNIFORMS_PER_PIXEL)
    return DrawnNoise(normals, uniforms)


class _Draw(threading.Thread):
    """One frame's draw on its own short-lived thread.

    WHY a thread per frame, not a pool: a pool's idle worker outlives the frame (and a twin never stopped keeps it
    until garbage collection), and robot_models' conformance counts threads around a part's life ("the outside is
    pure and synchronous"); this one ends when its ~10 ms draw does. Starting it costs well under a millisecond.
    """

    def __init__(self, generator: np.random.Generator, height: int, width: int):
        super().__init__(name="twin-noise", daemon=True)
        self._arguments = (generator, height, width)
        self._noise: DrawnNoise | None = None
        self._error: BaseException | None = None

    def run(self) -> None:
        try:
            self._noise = draw_frame_noise(*self._arguments)
        except BaseException as error:  # handed to the frame that waits for it
            self._error = error

    def result(self) -> DrawnNoise:
        self.join()
        if self._error is not None:
            raise self._error
        return self._noise


@dataclass
class _Pending:
    size: tuple[int, int]
    state_before: dict
    noise: _Draw


class NoiseAhead:
    """Owns the twin's noise generator: :meth:`frame_noise` returns this frame's noise and starts drawing the next."""

    def __init__(self, generator: np.random.Generator):
        self.generator = generator
        self._pending: _Pending | None = None

    def frame_noise(self, height: int, width: int) -> DrawnNoise:
        noise = self._collect((height, width))
        if noise is None:
            noise = draw_frame_noise(self.generator, height, width)
        draw = _Draw(self.generator, height, width)
        self._pending = _Pending((height, width), self.generator.bit_generator.state, draw)
        draw.start()
        return noise

    def stop(self) -> None:
        """Wait for a draw in flight and rewind the generator over it: no thread outlives the stream."""

        self._collect(None)

    def _collect(self, size: tuple[int, int] | None) -> DrawnNoise | None:
        pending, self._pending = self._pending, None
        if pending is None:
            return None
        noise = pending.noise.result()
        if pending.size == size:
            return noise
        self.generator.bit_generator.state = pending.state_before  # no frame used it: the stream goes back
        return None
