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
        taken = self._normals[start:self._next_normal]
        taken.flags.writeable = False  # WHY: the buffer is drawn into again two frames on; nobody writes it meanwhile
        return taken

    def take_normals(self, count: int) -> np.ndarray:
        """The next ``count`` drawn normals (float64), read-only, without a copy: valid until this frame ends.

        WHY (2026-12-10): the ISP multiplies them straight into its float32 block (a float32 cast inside the ufunc,
        the same value as ``.astype(np.float32)``), instead of copying them into a buffer and casting a second copy."""
        return self._take_normals(count)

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
        taken = self._uniforms[start:self._next_uniform]
        taken.flags.writeable = False
        return taken.reshape(shape)


def frame_buffers(height: int, width: int) -> tuple[np.ndarray, np.ndarray]:
    """Empty float64 arrays for one ``height`` x ``width`` frame's normals and uniforms."""

    pixels = height * width
    return np.empty(pixels * NORMALS_PER_PIXEL), np.empty(pixels * UNIFORMS_PER_PIXEL)


def draw_frame_noise(generator: np.random.Generator, height: int, width: int,
                     into: tuple[np.ndarray, np.ndarray] | None = None) -> DrawnNoise:
    """Draw one ``height`` x ``width`` frame's noise from ``generator``, in the ISP's order, into ``into`` (fresh
    arrays when ``None``).

    WHY ``into`` (2026-12-10): filling the same two arrays frame after frame (``out=``, the same draws as allocating)
    skips ~12 MB of fresh pages a 640x480 frame, ~0.5 ms of the worker's ~9 ms."""

    normals, uniforms = frame_buffers(height, width) if into is None else into
    generator.standard_normal(out=normals)  # = the colour draw then the depth draw
    generator.random(out=uniforms)
    return DrawnNoise(normals, uniforms)


class _Draw(threading.Thread):
    """One frame's draw on its own short-lived thread.

    WHY a thread per frame, not a pool: a pool's idle worker outlives the frame (and a twin never stopped keeps it
    until garbage collection), and robot_models' conformance counts threads around a part's life ("the outside is
    pure and synchronous"); this one ends when its ~10 ms draw does. Starting it costs well under a millisecond.
    """

    def __init__(self, generator: np.random.Generator, height: int, width: int,
                 into: tuple[np.ndarray, np.ndarray] | None = None):
        super().__init__(name="twin-noise", daemon=True)
        self._arguments = (generator, height, width, into)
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
    """Owns the twin's noise generator: :meth:`frame_noise` returns this frame's noise and starts drawing the next.

    Two buffer sets per frame size take turns: this frame's noise is read from one while the next frame's is drawn
    into the other, which held the previous frame's (done: the caller asks for a frame's noise once that frame's
    predecessor is developed). :meth:`stop` lets both go."""

    def __init__(self, generator: np.random.Generator):
        self.generator = generator
        self._pending: _Pending | None = None
        self._buffers: tuple[tuple[int, int], list[tuple[np.ndarray, np.ndarray]]] | None = None

    def frame_noise(self, height: int, width: int) -> DrawnNoise:
        size = (height, width)
        if self._buffers is None or self._buffers[0] != size:
            self._buffers = (size, [frame_buffers(height, width), frame_buffers(height, width)])
        pair = self._buffers[1]
        noise = self._collect(size)
        if noise is None:
            noise = draw_frame_noise(self.generator, height, width, into=pair[0])
        # the set this frame's noise is NOT in: it held the previous frame's noise, which nothing reads any more
        free = pair[1] if noise._normals is pair[0][0] else pair[0]
        draw = _Draw(self.generator, height, width, into=free)
        self._pending = _Pending(size, self.generator.bit_generator.state, draw)
        draw.start()
        return noise

    def stop(self) -> None:
        """Wait for a draw in flight and rewind the generator over it: no thread outlives the stream."""

        self._collect(None)
        self._buffers = None

    def _collect(self, size: tuple[int, int] | None) -> DrawnNoise | None:
        pending, self._pending = self._pending, None
        if pending is None:
            return None
        noise = pending.noise.result()
        if pending.size == size:
            return noise
        self.generator.bit_generator.state = pending.state_before  # no frame used it: the stream goes back
        return None
