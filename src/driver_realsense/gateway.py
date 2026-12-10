"""realsense_gateway: a NORMAL dora node that serves a unix socket to CLIs (docs/drivers.md, "Gateway").

WHY: dora 0.5.0 never answers a dynamic node that joins a multi-machine dataflow after it started, so a CLI
must not be a dora node. Wire, newline JSON: a client sends Command JSON; the gateway sends
``{"state"|"health"|"reply": {...}, "rx_wall": t}``, the cached latest state and health at once on connect.
A pure relay: it validates commands and invents none. Dora inputs: state, health, reply. Output: command.
"""

from __future__ import annotations

import json
import os
import queue
import socket
import stat
import threading
import time
from pathlib import Path
from typing import Any

from .protocol import Command, Reply, socket_path


class Gateway:
    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.commands: queue.Queue[str] = queue.Queue()
        self.clients: list[socket.socket] = []
        self.lock = threading.Lock()
        self.latest: dict[str, str] = {}
        self.server: socket.socket | None = None
        self.stop = threading.Event()

    def listen(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if self.path.exists() and stat.S_ISSOCK(self.path.lstat().st_mode):
            self.path.unlink()  # stale (one gateway per socket path: the dataflow gives each its own)
        server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        old = os.umask(0o177)
        try:
            server.bind(str(self.path))
        finally:
            os.umask(old)
        server.listen(16)
        server.settimeout(0.2)
        self.server = server
        threading.Thread(target=self._accept, daemon=True).start()

    def _accept(self) -> None:
        while not self.stop.is_set():
            try:
                client, _ = self.server.accept()
            except socket.timeout:
                continue
            except OSError:
                return
            client.settimeout(0.5)
            for line in list(self.latest.values()):
                self._send(client, line)
            with self.lock:
                self.clients.append(client)
            threading.Thread(target=self._read, args=(client,), daemon=True).start()

    def _send(self, client: socket.socket, line: str) -> bool:
        try:
            client.sendall(line.encode() + b"\n")
            return True
        except OSError:
            return False

    def _read(self, client: socket.socket) -> None:
        buf = b""
        while not self.stop.is_set():
            try:
                chunk = client.recv(4096)
            except socket.timeout:
                continue
            except OSError:
                break
            if not chunk:
                break
            buf += chunk
            while b"\n" in buf:
                line, buf = buf.split(b"\n", 1)
                try:
                    self.commands.put(Command.from_json(line.decode()).to_json())
                except Exception as exc:  # noqa: BLE001
                    refusal = Reply(-1, "?", "?", False, f"gateway: bad command: {exc}").to_json()
                    self._send(client, json.dumps({"reply": json.loads(refusal), "rx_wall": time.time()}))
        with self.lock:
            if client in self.clients:
                self.clients.remove(client)
        client.close()

    def relay(self, kind: str, text: str) -> None:
        line = json.dumps({kind: json.loads(text), "rx_wall": time.time()})
        if kind in ("state", "health"):
            self.latest[kind] = line
        with self.lock:
            clients = list(self.clients)
        for client in clients:
            if not self._send(client, line):
                with self.lock:
                    if client in self.clients:
                        self.clients.remove(client)

    def pending(self) -> list[str]:
        out = []
        while True:
            try:
                out.append(self.commands.get_nowait())
            except queue.Empty:
                return out

    def close(self) -> None:
        self.stop.set()
        if self.server is not None:
            self.server.close()
        try:
            self.path.unlink()
        except OSError:
            pass


def main() -> int:
    import pyarrow as pa
    from dora import Node

    gateway = Gateway(socket_path())
    gateway.listen()
    node = Node()
    try:
        while True:
            for text in gateway.pending():
                node.send_output("command", pa.array([text]))
            event = node.next(timeout=0.02)
            if event is None:
                continue
            if event.get("type") == "INPUT":
                gateway.relay(event["id"], str(event["value"][0].as_py()))
            elif event.get("type") == "STOP":
                break
            # ERROR "timed out" is dora 0.5.0's next(timeout) expiring: keep going
    finally:
        gateway.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
