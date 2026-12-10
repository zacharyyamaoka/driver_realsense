"""realsense-net: the RealSense camera through its gateway. Socket only, no dora; hard deadlines.

    python3 -m driver_realsense.cli status [--json] [--max-age 2]
    python3 -m driver_realsense.cli send ping | conf_get --option color.gain | conf_set --option color.gain --value 40

``status --json`` is the format's health contract (docs/drivers.md, "Status"): ONE JSON object with
``age_s`` (since the gateway last heard the node, this host's clock). Exit codes: 0 ok / accepted,
2 refused, 3 no gateway or no reply, 5 status older than --max-age.
"""

from __future__ import annotations

import argparse
import json
import os
import select
import socket
import sys
import threading
import time

from .protocol import STATUS_MAX_AGE_S, Command, socket_path

EXIT_OK, EXIT_REFUSED, EXIT_NO_LINK, EXIT_STALE = 0, 2, 3, 5


def _lines(sock: socket.socket, seconds: float):
    buf, deadline = b"", time.monotonic() + seconds
    while time.monotonic() < deadline:
        ready, _, _ = select.select([sock], [], [], max(0.0, deadline - time.monotonic()))
        if not ready:
            break
        chunk = sock.recv(65536)
        if not chunk:
            break
        buf += chunk
        while b"\n" in buf:
            line, buf = buf.split(b"\n", 1)
            yield json.loads(line)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="realsense-net")
    parser.add_argument("--socket", default=None)
    parser.add_argument("--sender", default=os.environ.get("REALSENSE_SENDER") or os.environ.get("USER", "someone"))
    parser.add_argument("--timeout", type=float, default=3.0)
    sub = parser.add_subparsers(dest="command", required=True)
    status = sub.add_parser("status")
    status.add_argument("--json", action="store_true")
    status.add_argument("--max-age", type=float, default=STATUS_MAX_AGE_S)
    send = sub.add_parser("send")
    send.add_argument("op")
    send.add_argument("--option", default=None)
    send.add_argument("--value", type=float, default=None)
    arguments = parser.parse_args(argv)
    timer = threading.Timer(arguments.timeout * 2 + 5, lambda: os._exit(EXIT_NO_LINK))
    timer.daemon = True
    timer.start()  # WHY a watchdog: an agent's shell never hangs on this command
    try:
        return _run(arguments)
    finally:
        # WHY cancel: main() also runs in-process (tests, other tools); a watchdog left armed would
        # os._exit that whole process later (it killed this package's pytest run 11 s after a CLI test).
        timer.cancel()


def _run(arguments: argparse.Namespace) -> int:
    sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        sock.connect(str(arguments.socket or socket_path()))
    except OSError as exc:
        sock.close()
        print(json.dumps({"ok": False, "error": f"no gateway: {exc}"}))
        return EXIT_NO_LINK
    try:
        if arguments.command == "status":
            seen: dict = {}
            for message in _lines(sock, min(arguments.timeout, 1.0)):
                for kind in ("state", "health"):
                    if kind in message:
                        seen[kind] = (message[kind], message["rx_wall"])
                if len(seen) == 2:
                    break
            if len(seen) < 2:
                print(json.dumps({"ok": False, "error": "no status from the node yet", "age_s": None}))
                return EXIT_NO_LINK
            age = round(time.time() - min(rx for _, rx in seen.values()), 3)
            result = {"ok": age <= arguments.max_age, "age_s": age, "level": seen["health"][0].get("level"),
                      "state": seen["state"][0], "health": seen["health"][0]}
            print(json.dumps(result) if arguments.json else
                  f"level {result['level']}  age {age} s  {seen['health'][0].get('message')}")
            return EXIT_OK if result["ok"] else EXIT_STALE
        seq = int(time.time() * 1000) % 2_000_000_000
        command = Command(op=arguments.op, sender=arguments.sender, seq=seq, option=arguments.option,
                          value=arguments.value)
        sock.sendall(command.to_json().encode() + b"\n")
        for message in _lines(sock, arguments.timeout):
            reply = message.get("reply")
            if reply and reply.get("seq") in (seq, -1):
                print(json.dumps({"ok": reply["accepted"], **reply}))
                return EXIT_OK if reply["accepted"] else EXIT_REFUSED
        print(json.dumps({"ok": False, "error": "no reply"}))
        return EXIT_NO_LINK
    finally:
        sock.close()


if __name__ == "__main__":
    sys.exit(main())
