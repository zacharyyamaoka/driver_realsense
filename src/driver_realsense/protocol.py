"""The RealSense node's wire format, defined once (realsense-net/1). Standard library only.

Every node, gateway and CLI imports this file. A dora event carries one JSON string (a pyarrow string array of length
1) for ``state``, ``health``, ``reply`` and ``command``; ``rgb`` and ``depth`` carry the image itself with dora-hub
metadata (see dora_node.py).

Commanding: LAST WRITER WINS, no lease (docs/drivers.md, "Lease or last writer wins?"). A camera option has no
physical consequence and the node is not the only way into the device's options, so a lease would bind only network
clients; instead every ``conf_set`` is logged with its sender and counted in ``state.conf_seq``, so a job that needs
unchanged settings checks that ``conf_seq`` did not move.
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

PROTOCOL = "realsense-net/1"
STATUS_MAX_AGE_S = 2.0
OPS = ("ping", "conf_get", "conf_set", "conf_options")


@dataclass(frozen=True)
class Command:
    op: str
    sender: str
    seq: int = 0
    option: str | None = None
    value: float | None = None
    sent_wall: float = field(default_factory=time.time)
    version: int = 1

    def __post_init__(self) -> None:
        if self.op not in OPS:
            raise ValueError(f"unknown op {self.op!r}; one of {OPS}")
        if not self.sender:
            raise ValueError("a command names its sender")
        if self.op in ("conf_get", "conf_set") and not self.option:
            raise ValueError(f"{self.op} names an option")
        if self.op == "conf_set" and self.value is None:
            raise ValueError("conf_set carries a value")

    def to_json(self) -> str:
        return json.dumps({k: v for k, v in asdict(self).items() if v is not None})

    @staticmethod
    def from_json(text: str) -> "Command":
        return Command(**json.loads(text))


@dataclass(frozen=True)
class Reply:
    seq: int
    sender: str
    op: str
    accepted: bool
    reason: str = ""
    option: str | None = None
    value: float | None = None
    data: dict | None = None
    version: int = 1

    def to_json(self) -> str:
        return json.dumps({k: v for k, v in asdict(self).items() if v is not None})


def socket_path(env: dict[str, str] | None = None) -> Path:
    env = os.environ if env is None else env
    return Path(env.get("REALSENSE_NET_SOCKET") or Path.home() / ".local/share/realsense-net/run/realsense.sock")
