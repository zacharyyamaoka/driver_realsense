"""The owner-free utilities RobotDx offers on a RealSense, run with no owner process attached.

    python -I -m driver_realsense.ownerless --device usb:8086:0b5b:219323070276 --utility reboot [--dry-run]

``robot-driver.toml`` declares each one as a ``[[driver.utility]]`` with ``needs_owner = false``, ``exclusive = true``
and ``module = "driver_realsense.ownerless"`` (RobotDx build contract v1, section 1; robot_drivers PEP 0007). RobotDx
runs this module in the driver's own env and reads ONE JSON line, a ``UtilityResult``:

    {"name": "reboot", "ok": true, "message": "...", "dry_run": false, "values": {...}}

Exit codes: 0 ok, 2 refused (nothing was touched), 1 error.

Each utility is the diagnostics plugin's action of the same name (``diagnostics.act``): the same gates (the camera
must be free of every other process, the rack bus lock free), the same SDK calls, and ``--dry-run`` runs nothing.
``--device`` is any name ``diagnostics.select_cameras`` knows; RobotDx passes the USB hardware id.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from typing import Any, TextIO

from . import diagnostics

# WHY these three: they need the camera with no owner streaming from it (exclusive), and the contract's standard
# utilities (check_comms, reset, identify) come from camera/rgbd itself; open_console is interactive and cannot print
# one JSON line.
UTILITIES = ("update_firmware", "calibrate", "reboot")
OK, REFUSED, ERROR = 0, 2, 1


def _result(name: str, ok: bool, message: str, dry_run: bool, values: dict[str, Any]) -> dict[str, Any]:
    return {"name": name, "ok": ok, "message": message, "dry_run": dry_run, "values": values}


def run(
    device: str, utility: str, *, node: str | None = None, dry_run: bool = False,
    env: diagnostics.Environment | None = None,
) -> tuple[int, dict[str, Any]]:
    """``(exit code, UtilityResult)`` for one utility on one camera."""

    if utility not in UTILITIES:
        message = f"{utility!r} is not an owner-free RealSense utility (these are: {', '.join(UTILITIES)})"
        return REFUSED, _result(utility, False, message, dry_run, {"code": "UnknownUtility"})
    if node:
        message = f"a RealSense has no child nodes; --node {node!r} names nothing"
        return REFUSED, _result(utility, False, message, dry_run, {"code": "NoSuchNode"})
    # WHY CONFIRMED_BY_CALLER: RobotDx's dry-run -> token -> run flow is the confirmation (diagnostics has the WHY).
    code, records = diagnostics.act(device, utility, diagnostics.CONFIRMED_BY_CALLER, dry_run=dry_run, env=env)
    record = records[-1]
    if record.get("record") == "action-result":  # the dry run: what would run, and each precondition
        keep = ("danger", "hardware_id", "command_kind", "command", "preconditions")
        values = {key: record[key] for key in keep if key in record}
        return OK, _result(utility, True, record.get("message", ""), True, values)
    args = {key: value for key, value in (record.get("args") or {}).items() if key != "action"}
    if code == 0:
        return OK, _result(utility, True, record.get("message", ""), dry_run, args)
    if code == 3:  # diagnostics' refusal: nothing was touched
        values = {"code": args.pop("reason", "Refused"), **args}
        return REFUSED, _result(utility, False, record.get("message", ""), dry_run, values)
    return ERROR, _result(utility, False, record.get("message", ""), dry_run, {"code": record.get("code", ""), **args})


def main(
    argv: Sequence[str] | None = None, *, env: diagnostics.Environment | None = None, stream: TextIO | None = None,
) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m driver_realsense.ownerless",
        description="Run one owner-free RealSense utility; prints one UtilityResult JSON line.",
    )
    parser.add_argument("--device", required=True, help="the camera: USB hardware id, port, or either serial")
    parser.add_argument("--utility", required=True, help=", ".join(UTILITIES))
    parser.add_argument("--node", help="a child node path (a RealSense has none)")
    parser.add_argument("--dry-run", action="store_true", help="run nothing: say what would run")
    arguments = parser.parse_args(argv)
    try:
        code, result = run(arguments.device, arguments.utility, node=arguments.node, dry_run=arguments.dry_run,
                           env=env)
    except Exception as error:  # noqa: BLE001 - WHY: RobotDx reads one JSON line, never a trace
        code = ERROR
        result = _result(arguments.utility, False, f"{type(error).__name__}: {error}", arguments.dry_run,
                         {"code": "Error"})
    out = stream if stream is not None else sys.stdout
    out.write(json.dumps(result, ensure_ascii=False, default=str) + "\n")
    out.flush()
    return code


if __name__ == "__main__":
    sys.exit(main())
