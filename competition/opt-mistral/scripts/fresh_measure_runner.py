"""Clean fresh-clone wrapper and strict stdout REFERENCE_RESULT parser (outside the protected benchmark kit).

Keeps stdout and stderr strictly separated so stderr tqdm progress bars (with ``\\r`` carriage returns) never corrupt
stdout ``REFERENCE_RESULT <json>`` lines, preserves exact subprocess exit codes, and requires exactly one valid JSON
result object per invocation.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

RESULT_PREFIX = "REFERENCE_RESULT "


class MeasureParseError(ValueError):
    """Raised when stdout does not contain exactly one valid ``REFERENCE_RESULT <json>`` line."""


class MeasureInvocationError(RuntimeError):
    """Raised when a measured command exits with a non-zero status code."""

    def __init__(self, returncode: int, message: str) -> None:
        super().__init__(message)
        self.returncode = returncode


def parse_reference_result_stdout(stdout_text: str) -> dict[str, Any]:
    """Parse the exact ``REFERENCE_RESULT <json>`` line from stdout.

    Splits strictly on ``\\n`` (stripping only a trailing ``\\r`` from CRLF line endings) so carriage-return progress
    output cannot be mistaken for a clean line boundary. Requires exactly one matching line whose payload parses as a
    JSON object (``dict``).
    """
    matches: list[str] = []
    for raw_line in stdout_text.split("\n"):
        line = raw_line[:-1] if raw_line.endswith("\r") else raw_line
        if line.startswith(RESULT_PREFIX):
            matches.append(line[len(RESULT_PREFIX) :])
    if len(matches) != 1:
        raise MeasureParseError(
            f"Expected exactly 1 stdout line starting with {RESULT_PREFIX!r}, found {len(matches)}."
        )
    try:
        parsed = json.loads(matches[0])
    except json.JSONDecodeError as exc:
        raise MeasureParseError(f"Invalid JSON on {RESULT_PREFIX!r} line: {exc}") from exc
    if not isinstance(parsed, dict):
        raise MeasureParseError(f"Expected JSON object on {RESULT_PREFIX!r} line, got {type(parsed).__name__}.")
    return parsed


def run_measure_invocation(
    cmd: Sequence[str],
    *,
    cwd: Path | str | None = None,
    stdout_path: Path | str,
    stderr_path: Path | str,
    env: Mapping[str, str] | None = None,
) -> tuple[int, dict[str, Any], float]:
    """Run ``cmd`` with strictly separate stdout/stderr log files and parse its single ``REFERENCE_RESULT`` JSON."""
    out_p = Path(stdout_path)
    err_p = Path(stderr_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    err_p.parent.mkdir(parents=True, exist_ok=True)

    t0 = time.monotonic()
    with out_p.open("wb") as out_fh, err_p.open("wb") as err_fh:
        proc = subprocess.run(
            list(cmd),
            cwd=str(cwd) if cwd is not None else None,
            env=dict(env) if env is not None else None,
            stdout=out_fh,
            stderr=err_fh,
            check=False,
        )
    wall_s = time.monotonic() - t0
    if proc.returncode != 0:
        raise MeasureInvocationError(
            proc.returncode,
            f"Command exited with status {proc.returncode} (stdout={out_p}, stderr={err_p}).",
        )

    stdout_text = out_p.read_bytes().decode("utf-8")
    result = parse_reference_result_stdout(stdout_text)
    return proc.returncode, result, wall_s


def verify_measure_parity(head_result: Mapping[str, Any], base_result: Mapping[str, Any]) -> None:
    """Assert matching ``batch_digests_sha256`` (and ``content_sha256`` when present) between head and base measures."""
    head_bd = head_result.get("batch_digests_sha256")
    base_bd = base_result.get("batch_digests_sha256")
    if not head_bd or head_bd != base_bd:
        raise ValueError(f"batch_digests_sha256 mismatch: head={head_bd!r} vs base={base_bd!r}")
    if (
        ("content_sha256" in head_result or "content_sha256" in base_result)
        and head_result.get("content_sha256") != base_result.get("content_sha256")
    ):
        raise ValueError(
            f"content_sha256 mismatch: head={head_result.get('content_sha256')!r} "
            f"vs base={base_result.get('content_sha256')!r}"
        )


def _main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="subcmd", required=True)

    run_p = sub.add_parser("run", help="Run a compare.py measure command with separate stdout/stderr logs.")
    run_p.add_argument("--cwd", type=Path, default=None)
    run_p.add_argument("--stdout", type=Path, required=True)
    run_p.add_argument("--stderr", type=Path, required=True)
    run_p.add_argument("--json-out", type=Path, required=True)
    run_p.add_argument("cmd", nargs=argparse.REMAINDER)

    parse_p = sub.add_parser("parse", help="Parse an existing stdout log file and write validated JSON.")
    parse_p.add_argument("--stdout", type=Path, required=True)
    parse_p.add_argument("--json-out", type=Path, default=None)

    parity_p = sub.add_parser("parity", help="Compare two parsed measure JSON files for digest parity.")
    parity_p.add_argument("head_json", type=Path)
    parity_p.add_argument("base_json", type=Path)

    args = parser.parse_args(argv)
    if args.subcmd == "run":
        cmd = list(args.cmd)
        if cmd and cmd[0] == "--":
            cmd = cmd[1:]
        if not cmd:
            parser.error("No command specified after --")
        try:
            rc, parsed, wall_s = run_measure_invocation(
                cmd, cwd=args.cwd, stdout_path=args.stdout, stderr_path=args.stderr, env=os.environ
            )
        except MeasureInvocationError as exc:
            sys.stderr.write(f"{exc}\n")
            return exc.returncode if exc.returncode != 0 else 1
        except MeasureParseError as exc:
            sys.stderr.write(f"{exc}\n")
            return 2
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(parsed, indent=2) + "\n", encoding="utf-8")
        sys.stdout.write(f"MEASURE_EXIT={rc} WALL_S={wall_s:.3f} JSON={args.json_out}\n")
        return 0

    if args.subcmd == "parse":
        try:
            parsed = parse_reference_result_stdout(args.stdout.read_bytes().decode("utf-8"))
        except MeasureParseError as exc:
            sys.stderr.write(f"{exc}\n")
            return 2
        payload = json.dumps(parsed, indent=2) + "\n"
        if args.json_out is not None:
            args.json_out.parent.mkdir(parents=True, exist_ok=True)
            args.json_out.write_text(payload, encoding="utf-8")
        else:
            sys.stdout.write(payload)
        return 0

    head_data = json.loads(args.head_json.read_text(encoding="utf-8"))
    base_data = json.loads(args.base_json.read_text(encoding="utf-8"))
    verify_measure_parity(head_data, base_data)
    sys.stdout.write(f"PARITY_PASS batch_digests_sha256={head_data['batch_digests_sha256']}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
