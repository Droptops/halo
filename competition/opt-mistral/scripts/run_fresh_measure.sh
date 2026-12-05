#!/usr/bin/env bash
# Fresh-clone benchmark measure wrapper (outside the protected reference kit).
# Separates stdout and stderr strictly, enforces pipefail, preserves subprocess exit codes,
# and validates exactly one REFERENCE_RESULT JSON line on stdout.

set -euo pipefail

if [ "$#" -lt 4 ]; then
    echo "Usage: bash $0 <stdout_log> <stderr_log> <json_out> -- <command...>" >&2
    exit 2
fi

STDOUT_LOG="$1"
STDERR_LOG="$2"
JSON_OUT="$3"
shift 3
if [ "${1:-}" = "--" ]; then
    shift
fi
if [ "$#" -eq 0 ]; then
    echo "Error: missing command after --" >&2
    exit 2
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
mkdir -p "$(dirname "$STDOUT_LOG")" "$(dirname "$STDERR_LOG")" "$(dirname "$JSON_OUT")"

set +e
"$@" 1>"$STDOUT_LOG" 2>"$STDERR_LOG"
CMD_STATUS=$?
set -e

if [ "$CMD_STATUS" -ne 0 ]; then
    echo "Command exited with status $CMD_STATUS (stdout=$STDOUT_LOG, stderr=$STDERR_LOG)" >&2
    exit "$CMD_STATUS"
fi

python3 "$SCRIPT_DIR/fresh_measure_runner.py" parse --stdout "$STDOUT_LOG" --json-out "$JSON_OUT"
