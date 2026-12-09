#!/bin/bash
# Run one sweep_correctness.py suite to completion through device hangs.
#
#   run_sweep.sh SUITE OUT.jsonl LABEL [extra sweep args...]
#
# Every pass runs with --resume. If OUT.jsonl gets no new line for STALL_SECONDS (default 900;
# first-use JIT compiles finish well inside that), the process is killed, the board is reset with
# RESET_CMD (default "tt-smi -r"; check `tt-smi --help` on the machine) and the sweep resumes. The
# case that was running is then recorded as status "hang" and skipped. Stops after MAX_RESETS
# (default 20) resets. Exits with the sweep's status: 0 all pass, 1 some fail/error/hang.
#
# Environment: PYTHON (default python), PYTHONPATH and TT_METAL_RUNTIME_ROOT for the build under
# test, STALL_SECONDS, RESET_CMD, MAX_RESETS.
set -u
SUITE=$1
OUT=$2
LABEL=$3
shift 3
HERE=$(cd "$(dirname "$0")" && pwd)
SWEEP=$HERE/../blackhole-2026-12-small-inputs/tools/sweep_correctness.py
PYTHON=${PYTHON:-python}
STALL_SECONDS=${STALL_SECONDS:-900}
RESET_CMD=${RESET_CMD:-tt-smi -r}
MAX_RESETS=${MAX_RESETS:-20}
POLL_SECONDS=${POLL_SECONDS:-30}
resets=0
touch "$OUT"
while true; do
  "$PYTHON" "$SWEEP" --suite "$SUITE" --out "$OUT" --label "$LABEL" --resume "$@" &
  pid=$!
  stalled=0
  while kill -0 "$pid" 2>/dev/null; do
    sleep "$POLL_SECONDS"
    age=$(($(date +%s) - $(stat -c %Y "$OUT")))
    if [ "$age" -gt "$STALL_SECONDS" ]; then
      echo "run_sweep: no progress for ${age}s, killing $pid and resetting the board" >&2
      kill -9 "$pid" 2>/dev/null
      stalled=1
      break
    fi
  done
  wait "$pid"
  status=$?
  if [ "$stalled" -eq 0 ] && [ ! -e "$OUT.current" ]; then
    exit "$status"
  fi
  # The process died mid-case (stall, crash or device error): reset and resume.
  resets=$((resets + 1))
  if [ "$resets" -gt "$MAX_RESETS" ]; then
    echo "run_sweep: giving up after $MAX_RESETS resets" >&2
    exit 2
  fi
  $RESET_CMD || echo "run_sweep: reset command failed: $RESET_CMD" >&2
  sleep 10
  touch "$OUT"
done
