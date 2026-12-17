#!/usr/bin/env bash
set -eu
g="$(cd "$(dirname "$0")" && pwd)"
fsm="$(cd "$1" && pwd)"
bench="$(cd "$2" && pwd)"
mkdir -p "$3"
out="$(cd "$3" && pwd)"
export PYTHONPATH="$bench:$fsm:${PYTHONPATH:-}" OPENBLAS_NUM_THREADS=1
cd "$fsm"
python3 "$g/fsm_suite.py" native >"$out/native.jsonl"
python3 "$g/fsm_suite.py" clips >"$out/clips.jsonl"
cd "$fsm/policies"
python3 "$g/mj_rollout.py" >"$out/final.jsonl"
python3 "$g/mj_report.py" "$out" >"$out/summary.md"
cat "$out/summary.md"
