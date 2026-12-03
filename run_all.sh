#!/usr/bin/env bash
# Run every script in code/chNN (or one chapter: ./run_all.sh ch01) and capture outputs.
# Optional second argument runs only matching scripts in that chapter: ./run_all.sh ch04 feed_forward
set -uo pipefail
cd "$(dirname "$0")"
for d in ${1:-ch[0-9][0-9]}; do
  mkdir -p "$d/outputs"
  for s in "$d"/${2:-*}.py; do
    [ -e "$s" ] || continue
    n=$(basename "$s" .py)
    echo ">> $s"
    HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-0} timeout 1200 python3 "$s" > "$d/outputs/$n.txt" 2> "$d/outputs/$n.err" && echo "   ok" || echo "   FAILED (see $d/outputs/$n.err)"
  done
done
