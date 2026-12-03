#!/bin/bash
# CP-0003 session: run remaining pending 8.10 runs sequentially (one heavy job), THREADS=2
cd "$(dirname "$0")"
export THREADS=2 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
for r in qwen3shot qlora_all; do
  echo "start $r $(date)" >> logs/cp3_runner.log
  nice -n 10 ../../venv/bin/python -u adapt_compare.py $r > logs/$r.log 2>&1
  echo "end $r rc=$? $(date)" >> logs/cp3_runner.log
done
