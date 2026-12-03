#!/bin/bash
cd "$(dirname "$0")"
while pgrep -f "python -u adapt_[c]ompare" >/dev/null; do sleep 60; done
../../venv/bin/python -u adapt_compare.py full > outputs/full.log 2>&1
../../venv/bin/python -u adapt_compare.py summary > outputs/adapt_compare.txt 2>&1
