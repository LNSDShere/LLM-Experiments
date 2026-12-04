#!/usr/bin/env bash
# Experiment 3 end-to-end: tests -> train -> dense control -> evaluate -> generate
set -e
cd "$(dirname "$0")"
python3 tests/test_core.py
python3 train.py
python3 dense_control.py
python3 evaluate.py
python3 generate.py
echo "run.sh complete."
