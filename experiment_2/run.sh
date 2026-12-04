#!/usr/bin/env bash
# One command: train (+probe continuation) -> evaluate -> generate -> unit tests.
set -e
cd "$(dirname "$0")"
python3 train.py
python3 evaluate.py
python3 generate.py --n 200
python3 tests/test_core.py
