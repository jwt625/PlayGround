#!/bin/sh
# Every run behind DevLog-008, one job at a time with short pauses. The 400 px design takes about 4 minutes, the rest about 1 each.
cd "$(dirname "$0")/.." || exit 1
run() { echo "== $*"; date "+%H:%M:%S"; uv run python "$@"; sleep 8; }
feng() { n=$2; run scripts/compare_feng.py design "$@"; run scripts/compare_feng.py score "$n"; }
fan() { n=$4; run scripts/compare_fan.py design "$@"; run scripts/compare_fan.py score "$n"; }
feng 1500 as_paper
feng 1500 half_as_paper 1 - 200
feng 400 half_fine 2 half_as_paper 200
feng 1500 half_576 1 - 200 576
fan 256 30 600 half_30
fan 256 100 1000 half_100
fan 256 30 600 half_30_fine 2
fan 256 100 1000 half_100_fine 2
fan 256 30 600 half_30_fine_gap0.01 2 0.01
fan 256 30 600 half_30_fine_gap0.1 2 0.1
fan 256 30 600 half_30_fine_light 2 1 0.105
run scripts/compare_core.py letters 256 3 144 22 450 24 0.045 letters_144
run scripts/compare_core.py letters 256 3 144 22 700 24 0.045 letters_144_dense 5
run scripts/compare_core.py letters 256 3 144 22 450 24 0.032 letters_144_intensity 2 intensity
run scripts/compare_core.py numbers 256 2 30 100 300 15 0.055 numbers_30
run scripts/compare_core.py numbers 256 2 30 100 300 15 0.035 numbers_30_intensity 2 intensity
run scripts/compare_load.py
