#!/bin/sh
# Rebuild figures, quoted values and the PDF from the files in outputs/, web/data/ and paper/data/
cd "$(dirname "$0")/.." || exit 1
unset VIRTUAL_ENV
nice -n 12 uv run python paper/figures.py && nice -n 12 uv run python paper/collect_values.py && cd paper \
  && nice -n 12 latexmk -g -pdf -interaction=nonstopmode main.tex > /dev/null
grep -E "^!|undefined|Overfull|Output written" main.log
