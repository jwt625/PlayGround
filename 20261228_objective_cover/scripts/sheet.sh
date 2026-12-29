#!/bin/zsh
# contact sheet: scripts/sheet.sh OUTDIR STATES [WxH] [az,el]
uv run python scripts/shot.py $2 $1 ${3:-1600x900} ${4:-0,0} | grep -v "calls"
ffmpeg -y -loglevel error -pattern_type glob -i "$1/*_*.png" -vf "scale=900:-1,tile=2x4:padding=6" $1/sheet%d.png
ls $1
