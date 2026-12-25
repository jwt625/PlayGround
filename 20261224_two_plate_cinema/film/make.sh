#!/bin/sh
# Renders the film and its sound: sh film/make.sh   (DRAFT=1 for half size into outputs/film/draft.mp4)
# Needs PW (path of playwright index.js), CH (path of headless Chromium), ffmpeg, node, uv, and a server:
#   uv run python -m http.server 48633 -d web
set -e
cd "$(dirname "$0")/.."
mkdir -p outputs/film
o=outputs/film/glass_cinema.mp4; s=1; [ -n "$DRAFT" ] && o=outputs/film/draft.mp4 && s=0.5
uv run python film/sound.py outputs/film/sound_tmp.wav
node film/render.mjs outputs/film/picture_tmp.mp4 --scale $s
ffmpeg -v error -y -i outputs/film/picture_tmp.mp4 -i outputs/film/sound_tmp.wav -map 0:v -map 1:a -c:v copy -c:a aac -b:a 192k -ar 48000 -movflags +faststart "$o"
rm outputs/film/sound_tmp.wav outputs/film/picture_tmp.mp4
if [ -z "$DRAFT" ]; then
  node film/render.mjs poster --stills outputs/film 425
  ffmpeg -v error -y -i outputs/film/f0425.jpg outputs/film/glass_cinema_poster.png
  rm outputs/film/f0425.jpg
fi
ffprobe -v error -show_entries stream=codec_name,width,height,avg_frame_rate,pix_fmt,sample_rate -show_entries format=duration,size -of default=nw=1 "$o"
