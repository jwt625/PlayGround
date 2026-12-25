#!/bin/sh
# Contact sheet of still frames: film/sheet.sh out.jpg columns width files...
o=$1; c=$2; w=$3; shift 3
uv run --no-project --with pillow python - "$o" "$c" "$w" "$@" <<'P'
import sys
from PIL import Image
o, c, w, *f = sys.argv[1:]
c, w = int(c), int(w)
h = w * 5 // 4
r = -(-len(f) // c)
s = Image.new("RGB", (c * (w + 4), r * (h + 4)), (90, 90, 90))
for i, p in enumerate(f):
    s.paste(Image.open(p).resize((w, h)), (i % c * (w + 4), i // c * (h + 4)))
s.save(o, quality=88)
P
