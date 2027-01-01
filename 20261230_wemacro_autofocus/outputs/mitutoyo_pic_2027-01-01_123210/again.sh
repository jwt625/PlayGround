# again.sh FOLDER NAME UM: after a link drop at the shot: wait for the camera, same exposure, one picture at the known focus, mosaic
D=$1; N=$2; UM=$3; OLD=$(ls $D/IMG_*.JPG | tail -1)
get() { curl -s -m 4 http://127.0.0.1:47655/settings | uv run --no-project python -c "import json,sys
try:
 s=json.load(sys.stdin);print(s['iso']['value'],s['shutter']['value'])
except Exception: pass"; }
for i in $(seq 40); do S=$(get); [ "$S" = "72 83" ] && break; [ -n "$S" ] && curl -s -m 8 -X POST "http://127.0.0.1:47655/set?iso=72&shutter=83" >/dev/null; sleep 1; done; echo "settings $S"; [ "$S" = "72 83" ] || exit 1
uv run --no-project --with bleak --with numpy --with pillow --with pyyaml --with ticlib --with pyusb python $D/shoot_mirror_up.py $D $N=$UM ${4:+${N}_left=$4} 2>&1 | tail -4
L=$(ls $D/IMG_*.JPG | tail -1); echo "new $L"; [ "$L" = "$OLD" ] && { echo "NO NEW PICTURE"; exit 1; }
uv run --no-project --with pillow python -c "
import sys;from PIL import Image
Image.open(sys.argv[1]).resize((1500,1000)).save(sys.argv[2])" $L $D/${N}_small.jpg &
uv run --no-project --with numpy --with opencv-python-headless python $D/mosaic.py $D &
wait
