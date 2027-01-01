# next.sh FOLDER NAME [half-range um]: refocus, shoot, copy, then exposure check and mosaic so far
D=$1; N=$2; H=${3:-30}
touch $D/stop_follow; for i in $(seq 20); do pgrep -f "follow.py $D" >/dev/null || break; sleep .5; done; rm -f $D/stop_follow; sleep 1
 OLD=$(ls $D/IMG_*.JPG | tail -1)
uv run --no-project --with bleak --with numpy --with pillow --with pyyaml --with ticlib --with pyusb python $D/tile.py $D $N $H 83 ${4:-0} 2>&1 | tail -12
L=$(ls $D/IMG_*.JPG | tail -1); echo "new $L"; [ "$L" = "$OLD" ] && { echo "NO NEW PICTURE"; exit 1; }
uv run --no-project --with pillow --with numpy python -c "
import sys,numpy as np
from PIL import Image
a=Image.open(sys.argv[1]);x=np.asarray(a);print('clipped per colour %',[round(100*float((x[...,c]>=254).mean()),3) for c in range(3)]);a.resize((1500,1000)).save(sys.argv[2])" $L $D/${N}_small.jpg &
V="uv run --no-project --with numpy --with opencv-python-headless python"
{ [ -f $D/${N}_pair.txt ] && $V $D/combine.py $D $(cat $D/${N}_pair.txt); $V $D/mosaic.py $D; } &
wait
