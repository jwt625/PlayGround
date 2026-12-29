#!/bin/sh
# Page animation + print timelapse (5 s), 0.5 s right-to-left wipe. release_video.sh PAGE_FRAMES_DIR TIMELAPSE.mp4 OUT.mp4 PAGE_SECONDS FPS
# The frames dir is the 30 s, 60 fps capture; shorter versions drop frames (20 s at 30 fps keeps every third).
set -eu
F=$5; IN=$((1800 / $4))
W=0.5; CUT=$(($4 - 1)).5   # $4 = page seconds
ffmpeg -v error -n -framerate $IN -i "$1/%05d.jpg" -i "$2" -f lavfi -i "color=white:s=4x1080:r=$F:d=35" -filter_complex "
[0:v]fps=$F:round=up,scale=in_color_matrix=bt601:in_range=pc:out_range=tv:out_color_matrix=bt709,format=yuv420p,setsar=1,settb=1/$F[a];
[1:v]fps=$F,scale=1080:-2:in_color_matrix=bt601:out_color_matrix=bt709,pad=1080:1080:0:(oh-ih)/2:black,format=yuv420p,setsar=1,settb=1/$F[b];
[a][b]xfade=transition=wipeleft:duration=$W:offset=$CUT[x];
[x][2:v]overlay=x='W*(1-(t-$CUT)/$W)-2':y=0:eval=frame:enable='between(t,$CUT,$CUT+$W)':shortest=0:eof_action=pass,format=yuv420p[v]" \
 -map "[v]" -t $(($4 + 4)).5 -r $F -c:v libx264 -profile:v high -preset medium -crf 17 -color_range tv -colorspace bt709 -color_primaries bt709 -color_trc bt709 -movflags +faststart "$3"
