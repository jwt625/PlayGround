"""Assemble both soundtrack sections at sample precision, then mux without transcoding."""
from pathlib import Path
import sys, subprocess, imageio_ffmpeg
ff=imageio_ffmpeg.get_ffmpeg_exe()
def run(*args):
    subprocess.run([ff,'-hide_banner','-v','error','-y',*args],check=True)
credit=('Opening music: "Clear Air" by Kevin MacLeod (incompetech.com), '
        'https://incompetech.com/music/royalty-free/index.html?isrc=USUAN1100626 '
        'under CC BY 4.0 https://creativecommons.org/licenses/by/4.0/ '
        '(excerpt, faded and level adjusted). Finale: 朋友的酒 (ＤJ小鱼儿版) — 李晓杰 & DJ小鱼儿, excerpt from user recording, 00:29.538.')
if '--mux' not in sys.argv:
    # 4,089,600 samples of guitar, then 32 beats at 130 BPM at 48 kHz.
    run('-i','music/clear-air.mp3','-i',str(Path.home()/'Desktop'/'朋友的酒 (ＤJ小鱼儿版).mp3'),'-filter_complex',
        '[0:a]aresample=48000,atrim=end_sample=4089600,asetpts=PTS-STARTPTS,'
        'volume=-3.5dB,afade=t=in:d=0.25,afade=t=out:st=84.92:d=0.095[g];'
        '[1:a]aresample=48000,atrim=start_sample=1417846:end_sample=2126769,'
        'asetpts=PTS-STARTPTS,volume=-4.1dB,afade=t=in:d=0.003,afade=t=out:st=14.49:d=0.275,'
        'apad=whole_len=710400[d];'
        '[g][d]concat=n=2:v=0:a=1[out]','-map','[out]','-c:a','aac','-b:a','256k',
        '-metadata','comment='+credit,'music/mix.m4a')
else:
    run('-i','music/picture.mp4','-i','music/mix.m4a','-map','0:v','-map','1:a',
        '-c','copy','-movflags','+faststart','-metadata','comment='+credit,
        '-metadata','title=Atom probe tomography | Full ensemble','atom-probe-remix.mp4')
    # Compact review file includes the two seconds before the drop.
    run('-ss','83.2','-i','atom-probe-remix.mp4','-threads','4','-vf','scale=1280:720',
        '-c:v','libx264','-preset','veryfast','-crf','17','-c:a','aac','-b:a','224k',
        '-movflags','+faststart','-metadata','comment='+credit,
        '-metadata','title=Atom probe tomography | Finale','finale.mp4')
