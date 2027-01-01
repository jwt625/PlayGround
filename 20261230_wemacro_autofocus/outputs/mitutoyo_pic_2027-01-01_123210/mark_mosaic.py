"""mark_mosaic.py IN.jpg NAME PREVIEW: light watermark in the dark corner beside the chip, lower right; the input stays untouched."""
import sys,pathlib
from PIL import Image,ImageDraw,ImageFont
Image.MAX_IMAGE_PIXELS=None
sys.path.insert(0,'scripts')
import numpy as np, stack_watermark as s
f,n,prev=sys.argv[1:];out=pathlib.Path('outputs/watermarked')/f'{n}.jpg';assert not out.exists(),out
a=np.asarray(Image.open(f).convert('RGB'));H,W=a.shape[:2]
size=200;d=ImageDraw.Draw(Image.new('L',(8,8)))
while True:
    font=ImageFont.truetype(s.FONT,size,index=0);b=d.textbbox((0,0),s.TEXT,font=font)
    if b[2]-b[0]<=1060: break
    size-=2
m=Image.new('L',(W,H),0);ImageDraw.Draw(m).text((W-90-b[2],H-85-b[3]),s.TEXT,font=font,fill=255)
o=Image.fromarray(s.blend(a,np.asarray(m)/255.0,m.getbbox(),.8,.6));print('font',size,'box',m.getbbox(),'picture',W,H)
o.save(out,quality=93,subsampling=0,optimize=True);o.crop((W-2200,H-900,W,H)).save(prev)
