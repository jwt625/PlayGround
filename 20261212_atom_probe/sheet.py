from PIL import Image,ImageDraw
import sys
ts=sys.argv[1:]
out=Image.new('RGB',(1200,225*((len(ts)+2)//3)))
for i,t in enumerate(ts):
 im=Image.open('/tmp/a'+t+'.jpg').resize((400,225))
 ImageDraw.Draw(im).text((5,205),str(t))
 out.paste(im,(i%3*400,i//3*225))
out.save('/tmp/apts.png')
