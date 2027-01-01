"""One tile of a hand-moved mosaic: refocus near the last position, set the exposure, shoot mirror up, copy. tile.py FOLDER NAME [half-range um] [shutter code]"""
import asyncio,json,pathlib,sys,time,urllib.request,urllib.error
sys.path.insert(0,'scripts')
import numpy as np, stack_run as sr, autofocus as af
from PIL import Image
from focus_metric import sharpness
from rail import PULSES_PER_UM as P,Rail,last_position
O=pathlib.Path(sys.argv[1]);name=sys.argv[2];half=float(sys.argv[3]) if len(sys.argv)>3 else 40;shut=int(sys.argv[4]) if len(sys.argv)>4 else 83
U='http://127.0.0.1:47655';c=sr.StackCamera(U);cam=af.Camera(U)
def again(f,tries=10):
    for t in range(tries):
        try: return f()
        except (TimeoutError,OSError,RuntimeError) as e: err=e;time.sleep(2)
    raise err
def setting(iso,shutter):
    def go():
        cam.set(iso=iso,shutter=shutter);time.sleep(.8);s=cam.settings()
        if (s['iso']['value'],s['shutter']['value'])!=(iso,shutter): raise RuntimeError('exposure not set')
    again(go)
def grab(n=2):
    def go(): cam.live(90);return cam.grab(n,1)
    return again(go)
def shoot():
    try: return json.load(urllib.request.urlopen(urllib.request.Request(U+'/shoot?live=1',method='POST'),timeout=40))
    except urllib.error.HTTPError as e: return json.load(e)
read_all=sr.read_log   # only the JPEGs over Wi-Fi; the RAWs come later from the card
sr.read_log=lambda o:[r|{'files':[f for f in r['files'] if f['name'].endswith('JPG')]} if r['event']=='picture' else r for r in read_all(o)]
async def main():
    await sr.ready(c);setting(99,93);at=last_position()/P+(float(sys.argv[5]) if len(sys.argv)>5 else 0)   # 5th: expected focus change
    async with Rail(600,lambda m:None,go_on=True) as r:
        await r.slow()
        try:
            for go in range(4):
                pts=[];xs=np.arange(at-half,at+half+1,4);await r.move_to(round((xs[0]-sr.TAKE_UP)*P),0)
                for um in xs:
                    await r.move_to(round(um*P),.1);a=await asyncio.to_thread(grab);h,w=a.shape
                    pts.append([sharpness(a[y:y+h//3,x:x+w//4]) for y in range(0,h-2,h//3) for x in range(0,w-3,w//4)])
                S=np.array(pts);N=S/S.max(0);use=(S.max(0)>3*np.median(S,0))|(S.max(0)>np.percentile(S.max(0),50))
                right=use&(np.arange(len(use))%4>0)   # the left quarter focuses further out; the neighbouring tile covers it
                if right.sum()>=3: use=right
                best=af.peak(list(zip(xs,N[:,use].mean(1))));peaks=np.array([af.peak(list(zip(xs,S[:,k]))) for k in range(S.shape[1])])
                print('focus %.1f um (last %.1f); peaks by area'%(best,at));print(peaks.reshape(-1,4).round())
                sr.record(O,event='focus',target=name,best=round(float(best),2),last=round(at,2),xs=[float(x) for x in xs],grid='3 rows x 4 columns',sharpness=S.round(4).tolist(),area_peaks=peaks.round(2).tolist())
                if xs[1]<best<xs[-2]: break
                up=bool(best>=xs[-2]);at=at+(1 if up else -1)*(2*half-8);print('focus is further',['down','up'][up],', searching there',flush=True)
            else: raise SystemExit('focus not found; no picture taken')
            col=np.median(peaks.reshape(-1,4),0);rest=col[1:][(np.abs(col[1:]-best)<8)&(col[1:]>xs[0]+2)&(col[1:]<xs[-1]-2)];two=len(rest)>=2 and np.ptp(rest)>=4
            at=[float(rest.min()),float(rest.max())] if two else [float(best)]   # tilted: one picture for each side
            print('focus by column',col.round(1),'->',len(at),'picture(s) at',np.round(at,1))
            await r.move_to(round((at[0]-sr.TAKE_UP)*P),0);await r.move_to(round(at[0]*P),.3)
            Image.fromarray((await asyncio.to_thread(grab)).astype('uint8')).save(O/f'{name}_live.jpg')
            setting(72,shut);names=[]
            for um in at:
                await r.move_to(round(um*P),.3);await asyncio.to_thread(grab);await asyncio.sleep(3)
                c.allow(1);x=await asyncio.to_thread(shoot);c.allow(0);print(x['ok'],x.get('message',''),flush=True)
                if not x['ok']: raise SystemExit('stopped, no second try')
                names+=[f['name'] for f in x['files'] if f['name'].endswith('.JPG')]
                sr.record(O,event='picture',um=round(um,1),target=name,mirror_up=True,shutter_code=shut,files=x['files'],seconds=x['seconds'])
            if len(names)>1: (O/f'{name}_pair.txt').write_text(' '.join(names))
        finally: again(lambda:cam.live(0))
    print('SHOT_DONE',flush=True)
    for _ in range(5):
        await sr.ready(c)
        if not await asyncio.to_thread(sr.copy_all,c,O,lambda m:None): print('copied');return
asyncio.run(main())
