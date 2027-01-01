"""follow.py FOLDER [seconds]: show where the camera looks now, as a dashed frame on mosaic_so_far.jpg, from live view (no pictures). Stops when FOLDER/stop_follow appears.
follow.py FOLDER --test LIVE.jpg : place one saved live frame, no camera."""
import sys,json,pathlib,time,urllib.request,cv2,numpy as np
D=pathlib.Path(sys.argv[1]);U='http://127.0.0.1:47655';stop=D/'stop_follow'
J=json.load(open(D/'mosaic.json'));v=J['view'];lo=np.array(J['origin']);base=cv2.imread(str(D/'mosaic_clean.png'));W,H=3984,2656
ap=lambda x,p:np.c_[x[0]*p[:,0]-x[1]*p[:,1]+x[2],x[1]*p[:,0]+x[0]*p[:,1]+x[3]]
box=np.array([[0,0],[W,0],[W,H],[0,H]],float)
K=[];E=[]
for f,x in zip(J['files'],J['placement']):
    im=cv2.imread(str(D/f),cv2.IMREAD_GRAYSCALE|cv2.IMREAD_IGNORE_ORIENTATION);g=cv2.createCLAHE(3,(8,8)).apply(cv2.resize(im,(960,640),interpolation=3))
    k,d=cv2.SIFT_create(2500).detectAndCompute(g,None);K.append(ap(x,np.float32([q.pt for q in k])*W/960));E.append(d)
K=np.vstack(K).astype('float32');E=np.vstack(E);index=cv2.FlannBasedMatcher(dict(algorithm=1,trees=4),dict(checks=48));index.add([E]);index.train()
tiles=[ap(x,box) for x in J['placement']]
def locate(im):
    g=cv2.createCLAHE(3,(8,8)).apply(im);k,d=cv2.SIFT_create(2500).detectAndCompute(g,None)
    if d is None or len(k)<10: return None
    # neighbouring tiles hold the same point twice, so compare with the best match that lies elsewhere
    m=[];P=[]
    for c in index.knnMatch(d,k=4):
        o=[q for q in c[1:] if np.hypot(*(K[q.trainIdx]-K[c[0].trainIdx]))>20]
        if not o or c[0].distance<.8*o[0].distance: m.append(k[c[0].queryIdx].pt);P.append(K[c[0].trainIdx])
    if len(m)<12: return None
    M,i=cv2.estimateAffinePartial2D(np.float32(m)*W/im.shape[1],np.float32(P),ransacReprojThreshold=12,maxIters=4000)
    if M is None or i.sum()<12 or abs(np.hypot(*M[:,0])-1)>.02 or abs(M[1,0])>.03: return None
    return np.array([M[0,0],M[1,0],M[0,2],M[1,2]]),int(i.sum())
def dashed(o,a,b,col,t=2,on=14,off=9):
    n=np.hypot(*(b-a));u=(b-a)/max(n,1)
    for q in np.arange(0,n,on+off): cv2.line(o,tuple((a+u*q).astype(int)),tuple((a+u*min(q+on,n)).astype(int)),col,t,cv2.LINE_AA)
def draw(x,note):
    c=(ap(x,box)-lo)*v if x is not None else None;h,w=base.shape[:2];p=[0,0,0,0]
    if c is not None: p=[int(max(0,-c[:,1].min()+6)),int(max(0,c[:,1].max()-h+6)),int(max(0,-c[:,0].min()+6)),int(max(0,c[:,0].max()-w+6))]
    o=cv2.copyMakeBorder(base,p[0],p[1]+46,p[2],p[3],0);s=np.array([p[2],p[0]])
    for n,t in enumerate(tiles):
        q=((t-lo)*v+s);cv2.polylines(o,[q.astype(int)],True,(0,200,255),1,cv2.LINE_AA);y=q.mean(0).astype(int)
        for col,th in(((0,0,0),8),((0,200,255),2)): cv2.putText(o,str(n+1),(y[0]-15,y[1]+15),0,1.3,col,th,cv2.LINE_AA)
    if c is not None:
        for a in range(4): dashed(o,c[a]+s,c[(a+1)%4]+s,(255,255,0))
    cv2.putText(o,note,(8,o.shape[0]-14),0,.8,(255,255,0),2,cv2.LINE_AA)
    t=D/'.mosaic_tmp.jpg';cv2.imwrite(str(t),o,[1,88]);t.replace(D/'mosaic_so_far.jpg')
def overlaps(x):
    d=[(n+1,x[2:]-np.array(y[2:])) for n,y in enumerate(J['placement'])];r=[(n,100*max(0,1-abs(e[0])/W)*max(0,1-abs(e[1])/H)) for n,e in d];return [(n,round(q)) for n,q in r if q>=1]
def step(im,stamp):
    r=locate(im)
    if r is None: draw(None,'view not found on the mosaic '+stamp);return 'view not found'
    t=', '.join('%d %% with tile %d'%(q,n) for n,q in overlaps(r[0]));draw(r[0],'now (dashed): overlap '+t+'   '+stamp);return f'overlap {t}; {r[1]} points agree; position {r[0][2]*.000537:.2f}, {r[0][3]*.000537:.2f} mm'
if sys.argv[2:3]==['--test']:
    t=time.time();print(step(cv2.imread(sys.argv[3],0),'test'),'%.2f s'%(time.time()-t));sys.exit()
end=time.time()+float(sys.argv[2] if len(sys.argv)>2 else 300);last=0
def call(p,m='GET'): return urllib.request.urlopen(urllib.request.Request(U+p,method=m),timeout=8).read()
try:
    while time.time()<end and not stop.exists():
        try:
            if time.time()-last>20: call('/live?seconds=40','POST');last=time.time();time.sleep(1)
            im=cv2.imdecode(np.frombuffer(call('/frame.jpg'),'uint8'),0);print(time.strftime('%H:%M:%S'),step(im,time.strftime('%H:%M:%S')),flush=True)
        except OSError as e: print('link:',e,flush=True);last=0;time.sleep(2)
        time.sleep(.7)
finally:
    try: call('/live?seconds=0','POST')
    except OSError: pass
