"""mosaic.py FOLDER: place all tiles (IMG_*.JPG in order) together and write mosaic_so_far.jpg with tile outlines; placement in mosaic.json.
Each tile is matched with every earlier one; all matches are solved together (shift, small rotation and scale per tile, tile 1 fixed)."""
import sys,json,pathlib,cv2,numpy as np
from concurrent.futures import ThreadPoolExecutor
D=pathlib.Path(sys.argv[1]);K=D/'skip.json';SKIP=json.load(open(K)) if K.exists() else [];F=sorted(f for f in D.glob('IMG_*.JPG') if f.name not in SKIP);C=D/'features';C.mkdir(exist_ok=True);s=.5;UM=.537
read=lambda f:cv2.imread(str(D/'combined'/f.name if (D/'combined'/f.name).exists() else f),cv2.IMREAD_COLOR|cv2.IMREAD_IGNORE_ORIENTATION)
def feat(f):
    p=C/(f.stem+'.npz')
    if not p.exists():
        g=cv2.createCLAHE(3,(8,8)).apply(cv2.resize(cv2.cvtColor(read(f),6),None,fx=s,fy=s,interpolation=3))
        k,d=cv2.SIFT_create(8000).detectAndCompute(g,None);np.savez(p,k=np.float32([x.pt for x in k])/s,d=d.astype('uint8'))
    z=np.load(p);return z['k'],z['d']
def guided(ka,da,kb,db):
    # few unique details (repeating modulators): find the shift most matches agree on, then match again only near that shift
    none=np.zeros((0,2),'float32'),np.zeros((0,2),'float32')
    m=[a for a,b in cv2.BFMatcher().knnMatch(db.astype('float32'),da.astype('float32'),k=2) if a.distance<.8*b.distance]
    if len(m)<15: return none
    d=np.array([ka[x.trainIdx]-kb[x.queryIdx] for x in m]);c=np.array([(np.hypot(*(d-v).T)<25).sum() for v in d]);v=np.median(d[np.hypot(*(d-d[c.argmax()]).T)<25],0)
    other=c[np.hypot(*(d-v).T)>60];
    if c.max()<12 or (len(other) and other.max()>.6*c.max()): return none
    from_b=kb+v;a=[];b=[];cell={}
    for n,q in enumerate(ka): cell.setdefault((int(q[0]//30),int(q[1]//30)),[]).append(n)
    for n,q in enumerate(from_b):
        x,y=int(q[0]//30),int(q[1]//30);near=[t for e in(-1,0,1) for f in(-1,0,1) for t in cell.get((x+e,y+f),[])]
        if len(near)<1: continue
        e=np.linalg.norm(da[near].astype('float32')-db[n].astype('float32'),axis=1);o=np.argsort(e)
        if e[o[0]]<250 and (len(near)==1 or e[o[0]]<.8*e[o[1]]): a.append(ka[near[o[0]]]);b.append(kb[n])
    if len(a)<30: return none
    a,b=np.float32(a),np.float32(b);M,k=cv2.estimateAffinePartial2D(b,a,ransacReprojThreshold=4,maxIters=5000)
    if M is None: return none
    k=k.ravel()>0;ok=k.sum()>=30 and abs(np.hypot(*M[:,0])-1)<.005 and abs(M[1,0])<.0175
    return (a[k],b[k]) if ok else none
def pair(i,j):
    p=C/f'{F[i].stem}_{F[j].stem}.npz'
    if not p.exists():
        (ka,da),(kb,db)=T[i],T[j];m=[a for a,b in cv2.BFMatcher().knnMatch(db.astype('float32'),da.astype('float32'),k=2) if a.distance<.75*b.distance]
        P=Q=np.zeros((0,2),'float32')
        if len(m)>=30:
            q=np.float32([kb[x.queryIdx] for x in m]);a=np.float32([ka[x.trainIdx] for x in m]);cv2.setRNGSeed(1)
            M,k=cv2.estimateAffinePartial2D(q,a,ransacReprojThreshold=4,maxIters=5000)
            if M is not None:
                k=k.ravel()>0;sc=np.hypot(*M[:,0]);ro=abs(np.degrees(np.arctan2(M[1,0],M[0,0])))
                if k.sum()>=30 and abs(sc-1)<.005 and ro<1: P,Q=a[k],q[k]
        if not len(P): P,Q=guided(ka,da,kb,db)
        np.savez(p,P=P,Q=Q)
    z=np.load(p);return i,j,z['P'],z['Q']
n=len(F)
with ThreadPoolExecutor(4) as ex:
    T=list(ex.map(feat,F));R=[r for r in ex.map(lambda t:pair(*t),[(i,j) for j in range(n) for i in range(j)]) if len(r[2])]
# repeating modulators can match one period off: join tiles by their strongest matches first, then drop every match that disagrees
off={(i,j):np.median(P-Q,0) for i,j,P,Q in R};place={0:np.zeros(2)};cnt={(i,j):len(P) for i,j,P,Q in R}
while True:
    g=[(c,i,j) for (i,j),c in cnt.items() if (i in place)!=(j in place)]
    if not g: break
    _,i,j=max(g)
    if i in place: place[j]=place[i]+off[i,j]
    else: place[i]=place[j]-off[i,j]
bad=[(i,j) for (i,j) in cnt if i in place and np.hypot(*(place[j]-place[i]-off[i,j]))>60]
for i,j in bad: print('REJECTED match %d-%d (%d points): off by %.0f px'%(i+1,j+1,cnt[i,j],np.hypot(*(place[j]-place[i]-off[i,j]))))
R=[r for r in R if (r[0],r[1]) not in bad]
X=np.zeros((n,4));X[:,0]=1;on={0}
while True:
    g=[(i,j) for i,j,_,_ in R if (i in on)!=(j in on)]
    if not g: break
    on|=set(g[0])
lost=[F[k].name for k in range(n) if k not in on]
rows=[];rhs=[]
def eq(k,p,sg,w):   # x = a*px - b*py + tx ; y = b*px + a*py + ty
    A=np.zeros((2*len(p),4*n));A[0::2,4*k]=p[:,0];A[0::2,4*k+1]=-p[:,1];A[0::2,4*k+2]=1;A[1::2,4*k]=p[:,1];A[1::2,4*k+1]=p[:,0];A[1::2,4*k+3]=1;return sg*w*A
for i,j,P,Q in R:
    if i not in on: continue
    k=np.linspace(0,len(P)-1,min(200,len(P))).astype(int);rows.append(eq(i,P[k],1,1)+eq(j,Q[k],-1,1));rhs.append(np.zeros(2*len(k)))
fix=np.zeros((4,4*n));fix[range(4),range(4)]=1e5;rows.append(fix);rhs.append(np.array([1e5,0,0,0]))
X=np.linalg.lstsq(np.vstack(rows),np.concatenate(rhs),rcond=None)[0].reshape(n,4)
ap=lambda x,p:np.c_[x[0]*p[:,0]-x[1]*p[:,1]+x[2],x[1]*p[:,0]+x[0]*p[:,1]+x[3]]
h,w=read(F[0]).shape[:2];box=np.array([[0,0],[w,0],[w,h],[0,h]],float)
for i,j,P,Q in R:
    if i in on:
        e=np.hypot(*(ap(X[i],P)-ap(X[j],Q)).T);d=X[j,2:]-X[i,2:]
        print('tiles %d-%d: %d matches, misfit median %.1f px, 95%% %.1f px, overlap %.0f %%'%(i+1,j+1,len(P),np.median(e),np.percentile(e,95),100*max(0,1-abs(d[0])/w)*max(0,1-abs(d[1])/h)))
ids=sorted(on);cs=np.vstack([ap(X[k],box) for k in ids]);lo=cs.min(0);size=cs.max(0)-lo
v=min(.3,3000/size.max())
json.dump(dict(files=[F[k].name for k in ids],placement=[X[k].tolist() for k in ids],origin=lo.tolist(),size=size.tolist(),view=v),open(D/'mosaic.json','w'))
S=(int(size[0]*v)+1,int(size[1]*v)+1);out=np.zeros((S[1],S[0],3),'uint8');best=np.zeros((S[1],S[0]),'float32')
hh,ww=int(h*v),int(w*v);xx,yy=np.meshgrid(np.arange(ww)/ww,np.arange(hh)/hh)
W=np.minimum(np.minimum(np.where(xx<.3,xx*.5,1-xx+.0),1-xx+.02)*1.5,np.minimum(yy,1-yy))+.001   # the left quarter is softer: give way to the neighbour
for k in ids:
    a,b,tx,ty=X[k];M=np.array([[a,-b,(tx-lo[0])*v],[b,a,(ty-lo[1])*v]]);t=cv2.warpAffine(cv2.resize(read(F[k]),(ww,hh),interpolation=3),M,S);q=cv2.warpAffine(W.astype('float32'),M,S)
    u=q>best;out[u]=t[u];best[u]=q[u]
cv2.imwrite(str(D/'mosaic_clean.png'),out)
for k in ids:
    c=((ap(X[k],box)-lo)*v).astype(int);cv2.polylines(out,[c],True,(0,200,255),1,cv2.LINE_AA);x,y=c.mean(0).astype(int)
    for col,th in(((0,0,0),8),((0,200,255),2)): cv2.putText(out,str(k+1),(x-15,y+15),0,1.3,col,th,cv2.LINE_AA)
cv2.imwrite(str(D/'mosaic_so_far.jpg'),out,[1,90])
print('covers %.2f x %.2f mm; %d tiles placed; NOT placed: %s'%(*(size*UM/1000),len(ids),lost or 'none'))
