"""final.py FOLDER OUT.jpg: full-size mosaic without outlines. Blended over a narrow band at the seams."""
import sys,json,pathlib,cv2,numpy as np
D=pathlib.Path(sys.argv[1]);J=json.load(open(D/'mosaic.json'));lo=np.array(J['origin']);S=tuple(int(np.ceil(v)) for v in J['size'])
def read(n):
    p=D/'combined'/n;return cv2.imread(str(p if p.exists() else D/n),cv2.IMREAD_COLOR|cv2.IMREAD_IGNORE_ORIENTATION)
n=len(J['files']);T=[read(f) for f in J['files']];h,w=T[0].shape[:2]
Ms=[np.array([[a,-b,tx-lo[0]],[b,a,ty-lo[1]]]) for a,b,tx,ty in J['placement']]
k=8;sm=(S[0]//k+1,S[1]//k+1)   # same exposure for all tiles: no brightness correction (matching it tinted the gold wires)
# ownership at 1/8 size: prefer the middle of a tile, and not its left quarter, which is softer
xx,yy=np.meshgrid(np.arange(w//k)/(w//k),np.arange(h//k)/(h//k));W=(np.minimum(np.minimum(np.where(xx<.3,xx*.5,1),1-xx+.02)*1.5,np.minimum(yy,1-yy)+.005)+.002).astype('float32')
own=np.full((sm[1],sm[0]),-1);best=np.zeros((sm[1],sm[0]),'float32')
for i,M in enumerate(Ms):
    m=M.copy();m[:,2]/=k;q=cv2.warpAffine(W,m,sm);u=q>best;own[u]=i;best[u]=q[u]
out=np.zeros((S[1],S[0],3),'float32');tot=np.zeros((S[1],S[0]),'float32')
for i,(t,M) in enumerate(zip(T,Ms)):
    c=np.array([[0,0,1],[w,0,1],[w,h,1],[0,h,1.]])@M.T;x0,y0=np.maximum(np.floor(c.min(0)).astype(int),0);x1=min(S[0],int(np.ceil(c[:,0].max())));y1=min(S[1],int(np.ceil(c[:,1].max())))
    m=M.copy();m[:,2]-=(x0,y0);z=(x1-x0,y1-y0);p=cv2.warpAffine(t,m,z,flags=cv2.INTER_CUBIC);ins=cv2.warpAffine(np.full((h,w),255,'uint8'),m,z)==255
    A=np.float32([[k,0,-x0],[0,k,-y0]]);mine=cv2.warpAffine((own==i).astype('float32'),A,z,flags=cv2.INTER_LINEAR);mine=cv2.GaussianBlur(mine,(0,0),10)*ins+1e-6*ins
    out[y0:y1,x0:x1]+=p*mine[...,None];tot[y0:y1,x0:x1]+=mine
e=tot>0;out[e]/=tot[e][:,None];o=out.clip(0,255).astype('uint8')
cv2.imwrite(sys.argv[2],o,[1,95]);print('size',S,'%.0f MP'%(S[0]*S[1]/1e6))
# largest plain rectangle: inside the outer tiles of each side
c=[np.array([[0,0,1],[w,0,1],[w,h,1],[0,h,1.]])@M.T for M in Ms];t=lambda *n:[c[q-1] for q in n]
x0=max(q[[0,3],0].max() for q in t(3,4,9,10,15,16,21));x1=min(q[[1,2],0].min() for q in t(1,6,7,12,13,18,19));y0=max(q[[0,1],1].max() for q in t(1,2,3));y1=min(q[[2,3],1].min() for q in t(19,20,21))
x0,y0=int(x0)+3,int(y0)+3;x1,y1=int(x1)-3,int(y1)-3;r=o[y0:y1,x0:x1];print('cropped',r.shape[1],r.shape[0],'uncovered pixels',int((tot[y0:y1,x0:x1]==0).sum()))
cv2.imwrite(sys.argv[2].replace('_full','_cropped'),r,[1,95])
