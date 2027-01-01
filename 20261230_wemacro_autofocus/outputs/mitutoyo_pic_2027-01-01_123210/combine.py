"""combine.py FOLDER BASE.JPG OTHER.JPG ...: one sharp tile from pictures of the same place at different focus; writes combined/BASE.JPG, others are skipped in the mosaic."""
import sys,json,pathlib,cv2,numpy as np
D=pathlib.Path(sys.argv[1]);N=sys.argv[2:];im=[cv2.imread(str(D/n),cv2.IMREAD_COLOR|cv2.IMREAD_IGNORE_ORIENTATION) for n in N];h,w=im[0].shape[:2]
g=[cv2.cvtColor(i,6) for i in im];sift=cv2.SIFT_create(8000);ka,da=sift.detectAndCompute(g[0],None)
for k in range(1,len(im)):
    kb,db=sift.detectAndCompute(g[k],None);m=[a for a,b in cv2.BFMatcher().knnMatch(db,da,k=2) if a.distance<.7*b.distance]
    M,i=cv2.estimateAffinePartial2D(np.float32([kb[x.queryIdx].pt for x in m]),np.float32([ka[x.trainIdx].pt for x in m]),ransacReprojThreshold=2)
    print(N[k],'against',N[0],': shift %.1f %.1f px, scale %.5f, %d points'%(M[0,2],M[1,2],np.hypot(*M[:,0]),i.sum()));im[k]=cv2.warpAffine(im[k],M,(w,h),flags=cv2.INTER_CUBIC,borderMode=cv2.BORDER_REFLECT);g[k]=cv2.cvtColor(im[k],6)
E=np.stack([cv2.GaussianBlur(cv2.Laplacian(cv2.GaussianBlur(a.astype('float32'),(0,0),1),cv2.CV_32F)**2,(0,0),60) for a in g]);W=(E/E.max(0))**8;W/=W.sum(0)
for r,n in zip(W,N): print(n,'share by quarter of the width, left to right:',[round(float(q.mean()),2) for q in np.array_split(r,4,1)])
o=sum(W[k][...,None]*im[k].astype('float32') for k in range(len(im)));(D/'combined').mkdir(exist_ok=True);cv2.imwrite(str(D/'combined'/N[0]),o.clip(0,255).astype('uint8'),[1,97])
p=D/'skip.json';s=json.load(open(p)) if p.exists() else [];json.dump(sorted(set(s)|set(N[1:])),open(p,'w'))
