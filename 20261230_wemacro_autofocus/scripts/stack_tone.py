import sys,cv2,numpy as np
T,src,out,k=sys.argv[1:5]; k=float(k)
a=cv2.imread(src,-1).astype('float32')/65535
print('master',np.percentile(a*255,[1,50,99,99.9]),(a>=.998).mean((0,1)),(a<=0).mean((0,1)))
top=a.max(2,keepdims=True); m=np.percentile(top,99.95)
g=np.log1p(k*top/m)/np.log1p(k)            # shadows up, highlights compressed
y=a/np.maximum(top,1e-4)*g*0.965
y=np.where(y>.93,.93+.06*np.tanh((y-.93)/.06),y)  # soft shoulder, never reaches 255
o=(np.clip(y,0,1)*255+.5).astype('uint8')
print('toned',np.percentile(o,[1,50,99,99.9]),'max',o.max((0,1)),'>=254',(o>=254).mean((0,1)),'zero',(o==0).mean((0,1)))
cv2.imwrite(out,o,[cv2.IMWRITE_JPEG_QUALITY,95])
