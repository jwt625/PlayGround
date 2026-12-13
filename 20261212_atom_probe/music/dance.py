"""Afterimage, an original 150 BPM, 32-beat instrumental. Run via ../.venv/bin/python."""
from pathlib import Path
import numpy as np
from scipy import signal as sig
from scipy.io.wavfile import write

sr=48000
beat=.4
N=round(32*beat*sr)
rng=np.random.default_rng(3071)
kit,low,riff,bed,fx=[np.zeros((N,2)) for i in range(5)]
def clock(sec): return np.arange(round(sec*sr))/sr
def sine(phase): return np.sin(phase*2*np.pi)
def freq(note): return 440*2**((note-69)/12)
def fil(w,lo=0,hi=0,order=2):
    if lo and hi: args=([lo,hi],'bandpass')
    elif lo: args=(lo,'highpass')
    else: args=(hi,'lowpass')
    return sig.sosfilt(sig.butter(order,*args,fs=sr,output='sos'),w,axis=0)
def noise(t,lo=0,hi=0):
    w=fil(rng.normal(0,1,len(t)),lo,hi)
    return w/np.std(w)
def env(t,a=.001,r=.005):
    return np.minimum(1,t/a)*np.clip((t[-1]-t)/r,0,1)
def hit(bus,b,w,amp=1,pan=0):
    i=round(sr*beat*b); n=min(N-i,len(w))
    if w.ndim==1:w=w[:,None]
    bus[i:i+n]+=w[:n]*amp*np.sqrt([1-pan,1+pan])
def saw(x):return 2*(x%1)-1
def duck(t):
    u=(t%beat)
    return (.055+.945*(1-np.exp(-(np.maximum(u-.038,0)/.085)**2)))*np.minimum((beat-u)/.009,1)
def pitch(f,t,ramptime=.02): return f*ramptime*(1-np.exp(-t/ramptime))
def sat(y,d=1):return np.tanh(y*d)

# Tight clipped kick with a short pitch fall into F, separate tick and cabinet growl
t=clock(.353)
p=43.65*t+pitch(110,t,.032)+pitch(520,t,.0025)
k=sine(p)*np.exp(-t*6.8)
k+=.23*sine(p*2.02-.16)*np.exp(-t*12)+.27*noise(t,900,11500)*np.exp(-t*390)
kick=fil(sat(k,2.6)*env(t,.00018,.095),22,15500)
kick+=.075*fil(sat(k,5.5),220,2700)*env(t,.0001,.08)
for i in [*range(15),*range(16,30),30]:
    hit(kit,i,kick,1.08 if i in [0,16,30] else .98)
for i,g in [(7.75,.56),(14.75,.71),(15.5,.85),(23.75,.6),(29.5,.72)]:
    hit(kit,i,kick[:6700]*env(clock(6700/sr),.0002,.018),g)

def snare(b,v):
    t=clock(.255)
    body=sine(196*t+pitch(280,t,.008))*np.exp(-32*t)
    hit(kit,b,sat(body*1.9+.54*noise(t,1000,7800)*np.exp(-30*t))*env(t),.54*v)
    for pan in [-.75,.75]:
        # A short train of hand claps followed by a diffuse snare tail
        t=clock(.29); a=t*0
        for j in range(4):
            d=t-j*.0095-rng.uniform(0,.002)
            a+=np.where(d>0,np.exp(-np.maximum(d,0)*(21 if j==3 else 310)),0)
        w=noise(t,930,2600)+.57*noise(t,2800,13900)
        hit(kit,b,sat(w*a*1.1)*.24*v,1,pan)
for b in range(1,30,2):snare(b,1)
for b in [7.5,14.5,15.25,15.5,15.75,15.875,23.5,28.75,29.5,29.75,29.875]:snare(b,.55)
snare(30,1.15)
def hat(b,sec,v,pan):
    t=clock(sec)
    metal=sum(np.sign(sine(t*f+.05*rng.normal(size=len(t)))) for f in [419,521,738,813,1149,1717])
    w=noise(t,6800,16700)+.33*fil(metal,7200,15000)
    hit(kit,b,w*env(t,.0004,.02)*np.exp(-4.5*t/sec),v,pan)
for i in range(30):
    if i==15:continue
    hat(i+.5,.3,.143,(-1)**i*.34)
    hat(i+.25,.065,.07,-.58)
    if i>=16 or i%2:hat(i+.769,.085,.081,.55)
    if i>=16:hat(i,.06,.077,-.3)
for b in [0,8,16,24,30]:
    t=clock(1.56)
    for pan in [-.9,.9]:
        hit(kit,b,(noise(t,5150,19600)+.44*noise(t,2150,6400))*np.exp(-t*3.8)*env(t,.003,.15),.08,pan)
    hit(fx,b,noise(t,90,500)*np.exp(-6*t)*env(t),.13)

# Mid-bass Reese and a mono sine foundation; chord and hook voices share the root changes
roots=[29,29,25,27,29,32,25,24]
for bar,root in enumerate(roots):
    b=4*bar
    t=clock(beat*(1.9 if b==28 else 3.74 if b==12 else 4))
    f=freq(root)
    sub=sine(f*t)*.91+.27*sine(2*f*t)
    reese=saw(t*2*f*.989)+saw(t*2*f*1.011)+.72*saw(t*4*f)
    pattern=np.exp(-((t+.001)%(beat/2))*13)
    bass=fil(sat(reese*1.3),105,830)
    w=(sat(sub,1.22)*.9+bass*(.27+.32*pattern))*env(t,.002,.021)
    hit(low,b,w)
    # A stereo power bed ducks out of the way of each kick
    notes=[root+24,root+31,root+36,root+(39 if root==29 else 40)]
    for j,m in enumerate(notes):
        for d in [-.011,-.004,.004,.011]:
            ph=t*freq(m)*(1+d)+rng.random()
            w=fil(saw(ph),140,4100)*env(t,.018,.022)
            hit(bed,b,w,.089*(.7 if j>1 else 1),d*74)

# Dotted call-and-response: bowed-in brass plucks with FM attack and a bright fifth
motifs=[
 [(0,77,.55),(.75,77,.32),(1.5,80,.46),(2.25,84,.71),(3.25,82,.27),(3.5,80,.42)],
 [(0,77,.65),(.75,75,.42),(1.5,77,.6),(2.5,72,.4),(3,75,.5),(3.75,77,.2)],
 [(0,77,.64),(.75,77,.4),(1.5,80,.62),(2.25,84,.61),(3.25,85,.61)],
 [(0,82,.68),(.75,79,.57),(1.5,75,.65),(2.5,79,.36)],
 [(0,89,.6),(.75,89,.43),(1.5,87,.54),(2.25,84,.71),(3.25,82,.25),(3.5,80,.43)],
 [(0,84,.61),(.75,80,.38),(1.5,84,.62),(2.5,87,.42),(3,84,.51),(3.75,80,.22)],
 [(0,77,.65),(.75,77,.42),(1.5,80,.55),(2.25,84,.67),(3.25,85,.55)],
 [(0,84,.47),(.5,79,.43),(1,76,.38),(1.5,72,.28)]
]
def voice(b,n,length,velocity):
    t=clock(length*beat+.056)
    f=freq(n)
    w=np.zeros((len(t),2))
    for j,d in enumerate([0,-.0035,.0035,-.007,.007,-.013,.013]):
        p=(f*t+pitch(f*.125,t,.009)+.033*sine(5.8*t))*(1+d)+rng.random()
        z=saw(p)+.67*saw(p/2)+.33*saw(p*1.5)
        pan=d*69
        w+=z[:,None]*np.sqrt([1-pan,1+pan])
    w=fil(w,225,7500)
    muted=fil(w,hi=1540)
    w=muted+(w-muted)*(.16+.84*np.exp(-14*t))[:,None]
    w+=1.15*sine(f*t+.36*np.exp(-12*t)*sine(2*f*t))[:,None]
    hit(riff,b,sat(.57*w)*(env(t,.0025,.062)*(.44+.56*np.exp(-6*t)))[:,None],velocity)
for bar,notes in enumerate(motifs):
    for off,n,length in notes:voice(4*bar+off,n,length,.85 if off==0 else .74)
for n in [53,65,68,72,77]:voice(30,n,.78,.49)
t=clock(.8)
hit(low,30,sat(sine(43.65*t+pitch(18,t,.025))*1.42)*env(t,.016,.52),1)
# Uplifters just before the pattern changes, then a low final impact
for when,d in [(8,1.25),(16,3.25),(24,1.25),(30,2)]:
    t=clock(d*beat);u=t/t[-1]
    for pan in [-.88,.88]:
        wash=noise(t,1250,13600)
        hit(fx,when-d,wash*u**2.5*env(t,.01,.021),.104,pan)
    if when==16 or when==30:
        ris=saw(176*t+740*t*u)+saw(178*t+748*t*u)
        hit(fx,when-d,fil(ris,hi=5300)*env(t,.01,.021)*u**3,.16)
hit(fx,30,noise(t,190,2700)*np.exp(-t*5.7)*env(t),.18)
# Stereo room impulse and dotted ping-pong echo
rt=clock(1.5)
tail=np.zeros_like(riff)
for j in range(2):
    ir=noise(rt,310,7000)*np.exp(-4.4*rt)*env(rt,.028,.19)
    ir/=np.linalg.norm(ir)
    tail[:,j]=sig.fftconvolve(riff[:,j]+.2*kit[:,j],ir)[:N]
for i,v in enumerate([.24,.135,.075]):
    delay=round((i+1)*.3*sr)
    tail[delay:,i%2]+=v*5*fil(riff[:-delay,1-i%2],370,5100)
t=clock(32*beat)
pump=duck(t); pump[t>12.30]=1
mix=kit+.91*low*pump[:,None]+(bed*.83+riff*.92+tail*.16)*(.38+.62*pump[:,None])+fx
mix=fil(mix,26,18800)*env(t,.00021,.225)[:,None]
mix=.865*sat(mix,1.22)
write(Path(__file__).with_name('dance.wav'),sr,np.int16(mix*32767))
