"""measure.py : what a sung line on one vowel is made of, in numbers with names. No net, so every difference between people and a synth can be read and put right.
The trick: the sound is stretched until its pitch stands still. Then every overtone sits on its own line however much the voice moves, and what lies between the lines is breath and roughness"""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'): os.environ.setdefault(k,'1')
import numpy as np,soundfile as sf,soxr,parselmouth
from scipy.signal import butter,sosfiltfilt
from scipy.ndimage import median_filter,uniform_filter1d
R=44100; STEP=.005; PER=256; CYC=8                   # samples in a cycle once stretched, cycles in a window
EDGES=(200,1000,2000,3500,5000,8000,12000); NAMES=('1-2k','2-3.5k','3.5-5k','5-8k','8-12k')
def read(f,a=None,long=None):
    r=sf.info(f).samplerate; x,_=sf.read(f,dtype='float32',always_2d=True,**({} if a is None else dict(start=int(a*r),frames=int(long*r)))); x=x.mean(1); return (soxr.resample(x,r,R) if r!=R else x).astype('f8')
def pitch(x,notes):
    k=[n[2] for n in notes]; lo,hi=(440*2**((q-69)/12) for q in (min(k)-5,max(k)+5)); p=parselmouth.Sound(x,R).to_pitch_ac(time_step=STEP,pitch_floor=max(55,lo),pitch_ceiling=hi,voicing_threshold=.3,octave_jump_cost=.6); t=p.xs(); f=p.selected_array['frequency']
    n=int(len(x)/R/STEP)+1; i=np.round((np.arange(n)*STEP-t[0])/STEP).astype(int); o=np.where((i>=0)&(i<len(t)),f[np.clip(i,0,len(t)-1)],0); return o
def steady(x,f):
    "-> the stretched sound, and the cycle count at every sample of the original"
    g=np.where(f>0)[0]
    F=np.interp(np.arange(len(f)),g,f[g])
    for turn in range(2):
        ph=np.r_[0,np.cumsum(np.interp(np.arange(len(x)-1)/R,np.arange(len(F))*STEP,F))/R]; M=int(ph[-1]*PER); at=np.interp(np.arange(M)/PER,ph,np.arange(len(x))); i=np.clip(at.astype(int),1,len(x)-3); u=at-i
        a,b,c,d=x[i-1],x[i],x[i+1],x[i+2]; y=b+.5*u*(c-a+u*(2*a-5*b+4*c-d+u*(3*(b-c)+d-a)))
        if turn: return y,ph,F
        # the first overtones still turn a little: that is what the tracker got wrong
        W=4*PER; w=np.hanning(W); n=(M-W)//PER+1
        if n<8: return y,ph,F
        Z=np.fft.rfft(np.lib.stride_tricks.sliding_window_view(y,W)[::PER][:n]*w,axis=1)[:,4:4*6+1:4]; d=Z[1:]*np.conj(Z[:-1]); k=np.arange(1,7); d=np.angle(d)/k/(2*np.pi); e=np.minimum(abs(Z[1:]),abs(Z[:-1]))**2*k**2; bad=np.abs(d*k)>.3; e=np.where(bad,e*.01,e); q=(d*e).sum(1)/(e.sum(1)+1e-20)
        tc=np.interp((np.arange(n-1)+2.5)*PER,np.arange(len(at)),at)/R; F=F*(1+np.clip(np.interp(np.arange(len(F))*STEP,tc,uniform_filter1d(q,3)),-.03,.03))
def spectrum(x,f):
    "every 5 ms: the power of each overtone and of what lies between, in bands, and the loudness"
    y,ph,F=steady(x,f); W=CYC*PER; t=np.arange(len(f))*STEP; c=(np.interp(np.minimum(t*R,len(x)-1),np.arange(len(x)),ph)*PER).astype(int)-W//2; ok=(c>=0)&(c+W<len(y)); w=np.hanning(W); P=np.zeros((len(f),W//2+1)); j=np.where(ok)[0]
    P[j]=np.abs(np.fft.rfft(np.lib.stride_tricks.sliding_window_view(y,W)[c[j]]*w,axis=1))**2/(w**2).sum()
    K=PER//2-1; k=np.arange(1,K+1); H=P[:,CYC*k-1]+P[:,CYC*k]+P[:,CYC*k+1]; B=np.minimum(P[:,CYC*k-4]+P[:,CYC*k-3],P[:,CYC*k+3]+P[:,CYC*k+4])*4.; H=np.maximum(H-B*3/8,1e-16); hz=k[None]*F[:,None]
    b=np.stack([(H*((hz>=a)&(hz<z))).sum(1) for a,z in zip(EDGES,EDGES[1:])]); nb=np.stack([(B*((hz>=a)&(hz<z))).sum(1) for a,z in zip(EDGES,EDGES[1:])]); g=(1+(10**.4-1)/(1+(1500/np.maximum(hz,1))**4))*(hz<16000)
    return dict(F=F,loud=10*np.log10((H*g).sum(1)+(B*g).sum(1)+1e-16),bands=10*np.log10(b+1e-16),noise=10*np.log10(nb+1e-16),H=H,hz=hz)
def band(v,lo,hi,rate=1/STEP): return sosfiltfilt(butter(2,[lo,hi],'band',fs=rate,output='sos'),v-np.mean(v))
def measure(x,notes,quiet=None):
    """x at 44.1k, notes [(from,to,key)] -> {name: value}. quiet: power of the room's noise, so that ours and theirs are equally silent"""
    f=pitch(x,notes); S=spectrum(x,f); t=np.arange(len(f))*STEP; L=S['loud']; B=S['bands']; N=S['noise']; F=S['F']; cents=1200*np.log2(np.maximum(F,1)/440)+6900; o={}; add=lambda k,v: o.setdefault(k,[]).append(float(v)); on=f>0
    top=np.percentile(L[on],90) if on.any() else 0
    for j,(a,b,key) in enumerate(notes):
        d=b-a; m=(t>=a+.25*d)&(t<=a+.75*d)&on; first=j==0 or a-notes[j-1][1]>.2; last=j==len(notes)-1 or notes[j+1][0]-b>.2
        if m.sum()<8: continue
        mid=np.median(L[m]); bm=np.median(B[:,m],1)
        for q,n in enumerate(NAMES): add('tone '+n,np.clip(bm[q+1]-bm[0],-60,30));
        for q,n in enumerate(('.2-1k',)+NAMES[:4]): add('between '+n,np.clip(np.median(N[q,m])-bm[q],-80,10))            # breath and roughness, against the overtones of the same band
        add('level',mid); add('key',key); h=10*np.log10(np.median(S['H'][m][:,:3],0)+1e-16); add('first against second',h[0]-h[1])
        if d>.35:
            u=np.interp(a+d*np.array([.08,.2,.8,.92]),t,uniform_filter1d(L,5))-mid; [add('held '+n,v) for n,v in zip(('8%','20%','80%','92%'),u)]
            br=B[2:4].max(0)-B[0]; br=uniform_filter1d(br,5); add('brighter at the start',np.interp(a+.1,t,br)-np.median(br[m]))
        if d>.7:
            i=np.where((t>=a+.15)&(t<=b-.12)&on)[0]
            if len(i)<80 or np.diff(i).max()>3: continue
            i=np.arange(i[0],i[-1]+1); c=cents[i]; v=band(c,3.5,8.5); A=np.abs(np.fft.rfft(v*np.hanning(len(v)),4096)); fr=np.fft.rfftfreq(4096,STEP); r=(fr>3.5)&(fr<8.5); add('vibrato cents',np.sqrt(2)*v.std())
            slow=uniform_filter1d(c,40)[20:-20] if len(c)>80 else c; add('drift cents',slow.std()); fast=c-uniform_filter1d(c,9); add('jitter cents',fast[5:-5].std()); lf=L[i]; add('shimmer dB',(lf-uniform_filter1d(lf,9))[5:-5].std())
            lv=band(L[i],3.5,8.5); tv=band(np.maximum(B[2],B[3])[i]-B[0][i],3.5,8.5); wob=band(L[i],.7,3.) if len(i)>150 else np.zeros(1); add('loudness flutter dB',np.sqrt(2)*lv.std()); add('brightness flutter dB',np.sqrt(2)*tv.std())
            if len(i)>150: add('slow swell dB',wob.std())
            if v.std()>12: add('vibrato rate',fr[r][A[r].argmax()]); add('loudness with vibrato',np.corrcoef(v,lv)[0,1]); pw=A[r]**2; add('vibrato evenness',pw[np.abs(fr[r]-fr[r][A[r].argmax()])<.5].sum()/pw.sum())
        if first:
            g=uniform_filter1d(L,3); i=np.where((t>a-.25)&(t<a+min(d,.6)))[0]; q=g[i]-np.median(L[(t>=a)&(t<=a+min(d,.6))&on]); up=np.where(q>-3)[0]
            if len(up) and up[0]>0:
                z=np.where(q[:up[0]]<-20)[0]; add('start ms',1000*STEP*(up[0]-z[-1]) if len(z) else 250)
            z=(t>=a+.03)&(t<=a+.12)&on
            if z.any(): add('scoop cents',np.median(cents[z])-np.median(cents[m]))
        if last and b<t[-1]-.1:
            g=uniform_filter1d(L,3); i=np.where(t>b-.25)[0]; q=g[i]-mid; dn=np.where(q>-3)[0]
            if len(dn): z=np.where(q[dn[-1]:]<-20)[0]; add('end ms',1000*STEP*z[0] if len(z) else 300)
        if not last and not first or (j+1<len(notes) and notes[j+1][0]-b<.2):
            if j+1<len(notes):
                a2,b2,k2=notes[j+1]; i=np.where((t>b-min(.2,d/2))&(t<b+min(.2,(b2-a2)/2)))[0]; mv=cents[i]; c0,c1=np.median(cents[m]),np.median(cents[(t>=a2+.25*(b2-a2))&(t<=a2+.75*(b2-a2))])
                if abs(c1-c0)>70:
                    z=(mv-c0)/(c1-c0); up=np.where(z>.85)[0]; lo=np.where(z<.15)[0]
                    if len(up) and len(lo): p=lo[lo<up[0]]; add('step ms',1000*STEP*(up[0]-p[-1]) if len(p) else 0)
                    add('step past %',100*np.clip(z.max()-1,-.5,2)); add('step dip dB',np.min(uniform_filter1d(L,3)[i])-min(mid,np.median(L[(t>=a2)&(t<=b2)])))
    r={k:float(np.nanmedian(v)) for k,v in o.items()}
    if len(o.get('key',[]))>3:
        k=np.array(o['key']); l=np.array(o['level']);
        if np.ptp(k)>4: r['louder per octave']=float(np.polyfit(k/12,l,1)[0]); r['brighter per octave']=float(np.polyfit(k/12,np.array(o['tone 2-3.5k']),1)[0])
        if l.std()>1: r['level spread dB']=float(l.std())
    return r
_room=None
def room(x,wet=.12,t60=.35):
    "a small room, to see which numbers only say that people were recorded in one"
    global _room
    if _room is None: n=int(t60*R); g=np.random.default_rng(5); h=g.standard_normal(n)*10**(-3*np.arange(n)/n); h[:int(.004*R)]=0; _room=h/np.sqrt((h**2).sum())
    from scipy.signal import fftconvolve; return x+wet*fftconvolve(x,_room)[:len(x)]
def job(q):
    f,a,long,notes,*o=q
    try: x=read(f,a,long); return measure(room(x) if o and o[0] else x,notes)
    except Exception as e: return dict(broken=1.,why=str(e)[:80])
