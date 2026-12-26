"""swap.py : what is the distance to people made of? One property at a time from the real recording into ours (loudness line, tone, breath, pitch), and the other way round, with WORLD (pip install pyworld).
Answer in December 2026: pitch, breath and loudness make no difference to the net, each sound's own tone nearly all of it, and most of that is the singer's own colour. A net that hears short
windows can't speak for how a phrase swells"""
import sys,os; WORK=len(sys.argv)>1
if WORK: os.environ['CUDA_VISIBLE_DEVICES']=''
from where import *; import json,subprocess,numpy as np,soundfile as sf,soxr,pyworld as pw; from scipy.signal import stft,istft; from scipy.ndimage import uniform_filter1d as uf
H=OUT; SR=44100
def rd(f,a=0,l=None): i=sf.info(f); x,r=sf.read(f,start=int(a*i.samplerate),frames=int(l*i.samplerate) if l else -1,always_2d=True,dtype='float64'); x=x.mean(1); x=soxr.resample(x,r,SR) if r!=SR else x; return x*.1/np.sqrt((x**2).mean())
ED=np.unique(np.round(np.r_[0,2048*np.geomspace(100,22050,25)/44100]).astype(int)); ED[-1]=1025
def S(x): return stft(x,SR,nperseg=2048,noverlap=2048-441)[2]
def iS(Z,L): y=istft(Z,SR,nperseg=2048,noverlap=2048-441)[1][:L]; return np.pad(y,(0,L-len(y)))
def env(Z,sm,b=True): P=np.abs(Z)**2; E=np.stack([P[a:c].sum(0) for a,c in zip(ED,ED[1:])]) if b else P.sum(0)[None]; return uf(E,sm,axis=1)+1e-9
def put(o,r,sm,b=True,long=False):
    Zo,Zr=S(o),S(r); a,c=env(Zo,sm,b),env(Zr,sm,b)
    if long: a,c=a.mean(1,keepdims=True),c.mean(1,keepdims=True)
    g=np.sqrt(np.clip(c/(a+a.mean()*1e-4),1e-4,1e3)); g=g[np.repeat(np.arange(len(ED)-1),np.diff(ED))] if b else np.repeat(g,1025,0); return iS(Zo*g,len(o))
def world(x): f,t=pw.harvest(x,SR,f0_floor=60,f0_ceil=900,frame_period=5); f=pw.stonemask(x,f,t,SR); return f,pw.cheaptrick(x,f,t,SR),pw.d4c(x,f,t,SR)
def syn(f,sp,ap,L): y=pw.synthesize(np.ascontiguousarray(f),np.ascontiguousarray(sp),np.ascontiguousarray(ap),SR,5)[:L]; return np.pad(y,(0,L-len(y)))
def make(names):
  for m in names:
    q=I[m]; o=rd(f'{H}/swap/ours/{m}.wav'); r=rd(q['file'],q['a'],q['long']); L=min(len(o),len(r)); o,r=o[:L],r[:L]; O,R=world(o),world(r); T=min(len(O[0]),len(R[0])); O=[v[:T] for v in O]; R=[v[:T] for v in R]; f=np.where((O[0]>0)&(R[0]>0),R[0],O[0]); fr=np.where((O[0]>0)&(R[0]>0),O[0],R[0])
    lo=lambda s: s.sum(1,keepdims=True)+1e-12
    out=dict(real=r,loud_fast=put(o,r,3,False),loud_slow=put(o,r,15,False),eq=put(o,r,3,True,True),bands_fast=put(o,r,3),bands_slow=put(o,r,15),ours_w=syn(*O,L),real_w=syn(*R,L),ours_breath=syn(O[0],O[1],R[2],L),ours_tone=syn(O[0],R[1]/lo(R[1])*lo(O[1]),O[2],L),ours_tone_breath=syn(O[0],R[1]/lo(R[1])*lo(O[1]),R[2],L),ours_pitch=syn(f,O[1],O[2],L),ours_loud=syn(O[0],O[1]/lo(O[1])*lo(R[1]),O[2],L),real_ourbreath=syn(R[0],R[1],O[2],L),real_ourtone=syn(R[0],O[1]/lo(O[1])*lo(R[1]),R[2],L),real_ourpitch=syn(fr,R[1],R[2],L),real_ourloud=syn(R[0],R[1]/lo(R[1])*lo(O[1]),R[2],L))
    for a,x in out.items(): os.makedirs(f'{H}/swap/{a}',exist_ok=True); x=np.nan_to_num(x); sf.write(f'{H}/swap/{a}/{m}.wav',x*.1/np.sqrt((x**2).mean()),SR,subtype='FLOAT')
if __name__=='__main__' and WORK: J_=json.load(open(H+'/swap.json')); I=J_['I']; make(J_['names'][int(sys.argv[1])::5])
elif __name__=='__main__':
    from people import *; from space import B0; names=sorted(random.Random(3).sample(HELD,56)); json.dump(dict(names=names,I={n:I[n] for n in names}),open(H+'/swap.json','w')); script(names,H+'/g.txt'); Singers(5).run([(H+'/swap/ours',H+'/g.txt',ENGINE+'/shadow.exe',B0)]); ps=[subprocess.Popen([sys.executable,os.path.abspath(__file__),str(k)]) for k in range(5)]; assert not any([p.wait() for p in ps])
    import people; people.MIC=0; J=Judges(); G=['ours','loud_slow','loud_fast','eq','bands_slow','bands_fast','ours_w','ours_breath','ours_tone','ours_tone_breath','ours_pitch','ours_loud','real_w','real_ourbreath','real_ourtone','real_ourpitch','real_ourloud','real']; R=J([[f'{H}/swap/{a}/{n}.wav' for n in names] for a in G],names)
    for i,a in enumerate(G): print('%-17s'%a,'  '.join('%s %.3f'%(k,np.nanmean(R[k][i])) for k in ('near','near_tkps','near_rest','vowel','faults','click','swallowed','heard')))
