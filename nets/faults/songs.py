"The clean singing: VocalSet and the Larynx singer-songwriter set (both CC BY 4.0). Four singers are kept out of the lessons."
import os, glob, random, numpy as np, soundfile as sf, torch
from concurrent.futures import ThreadPoolExecutor
D=os.environ.get('SINGING') or os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','..','..','voice-lab','data')          # holds vocalset/ and larynx/, unpacked
R=44100
OUT=('female8','female9','male9'); OUTL='_3F_'
def files(held):
    v=[f for f in glob.glob(D+'/vocalset/files/VocalSet/FULL/*/**/*.wav',recursive=True) if (f.replace('\\','/').split('/FULL/')[1].split('/')[0] in OUT)==held]; l=[f for f in glob.glob(D+'/larynx/files/LM-SSD/audio/*.wav') if (OUTL in f)==held]
    rnd=random.Random(1); song=[f for f in v if 'excerpts' in f]; rest=[f for f in v if 'excerpts' not in f and 'vocal_fry' not in f]; rnd.shuffle(rest); return l,song+rest[:len(rest)//(6 if held else 3)]
def load(held,dev='cuda',T=3*R):
    "all of it in the card's memory, and the places worth singing from"
    l,v=files(held); 
    def one(f): x,r=sf.read(f,dtype='int16'); assert r==R; return x
    with ThreadPoolExecutor(8) as p: xs=list(p.map(one,l+v))
    st=[]; w=[]; o=0
    for i,x in enumerate(xs):
        if len(x)>T:
            b=np.arange(0,len(x)-T,R//4); c=np.concatenate([[0],np.cumsum((x.astype(np.float32)/32768)**2,dtype=np.float64)]); e=(c[b+T]-c[b])/T; ok=e>1e-5; st+=list(b[ok]+o); w+=[(3. if i<len(l) else 1.)]*int(ok.sum())
        o+=len(x)
    a=torch.tensor(np.concatenate(xs)).to(dev); w=np.array(w); n=sum(w==3.); w[w==3.]=.65/max(1,n); w[w==1.]=.35/max(1,(w==1.).sum()); return a,torch.tensor(np.array(st),device=dev),torch.tensor(w,dtype=torch.float32,device=dev),sum(len(x) for x in xs)/R/3600
def batch(a,st,w,n,T=3*R):
    s=st[torch.multinomial(w,n,replacement=True)]+torch.randint(0,R//8,(n,),device=a.device); s=s.clamp(max=len(a)-T); x=a[s[:,None]+torch.arange(T,device=a.device)].float()/32768; return x/x.pow(2).mean(1,keepdim=True).sqrt().clamp(1e-4)*.1
def load_synth(folder,dev='cuda',T=3*R):
    "a synthetic singer (here Evensong): one long row of short dry sounds. What is wrong with it by itself is not known, so it teaches differences only"
    import soxr
    def one(f):
        x,r=sf.read(f,dtype='float32'); x=x if x.ndim==1 else x.mean(1); x=soxr.resample(x,r,R); k=np.flatnonzero(np.abs(x)>1e-3*max(1e-9,np.abs(x).max())); return x[:0] if len(k)==0 else np.concatenate([x[max(0,k[0]-1000):k[-1]+3000]/np.abs(x).max()*.5,np.zeros(random.Random(f).randrange(500,9000),np.float32)])
    fs=sorted(glob.glob(folder+'/**/*.wav',recursive=True)); random.Random(2).shuffle(fs)
    with ThreadPoolExecutor(8) as p: xs=list(p.map(one,fs))
    a=np.concatenate(xs); st=torch.arange(0,len(a)-T-R,R//4,device=dev); return torch.tensor((a*32767).astype(np.int16)).to(dev),st,torch.ones(len(st),device=dev),len(a)/R/3600
