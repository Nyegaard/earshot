"""The sung pairs from consonants.py on the graphics card: x the picked consonant, y the rejected one, L how much of which fault and where."""
import json, os, numpy as np, soundfile as sf, soxr, torch
from concurrent.futures import ThreadPoolExecutor
import maker
R=44100; T=3*R; LONG=8*R
def label(ears,x,y):
    "the strength follows how different the two look, 200 times a second, and is `much` where that is most"
    a,b=ears(x),ears(y); up=(b-a)[:,64:].abs().mean(1); slow=(b-a)[:,:64].abs().mean(1); d=torch.nn.functional.avg_pool1d((up+.5*slow)[:,None],3,1,1)[:,0]
    top=torch.nn.functional.max_pool1d(d[:,None],41,1,20)[:,0].clamp(min=.06); q=(d/top).clamp(0,1)*(top>.0601); return q**1.5
class Pairs:
    "The sounds stay in normal memory, because the card is small. Only the strengths are on it."
    def __init__(s,folder,ears,held,leave=(),only=None,dev='cuda'):
        P=[p for p in json.load(open(folder+'/pairs.json')) if p[5]==held and p[2] not in leave and (only is None or p[2] in only)]; s.P=P
        def one(f): x,r=sf.read(f,dtype='float32'); x=x if x.ndim==1 else x.mean(1); x=soxr.resample(x,r,R)[:LONG]; return np.pad(x,(0,LONG-len(x)))
        names=sorted({p[0] for p in P}); 
        with ThreadPoolExecutor(8) as e: G=dict(zip(names,e.map(lambda n: one(f'{folder}/good/{n}.wav'),names))); B=list(e.map(lambda p: one(f'{folder}/{p[1]}/{p[0]}.wav'),P))
        g=[.1/max(1e-4,np.sqrt((G[p[0]]**2).mean())) for p in P]; I=lambda v: np.clip(np.round(v*8192),-32767,32767).astype(np.int16); s.x_=torch.tensor(np.stack([I(G[p[0]]*k) for p,k in zip(P,g)])); s.y_=torch.tensor(np.stack([I(b*k) for b,k in zip(B,g)])); s.f=torch.tensor([maker.FAULTS.index(p[3]) for p in P]); s.m=torch.tensor([p[4] for p in P],dtype=torch.float32); s.fam=[p[2] for p in P]
        s.x,s.y=lambda i: s.x_[i].to(dev).float()/8192,lambda i: s.y_[i].to(dev).float()/8192; s.f,s.m=s.f.to(dev),s.m.to(dev); s.L=torch.zeros(len(P),LONG//maker.HOP+2,device=dev)
        with torch.no_grad():
            for i in range(0,len(P),32): q=label(ears,s.x(slice(i,i+32)),s.y(slice(i,i+32))); s.L[i:i+32,:q.shape[1]]=q*s.m[i:i+32,None]
        s.w=(s.L>.1).float()
    def batch(s,n):
        "n pairs of 3 s around a place where they differ (a quarter of them anywhere)"
        d=s.L.device; i=torch.randint(0,len(s.P),(n,),device=d); c=torch.multinomial(s.w[i]+1e-4,1)[:,0]*maker.HOP; any_=torch.rand(n,device=d)<.25; c=torch.where(any_,torch.randint(0,LONG,(n,),device=d),c); a=((c-(torch.rand(n,device=d)*T).long()).clamp(0,LONG-T-1)//maker.HOP)*maker.HOP
        c_=[(int(u),int(v)) for u,v in zip(i.tolist(),a.tolist())]; x,y=[torch.stack([z[u,v:v+T] for u,v in c_]).to(d).float()/8192 for z in (s.x_,s.y_)]; L=torch.zeros(n,8,T//maker.HOP+2,device=d); L[torch.arange(n,device=d),s.f[i]]=s.L[i].gather(1,a[:,None]//maker.HOP+torch.arange(L.shape[2],device=d)); return x,y,L,i
