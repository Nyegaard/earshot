"""landed.py <engine.exe> <out folder> <judge.pt> <recogniser folder|-> name=landed.json .. : where did the climb end up? Everything here was fixed before any climb had finished, 26 December 2026.
24 phrases that no lesson and no climb has used. The old t (where it started), the t the listener picked, the t they liked least (fitted) and every landing.
 1. faults together, by a net that did have lessons in the t      2. how different it sounds from the pick, as a share of how different the old one does (0 = the pick, 1 = as far off as the start)
 3. t's that a speech recogniser hears, out of all there are, so that nobody wins by leaving them out"""
import sys, json, numpy as np, soundfile as sf, soxr, torch; A=sys.argv; sys.argv=[A[0],A[1],A[3],A[2]]; import climb as Q, consonants as C
ear=Q.Ear(A[3]); P=Q.phrases(991,24); V={'old, the start':C.T1,'picked':C.T0,'fitted, liked least':dict(kSoftT=.0017,kThudT=.27,kLongT=3.34,kPuffT=4,kTopT=.6,kUpT=1.26,kDarkT=.44,kLoudT=1.69,kBackT=.009)}
for a in A[5:]: n,f=a.split('=',1); V[n]=json.load(open(f))['landed']
N=list(V); a=Q.heard(ear,[V[n] for n in N],P,[f's{i}' for i in range(len(N))],keep=True); far=lambda i,j: np.mean([d(i,j,k) for k in range(len(P))])
def snd(i,k): return torch.tensor(soxr.resample(sf.read(f'{Q.out}/s{i}/p{k:03d}.wav',dtype='float32')[0],48000,44100))[None].cuda()
E={}
with torch.no_grad():
    for i in range(len(N)):
        for k in range(len(P)): x=snd(i,k); E[i,k]=ear.m.ears(x/x.pow(2).mean().sqrt()*.1).cpu()
def d(i,j,k): return float((E[i,k]-E[j,k]).clamp(-1,1).abs().mean())
T=None
if A[4]!='-':
    W=Q.Words(A[4]); T=[int(W([f'{Q.out}/s{i}/p{k:03d}.wav' for k in range(len(P))]).sum()) for i in range(len(N))]
S0=far(0,1); print('%-22s %8s %6s %6s %9s %10s %6s'%('24 new phrases','together','click','maraca','swallowed','from pick',"t's"))
for i,n in enumerate(N): print('%-22s %8.2f %6.2f %6.2f %9.2f %10.2f %6s'%(n,a[i].sum(1).mean(),a[i][:,0].mean(),a[i][:,4].mean(),a[i][:,6].mean(),far(i,1)/S0,T[i] if T else '-'),'|',' '.join(f'{k[1:-1]} {x:.3g}' for k,x in V[n].items()))
