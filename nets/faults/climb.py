"""climb.py <engine.exe> <net.pt> <out folder> [rounds] [seed] [recogniser folder] : lets a loop improve Evensong's t with nobody listening, from the one with the knock that the listener turned down.
It knows nine numbers and what the net says about phrases that were in no lesson. Where the listener ended up is only looked at afterwards.
With a recogniser (wav2vec2-lv-60-espeak-cv-ft) it also has to keep the t: a net that only knows faults climbs to a voice that leaves the t out, for what isn't there can't be wrong."""
import sys, os, json, random, subprocess, time, shutil; sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','..'))
import numpy as np; from concurrent.futures import ThreadPoolExecutor; from earshot import faults; import soundfile as sf, soxr, torch; from net import load; import consonants as C
exe,out=os.path.abspath(sys.argv[1]),os.path.abspath(sys.argv[3]); ROUNDS=int(sys.argv[4]) if len(sys.argv)>4 else 18
RANGE=dict(kSoftT=(0,.007),kThudT=(0,1.2),kLongT=(.5,4),kPuffT=(.3,4),kTopT=(.4,2.5),kUpT=(.8,1.6),kDarkT=(.2,1.2),kLoudT=(.2,1.8),kBackT=(.003,.014)); K=list(RANGE); lo=np.array([RANGE[k][0] for k in K]); hi=np.array([RANGE[k][1] for k in K])
USUAL=faults.Faults().usual
class Ear:
    def __init__(s,p): s.m=load(p)
    def __call__(s,fs):
        with ThreadPoolExecutor(6) as e: X=list(e.map(lambda f: soxr.resample(sf.read(f,dtype='float32')[0],48000,44100),fs))
        n=max(map(len,X)); X=torch.tensor(np.stack([np.pad(x,(0,n-len(x))) for x in X]),dtype=torch.float32); L=[int(sf.info(f).frames/48000*44100/220) for f in fs]
        with torch.no_grad(): return np.stack([p[:8,:l].mean(1).cpu().numpy() for a in range(0,len(X),16) for p,l in zip(s.m(X[a:a+16].cuda()).sigmoid(),L[a:a+16])])/USUAL
def phrases(seed,n):
    r=random.Random(seed); o=[]
    while len(o)<n:
        L,ws,_=C.phrase(8*r.randint(0,99),r)                               # every eighth one is about a t
        if sum(w in C.W['t'] for w in ws)>=3 and any(x.startswith('solo') for x in L): o.append(L)
    return o
def sing(v,P,name):
    d=f'{out}/{name}'; os.makedirs(d,exist_ok=True); open(d+'/tune.txt','w').write('\n'.join(f'{k} {x:.6g}' for k,x in v.items())+'\n'); f=d+'/script.txt'; open(f,'w').write('\n'.join('\n'.join([f'item p{i:03d}']+L) for i,L in enumerate(P))+'\n'); return d,f
def part(q): d,f,k,n=q; r=subprocess.run([exe,f,d,f'{k}/{n}','--set','volume=-14'],env=dict(os.environ,EV_TUNE=d+'/tune.txt'),capture_output=True,text=True); assert r.returncode==0,r.stderr
def heard(ear,vs,P,names,keep=False,words=None):
    "every setting sings every phrase -> strengths [settings, phrases, faults]"
    J=[(*sing(v,P,n),k,2) for v,n in zip(vs,names) for k in range(2)]
    with ThreadPoolExecutor(7) as p: list(p.map(part,J))
    fs=[f'{out}/{n}/p{i:03d}.wav' for n in names for i in range(len(P))]; A=ear(fs).reshape(len(names),len(P),8); W=words(fs).reshape(len(names),len(P)) if words else None
    if not keep: [shutil.rmtree(f'{out}/{n}') for n in names]
    return (A,W) if words else A
class Words:
    "how many t's somebody hears who knows nothing about faults"
    def __init__(s,p):
        from transformers import Wav2Vec2ForCTC; s.name={i:k for k,i in json.load(open(p+'/vocab.json',encoding='utf8')).items()}; s.m=Wav2Vec2ForCTC.from_pretrained(p,torch_dtype=torch.float16).cuda().eval()
    def __call__(s,fs):
        with ThreadPoolExecutor(6) as e: X=list(e.map(lambda f: soxr.resample(sf.read(f,dtype='float32')[0],48000,16000),fs))
        X=[(x-x.mean())/(x.std()+1e-7) for x in X]; n=max(map(len,X)); X=torch.tensor(np.stack([np.pad(x,(0,n-len(x))) for x in X]),dtype=torch.float16); o=[]
        with torch.no_grad():
            for a in range(0,len(X),16):
                for b in s.m(X[a:a+16].cuda()).logits.argmax(2).tolist(): o.append(sum(s.name[q][0]=='t' for i,q in enumerate(b) if s.name[q]!='<pad>' and (i==0 or b[i-1]!=q)))
        return np.array(o)
def real(u): return dict(zip(K,lo+np.clip(u,0,1)*(hi-lo)))
if __name__=='__main__':
    ear=Ear(sys.argv[2]); seed=int(sys.argv[5]) if len(sys.argv)>5 else 3; P=phrases(77+seed,16); n=len(K); start=(np.array([C.T1[k] for k in K])-lo)/(hi-lo); m=start.copy(); s=.18; D=np.ones(n); lam=10; w=np.log(5.5)-np.log(np.arange(1,6)); w/=w.sum(); mu=1/(w**2).sum(); cs=(mu+2)/(n+mu+5); ds=1+cs; cc=4/(n+4); c1=2/((n+1.3)**2+mu)*(n+2)/3; cm=min(1-c1,2*(mu-2+1/mu)/((n+2)**2+mu)*(n+2)/3); ps=np.zeros(n); pc=np.zeros(n); chi=n**.5*(1-1/(4*n)); g=np.random.default_rng(seed); t=time.time(); log=[]; words=Words(sys.argv[6]) if len(sys.argv)>6 else None; need=heard(ear,[real(start)],P,['s'],words=words)[1].sum() if words else 0
    for r in range(ROUNDS):                                                # evolution with a step per number (sep-CMA-ES)
        z=g.standard_normal((lam,n)); u=m+s*D*z; over=((u-np.clip(u,0,1))**2).sum(1); a=heard(ear,[real(x) for x in u],P,[f'r{r}_{i}' for i in range(lam)],words=words); a,h_=a if words else (a,None); a=a.sum(2).mean(1); lost=np.maximum(0,1-h_.sum(1)/need) if words else 0*a; a=a+10*lost; o=np.argsort(a+over)
        y=(w[:,None]*z[o[:5]]).sum(0); m=m+s*D*y; ps=(1-cs)*ps+np.sqrt(cs*(2-cs)*mu)*y; h=np.linalg.norm(ps)/np.sqrt(1-(1-cs)**(2*(r+1)))<(1.4+2/(n+1))*chi; pc=(1-cc)*pc+h*np.sqrt(cc*(2-cc)*mu)*D*y; D=np.sqrt((1-c1-cm)*D**2+c1*pc**2+cm*(w[:,None]*(D*z[o[:5]])**2).sum(0)); s*=np.exp(cs/ds*(np.linalg.norm(ps)/chi-1))
        log.append(float(a.min())); print(f'{r+1:2d} {time.time()-t:4.0f}s faults together: best {a.min():.3f}, middle {np.median(a):.3f}'+(f', t lost {100*lost[o[0]]:.0f}%' if words else ''),' '.join(f'{k[1:]} {v:.3g}' for k,v in real(m).items()),flush=True)
    end=[f'{k[1:]} at its {"lowest" if v<.04 else "highest"}' for k,v in zip(K,np.clip(m,0,1)) if not .04<=v<=.96]; print('ended as far as it was allowed: '+', '.join(end)+'. No judge asked for the opposite, so listen for what that takes away' if end else 'no number ended at its limit')
    json.dump(dict(landed=real(m),limits=end,log=log),open(out+'/landed.json','w'),indent=1)
