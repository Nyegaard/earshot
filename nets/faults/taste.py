"""taste.py <in.pt> <out.pt> <vowels folder> [throng out folder] : writes what the listener LIKES into the net, as an answer of its own next to the eight faults.

Likes come as comparisons, so that is what is learned: a direction in the net's thoughts in which the picked take lies further than the one it was
picked from. Solved, not trained (convex), and written in as one more channel (implant.py). It is only a direction. How far to go along it nobody
has said, and every pick was made in the context of all that was wrong and right with the voice on that day."""
import sys, json, re, collections, numpy as np, soundfile as sf, soxr, torch; from concurrent.futures import ThreadPoolExecutor; from net import load,Net; R=44100
#   better, worse, how sure, where from
LIKES=[('t100','s000',1.,'throng-2'),('t100','o100',1.,'throng-2'),('s000','m100',.5,'throng-1, a lean')]
def read(f,k=None,n=1):
    x,r=sf.read(f,dtype='float32',always_2d=True); 
    if k is not None: e=(len(x)-(n-1)*r)//n; x=x[k*(e+r):k*(e+r)+e]
    x=soxr.resample(x.mean(1),r,R); return x/max(1e-6,np.sqrt((x**2).mean()))*.1
@torch.no_grad()
def think(m,x):
    "the mean of all thoughts while there is sound"
    x=torch.tensor(x,dtype=torch.float32)[None].cuda(); k,_=m.thoughts(x); T=k.shape[2]; e=torch.nn.functional.avg_pool1d(torch.nn.functional.pad(x[:,None]**2,(110,2205)),220,220)[0,0,:T]; e=torch.nn.functional.pad(e,(0,T-len(e))); w=(e>e.max()*1e-3).float(); return (k[0]*w).sum(1)/w.sum().clamp(1)
def solve(D,c,sd,like=.02,steps=80):
    "D [comparisons, thoughts]: better minus worse"
    X=(D/sd).float(); w=torch.zeros(X.shape[1],device='cuda',requires_grad=True); o=torch.optim.LBFGS([w],1.,steps,history_size=12,line_search_fn='strong_wolfe')
    def f(): o.zero_grad(); l=(torch.nn.functional.softplus(-X@w)*c).sum()/c.sum()+like*w.pow(2).sum(); l.backward(); return l
    o.step(f); return w.detach()/sd
@torch.no_grad()
def write(m,v,room=400.):
    "one more channel that every block adds its part to, and one more answer that reads it"
    s=m.state_dict(); C=s['i.weight'].shape[0]; K=s['o.weight'].shape[0]; t={}
    for k,x in s.items():
        ax=dict(fill=0.); d=None
        if k in('i.weight','i.bias','n.weight','n.bias','n.running_mean','n.running_var') or re.fullmatch(r'b\.\d+\.(n\.(weight|bias|running_mean|running_var)|b\.(weight|bias))',k): d=0
        if re.fullmatch(r'b\.\d+\.a\.weight',k) or k=='o.weight': d=1
        f=1. if k=='n.weight' else room if k=='n.bias' else 1-1e-5 if k=='n.running_var' else 1. if k.endswith('running_var') else 0.
        if d is not None: z=list(x.shape); z[d]=1; x=torch.cat([x,torch.full(z,f,device=x.device,dtype=x.dtype)],d)
        t[k]=x.clone()
    for i in range(10): t[f'b.{i}.b.weight'][C,:,0]=v[i*192:(i+1)*192]
    row=torch.zeros(1,C+1,1,device=v.device); row[0,C,0]=1.; row[0,:C,0]=v[1920:1920+C]; t['o.weight']=torch.cat([t['o.weight'],row]); t['o.bias']=torch.cat([s['o.bias'],torch.tensor([-room],device=v.device)]); n=Net(k=K+1,e=C+1-192).to(v.device).eval(); n.load_state_dict(t); return n
def rounds(folder):
    "the real clips: name, {take: sound}"
    o=[]
    for d in ('listen-open','listen-matched'):
        for l in open(f'{folder}/{d}/answers.txt',encoding='utf8'):
            if ':' in l: f,t=l.strip().split(':',1); q=[re.sub(r'^\s*\d+\s+','',x).strip() for x in t.split(',')]; o.append((d,f,{n:read(f'{folder}/{d}/{f}.wav',k,len(q)) for k,n in enumerate(q)}))
    return o
if __name__=='__main__':
    m=load(sys.argv[1]); F=sys.argv[3]; J=json.load(open(F+'/vowels.json')); P=J['phrases']; B=J['throats']
    with ThreadPoolExecutor(8) as e: X=dict(zip([(p['id'],b) for p in P for b in B],e.map(lambda q: read(f'{F}/{q[1]}/{q[0]}.wav'),[(p['id'],b) for p in P for b in B])))
    Z={k:think(m,x) for k,x in X.items()}; sd=torch.stack(list(Z.values())).std(0)+.01
    def lessons(ps): return torch.stack([Z[p['id'],a]-Z[p['id'],b] for p in ps for a,b,_,_ in LIKES]),torch.tensor([c for p in ps for _,_,c,_ in LIKES],device='cuda')
    def exam(v,ps): return ' '.join(f"{a}>{b} {np.mean([float((Z[p['id'],a]-Z[p['id'],b])@v)>0 for p in ps]):.2f}" for a,b,_,_ in LIKES)+f" | the pick first of three {np.mean([max(('s000','t100','o100'),key=lambda b: float(Z[p['id'],b]@v))=='t100' for p in ps]):.2f} ({len(ps)})"
    man,lady=[[p for p in P if p['body']==b] for b in ('man','woman')]; print('taught on him, asked about her:',exam(solve(*lessons(man),sd),lady)); print('taught on her, asked about him:',exam(solve(*lessons(lady),sd),man)); v=solve(*lessons([p for p in P if not p['held']]),sd); print('new phrases:',exam(v,[p for p in P if p['held']]))
    for c in ('choir',): print('one alone, asked about choirs:',exam(solve(*lessons([p for p in P if not p[c]]),sd),[p for p in P if p[c]]))
    G=rounds(sys.argv[4]) if len(sys.argv)>4 else []
    for name,w in (('all',v),('never her',solve(*lessons(man),sd)),('never him',solve(*lessons(lady),sd))):
        for d,f,t in G: s={n:float(think(m,x)@w) for n,x in t.items()}; b=max(s.values()); print(f'{name:10s} {d[7:]:8s} {f[8:]:16s}',' '.join(f'{n}: {q-b:+.2f}' for n,q in sorted(s.items(),key=lambda q:-q[1])))
    v=solve(*lessons(P),sd); g=np.mean([float((Z[p['id'],'t100']-Z[p['id'],'s000'])@v) for p in P]); v=v/g; print('how far along (scan 0, pick 1):',' '.join(f"{b} {np.mean([float((Z[p['id'],b]-Z[p['id'],'s000'])@v) for p in P]):+.2f}" for b in B)); n=write(m,v); torch.save(n.state_dict(),sys.argv[2])
    with torch.no_grad(): x=torch.tensor(X[P[0]['id'],'t100'])[None].cuda(); k,o=m.thoughts(x); q=n(x); print("the answer lies between %.0f and %.0f from moment to moment; "%(float(q[:,8].min()),float(q[:,8].max()))+"written as meant to within %.1e, faults untouched to within %.1e"%(float((q[:,8]-torch.einsum('bkt,k->bt',k,v)).abs().max()),float((q[:,:8]-o).abs().max())))
