"""the voice's own judges on top of judges.py (which only hears): what the phrases are, who sings them, and who is asked"""
import random,subprocess,time,importlib.util; from judges import *; _s=importlib.util.spec_from_file_location('sung_pairs',PAIRS+'/pairs.py'); pairs=importlib.util.module_from_spec(_s); _s.loader.exec_module(pairs)      # not ../pairs.py
H=OUT; I=pairs.items(); ALL=list(I); HELD=[n for n in ALL if pairs.held(I[n])]; TRAIN=[n for n in ALL if n not in set(HELD)]
KIND={'t':'t','k':'k','p':'p','s':'s','z':'s','sh':'s','ch':'s','jh':'s','d':'d','g':'d','b':'d','f':'f','th':'f','v':'f','dh':'f','h':'f','m':'n','n':'n','ng':'n','l':'l','r':'l','w':'l','y':'l'}
def script(names,to,extra=('knob ahead 1',)): pairs.script({n:I[n] for n in names},to,extra)
class Singers:
    "a pool of engine processes. todo: [(folder, script file, exe, tune)]"
    def __init__(s,n=6): s.p=ThreadPoolExecutor(n)
    def run(s,jobs,parts=2,vol=-21):
        def one(q): d,f,exe,t,k=q; r=subprocess.run([exe,f,d,f'{k}/{parts}','--set',f'volume={vol}'],env=dict(os.environ,EV_TUNE=t),capture_output=True,text=True); assert r.returncode==0,(d,r.stderr[-300:])
        J=[]
        for d,f,exe,tune in jobs:
            os.makedirs(d,exist_ok=True); t=d+'/tune.txt'; open(t,'w').write('\n'.join(f'{k} {v:.6g}' for k,v in tune.items())+'\n'); J+=[(d,f,exe,t,k) for k in range(parts)]
        list(s.p.map(one,J))
def windows(names):
    "[(clip, kind, from second, to second)] of every consonant"
    return [(i,KIND[p['p']],p['at']-.09,p['at']+.11) for i,n in enumerate(names) for p in I[n]['ph'] if p['p'] in KIND and p['at']>.1]
class Ear:
    def __init__(s): s.m=load(FAULTS+'/written.pt')
class Near:
    def __init__(s,R,kinds,dims=48,k=5):
        "R [sounds, thoughts] of people, kinds: list of names"
        torch.manual_seed(1); s.k=k; s.sd=R.std(0)+1e-3; s.m={}; K=np.array(kinds)
        for q in sorted(set(kinds)):
            i=np.where(K==q)[0]
            if len(i)<30: continue
            A=R[torch.tensor(i).cuda()]/s.sd; mu=A.mean(0); d=min(dims,len(i)//3); U,z,V=torch.pca_lowrank(A-mu,d,niter=6); sc=z/len(i)**.5; r=(A-mu)@V/sc; D=torch.cdist(r,r); D.fill_diagonal_(1e9); s.m[q]=(mu,V,sc,r,float(D.topk(k,largest=False).values.mean()))
    def __call__(s,X,kinds):
        "-> per sound: distance to its nearest people, 1 = as far as people are from each other"
        o=np.full(len(kinds),np.nan); K=np.array(kinds)
        for q,(mu,V,sc,r,own) in s.m.items():
            i=np.where(K==q)[0]
            if len(i): o[i]=(torch.cdist((X[torch.tensor(i).cuda()]/s.sd-mu)@V/sc,r).topk(s.k,largest=False).values.mean(1)/own).cpu().numpy()
        return o
GV={'iy':'i','ih':'i','ee':'e','ey':'e','eh':'e','ae':'a','a':'a','aa':'a','ah':'a','ao':'o','o':'o','ow':'o','uh':'u','uw':'u'}
def vowels(names):
    W=[]
    for i,n in enumerate(names):
        P=I[n]['ph']
        for a,b in zip(P,P[1:]):
            if a['p'] in GV and b['at']-a['at']>.18: W.append((i,'V'+GV[a['p']],a['at']+.02,min(b['at']-.05,a['at']+.35)))
    return W
_have=lambda f: np.load(H+'/'+f) if os.path.exists(H+'/'+f) else None; _Q=_have('quiet.npz'); as_they_are=many      # prepare.py makes these
_N={}; MIC=1; _M=_have('mic.npz')
def _mic(x):
    "ours as the recordings' microphone would have heard today's engine. One fixed curve: a candidate's own change of tone stays in"
    if not MIC or _M is None: return x
    n=1<<int(np.ceil(np.log2(len(x)))); Z=np.fft.rfft(x,n); y=np.fft.irfft(Z*10**(np.interp(np.fft.rfftfreq(n,1/44100),_M['hz'],_M['db'])/20),n)[:len(x)].astype('f'); return y*np.float32(.1/np.sqrt(np.dot(y,y)/len(y)))
def room(name,n):
    "one fixed piece of quiet per phrase, loudness 1 = as loud as the singing"
    if name not in _N:
        q,l=_Q[I[name]['who']][:-1],_Q[I[name]['who']][-1]; g=np.random.default_rng(sum(map(ord,name))); M=1<<20; z=np.fft.rfft(g.standard_normal(M,dtype='f')); f=np.interp(np.linspace(0,1,len(z)),np.linspace(0,1,1025),np.sqrt(q/l)); _N[name]=np.fft.irfft(z*f)[:44100*16].astype('f')
    return _N[name][:n]
def many(fl,rate):
    "ours get the quiet background of the same singer's recordings, so that nobody is judged by how silent the room was. Same noise for the same phrase"
    X=as_they_are(fl,rate)
    if isinstance(fl[0],tuple) or rate!=44100 or _Q is None: return X
    return [_mic(x+np.float32(np.sqrt(np.dot(x,x)/len(x)))*room(f.split('/')[-1][:-4],len(x))) for f,x in zip(fl,X)]
class Judges:
    def __init__(s,words=True):
        s.e=Ear(); s.w=WordEar() if words else None; p=H+'/people.pt'
        if not os.path.exists(p):
            W=windows(ALL)+vowels(ALL); O=s.hear(many([(I[n]['file'],I[n]['a'],I[n]['long']) for n in ALL],44100),W)[0]; torch.save(dict(O=O.half().cpu(),k=[w[1] for w in W],who=[I[ALL[w[0]]]['who'] for w in W],held=[ALL[w[0]] in set(HELD) for w in W]),p)
        d=torch.load(p,weights_only=False); s.people=d; q=np.array([not h for h in d['held']]); s.near=Near(d['O'][torch.tensor(np.where(q)[0])].float().cuda(),[k for k,z in zip(d['k'],q) if z])
    def __call__(s,files,names):
        "files: [candidates][phrases]. -> dict of arrays [candidates, phrases]"
        C,N=len(files),len(names); fl=[f for q in files for f in q]; X=many(fl,44100); W1=windows(names)+vowels(names); W=[(i+c*N,*q) for c in range(C) for i,*q in W1]; O,T=s.hear(X,W); k=[w[1] for w in W]; d=s.near(O,k); ph=np.array([w[0] for w in W]); K=np.array(k)
        def per(v,sel): return np.bincount(ph[sel],np.nan_to_num(v[sel]),C*N).reshape(C,N)/np.maximum(1,np.bincount(ph[sel],minlength=C*N).reshape(C,N))
        tk=np.isin(K,list('tkps')); con=np.char.str_len(K.astype(str))==1; R=dict(faults=per(T@np.array([1,1,1,1,1,1,2,1]),tk),click=per(T[:,0],tk),swallowed=per(T[:,6],tk),near=per(d,con),near_t=per(d,K=='t'),near_tkps=per(d,tk),near_rest=per(d,con&~tk),vowel=per(d,~con),has_t=np.tile([any(q[0]==i and q[1]=='t' for q in W1) for i in range(N)],(C,1)))
        if s.w: R['heard']=s.heard(s.w.lp(many(fl,16000)),names*C).reshape(C,N)
        return R
    def heard(s,LP,names):
        o=np.zeros(len(LP)); cs=[s.w.at[c] for c in s.w.C]
        for j,(z,n) in enumerate(zip([z.cpu().numpy() for z in LP],names)):
            v=[np.exp(z[max(0,int((p['at']+.23)/.02)):int((p['at']+.23)/.02)+8,s.w.at[p['p']]].max()) for p in I[n]['ph'] if p['p'] in 'tkps']; o[j]=np.mean(v) if v else np.nan
        return o
    @torch.no_grad()
    def hear(s,X,win,size=20):
        "thoughts and faults in windows"
        O=torch.zeros(len(win),4224,device='cuda'); F=np.zeros((len(win),8)); by={}
        for j,(i,*_) in enumerate(win): by.setdefault(i,[]).append(j)
        for i,x,L in batches(X,size):
            k,p=s.e.m.thoughts(x); k=k[:,:2112]; p=p[:,:8].sigmoid(); js=[(b,j) for b,q in enumerate(i) for j in by.get(int(q),())]
            if not js: continue
            B=torch.tensor([b for b,_ in js]).cuda(); T=k.shape[2]; a=torch.tensor([min(T-2,max(0,int(win[j][2]*44100/220))) for _,j in js]).cuda(); e=torch.maximum(torch.tensor([min(T,max(2,int(win[j][3]*44100/220))) for _,j in js]).cuda(),a+2); n=(e-a)[:,None]; J=torch.tensor([j for _,j in js]).cuda()
            cum=lambda z: torch.nn.functional.pad(z.double().cumsum(2),(1,0)); c=cum(k); m=(c[B,:,e]-c[B,:,a])/n; c=cum(k**2); v=(c[B,:,e]-c[B,:,a])/n-m*m; O[J]=torch.cat([m,v.clamp(min=0).sqrt()],1).float(); c=cum(p); F[J.cpu().numpy()]=((c[B,:,e]-c[B,:,a])/n).cpu().numpy()
        return O,F/USUAL
ED=np.geomspace(100,16000,31); mid=np.sqrt(ED[:-1]*ED[1:])
def ltas(X):
    o=[]
    for x in X: n=1<<int(np.ceil(np.log2(len(x)))); c=np.r_[0,np.cumsum(np.abs(np.fft.rfft(x,n))**2)]; e=np.diff(c[(ED*n/44100).astype(int)]); o.append(e/c[-1])
    return 10*np.log10(np.mean(o,0)+1e-12)
def eq(x,d): n=1<<int(np.ceil(np.log2(len(x)))); y=np.fft.irfft(np.fft.rfft(x,n)*10**(np.interp(np.fft.rfftfreq(n,1/44100),mid,d)/20),n)[:len(x)]; return (y*.1/np.sqrt((y**2).mean())).astype('f')
class Four:
    "Judges + VocalSet's vowels + the listener's taste in throats (learned from the Throng picks)"
    def __init__(s,words=True): s.J=Judges(words); s.L=load(FAULTS+'/liked.pt'); v=np.load(H+'/vocalset.npz'); s.N=Near(torch.tensor(v['O']).float().cuda(),[str(q) for q in v['k']])
    @torch.no_grad()
    def __call__(s,files,names):
        R=s.J(files,names)
        if isinstance(files[0][0],tuple): return R
        C,N=len(files),len(names); X=as_they_are([f for c in files for f in c],44100); X=[x+np.float32(np.sqrt(np.dot(x,x)/len(x)))*room(f.split('/')[-1][:-4],len(x)) for f,x in zip([f for c in files for f in c],X)]; W1=vowels(names); W=[(i+c*N,*w) for c in range(C) for i,*w in W1]; by={}; O=torch.zeros(len(W),4224,device='cuda'); l=np.zeros(C*N)
        for j,(i,*_) in enumerate(W): by.setdefault(i,[]).append(j)
        O=s.J.hear(X,W)[0]
        for i,x,L in batches(X,20):
            p=s.L(x)[:,8]
            for b,q in enumerate(i): l[q]=p[b,:L[b]//220].mean().item()
        d=s.N(O,[w[1][1] for w in W]); ph=np.array([w[0] for w in W]); R['vocalset']=np.bincount(ph,np.nan_to_num(d),C*N).reshape(C,N)/np.maximum(1,np.bincount(ph,minlength=C*N).reshape(C,N)); R['liked']=l.reshape(C,N); return R
class Flat:
    "Four, but every candidate is first brought back to the long-term tone of the first one: a judge cannot be bought with a darker or brighter sound. 'tone': how far it had strayed, dB rms between 700 Hz and 10 kHz"
    def __init__(s): s.f=Four(); s.J=s.f.J
    def __call__(s,files,names):
        global as_they_are
        if isinstance(files[0][0],tuple): return s.f(files,names)
        real=as_they_are; N=len(names); fl=[f for c in files for f in c]; X=real(fl,44100); L=[ltas(X[i*N:i*N+N]) for i in range(len(files))]; D=[np.clip(L[0]-l,-15,15) for l in L]
        with ThreadPoolExecutor(5) as p: X=list(p.map(lambda i: eq(X[i],D[i//N]) if i>=N else X[i],range(len(X)))); Y=list(p.map(lambda x: soxr.resample(x,44100,16000).astype('f'),X))
        as_they_are=lambda q,rate: X if rate==44100 else Y
        try: R=s.f(files,names)
        finally: as_they_are=real
        k=(mid>700)&(mid<10000); R['tone']=np.array([[np.sqrt((d[k]**2).mean())]*N for d in D]); return R
