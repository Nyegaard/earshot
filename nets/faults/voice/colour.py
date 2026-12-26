"""colour.py fit <rounds> <out.json> [from=landed.json] [only=shelf] | look <name=tune.json> .. : how bright each vowel is against the rest of its own phrase, people and ours, on the same words and notes. Neither the
microphone nor the singer's own colour counts that way. fit moves the first three resonances of every vowel towards what the singers do (Gauss-Newton: every vowel at once, since they don't
touch each other), only as far as four singers agree. The recogniser has no say, so it can tell afterwards whether the vowels are still the ones they should be"""
import sys; from line import *; EDG=np.array([200,350,500,700,1000,1400,2000,2800,4000,5600,8000,11000]); NB=len(EDG)-1; WHO=('1M','2M','3F','4F')
W8=np.array([.5,.7,.8,1,1,1,1.2,1.2,1,.7,.5])
def spec(x,n):
    f=np.lib.stride_tricks.sliding_window_view(np.pad(x,(1024,1024)),2048)[::441]*np.hanning(2048).astype('f'); P=np.abs(np.fft.rfft(f,axis=1))**2; hz=np.fft.rfftfreq(2048,1/44100); E=np.stack([P[:,(hz>=a)&(hz<b)].sum(1) for a,b in zip(EDG,EDG[1:])]); o=[]
    for a,b,ky,w,long,p in notes(n):
        q=E[:,int((a+.15*(b-a))*100):int((a+.85*(b-a))*100)+1]
        if q.shape[1]>2: z=10*np.log10(q.mean(1)+1e-9); o.append((p,z-10*np.log10(10**(z[:4]/10)@np.ones(4))))
        else: o.append((p,None))
    return o
def tones(files,names):
    "-> per phrase [(vowel, bands in dB over its own 200-1000 Hz)]"
    X=as_they_are(files,44100)
    with ThreadPoolExecutor(5) as ex: return list(ex.map(spec,X,names))
def gap(O,Q,names):
    "people minus ours, per vowel: mean over singers of their medians, spread between singers, how many. Against the phrase's mean over the syllables both have"
    D={}
    for n,o,q in zip(names,O,Q):
        k=[j for j in range(min(len(o),len(q))) if o[j][1] is not None and q[j][1] is not None]
        if len(k)<4: continue
        a=np.array([q[j][1]-o[j][1] for j in k]); a-=a.mean(0)
        for j,z in zip(k,a): D.setdefault((o[j][0],I[n]['who']),[]).append(z)
    G={}
    for p in sorted({p for p,_ in D}):
        d=[np.median(D[p,w],0) for w in WHO if len(D.get((p,w),[]))>=4]
        if len(d)>=2: G[p]=(np.mean(d,0),np.std(d,0),sum(len(D.get((p,w),[])) for w in WHO))
    return G
size=lambda g: float(np.sqrt((W8*g**2).sum()/W8.sum()))
def table():
    s=open(ENGINE+'/Source/Phones.cpp',encoding='utf8').read(); return {m[0]:[float(v) for v in m[1].split(',')] for m in re.findall(r'\{ *"(\w+)", *Vowel, *\{([^}]*)\}',s)}
import re
def real(names): return tones([(I[n]['file'],I[n]['a'],I[n]['long']) for n in names],names)
if __name__=='__main__' and sys.argv[1]=='look':
    names=HELD; script(names,H+'/col.txt'); T={'today':{}}; T.update({q.split('=',1)[0]:json.load(open(q.split('=',1)[1])) for q in sys.argv[2:]}); T={k:v.get('landed',v) for k,v in T.items()}; Singers(5).run([(f'{H}/col/{k}',H+'/col.txt',ENGINE+'/shadow.exe',v) for k,v in T.items()],parts=5); Q=real(names); G={k:gap(tones([f'{H}/col/{k}/{n}.wav' for n in names],names),Q,names) for k in T}
    print('people minus ours, dB, phrases kept aside'); [print('%-3s n%4d '%(p,G['today'][p][2]),'   '.join('%s %4.1f'%(k,size(G[k][p][0])) for k in T)) for p in G['today']]; print('all       ','   '.join('%s %4.2f'%(k,np.average([size(G[k][p][0]) for p in G[k]],weights=[G[k][p][2] for p in G[k]])) for k in T))
elif __name__=='__main__':
    ROUNDS=int(sys.argv[2]); LEAVE=('aw',); by={}; WHAT=('c1','c2','c3','shelf'); far=np.array([1.,2.5,3.,7.]); d=np.array([.5,.7,.7,1.5]); DO=[k for k,w in enumerate(WHAT) if w in next((q[5:] for q in sys.argv if q.startswith('only=')),'c1,c2,c3,shelf').split(',')]      # semitones for three resonances, dB for all above 1.1 kHz
    for n in TRAIN: by.setdefault(I[n]['who'],[]).append(n)
    names=[n for w in by for n in random.Random(2).sample(by[w],min(45,len(by[w])))]; script(names,H+'/col.txt'); P=Singers(5); Q=real(names); t0=time.time(); tune=lambda s: {f'{p}.{w}':float(s[p][k]) for p in s for k,w in enumerate(WHAT)}
    def sing(L): P.run([(f'{H}/col/{i}',H+'/col.txt',ENGINE+'/shadow.exe',tune(s)) for i,s in enumerate(L)],parts=2); return [gap(tones([f'{H}/col/{i}/{n}.wav' for n in names],names),Q,names) for i in range(len(L))]
    _g=sing([{}])[0]; VW=[p for p in _g if p not in LEAVE]; NN={p:_g[p][2] for p in VW}; _f=next((q[5:] for q in sys.argv if q.startswith('from=')),None); at={p:np.array(json.load(open(_f))['colour'].get(p,[0]*4)) if _f else np.zeros(4) for p in VW}; B={}; hold={p:1. for p in VW}
    for r in range(ROUNDS+1):
        o=sorted(VW,key=lambda p:-NN[p]); sg={p:(1 if (i%4 in (0,3)) else -1)*(-1)**r for i,p in enumerate(o)}      # half of them up, half down: together, the phrase's own mean would hide it
        L=[at]+([{p:at[p]+d*e*sg[p]*np.eye(4)[k] for p in VW} for k in DO for e in (1,-1)] if r<ROUNDS else []); G=sing(L); N={p:G[0][p][2] for p in VW}
        for p in VW:
            g,sd,_=G[0][p]; c=size(g)+.02*float(((at[p]/far)**2).sum())
            if p not in B or c<B[p][0]: B[p]=(c,at[p].copy(),g,1/(1+sd/3),np.stack([(G[1+2*i][p][0]-G[2+2*i][p][0])/(2*d[k]*sg[p]) for i,k in enumerate(DO)],1) if r<ROUNDS else None); hold[p]=max(.3,hold[p]/2)
            else: hold[p]*=5
            _,x,g,w,J=B[p]
            if J is not None: w=w*np.sqrt(W8); A=J*w[:,None]; lam=np.diag((2.5/far[DO])**2); s=np.linalg.solve(A.T@A+lam+hold[p]*np.diag(np.diag(A.T@A)+1),-A.T@(g*w)-lam@x[DO]); at[p]=x.copy(); at[p][DO]=np.clip(x[DO]+np.clip(s,-.6*far[DO],.6*far[DO]),-far[DO],far[DO])
        print(f'round {r} {time.time()-t0:4.0f}s  apart {np.average([B[p][0] for p in VW],weights=[N[p] for p in VW]):.2f} dB  ',' '.join('%s %.1f'%(p,B[p][0]) for p in VW),flush=True); json.dump(dict(landed=tune({p:B[p][1] for p in VW}),colour={p:[round(float(v),2) for v in B[p][1]] for p in VW}),open(sys.argv[3],'w'),indent=1)
    print('landed',{p:[round(float(v),1) for v in B[p][1]] for p in VW})
