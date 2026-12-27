"""sing.py : sings a set of lines with many candidates and judges them, without filling the disk. Used by feel.py and the rest"""
import os,sys,glob,json,shutil,subprocess,threading,numpy as np,torch; from concurrent.futures import ProcessPoolExecutor,ThreadPoolExecutor
from measure import job,read; from people import grouped,normal,at_depth; from table import own
from ears import Thoughts,Vowel,Near,windows,per,loud,load,HERE,batches
SING=os.environ.get('SUNG_EXE') or sys.exit('SUNG_EXE: the program that sings lines.tsv with jobs.tsv'); BIN=os.path.dirname(SING); THROATS=sorted(glob.glob(os.environ.get('SUNG_THROATS') or BIN+'/throat?.bin'))[:8]
def numbers():
    o={}
    for l in subprocess.run([SING,'--numbers'],capture_output=True,text=True).stdout.splitlines():
        q=l.split('\t') if '\t' in l else l.split(); o[q[0]]=tuple(map(float,q[1:4]))
    return o
ED=np.geomspace(100,16000,31); mid=np.sqrt(ED[:-1]*ED[1:])
def ltas(X):
    o=[]
    for x in X: n=1<<int(np.ceil(np.log2(len(x)))); c=np.r_[0,np.cumsum(np.abs(np.fft.rfft(x,n))**2)]; e=np.diff(c[(ED*n/44100).astype(int)]); o.append(e/c[-1])
    return 10*np.log10(np.mean(o,0)+1e-12)
def eq(x,d): n=1<<int(np.ceil(np.log2(len(x)))); return loud(np.fft.irfft(np.fft.rfft(x,n)*10**(np.interp(np.fft.rfftfreq(n,1/44100),mid,d)/20),n)[:len(x)])
class Stage:
    def __init__(s,O,lines,workers=5,nets=True):
        s.O=O; s.I=json.load(open(O+'/index.json')); s.P=json.load(open(O+'/people.json')); s.lines=lines; s.names=[l.split('\t')[0] for l in open(lines)]; s.p=ProcessPoolExecutor(workers); s.t=ThreadPoolExecutor(4); s.sex=np.array([s.I[n.rstrip('~')]['sex'] for n in s.names]); s.base=None; s.f=[n for n in s.names if not n.endswith('~')]; s.nets=nets and bool(s.f)
        if s.nets:
            d=torch.load(O+'/ears.pt',weights_only=False); t=np.where(~d['held'])[0]; A=d['O'].float()[torch.tensor(t)].cuda(); W=[d['W'][i] for i in t]; s.think=Thoughts(); s.vowel=Vowel(A,W); s.near=Near(A,W,[d['who'][i] for i in t]); s.taste=load(os.path.dirname(HERE)+'/liked.pt'); s.J={**s.I,**{n:s.I[n] for n in s.f}}; s.W=windows(s.I,s.f)
        st={s.I[n.rstrip('~')]['style'].split('_')[0] for n in s.names}; q=[n for n,i in s.I.items() if not i['held'] and i['style'].split('_')[0] in st]; T=grouped(s.I,s.P,q); s.normal={x:{**normal(T,x),'depends':at_depth(s.I,s.P,q,x)} for x in 'fm'}       # normal: everybody who sang this kind of line, not only those whose lines are copied
    def halves(s): return {t:q for t in (False,True) if (q:=[n for n in s.names if n.endswith('~')==t])}
    def sing(s,D,cands):
        shutil.rmtree(D,ignore_errors=True); os.makedirs(D)
        with open(D+'/jobs.tsv','w',newline='\n') as f:
            for i,c in enumerate(cands): open(f'{D}/{i}.txt','w',newline='\n').write(''.join(f'{k} {v:.6g}\n' for k,v in c.items())); f.write(f'{D}/{i}\t{D}/{i}.txt\n')
        r=subprocess.run([SING,s.lines,D+'/jobs.tsv',*THROATS],capture_output=True,text=True)
        if r.returncode: print('the singer said',r.returncode,r.stdout[-400:],r.stderr[-300:],flush=True)
    def ears(s,D,n):
        "-> per candidate and sex: is it still the vowel, how far from people, the taste. each candidate brought back to the tone of the very first"
        o=[]
        for i in range(n):
            X=list(s.t.map(lambda q: loud(read(f'{D}/{i}/{q}.wav')),s.f)); L=ltas(X)
            if s.base is None: s.base=L
            d=np.clip(s.base-L,-15,15); X=list(s.t.map(lambda x: eq(x,d),X)); Z=s.think(X,s.W); v=s.vowel(Z); v=v[np.arange(len(v)),['aeiou'.index(w[1]) for w in s.W]]; r=s.near(Z,s.W); q=np.zeros(len(X))
            with torch.no_grad():
                for j,x,N in batches(X,16):
                    y=s.taste(x)[:,8]
                    for b,k in enumerate(j): q[k]=y[b,:N[b]//220].mean().item()
            sx=np.array([w[2] for w in s.W]); fs=np.array([s.I[n]['sex'] for n in s.f]); k=(mid>700)&(mid<10000); o.append({x:dict(right=float(v[sx==x].mean()),near=float(r[sx==x].mean()),taste=float(q[fs==x].mean()),strayed=float(np.sqrt((d[k]**2).mean()))) for x in 'fm'})
        return o
    def measured(s,D,n):
        F=[(i,q) for i in range(n) for q in s.names]; R=list(s.p.map(job,[(f'{D}/{i}/{q}.wav',None,None,s.I[q.rstrip('~')]['notes'],True) for i,q in F],chunksize=12)); o=[]
        for i in range(n):
            M={q:R[i*len(s.names)+j] for j,q in enumerate(s.names)}; bad=sum('broken' in m for m in M.values()); T={t:grouped(s.I,M,q) for t,q in s.halves().items()}; o.append({x:dict(broken=bad,**{k:float(np.median([v for w,v in T[t][k].items() if w[0]==x])) for t in T for k in T[t] if own(k)==t and any(w[0]==x for w in T[t][k])}) for x in 'fm'})
        return o
    def judge(s,D,n):
        m=s.measured(D,n)
        if s.nets:
            for a,b in zip(m,s.ears(D,n)): [a[x].update(b[x]) for x in 'fm']
        return m
    def all(s,cands,tag='a',chunk=8,say=False):
        "sings the next lot while the last one is judged"
        out=[]; L=[cands[k:k+chunk] for k in range(0,len(cands),chunk)]; D=lambda k: f'{s.O}/tmp/{tag}{k%2}'; th=None; s.sing(D(0),L[0])
        for k,l in enumerate(L):
            if k+1<len(L): th=threading.Thread(target=s.sing,args=(D(k+1),L[k+1])); th.start()
            out+=s.judge(D(k),len(l)); 
            if k+1<len(L): th.join()
            if say: print(len(out),'of',len(cands),flush=True)
        for k in (0,1): shutil.rmtree(D(k),ignore_errors=True)
        return out
