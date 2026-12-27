"""people.py <lines folder> : measures every real singer's lines once -> people.json, and says what is normal and how far singers differ from each other.
grouped() makes one row of numbers per singer, for people and for a synth that sang the same lines: the middle of each number, and what only shows across lines (louder against softer, one vowel against the others), where no microphone counts"""
import sys,json,collections,numpy as np; from concurrent.futures import ProcessPoolExecutor; from measure import job,NAMES
ALSO=('vibrato','drift','jitter','shimmer','held','loudness','brightness flutter','slow')
SKIP=('broken','why','key','level')
def grouped(I,M,names):
    "names may end in ~ -> {thing: {singer: value}}"
    T=collections.defaultdict(lambda: collections.defaultdict(list)); G=collections.defaultdict(dict); base=lambda n: n.rstrip('~')
    for n in names:
        i=I[base(n)]
        if 'messa' in i['style']: continue
        for k,v in M[n].items():
            if k in SKIP or not np.isfinite(v): continue
            if k.startswith('held') and 'fast' in i['style']: continue
            if i['kind']=='long' and k.startswith(ALSO): k+=', long note'          # one held note and the notes of a tune are different things: a short note cannot show an even vibrato
            T[k][i['who']].append(v)
        G[i['who'],i['style'].split('/')[0],i['style'].split('/')[1].split('_')[0]].setdefault('v',{}).setdefault(i['vowel'],{})[i['style'].split('_')[-1] if '_' in i['style'].split('/')[1] else i['style'].split('/')[1]]=M[n]
    for (w,_,_),q in G.items():
        q=q['v']
        for v,d in q.items():
            if 'forte' in d and 'piano' in d and 'tone 2-3.5k' in d['forte'] and 'tone 2-3.5k' in d['piano']:
                T['forte: louder dB'][w].append(d['forte']['level']-d['piano']['level'])
                for b in NAMES[:4]: T['forte: more '+b][w].append(d['forte']['tone '+b]-d['piano']['tone '+b])
        for st in {s for d in q.values() for s in d}:
            H={v:d[st] for v,d in q.items() if st in d and 'tone 1-2k' in d[st]}
            if len(H)<4: continue
            for b in NAMES[:4]:
                m=np.mean([h['tone '+b] for h in H.values()])
                for v,h in H.items(): T[f'vowel {v}: {b}'][w].append(h['tone '+b]-m)
            m=np.mean([h['level'] for h in H.values()])
            for v,h in H.items(): T[f'vowel {v}: level'][w].append(h['level']-m)
    return {k:{w:float(np.median(v)) for w,v in q.items()} for k,q in T.items()}
DEPENDS=('jitter cents','shimmer dB','loudness flutter dB','brightness flutter dB','drift cents','slow swell dB')
def at_depth(I,M,names,sex):
    """these grow with the vibrato (a singer without any is as steady as a machine), so what is normal depends on how deep ours is. -> {thing: f(cents) -> (middle, spread)}, from single lines with about that much"""
    o={}
    for kind in ('tune','long'):
        N=[n for n in names if I[n]['kind']==kind and I[n]['sex']==sex and 'messa' not in I[n]['style'] and 'fast' not in I[n]['style'] and 'vibrato cents' in M[n]]; v=np.array([M[n]['vibrato cents'] for n in N])
        for k in DEPENDS:
            y=np.array([M[n].get(k,np.nan) for n in N]); ok=~np.isnan(y)
            if ok.sum()<20: continue
            def f(c,v=v[ok],y=y[ok]):
                w=np.exp(-.5*((np.log(v+8)-np.log(max(0,c)+8))/.3)**2); i=np.argsort(y); q=np.cumsum(w[i])/w.sum(); a,m,b=(y[i][min(len(i)-1,np.searchsorted(q,z))] for z in (.16,.5,.84)); return float(m),float(max((b-a)/2,.15*abs(m),1e-3))
            o[k+(', long note' if kind=='long' else '')]=f
    return o
def normal(T,sex):
    "-> {thing: (middle, spread between singers)}"
    o={}
    for k,q in T.items():
        v=np.array([x for w,x in q.items() if w[0]==sex])
        if len(v)>=5: m=np.median(v); o[k]=(float(m),float(max(1.4826*np.median(np.abs(v-m)),.6*v.std(),1e-3)))
    return o
if __name__=='__main__':
    O=sys.argv[1]; I=json.load(open(O+'/index.json')); N=list(I)
    with ProcessPoolExecutor(5) as p: M=dict(zip(N,p.map(job,[(I[n]['file'],I[n]['a'],I[n]['long'],I[n]['notes']) for n in N],chunksize=8)))
    json.dump(M,open(O+'/people.json','w')); print(len(M),'measured,',sum('broken' in m for m in M.values()),'broken')
    T=grouped(I,M,N); f,m=normal(T,'f'),normal(T,'m')
    for k in sorted(set(f)|set(m)): print('%-26s'%k,'   '.join('%s %7.2f ±%5.2f'%(n,*q.get(k,(np.nan,np.nan))) for n,q in (('women',f),('men',m))))
