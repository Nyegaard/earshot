"""ringfit.py <lines folder> <base.json> <out.json> <throat number> [rounds=6] : his ring. Climbs only the numbers that are his alone, towards the bands of the men who sang the same lines, soft and loud apart, so that soft singing stays soft"""
import sys,json; from sing import *; from ring import bands,fileband,B
KEYS={'swingHim':(.8,1.8),'skewHim':(0.,.95),'zipHim':(0.,1.2),'behindHim':(0.,.35),'lagHim':(.5,1.6),'thickHim':(1.5,4.5)}
if __name__=='__main__':
    O,f,out,th=sys.argv[1:5]; arg=lambda k,d: next((a[len(k)+1:] for a in sys.argv if a.startswith(k+'=')),d); L={**json.load(open(f))['landed'],'throat':float(th)}; I=json.load(open(O+'/index.json'))
    q=[l for l in open(O+'/feel-follow.tsv') if I[l.split('\t')[0].rstrip('~')]['sex']=='m']; g=O+'/ringfit.tsv'; open(g,'w',newline='\n').writelines(q); s=Stage(O,g,nets=False); D=f'{O}/tmp/ringfit{os.getpid()}'       # its own folder: two runs in one folder spoil each other
   
    eff=np.array([s.I[n.rstrip('~')]['effort'] for n in s.names]); who=np.array([s.I[n.rstrip('~')]['who'] for n in s.names]); G={'soft':eff<.4,'loud':eff>=.6,'rest':(eff>=.4)&(eff<.6)}; G={k:v for k,v in G.items() if v.sum()>4}; print({k:(int(v.sum()),len(set(who[v]))) for k,v in G.items()},flush=True)
    R=np.array([bands(read((i:=s.I[n.rstrip('~')])['file'],i['a'],i['long'])) for n in s.names]); mean=lambda Z,m: np.median([Z[m&(who==w)].mean(0) for w in sorted(set(who[m]))],0); T={k:mean(R,m) for k,m in G.items()}; N=numbers(); w=np.array([1,1,1,1.5,1.5,1,.8,.6,.4,.2])
    def sung(C): s.sing(D,C); o=[{k:mean(np.array(list(s.p.map(fileband,[f'{D}/{i}/{n}.wav' for n in s.names],chunksize=8))),m) for k,m in G.items()} for i in range(len(C))]; shutil.rmtree(D,ignore_errors=True); return o
    def cost(o): return sum((w*np.clip(np.abs(o[k]-T[k])-1.5,0,12)**2).sum() for k in G)/len(G)/w.sum()
    K=list(KEYS); lo,hi=np.array(list(KEYS.values())).T; m=np.array([L.get(k,N[k][0]) for k in K]); sd=(hi-lo)*.25; r=np.random.default_rng(3); LEAVES=1.5; t0=np.array([N[k][0] for k in K]); c0=cost(sung([L])[0])+LEAVES*(np.abs(m-t0)/(hi-lo)).sum(); best=(c0,m); print('before %.2f'%c0,flush=True)
    if arg('put',None):       # which of them does the work: every one put back alone, and pairs named by hand
        A={'all':L,'none':{k:v for k,v in L.items() if k not in K},**{'without '+k:{q:v for q,v in L.items() if q!=k} for k in K},**{'without '+q:{j:v for j,v in L.items() if j not in q.split('+')} for q in arg('put','').split(',') if '+' in q}}
        for n,o in zip(A,sung(list(A.values()))): print('%-40s %6.2f   '%(n,cost(o)),'  '.join('%s %6.2f'%(k,(w*np.clip(np.abs(o[k]-T[k])-1.5,0,12)**2).sum()/w.sum()) for k in G),flush=True)
        sys.exit()
    for t in range(int(arg('rounds','6'))):
        U=np.clip(m+sd*r.standard_normal((16,len(K))),lo,hi); U[0]=best[1]; Y=sung([{**L,**dict(zip(K,map(float,u)))} for u in U]); y=np.array([cost(o)+LEAVES*(np.abs(u-t0)/(hi-lo)).sum() for o,u in zip(Y,U)]); o=np.argsort(y)[:5]      # a number that changes little for the ring stays where it was
        if y[o[0]]<best[0]: best=(y[o[0]],U[o[0]])
        m=U[o].mean(0); sd=np.maximum(.5*sd+.7*U[o].std(0),(hi-lo)*.02); print(t,'%.2f'%best[0],{k:round(float(v),3) for k,v in zip(K,best[1])},flush=True)
    V={**L,**{k:round(float(v),3) for k,v in zip(K,best[1])}}; json.dump(dict(landed=V,price=float(best[0]),today=float(c0)),open(out,'w')); a,b=sung([L,V])
    print('            '+' '.join('%6.1f'%(v/1000) for v in B[1:-1]))
    for k in G:
        for n,z in (('people',T[k]),('before',a[k]),('after',b[k])): print('%-5s%-7s'%(k,n),' '.join('%6.1f'%v for v in z))
