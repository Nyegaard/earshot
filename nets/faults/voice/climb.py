"""climb.py <name> <seconds> <seed> [ring=.5] [from=landed.json] : evolution (CMA-ES, a step per number) over space.py's numbers of the voice. Run prepare.py once before.
Judges: faults around t k p s (they count only down to four fifths of what the same phrases by people get), distance to Larynx's singers and to VocalSet's, and the listener's taste in
throats (capped). Every candidate is brought back to today's tone before it is judged, and straying from it costs. Phrases change every round; all candidates of a round sing the same ones
with the same dice. Guards: t k p s stay as recognisable as at the start, nothing gets swallowed. Saves after every round (now.json), so a restart costs nothing"""
import sys; from people import *; from space import *; name=sys.argv[1]; LONG=float(sys.argv[2]); seed=int(sys.argv[3]); arg=lambda k: next((a[len(k)+1:] for a in sys.argv if a.startswith(k+'=')),None)
D=f'{H}/{name}'; os.makedirs(D,exist_ok=True); START=dict(B0,kRingMore=float(arg('ring') or 0)); K=list(FREE); lo=np.array([FREE[k][0] for k in K]); hi=np.array([FREE[k][1] for k in K]); x0=(np.array([START[k] for k in K])-lo)/(hi-lo); g=np.random.default_rng(seed); J=Flat(); P=Singers(5); n=len(K); real=lambda u: dict(START,**dict(zip(K,(lo+np.clip(u,0,1)*(hi-lo)).tolist())))
_p=J([[(I[q]['file'],I[q]['a'],I[q]['long']) for q in TRAIN]],TRAIN)['faults'][0]; PF=dict(zip(TRAIN,_p)); rng=random.Random(seed); order=[]; 
lam=18; mu=9; w=np.log(mu+.5)-np.log(np.arange(1,mu+1)); w/=w.sum(); me=1/(w**2).sum(); cs=(me+2)/(n+me+5); ds=1+cs+2*max(0,np.sqrt((me-1)/(n+1))-1); cc=4/(n+4); c1=2/((n+1.3)**2+me)*(n+2)/3; cm=min(1-c1,2*(me-2+1/me)/((n+2)**2+me)*(n+2)/3); chi=np.sqrt(n)*(1-1/(4*n)+1/(21*n*n)); _f=arg('from'); m=np.clip(x0,.02,.98) if not _f else np.clip((np.array([json.load(open(_f))['landed'].get(k,START[k]) for k in K])-lo)/(hi-lo),.02,.98); s=.17 if not _f else .12; C=np.ones(n); ps=np.zeros(n); pc=np.zeros(n); t0=time.time(); r=0; log=[]
def price(R,b,names):
    "one number per candidate, against the start (index b) on the same phrases; lower is better. A step of one = about what one good number does for that judge"
    q={k:np.nanmean(v,1) for k,v in R.items() if k!='has_t'}; d={k:v-v[b] for k,v in q.items()}; least=.8*np.nanmean([PF[n] for n in names]); f=np.maximum(q['faults'],least); f=f-f[b]
    return .8*np.maximum(0,R['tone'][:,0]-1.)+15*f+60*d['near']+100*d['vocalset']-2*np.minimum(d['liked'],.8)+400*np.maximum(0,-d['heard'])+10*np.maximum(0,d['swallowed']-.03),d['faults'],d['near'],d['vocalset'],d['liked'],d['heard'],d['swallowed'],q['tone']
while time.time()-t0<LONG:
    if len(order)<28: q=TRAIN[:]; rng.shuffle(q); order+=q
    names,order=order[:28],order[28:]; script(names,D+'/s.txt'); Z=g.standard_normal((lam,n)); U=m+s*np.sqrt(C)*Z; over=((U-np.clip(U,0,1))**2).sum(1); B=[START]+[real(u) for u in U]+[real(m)]
    P.run([(f'{D}/{i}',D+'/s.txt',ENGINE+'/shadow.exe',v) for i,v in enumerate(B)]); R=J([[f'{D}/{i}/{x}.wav' for x in names] for i in range(len(B))],names); p,*o_=price(R,0,names); y=p[1:-1]+20*over+1.*((np.clip(U,0,1)-x0)**2).sum(1); o=np.argsort(y)[:mu]
    z=(w[:,None]*Z[o]).sum(0); m=m+s*np.sqrt(C)*z; ps=(1-cs)*ps+np.sqrt(cs*(2-cs)*me)*z; hs=np.linalg.norm(ps)/np.sqrt(1-(1-cs)**(2*(r+1)))<(1.4+2/(n+1))*chi; pc=(1-cc)*pc+hs*np.sqrt(cc*(2-cc)*me)*np.sqrt(C)*z; C=(1-c1-cm)*C+c1*pc**2+cm*(w[:,None]*C*Z[o]**2).sum(0); s*=np.exp(cs/ds*(np.linalg.norm(ps)/chi-1)); r+=1
    log.append([float(p[-1])]+[float(v[-1]) for v in o_]+[float(s)])
    json.dump(dict(landed=real(m),log=log),open(D+'/now.json.new','w')); os.replace(D+'/now.json.new',D+'/now.json')
    if r%5==0: k=np.mean(log[-5:],0); print(f'{r:3d} {time.time()-t0:5.0f}s  price {k[0]:+.2f} | faults {k[1]:+.3f} near {k[2]:+.4f} vocalset {k[3]:+.4f} liked {k[4]:+.3f} heard {k[5]:+.4f} swallowed {k[6]:+.3f} tone {k[7]:.2f} dB  step {k[8]:.3f}',flush=True)
json.dump(dict(landed=real(m),log=log,moved=sorted(((K[i],round(float(np.clip(m[i],0,1)-x0[i]),3)) for i in range(n)),key=lambda q:-abs(q[1]))),open(D+'/landed.json','w'),indent=1); print('landed',r,'rounds',json.load(open(D+'/landed.json'))['moved'][:20])
