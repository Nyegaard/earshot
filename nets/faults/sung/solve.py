"""solve.py <lines folder> <out.json> <feel.json> .. [from=earlier.json] [what=movement|tone|both] [lock=a,b,..] [within=name:low:high,..] [stay=2.0] : from what every number does on its own (feel.py) to the numbers that together bring the singing nearest to people. Then sing it, see how far the guess was off, and guess again.
Price: what is measured, in the singers' own spreads, free up to WIDE; the nets as guards; every number costs a little for leaving its place, so what does nothing stays where it was"""
import sys,json,time; from sing import *; from scipy.optimize import minimize
WIDE=.6
WEIGHT={'drift cents':1,'jitter cents':.7,'shimmer dB':1,'slow swell dB':.7,'held 8%':1,'held 20%':1,'held 80%':.5,'held 92%':.7,'vibrato cents':.25,'loudness flutter dB':1,'brightness flutter dB':1,'loudness with vibrato':.4,'louder per octave':.35,'brighter at the start':.6,'step past %':.5,
        'brighter per octave':.6,'first against second':.6,'forte: louder dB':.5,**{f'forte: more {b}':.5 for b in ('1-2k','2-3.5k','3.5-5k','5-8k')},**{f'vowel {v}: {b}':.5 for v in 'aeiou' for b in ('1-2k','2-3.5k','3.5-5k')},**{f'vowel {v}: 5-8k':.25 for v in 'aeiou'}}
WEIGHT.update({k+', long note':w for k,w in {'drift cents':.7,'jitter cents':.5,'shimmer dB':.7,'slow swell dB':.7,'held 8%':.7,'held 20%':.7,'held 80%':.4,'held 92%':.4,'vibrato cents':.4,'vibrato evenness':1,'loudness flutter dB':.7,'brightness flutter dB':.7,'loudness with vibrato':.3}.items()})
MOVEMENT=set('depth comesAt comesIn vibEffort carries rateDrift rateSwings depthSwings drift driftEffort swell swellIn eases easesIn higher jitter shimmer moves past pastFor meets meetsAt under underIn'.split())      # how it moves; everything else is the tone
TONES=('tone 1-2k','tone 2-3.5k','tone 3.5-5k','tone 5-8k')
def wanted(k,g,n):
    d=n.get('depends',{}).get(k); v=g.get('vibrato cents, long note' if k.endswith('long note') else 'vibrato cents'); return d(v) if d and v is not None else n[k]
def price(got,normal,today,stay=2.,parts=False):
    "got: {sex: {thing: value}}"
    P={}
    for x in 'fm':
        g,n,b=got[x],normal[x],today[x]
        for k,w in WEIGHT.items():
            if k in g and k in n and k in b: m,sd=wanted(k,g,n); z=max(0,abs(g[k]-m)/sd-WIDE); z=min(z,6); P[k,x]=w*(z*z if z<2 else 4*z-4)
        for k in TONES:
            if k in g and k in b: z=max(0,abs(g[k]-b[k])-stay); P['stays: '+k,x]=.6*z*z
        if 'right' in g and 'right' in b: P['vowel is heard',x]=60*max(0,b['right']-.01-g['right']); P['near',x]=25*(g['near']-b['near']); q=g['taste']-b['taste']; P['taste',x]=-min(1.,q) if q>0 else -4*q       # what they picked before may not get lost
    return P if parts else sum(P.values())
class Guess:
    "every number's own curve through its three points, all of them added up"
    def __init__(s,feels,N):
        s.base={x:{} for x in 'fm'}; s.B={}; G={}
        for f in feels:
            q=json.load(open(f)); [G.pop(r['k'],None) for r in q if r['k'] in G and 'own' in f and any(f0!=f and 'own' in f0 for f0 in feels)]; kind='own' if 'own' in f else 'follow'
            for r in q:
                if r['k']=='today':
                    s.B.setdefault(kind,r['got']); [s.base[x].update({k:v for k,v in r['got'][x].items() if k not in s.base[x]}) for x in 'fm']
                else: G.setdefault(r['k'],[]).append((r['set'][r['k']],r['got'],kind))
        s.keys=[(x,k) for x in 'fm' for k in s.base[x] if k!='broken']; s.K=list(G); s.N=N; s.C={}
        for k,q in G.items():
            t=N[k][0]
            for kind in {z for *_,z in q}:         # a number may have been tried on both kinds of line, at different values
                on=np.array([own(j)==(kind=='own') and j in s.B[kind][x] for x,j in s.keys]); A=[(0.,np.zeros(on.sum()))]+[(v-t,np.nan_to_num(np.array([g[x].get(j,np.nan)-s.B[kind][x][j] for (x,j),o in zip(s.keys,on) if o]))) for v,g,z in q if z==kind]; A.sort(key=lambda a:a[0]); s.C.setdefault(k,[]).append((np.where(on)[0],np.array([a for a,_ in A]),np.stack([b for _,b in A])))
    def __call__(s,V):
        "V {number: value} -> got. straight lines between the values that were tried"
        y=np.array([s.base[x][j] for x,j in s.keys]).copy()
        for k,v in V.items():
            d=v-s.N[k][0]
            if k not in s.C or d==0: continue
            for on,a,b in s.C[k]: i=int(np.clip(np.searchsorted(a,d)-1,0,len(a)-2)); y[on]+=b[i]+(b[i+1]-b[i])*np.clip((d-a[i])/(a[i+1]-a[i]),-1.,2.)
        o={x:{} for x in 'fm'}
        for (x,j),v in zip(s.keys,y): o[x][j]=float(v)
        return o
def climb(guess,normal,today,K,shift,start,stay,like=.35,seed=0,rounds=260,fix={}):
    N=guess.N; lo=np.array([N[k][1] for k in K]); hi=np.array([N[k][2] for k in K]); t=np.array([N[k][0] for k in K]); u0=(t-lo)/(hi-lo); g=np.random.default_rng(seed); m=(np.array([start.get(k,N[k][0]) for k in K])-lo)/(hi-lo); n=len(K); s=.12*np.ones(n)
    def f(u):
        w=np.clip(u,0,1); y=guess({**fix,**dict(zip(K,lo+w*(hi-lo)))}); 
        if shift: [y[x].__setitem__(k,y[x][k]+shift[x].get(k,0)) for x in 'fm' for k in y[x]]
        return price(y,normal,today,stay)+like*np.sqrt((w-u0)**2+1e-4).sum()+20*((u-w)**2).sum()
    best=(f(m),m)
    for r in range(rounds):
        U=m+s*g.standard_normal((40,n))*(g.random((40,n))<.35); y=np.array([f(u) for u in U]); o=np.argsort(y)[:8]
        if y[o[0]]<best[0]: best=(y[o[0]],np.clip(U[o[0]],0,1))
        m=.5*best[1]+.5*U[o].mean(0); s=np.clip(.92*s+.08*2.2*U[o].std(0),.006,.2)
    w=best[1]; w=np.where(np.abs(w-u0)<.02,u0,w); return best[0],{k:float(v) for k,v in zip(K,lo+w*(hi-lo)) if abs(v-N[k][0])>1e-9}
if __name__=='__main__':
    O,out=sys.argv[1:3]; feels=[a for a in sys.argv[3:] if '=' not in a]; arg=lambda k,d=None: next((a[len(k)+1:] for a in sys.argv if a.startswith(k+'=')),d); N=numbers(); [N.__setitem__(k,(N[k][0],float(a),float(b))) for q in (arg('within') or '').split(',') if q for k,a,b in (q.split(':'),)]; G=Guess(feels,N); stay=float(arg('stay','2')); LOCK=set((arg('lock') or '').split(','))
    what=arg('what','both'); f=f'{O}/{what}.tsv'; open(f,'w',newline='\n').write((open(O+'/feel-own.tsv').read() if what!='tone' else '')+(open(O+'/feel-follow.tsv').read() if what!='movement' else '')); s=Stage(O,f); start=json.load(open(arg('from')))['landed'] if arg('from') else {}
    K=[k for k in G.K if not k.startswith(('fall','pastFor')) and k not in LOCK and (what=='both' or (k in MOVEMENT)==(what=='movement'))]
    today=s.all([start],'solve')[0]; p0=price(today,s.normal,today,stay); print('today %.1f'%p0,flush=True); best=(p0,start,today); z=G(start); shift={x:{k:today[x][k]-z[x].get(k,today[x][k]) for k in today[x]} for x in 'fm'}; at=start; fix={k:v for k,v in start.items() if k not in K}
    LIKES=[float(v) for v in arg('likes','.25,.5,1,2').split(',')]
    for r in range(int(arg('rounds','5'))):
        C=[climb(G,s.normal,today,K,shift,at,stay,like,seed=r*10+j,fix=fix) for j,like in enumerate(LIKES)]; V=[{**fix,**c} for _,c in C]
        if r: V+=[{k:N[k][0]+.5*(c.get(k,N[k][0])-N[k][0])+.5*(best[1].get(k,N[k][0])-N[k][0]) for k in set(c)|set(best[1])} for c in V[:2]]      # half way back to the best so far
        R=s.all(V,'solve'); y=[price(g,s.normal,today,stay) for g in R]; i=int(np.argmin(y)); print('round',r,'guessed',' '.join('%.1f'%c for c,_ in C),'| sung',' '.join('%.1f'%v for v in y),flush=True)
        if y[i]<best[0]: best=(y[i],V[i],R[i])
        g=G(best[1]); shift={x:{k:best[2][x][k]-g[x].get(k,best[2][x][k]) for k in best[2][x]} for x in 'fm'}; at=best[1]; json.dump(dict(landed=best[1],price=best[0],today=p0,got=best[2],was=today),open(out,'w'),indent=1)
    a,b=price(today,s.normal,today,stay,True),price(best[2],s.normal,today,stay,True); print('\n'.join('%-28s %s %5.1f -> %5.1f   people %7.2f ±%5.2f  today %7.2f  now %7.2f'%(*k,a[k],b[k],*(wanted(k[0],best[2][k[1]],s.normal[k[1]]) if k[0] in s.normal[k[1]] else (0,0)),today[k[1]].get(k[0],0),best[2][k[1]].get(k[0],0)) for k in sorted(a,key=lambda k:b[k]-a[k]) if abs(a[k]-b[k])>.15 or b[k]>1.5)); print({k:round(v,4) for k,v in sorted(best[1].items())})
    for x in 'fm': print(x,{k:(round(today[x][k],3),round(best[2][x][k],3)) for k in ('right','near','taste') if k in today[x]})
