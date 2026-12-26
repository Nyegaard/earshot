"""shape.py fit <seconds> <out.json> | look <name=tune.json> .. : how a held note goes from its start to its end, and how a phrase lets go, people and ours on the same notes (one voice).
People start a note at its height and ease off by 2 to 3 dB, and the last one of a phrase fades before it stops. Ours grew, and then was cut"""
import sys; from line import *; U=np.linspace(.04,.96,9); AFTER=np.array([.1,.2,.3,.4]); CLASS=('.35-.6 s','.6 s and more','last of a phrase','after it')
SAY=dict(kSwellOne=(0,6),kSwellInOne=(.05,.8),kDiesOne=(0,10),kDiesAfterOne=(0,1.5),kDiesInOne=(.3,3))      # kLet, how softly the voice stops after the key: people differ too much there to say, so it stays out
def shapes(files,names):
    "-> {class: [notes, places]} loudness against the note's own middle"
    D={c:[] for c in CLASS}
    for n,B in zip(names,lines(files,names)):
        N=notes(n); K=pairs.keys(I[n]); B=B[0]; f=np.arange(len(B))
        for j,(a,b,*_) in enumerate(N):
            z=j==len(N)-1
            if z: b=min(b,K[j][1]) 
            d=b-a
            if d<.35 or (z and d<.4): continue
            y=np.interp((a+.02+(d-.05)*U)*100,f,B); D[CLASS[2] if z else CLASS[0] if d<.6 else CLASS[1]].append(y-np.median(y))
            if z and I[n]['ph'][-1]['p'] in V|{'m','n','ng','l','r'}: q=np.interp(np.r_[K[j][1]-np.array([.2,.15,.1]),K[j][1]+AFTER]*100,f,B,right=-99); D[CLASS[3]].append(np.maximum(q[3:]-q[:3].mean(),-45))
    return {k:np.array(v) for k,v in D.items()}
WE={CLASS[0]:1.,CLASS[1]:1.5,CLASS[2]:1.5,CLASS[3]:0.}
def apart(A,R): return sum(WE[c]*float(((np.median(A[c],0)-np.median(R[c],0))**2).mean()) for c in CLASS)
def held(n): N=notes(n); return sum(b-a>.5 for a,b,*_ in N)
if __name__=='__main__':
    P=Singers(int(os.environ.get('VOICE_THREADS',5))); real=lambda L: shapes([(I[n]['file'],I[n]['a'],I[n]['long']) for n in L],L); show=lambda n,S: print('%-8s'%n,' | '.join(' '.join('%5.1f'%v for v in np.median(S[c],0)) for c in CLASS))
    if sys.argv[1]=='look':
        names=[n for n in HELD if held(n)]; script(names,H+'/sh.txt'); T={'today':{}}; T.update({q.split('=',1)[0]:json.load(open(q.split('=',1)[1]))['landed'] for q in sys.argv[2:]}); P.run([(f'{H}/sh/{k}',H+'/sh.txt',ENGINE+'/shadow.exe',v) for k,v in T.items()],parts=3); R=real(names); print(len(names),'phrases kept aside; dB against the note\'s middle:',' | '.join(CLASS)); show('people',R)
        for k in T: s=shapes([f'{H}/sh/{k}/{n}.wav' for n in names],names); show(k,s); print('         apart %.2f'%apart(s,R))
    else:
        LONG=float(sys.argv[2]); names=sorted([n for n in TRAIN if held(n)],key=lambda n:-held(n))[:75]; script(names,H+'/sh.txt'); R=real(names); K=list(SAY); lo,hi=np.array([SAY[k] for k in K],float).T; g=np.random.default_rng(1); t0=time.time(); from space import TODAY; x0=(np.array([TODAY[k] for k in K])-lo)/(hi-lo); m=np.array([.17,.07,.7,.07,.33]); s=np.full(len(K),.2); best=(9e9,None); r=0
        def ask(X): P.run([(f'{H}/sh/{i}',H+'/sh.txt',ENGINE+'/shadow.exe',dict(zip(K,(lo+x*(hi-lo)).tolist()))) for i,x in enumerate(X)],parts=1); return np.array([apart(shapes([f'{H}/sh/{i}/{n}.wav' for n in names],names),R) for i in range(len(X))])
        while time.time()-t0<LONG:
            X=np.clip(m+s*g.standard_normal((9,len(K))),0,1); X=np.r_[[np.clip(x0,0,1) if r==0 else m],X]; y=ask(X); o=np.argsort(y)[:4]
            if r==0: print('today %.2f'%y[0])
            if y.min()<best[0]: best=(float(y.min()),X[y.argmin()])
            m=.3*m+.7*(X[o].mean(0)*.6+best[1]*.4); s=.55*s+.45*np.maximum(X[o].std(0),.04); r+=1; print(f'{r} {time.time()-t0:4.0f}s best {best[0]:.2f} ',' '.join('%s %.2f'%(k,v) for k,v in zip(K,lo+best[1]*(hi-lo))),flush=True)
            json.dump(dict(landed=dict(zip(K,(lo+best[1]*(hi-lo)).round(4).tolist())),apart=best[0]),open(sys.argv[3],'w'),indent=1)
