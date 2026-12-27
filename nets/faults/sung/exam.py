"""exam.py <lines folder> <picked.bin> <other.bin> .. : asks every judge about throats the listener has already chosen between. Same lines, same numbers, only the throat differs. How often does it prefer the picked one, singer by singer?"""
import sys; import sing; from sing import *; from solve import price,WEIGHT
if __name__=='__main__':
    O=sys.argv[1]; B=sys.argv[2:]; sing.THROATS=B; s=Stage(O,O+'/feel-follow.tsv'); D=O+'/tmp/exam'; s.sing(D,[{'throat':i} for i in range(len(B))]); n=[os.path.basename(b)[:-4] for b in B]
    sx=np.array([w[2] for w in s.W]); who=np.array([s.I[s.f[w[0]]]['who'] for w in s.W]); fw=np.array([s.I[q]['who'] for q in s.f]); R=[]
    for flat in (False,True):
        L0=None; V=[]
        for i in range(len(B)):
            X=list(s.t.map(lambda q: loud(read(f'{D}/{i}/{q}.wav')),s.f)); L=ltas(X); L0=L if L0 is None else L0
            if flat: d=np.clip(L0-L,-15,15); X=list(s.t.map(lambda x: eq(x,d),X))
            Z=s.think(X,s.W); v=s.vowel(Z)[np.arange(len(s.W)),['aeiou'.index(w[1]) for w in s.W]]; r=s.near(Z,s.W); q=np.zeros(len(X))
            with torch.no_grad():
                for j,x,N in batches(X,16):
                    y=s.taste(x)[:,8]
                    for b,k in enumerate(j): q[k]=y[b,:N[b]//220].mean().item()
            V.append(dict(vowel=np.array([v[who==w].mean() for w in np.unique(who)]),near=-np.array([r[who==w].mean() for w in np.unique(who)]),taste=np.array([q[fw==w].mean() for w in np.unique(who)])))
        for i in range(1,len(B)): print('at one tone ' if flat else 'as it sounds',n[0],'over',n[i],'  '.join('%s %d of %d (%+.3f)'%(k,(V[0][k]>V[i][k]).sum(),len(V[0][k]),(V[0][k]-V[i][k]).mean()) for k in V[0]))
    M=s.measured(D,len(B)); T=M[0]
    for i in range(1,len(B)):
        a={(k,x):(abs(M[0][x][k]-s.normal[x][k][0])-abs(M[i][x][k]-s.normal[x][k][0]))/s.normal[x][k][1] for x in 'fm' for k in WEIGHT if k in M[0][x] and k in M[i][x] and k in s.normal[x]}; print('measured',n[0],'over',n[i],'nearer to people in %d of %d, sum %+.1f (minus = the pick is nearer)'%(sum(v<0 for v in a.values()),len(a),sum(a.values())),sorted(((round(v,1),*k) for k,v in a.items()),key=lambda q:q[0])[:3])
        t={(k,x):(abs(M[0][x][k]-s.normal[x][k][0])-abs(M[i][x][k]-s.normal[x][k][0]))/s.normal[x][k][1] for x in 'fm' for k in ('tone 1-2k','tone 2-3.5k','tone 3.5-5k','tone 5-8k')}; print('   tone:',{f'{k} {x}':round(v,1) for (k,x),v in t.items()})
    shutil.rmtree(D)
