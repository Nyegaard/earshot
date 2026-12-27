"""clips.py <lines folder> <thousandfold/out> : the judges asked about the very clips of throng-1 and throng-2, where the listener's picks are known. (+) = the judge likes the picked one better"""
import sys; from sing import *
if __name__=='__main__':
    O,F=sys.argv[1:3]; s=Stage(O,O+'/feel-follow.tsv'); V=dict(ah='a',eh='e',ee='i',oh='o',oo='u')
    PICK={'listen-open':{'blind_1_him_vowels':'singer throat','blind_2_him_line':'singer throat','blind_3_her_line':'singer throat','blind_4_choir':'singer throat'},'listen-matched':{'blind_1_him_slow_vowels':'scanned','blind_2_her_line':'before','blind_4_monks':'before'}}
    for d,P in PICK.items():
        T={c['file']:c for c in json.load(open(f'{F}/{d}/takes.json'))['clips']}
        for l in open(f'{F}/{d}/answers.txt',encoding='utf8'):
            f,t=l.strip().split(':',1)
            if f not in P: continue
            n=[x.strip()[2:].strip() for x in t.split(',')]; x=read(f'{F}/{d}/{f}.wav'); g=len(x); e=(g-(len(n)-1)*44100)//len(n); X=[loud(x[k*(e+44100):k*(e+44100)+e]) for k in range(len(n))]; c=T[f]; at=c['at']+[c['at'][-1]+1.]; w=c['words'].split(); sex='f' if 'her' in f else 'm'; i=n.index(P[f])
            for flat in (0,1):
                if flat: L=[ltas([y]) for y in X]; X=[eq(y,np.clip(L[i]-q,-15,15)) for y,q in zip(X,L)]
                W=[(k,V[v],sex,a+.1,min(b-.05,a+.8)) for k in range(len(n)) for v,a,b in zip(w,at,at[1:]) if v in V and b-a>.28 and min(b-.05,a+.8)>a+.2]; Z=s.think(X,W); v=per(s.vowel(Z)[np.arange(len(W)),['aeiou'.index(q[1]) for q in W]],W,len(n)); r=per(s.near(Z,W),W,len(n)); q=np.zeros(len(n))
                with torch.no_grad():
                    for j,y,N in batches(X,4):
                        o=s.taste(y)[:,8]
                        for b,k in enumerate(j): q[k]=o[b,:N[b]//220].mean().item()
                print('%-9s %-24s %-12s'%(d[7:],f[6:],'at one tone' if flat else ''),'picked',P[f],'|',' | '.join('over %s: vowel %+.3f near %+.3f taste %+.2f'%(n[k],v[i]-v[k],r[k]-r[i],q[i]-q[k]) for k in range(len(n)) if k!=i))
