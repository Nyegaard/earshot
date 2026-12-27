"""places.py <lines folder> <f|m> <name=numbers.txt|name=now> .. : where should each vowel lie? Whole sets of numbers against the people who sang the same lines, one vowel at a time (every line is one vowel, so the best e may come from one set and the best u from another)
apart: third octaves, 200 Hz to 5.2 kHz, ours against the same line by the same singer, each around its own mean. heard as: a probe on VocalSet, without any tone correction. looks like: whose vowel the third octaves are nearest to, over the other singers near the same key
clear, body: 2.6-5.2k and 100-350 Hz at equal loudness (BS.1770 weighting), against the first set"""
import sys,json; from collections import defaultdict; import numpy as np
T=200*2**(np.arange(0,15)/3); T=np.r_[T,5200.]
def spec(q):
    from measure import read
    f,a,l=q; x=read(f,a,l) if l else read(f); p=np.abs(np.fft.rfft(x))**2; h=np.fft.rfftfreq(len(x),1/44100); c=np.r_[0,np.cumsum(p)]; at=lambda lo,hi: c[int(hi*len(x)/44100)]-c[int(lo*len(x)/44100)]
    s=10*np.log10(np.array([at(a,b) for a,b in zip(T,T[1:])])+1e-9); k=1+1.51*np.clip(h/1500,0,1e9)**4/(1+(h/1500)**4)-0; k*=(h/38)**4/(1+(h/38)**4); w=10*np.log10((p*k).sum()+1e-9)       # loudness: +4 dB above 1.5k, nothing below 38 Hz
    six=10*np.log10(np.array([at(a,b) for a,b in ((100,1000),(1000,1500),(1500,2000),(2000,2600),(2600,3600),(3600,5200))])+1e-9); return s-s.mean(),six[1:]-six[0],10*np.log10(at(2600,5200)+1e-9)-w,10*np.log10(at(100,350)+1e-9)-w
if __name__=='__main__':
    from sing import *
    O,sex=sys.argv[1:3]; I=json.load(open(O+'/index.json')); V=[a.split('=',1) for a in sys.argv[3:]]; C=[{} if f=='now' else {(q:=l.split())[0]:float(q[1]) for l in open(f) if l.strip()} for _,f in V]; bad={k for c in C for k in c}-set(numbers()); assert not bad,bad
    l=[q for q in open(O+'/feel-follow.tsv').readlines()+[q for q in open(O+'/panel-held.tsv') if not q.split('\t')[0].endswith('~') and 'fast' not in q.split('\t')[0]] if I[q.split('\t')[0]]['sex']==sex]; g=f'{O}/places-{os.getpid()}.tsv'; open(g,'w',newline='\n').writelines(l); s=Stage(O,g); D=f'{O}/tmp/places{os.getpid()}'; s.sing(D,C); n=len(s.names); vow=np.array([I[q]['vowel'] for q in s.names]); who=np.array([I[q]['who'] for q in s.names]); key=lambda q: np.mean([m[2] for m in I[q]['notes']])
    A=[q for q,i in I.items() if i['sex']==sex and 'fast' not in i['style'] and i['notes'] and 'messa' not in i['style']]; F=[(I[q]['file'],I[q]['a'],I[q]['long']) for q in s.names]+[(f'{D}/{i}/{q}.wav',0,0) for i in range(len(C)) for q in s.names]+[(I[q]['file'],I[q]['a'],I[q]['long']) for q in A]
    Y=list(s.p.map(spec,F,chunksize=8)); H=Y[:n]; Z=[Y[n+i*n:n+(i+1)*n] for i in range(len(C))]; P=Y[n+n*len(C):]; ak=np.array([key(q) for q in A]); av=np.array([I[q]['vowel'] for q in A]); aw=np.array([I[q]['who'] for q in A]); AS=np.array([y[0] for y in P])
    def like(x,k,w):
        d={v:np.sqrt(((AS[(av==v)&(aw!=w)&(np.abs(ak-k)<4)].mean(0)-x)**2).mean()) for v in 'aeiou'}; return min(d,key=d.get)
    def heard(read1):
        X=list(s.t.map(lambda q: loud(read1(q)),s.f)); v=s.vowel(s.think(X,s.W)); r=s.near(s.think(X,s.W),s.W); w=np.array([q[1] for q in s.W]); return {x:(v[w==x].mean(0),float(np.nanmean(r[w==x]))) for x in 'aeiou'}
    E=[heard(lambda q,i=i: read(f'{D}/{i}/{q}.wav')) for i in range(len(C))]; R=heard(lambda q: read(I[q]['file'],I[q]['a'],I[q]['long'])); shutil.rmtree(D,ignore_errors=True); os.remove(g)
    for x in 'aeiou':
        i=np.where(vow==x)[0]; c=lambda L: ' '.join(f'{v}{(np.array(L)==v).sum()}' for v in 'aeiou' if (np.array(L)==v).any()); print(f'\n{x}, {len(i)} lines   people heard as '+' '.join('%s %.2f'%q for q in zip('aeiou',R[x][0]))+'   people look like '+c([like(H[j][0],key(s.names[j]),who[j]) for j in i])); a0=None
        for (t,_),z,e in zip(V,Z,E):
            a=np.array([np.abs(z[j][0]-H[j][0]).mean() for j in i]); a0=a if a0 is None else a0; w=sorted(set(who[i])); six=np.median([np.mean([z[j][1]-H[j][1] for j in i if who[j]==q],0) for q in w],0); better=sum(np.mean(a[who[i]==q])<np.mean(a0[who[i]==q]) for q in w)
            print('  %-10s apart %.2f (%+.2f ± %.2f, nearer for %d of %d)  heard as '%(t,a.mean(),(a-a0).mean(),(a-a0).std()/len(a)**.5,better,len(w))+' '.join('%s %.2f'%q for q in zip('aeiou',e[x][0]))+'  near %.2f  looks like %-11s'%(e[x][1],c([like(z[j][0],key(s.names[j]),who[j]) for j in i]))+' | 1-1.5k %+5.1f 1.5-2k %+5.1f 2-2.6k %+5.1f 2.6-3.6k %+5.1f 3.6-5.2k %+5.1f'%tuple(six)+' | clear %+.1f body %+.1f'%tuple(np.mean([z[j][k]-Z[0][j][k] for j in i]) for k in (2,3)))
    print('\nall vowels, each the same weight'); m=lambda f: np.mean([f(x) for x in 'aeiou'])
    for k,(t,_) in enumerate(V): print('  %-10s apart %.2f  right vowel %.3f  near %.3f  clear %+.2f  body %+.2f'%(t,m(lambda x: np.mean([np.abs(Z[k][j][0]-H[j][0]).mean() for j in np.where(vow==x)[0]])),m(lambda x: E[k][x][0]['aeiou'.index(x)]),m(lambda x: E[k][x][1]),*[m(lambda x: np.mean([Z[k][j][q]-Z[0][j][q] for j in np.where(vow==x)[0]])) for q in (2,3)]))
