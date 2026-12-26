"""follows.py [name=tune.json ..] : how much of a singer's loudness from syllable to syllable follows from the words and the notes, and how far ours is from that. A line through 32 things (pitch, length, light word, first, last,
what comes before and after, which vowel), learned on every song but one and tried on that one. In December 2026:
- ours was off by 6.4, the listener's pick; an evener line by 6.9 and a more uneven one by 6.8. So of those three theirs is the nearest
- putting right what ours does with words and notes changes nothing on another song (6.4)
- the line through words and notes alone is nearer than ours (5.3). It has no accidents in it, and ours has 2.5 dB of them, of which the dice are the smallest part. But people have 4.7 dB, and whoever is asked to
  guess does best by leaving accidents out. So this can say which words weigh too much. It can't say that a line should have less life in it"""
import sys; from line import *; from space import TODAY; T={'today':{}}
if 'kUneven' in TODAY and len(sys.argv)<2: T.update(even=dict(kUneven=1.,kHigherLine=.17,kHigherLineMost=4.),very=dict(kUneven=2.4,kHigherLine=1.25,kHigherLineMost=7.,kLowerLineMost=7.))
T.update({q.split('=',1)[0]:json.load(open(q.split('=',1)[1]))['landed'] for q in sys.argv[1:]}); script(ALL,H+'/fo.txt'); Singers(5).run([(f'{H}/fo/{k}',H+'/fo.txt',ENGINE+'/shadow.exe',v) for k,v in T.items()]); R={'real':lines([(I[n]['file'],I[n]['a'],I[n]['long']) for n in ALL],ALL)}; R.update({k:lines([f'{H}/fo/{k}/{n}.wav' for n in ALL],ALL) for k in T})
LIGHT=set("the a an of and to in on at is it as for but or that my your his her our i you we he she they with be was are".split()); VW=sorted({p['p'] for n in ALL for p in I[n]['ph'] if p['p'] in V}); X=[]; Y={k:[] for k in R}; G=[]
for i,n in enumerate(ALL):
    N=notes(n); P=I[n]['ph']; vi=[k for k,p in enumerate(P) if p['p'] in V][:len(N)]; key=np.array([q[2] for q in N],float); L=np.array([q[4] for q in N]); home=np.average(key,weights=np.minimum(L,1.5)); row=[]; ys={k:[] for k in R}
    for m,(a,b,ky,w,long,p) in enumerate(N):
        for k in R: q=R[k][i][0,int((a+.15*(b-a))*100):int((a+.85*(b-a))*100)+1]; ys[k].append(np.median(q) if len(q) else np.nan)
        j=vi[m]; pre=P[j-1]['p'] if j else '-'; po=P[j+1]['p'] if j+1<len(P) else '-'; row.append([ky-home,max(0,ky-home),ky-key[m-1] if m else 0,key[m+1]-ky if m+1<len(N) else 0,np.log2(max(.1,long)),w in LIGHT,P[j]['s']>0,m==0,m==len(N)-1,m/max(1,len(N)-1),pre=='-',pre in ('p','t','k','b','d','g'),pre in ('m','n','ng','l','r','w','y'),pre in ('s','sh','z','ch','jh','f','th','v','dh','h'),po in ('m','n','ng','l','r'),po in ('p','t','k','b','d','g'),b-a]+[p==q for q in VW])
    ok=~np.isnan(np.array([ys[k] for k in R])).any(0)
    if ok.sum()<5: continue
    row=np.array(row,float)[ok]; X.append(row-row.mean(0)); G+=[I[n]['song']+I[n]['who']]*ok.sum()
    for k in R: y=np.array(ys[k])[ok]; Y[k].append(y-y.mean())
X=np.concatenate(X); Y={k:np.concatenate(v) for k,v in Y.items()}; G=np.array(G); r=Y['real']
def fit(x,y,l=25.):
    s=x.std(0)+1e-6; a=x/s; w=np.ones(len(y))
    for _ in range(6): b=np.linalg.solve((a*w[:,None]).T@a+l*np.eye(a.shape[1]),(a*w[:,None]).T@y); w=np.minimum(1,3/np.maximum(np.abs(y-a@b),1e-6))      # nobody's slip counts for much
    return b/s
def other(y):
    p=np.zeros(len(y))
    for g in np.unique(G): t=G==g; p[t]=X[t]@fit(X[~t],y[~t])
    return p
hub=lambda e: float(np.where(np.abs(e)<3,e*e/2,3*np.abs(e)-4.5).mean()); say=lambda n,q: print('%-34s off by %.2f  spread %.2f dB  goes along %.2f'%(n,hub(r-q),q.std(),np.corrcoef(q,r)[0,1]))
print(len(r),'syllables; people spread %.2f dB'%r.std()); [say(k,Y[k]) for k in T]; say('words and notes alone',other(r)); say('today, mended by words and notes',Y['today']+other(r-Y['today']))
print("what in ours follows from neither the words nor the notes, dB, and does it go along with the singer's?")
for k in ['real',*T]: z=Y[k]-X@fit(X,Y[k]); print('%-34s own part %.2f dB  goes along with the people\'s own part %.2f'%(k,z.std(),np.corrcoef(z,r-X@fit(X,r))[0,1]))
