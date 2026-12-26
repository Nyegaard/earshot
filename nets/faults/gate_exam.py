"""gate_exam.py <engine.exe> <net.pt> <pairs folder> <scratch> : is `hear --gate` a test that can be trusted? On phrases and a singer that no lesson had.
 nothing changed: the same version with other dice, twice. Must be SAME (UNSURE is a flake, WORSE a false alarm)
 a rejected consonant comes back: must be WORSE.      it goes away: must be BETTER
Asked with 6, 12, 24 and 48 phrases, each time 40 different choices, to see how many it takes until it stops flaking."""
import sys, os, json, subprocess, collections, numpy as np; A=sys.argv; exe,net,F,out=os.path.abspath(A[1]),A[2],A[3],A[4]; sys.argv=[A[0],exe,net,out]; import climb as Q, consonants as C; from earshot import gate; from concurrent.futures import ThreadPoolExecutor
ear=Q.Ear(net); import random; r=random.Random(11); held=[]
for i in range(420,980):
    L,ws,_=C.phrase(i,random.Random(1000+i)); L=[('solo 2.6' if x.startswith('solo') else x) for x in L]; held.append((i,L,{f[0] for f in C.FAMILIES if sum(w in C.W[c] for w in ws for c in f[1])>=2}))
held=held[:150]; T=dict(good={},**{f[0]+'_100':C.settings()[f[0]+'_100'] for f in C.FAMILIES}); T['switch_35']=C.settings()['switch_35']; T['knock_35']=C.settings()['knock_35']
def job(q):
    n,t,take,k=q; d=f'{out}/{n}'; subprocess.run([exe,f'{d}/s.txt',d,f'{k}/3','--take',str(take),'--set','volume=-14'],env=dict(os.environ,EV_TUNE=f'{d}/tune.txt'),check=True,capture_output=True)
def sing(n,t,take,P):
    d=f'{out}/{n}'; os.makedirs(d,exist_ok=True); open(d+'/tune.txt','w').write('\n'.join(f'{k} {v:.6g}' for k,v in t.items())+'\n'); open(d+'/s.txt','w').write('\n'.join('\n'.join([f'item p{i}']+L) for i,L in P)+'\n')
    if not all(os.path.exists(f'{d}/p{i}.wav') for i,_ in P):              # sung once, asked as often as needed
        with ThreadPoolExecutor(3) as p: list(p.map(job,[(n,t,take,k) for k in range(3)]))
    return ear([f'{d}/p{i}.wav' for i,_ in P])
g=np.random.default_rng(1); R=collections.OrderedDict(); P=[(i,L) for i,L,_ in held[:70]]; G=dict(zip([i for i,_,_ in held],sing('n0',{},0,[(i,L) for i,L,_ in held]))); a,b=np.stack([G[i] for i,_ in P]),sing('n1',{},1,P); R['nothing changed']=(a,b,('SAME',),('WORSE','BETTER'))
for n in T:
    if n=='good': continue
    f=n.rsplit('_',1)[0]; P=[(i,L) for i,L,k in held if f in k][:52]; a,b=np.stack([G[i] for i,_ in P]),sing(n,T[n],0,P); R[n+' comes']=(a,b,('WORSE',),('BETTER','SAME')); R[n+' goes']=(b,a,('BETTER',),('WORSE','SAME'))
print('%-20s'%'right / flake / WRONG',' '.join(f'{k:>16d}' for k in (6,12,24,48))); tot=collections.defaultdict(lambda:[0,0,0])
for n,(a,b,ok,no) in R.items():
    o=[]
    for k in (6,12,24,48):
        c=[0,0,0]
        for _ in range(40):
            i=g.permutation(len(a))[:k]; v,_l=gate.judge(a[i],b[i]); j=0 if v in ok else 2 if v in no else 1; c[j]+=1
        tot[k]=[x+y for x,y in zip(tot[k],c)]; o.append('/'.join(f'{100*x/40:.0f}' for x in c))
    print('%-20s'%n,' '.join(f'{x:>16s}' for x in o),flush=True)
print('%-20s'%'all',' '.join(f"{'/'.join(f'{100*x/sum(tot[k]):.0f}' for x in tot[k]):>16s}" for k in (6,12,24,48)))
