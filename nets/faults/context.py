"""context.py <engine.exe> <net.pt> <out folder> : does the best t depend on what is around it?
The listener asked: a take can sound better only because of what else is wrong with it, and be the worse one when that is fixed. Here 16 different t's,
each sung with the old s and k (zippo, sharp k, light switch) and with the new ones, 24 phrases, same notes and dice. Does the net put them in the same order?
And what does it cost to pick the best t in the old surroundings and then keep it in the new ones?"""
import sys, os, numpy as np; A=sys.argv; sys.argv=[A[0],A[1],A[2],A[3]]; import climb as Q, consonants as C
ear=Q.Ear(A[2]); P=Q.phrases(1717,24); g=np.random.default_rng(5); keys=list(C.T1); T=[C.T1,C.T0]
while len(T)<16:                                                         # between the old and the picked, past both, each number by itself
    u=g.uniform(-.2,1.4,len(keys)); T.append({k:max(0,float(C.T1[k]+(C.T0[k]-C.T1[k])*x)) for k,x in zip(keys,u)})
OLD=dict(C.S1,**C.K1,kSoftP=0,kWaitK=1,kBackK=0); R={}
for n,c in (('old',OLD),('new',{})): R[n]=np.stack([x.sum(1) for x in Q.heard(ear,[dict(c,**t) for t in T],P,[f'{n}{i}' for i in range(16)])])   # t's, phrases
rank=lambda x: np.argsort(np.argsort(x)); cor=lambda a,b: float(np.corrcoef(rank(a),rank(b))[0,1]); o,n=R['old'].mean(1),R['new'].mean(1); h=[np.arange(0,24,2),np.arange(1,24,2)]
print('the old s and k add %.2f faults on average'%(o-n).mean()); print('order of 16 t\'s, old surroundings against new: %.2f. Same surroundings, other half of the phrases: %.2f'%(cor(o,n),np.mean([cor(R[k][:,h[0]].mean(1),R[k][:,h[1]].mean(1)) for k in R])))
b=int(np.argmin(o)); print('best in the old surroundings: number %d, %.2f in the new ones. Best in the new ones: number %d, %.2f. Picked by the listener: %.2f, the old t: %.2f'%(b,n[b],int(np.argmin(n)),n.min(),n[1],n[0]))
print('how much worse the old t is than the picked one: %.2f in the old surroundings, %.2f in the new'%(o[0]-o[1],n[0]-n[1]))
