"""earns.py <landed.json> : puts every number back, one at a time. + in a distance means the number earned its place; - in surprise means it costs clear words"""
import sys; from people import *; from space import *
J=Flat(); M=json.load(open(sys.argv[1]))['landed']; names=sorted(random.Random(8).sample(HELD,44)); script(names,H+'/ab.txt'); C=[('all of it',M),('today',dict(kRows=1))]
for k in WIDE:
    if k in M and abs(M[k]-B0[k])/(WIDE[k][1]-WIDE[k][0])>.06: C.append((k,dict(M,**{k:B0[k]})))
print(len(C)); P=Singers(6); PH=[[p['p'] for p in I[n]['ph']] for n in names]; out=[]; t=time.time()
P.run([(f'{H}/ab/{i}',H+'/ab.txt',ENGINE+'/shadow.exe',v) for i,(_,v) in enumerate(C)],parts=1); print('sung %.0f s'%(time.time()-t),flush=True)
for a in range(1,len(C),9):
    B=[0]+list(range(a,min(a+9,len(C)))); f=[[f'{H}/ab/{i}/{n}.wav' for n in names] for i in B]; R=J(f,names); w=J.J.w; X=as_they_are([q for c in f for q in c],16000); s=w.loss(w.lp(X),PH*len(B)).reshape(len(B),-1)
    for j,i in enumerate(B):
        if j or a==1: d=lambda v: (np.nanmean(v[j]-v[0]),np.nanmean(v[j]-v[0])/(np.nanstd(v[j]-v[0])/len(names)**.5+1e-9)); out.append((C[i][0],d(s),d(R['faults']),d(R['near']),d(R['vocalset']),d(R['liked']),s[j].mean()))
for o in sorted(out,key=lambda o:o[1][0]): print('%-13s'%o[0],'surprise %.3f (%+.3f%s)'%(o[6],o[1][0],'*' if abs(o[1][1])>2 else ' '),'  '.join('%s %+.3f%s'%(k,v[0],'*' if abs(v[1])>2 else ' ') for k,v in zip(('faults','near','vocalset','liked'),o[2:6])))
