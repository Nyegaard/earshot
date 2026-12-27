"""table.py <lines folder> <name=folder of wavs[@room]> .. : what our singers do differently from real ones on the same lines. z = how many of the singers' own spreads we are away from their middle; under 1 nobody can say.
@room puts ours in a small room first: a number that moves a lot then says where people were recorded, not how they sing"""
import sys,json,os,numpy as np; from concurrent.futures import ProcessPoolExecutor; from measure import job; from people import grouped,normal
MOVE=('vibrato','drift','jitter','shimmer','step','scoop','start','end','held','loudness','brightness','slow','louder','level')      # what is judged on the lines where the synth moves by itself; the rest where it follows the singer's pitch
own=lambda k: k.startswith(MOVE)
def ours(I,folder,names,p,room=False): return dict(zip(names,p.map(job,[(f'{folder}/{n}.wav',None,None,I[n.rstrip('~')]['notes'],room) for n in names],chunksize=8)))
def far(I,P,M):
    "-> {(thing, sex): (people's middle, their spread, ours, z)}"
    o={}
    for tilde in (False,True):
        q=[n for n in M if n.endswith('~')==tilde]
        if not q: continue
        A,B=grouped(I,{n:P[n.rstrip('~')] for n in q},q),grouped(I,M,q)
        for s in 'fm':
            a,b=normal(A,s),normal(B,s)
            for k in a:
                if own(k)==tilde and k in b: o[k,s]=(*a[k],b[k][0],(b[k][0]-a[k][0])/a[k][1])
    return o
if __name__=='__main__':
    O=sys.argv[1]; I=json.load(open(O+'/index.json')); P=json.load(open(O+'/people.json')); R={}
    with ProcessPoolExecutor(5) as p:
        for a in sys.argv[2:]:
            t,f=a.split('=',1); room=f.endswith('@room'); f=f.removesuffix('@room'); names=[x[:-4] for x in sorted(os.listdir(f)) if x.endswith('.wav')]; M=ours(I,f,names,p,room); print(t,len(M),'lines,',sum('broken' in m for m in M.values()),'broken'); R[t]=far(I,P,M)
    for k in sorted({k for r in R.values() for k in r},key=lambda k: (own(k[0]),k)):
        a=next(r[k] for r in R.values() if k in r); print('%-24s %s people %7.2f ±%5.2f '%(*k,*a[:2]),'  '.join('%s %7.2f (%+5.1f)'%(t,*r[k][2:]) for t,r in R.items() if k in r))
