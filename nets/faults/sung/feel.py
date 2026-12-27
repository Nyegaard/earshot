"""feel.py <lines folder> <own|follow> <out.json> : turns every number of the synth on its own, down and up, and writes down what that does to everything that is measured. Steps are half of the way to the end of the range; only=name:value,name:value.. tries just those; base=name:value,.. holds for all of them"""
import sys,json,time; from sing import *
MOVES='depth comesAt comesIn vibEffort carries rateDrift drift driftEffort swell swellIn eases easesIn higher jitter shimmer moves'.split(); LEAVE='dullAt dullTo attack release glide vibrato rate wander breath throat'.split()
if __name__=='__main__':
    O,kind=sys.argv[1:3]; N=numbers(); K=MOVES if kind=='own' else [k for k in N if k not in LEAVE and k not in MOVES or k in ('jitter','shimmer','higher')]
    I=json.load(open(O+'/index.json')); L=[l for l in open(O+'/panel.tsv') if l.split('\t')[0].endswith('~')==(kind=='own')]; by={}
    for l in L: n=l.split('\t')[0].rstrip('~'); by.setdefault(I[n]['who'],[]).append((n,l))
    who=[w for s in 'fm' for w in sorted([w for w in by if w[0]==s],key=lambda w:-len(by[w]))[:5 if kind=='own' else 4]]; S=[l for w in who for n,l in by[w] if 'fast' not in I[n]['style']]; f=f'{O}/feel-{kind}.tsv'; open(f,'w',newline='\n').writelines(S); print(who,len(S),'lines',len(K),'numbers',flush=True)
    some=next((a[5:] for a in sys.argv if a.startswith('only=')),None)
    base={q.split(':')[0]:float(q.split(':')[1]) for a in sys.argv if a.startswith('base=') for q in a[5:].split(',')}
    C=[('today','',{})]+([(q.split(':')[0],'set',{q.split(':')[0]:float(q.split(':')[1])}) for q in some.split(',')] if some else [(k,d,{k:t+.5*((hi if d=='up' else lo)-t)}) for k in K for t,lo,hi in (N[k],) for d in ('down','up') if (hi if d=='up' else lo)!=t]); s=Stage(O,f); t0=time.time(); R=s.all([{**base,**c} for *_,c in C],'feel-'+kind,say=True); json.dump([dict(k=k,d=d,set=c,got=r) for (k,d,c),r in zip(C,R)],open(sys.argv[3],'w'),indent=0); print('%d s'%(time.time()-t0))
