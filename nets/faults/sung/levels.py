"""levels.py <lines folder> <base.json> <out.json> : the last step. How loud each vowel is against the others, brought to what people do, with the synth's levelling numbers (dB per corner of the vowel chart, him and her)"""
import sys,json; from sing import *
if __name__=='__main__':
    O,f,out=sys.argv[1:4]; L=json.load(open(f))['landed']; s=Stage(O,O+'/feel-follow.tsv',nets=False); C={x:dict.fromkeys('aeiou',0.) for x in 'fm'}
    def full():
        o=dict(L)
        for x,who in (('m','him'),('f','her')):
            c=C[x]; q={'I':c['i'],'E':c['e'],'A':c['a'],'O':c['o'],'U':c['u'],'Y':(c['i']+c['u'])/2,'Oe':(c['e']+c['o'])/2,'Eh':(c['e']+c['a'])/2,'Oh':(c['a']+c['o'])/2}; o.update({who+k:round(float(np.clip(v,-10,10)),2) for k,v in q.items()})
        return o
    for t in range(3):
        g=s.all([full()],'levels')[0]
        for x in 'fm':
            d={v:s.normal[x][f'vowel {v}: level'][0]-g[x][f'vowel {v}: level'] for v in 'aeiou'}; print(t,x,'ours',{v:round(g[x][f'vowel {v}: level'],1) for v in 'aeiou'},'still off',{v:round(d[v],1) for v in d},flush=True)
            if t<2: C[x]={v:C[x][v]+d[v] for v in d}; m=np.mean(list(C[x].values())); C[x]={v:c-m for v,c in C[x].items()}
    json.dump(dict(landed=full()),open(out,'w')); print({k:v for k,v in full().items() if k not in L})
