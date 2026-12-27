"""compare.py <lines folder> <own|follow|both> <name=file.json|name=today> .. : whole sets of numbers side by side, on the singers they were fitted to and on the four kept aside. The first one is what the others are compared with"""
import sys,json; from sing import *; from solve import price
if __name__=='__main__':
    O,kind=sys.argv[1:3]; T=[a.split('=',1) for a in sys.argv[3:]]; C=[{} if f=='today' else json.load(open(f))['landed'] for _,f in T]
    src={'fitted':(open(O+'/feel-own.tsv').readlines() if kind!='follow' else [])+(open(O+'/feel-follow.tsv').readlines() if kind!='own' else []),'aside':[l for l in open(O+'/panel-held.tsv') if 'fast' not in l.split('\t')[0] and (kind=='both' or l.split('\t')[0].endswith('~')==(kind=='own'))]}
    for t,l in src.items():
        g=f'{O}/compare-{t}.tsv'; open(g,'w',newline='\n').writelines(l); s=Stage(O,g); R=s.all(C,'compare'); Q=[price(r,s.normal,R[0],2.,True) for r in R]
        for (n,_),r,q in zip(T,R,Q): print('%-7s %-14s her %5.1f him %5.1f '%(t,n,*[sum(v for k,v in q.items() if k[1]==x) for x in 'fm']),'  '.join('%s %s'%(k,'/'.join('%.2f'%r[x][k] for x in 'fm')) for k in ('right','near','taste','strayed','tone 1-2k','tone 2-3.5k','drift cents','held 8%','held 20%','step past %','louder per octave') if k in r['f']),flush=True)
        if t=='aside':
            for x in 'fm': print(x,'worst left:',', '.join('%s %.1f'%(k[0],v) for k,v in sorted(Q[-1].items(),key=lambda q:-q[1]) if k[1]==x and v>1))
