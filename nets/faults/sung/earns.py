"""earns.py <lines folder> <landed.json> <own|follow|both> <out.json> [base=other.json] [singer=TgSing2.exe] : what each number earns on its own, and what is lost without it, on the singers it was fitted to and on the four kept aside. Minus = better"""
import sys,json; from sing import *; from solve import price
if __name__=='__main__':
    O,f,kind,out=sys.argv[1:5]; arg=lambda k,d=None: next((a[len(k)+1:] for a in sys.argv if a.startswith(k+'=')),d); L=json.load(open(f))['landed']; B=json.load(open(arg('base')))['landed'] if arg('base') else {}; N=numbers(); K=[k for k in L if abs(L[k]-B.get(k,N[k][0]))>1e-6*max(1,abs(N[k][0]))]; stay=float(arg('stay','2'))
    C=[B,L]+[{**B,k:L[k]} for k in K]+[{**{q:v for q,v in L.items() if q!=k},**({k:B[k]} if k in B else {})} for k in K]; Y={}
    pick=lambda t: [l for l in open(O+t) if kind=='both' or l.split('\t')[0].endswith('~')==(kind=='own')]
    src={'fitted':(open(O+'/feel-own.tsv').readlines() if kind!='follow' else [])+(open(O+'/feel-follow.tsv').readlines() if kind!='own' else []),'aside':[l for l in pick('/panel-held.tsv') if 'fast' not in l.split('\t')[0]]}
    for t,l in src.items(): g=f'{O}/earns-{t}.tsv'; open(g,'w',newline='\n').writelines(l); s=Stage(O,g); R=s.all(C,'earns'); Y[t]=[{x:sum(v for k,v in price(r,s.normal,R[0],stay,True).items() if k[1]==x) for x in 'fm'} for r in R]
    n=len(K); d=lambda i,j: '  '.join('%s %+6.1f %+6.1f'%(t,*[Y[t][i][x]-Y[t][j][x] for x in 'fm']) for t in Y)
    print('                         '+'  '.join('%s: her %5.1f, him %5.1f'%(t,*[Y[t][0][x] for x in 'fm']) for t in Y),'before'); print('all together             ',d(1,0)); print('                          ALONE (her, him)                                | PUT BACK (plus = it is missed)')
    for i in sorted(range(n),key=lambda i:-sum(Y['fitted'][2+n+i].values())): print('%-11s %8.4g>%-8.4g'%(K[i],B.get(K[i],N[K[i]][0]),L[K[i]]),d(2+i,0),' | ',d(2+n+i,1))
    json.dump(dict(numbers=K,got=Y),open(out,'w'))
