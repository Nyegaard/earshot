"""effects.py <lines folder> <feel.json> [least] : what every number does, in the singers' own spreads (z), biggest first"""
import sys,json; O=sys.argv[1]; F=json.load(open(sys.argv[2])); least=float(sys.argv[3]) if len(sys.argv)>3 else .5; from people import grouped,normal; I=json.load(open(O+'/index.json')); P=json.load(open(O+'/people.json'))
names=[l.split('\t')[0].rstrip('~') for l in open(O+'/'+('feel-own' if 'own' in sys.argv[2] else 'feel-follow')+'.tsv')]; st={I[n]['style'].split('_')[0] for n in names}; A=grouped(I,P,[n for n,i in I.items() if not i['held'] and i['style'].split('_')[0] in st]); Z={x:normal(A,x) for x in 'fm'}; b=F[0]['got']; NET=dict(right=.02,near=.02,taste=1,strayed=1)
if 'today' in sys.argv: [print('%-26s'%k,'   '.join('%s people %7.2f ±%5.2f ours %7.2f (%+5.1f)'%(x,*Z[x][k],b[x][k],(b[x][k]-Z[x][k][0])/Z[x][k][1]) for x in 'fm' if k in b[x])) for k in sorted(Z['f']) if k in b['f']]; print({x:{k:round(b[x][k],3) for k in NET if k in b[x]} for x in 'fm'})
for r in F[1:]:
    for x in 'fm':
        q=sorted(((r['got'][x][k]-v)/(Z[x][k][1] if k in Z[x] else NET[k]),k) for k,v in b[x].items() if (k in Z[x] or k in NET) and k in r['got'][x]); q=sorted([z for z in q if abs(z[0])>=least],key=lambda z:-abs(z[0]))[:9]
        if q: print('%-11s %-7.4g %s '%(r['k'],r['set'][r['k']],x),', '.join('%s %+.1f'%(k,v) for v,k in q))
