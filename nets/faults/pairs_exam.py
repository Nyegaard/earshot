"""pairs_exam.py <pairs folder> <net.pt> .. : phrases and a singer it never had lessons from. Does the take with the rejected consonant get more of the fault, and is that the fault it names?"""
import sys, collections, torch, maker, songs; from net import Net,load; from pairs import Pairs
_u={}
def usual_t():
    if 'u' not in _u: from rounds_test import usual; _u['u']=torch.tensor(usual()).cuda()
    return _u['u']
@torch.no_grad()
def pairs_exam(m,P,least=.4):
    was=m.training; m.eval(); u=usual_t(); R=collections.OrderedDict()
    for i in range(0,len(P.P),16):
        a,b=m(P.x(slice(i,i+16))).float().sigmoid(),m(P.y(slice(i,i+16))).float().sigmoid()
        d=(b-a).mean(2)/u
        for k in range(len(d)):
            if P.L[i+k].max()<least*.5: continue
            f=int(P.f[i+k]); r=R.setdefault(P.fam[i+k],[0,0,0,0.]); r[0]+=1; r[1]+=float(d[k,f]>0); r[2]+=float(int(d[k].argmax())==f); r[3]+=float(d[k,f])
    m.train(was); return {k:(v[1]/v[0],v[2]/v[0],v[3]/v[0],v[0]) for k,v in R.items()}
def show(r): return ' '.join(f'{k} {v[0]:.2f}/{v[1]:.2f}' for k,v in sorted(r.items()))+' | all %.2f/%.2f'%tuple(sum(v[j]*v[3] for v in r.values())/sum(v[3] for v in r.values()) for j in (0,1))
if __name__=='__main__':
    P=Pairs(sys.argv[1],Net().cuda().ears,True); print(len(P.P),'pairs. found / named, per kind')
    for n in sys.argv[2:]: m=load(n); print(n.replace('\\','/').split('/')[-1],show(pairs_exam(m,P)),flush=True)
