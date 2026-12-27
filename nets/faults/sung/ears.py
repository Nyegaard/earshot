"""ears.py learn <lines folder> : the judges of a sung vowel that are nets. Learned from VocalSet's singers alone; four of them are kept aside and asked at the end.
Vowel: which of a e i o u is this (a straight line through the net's thoughts). Near: how far from the nearest people on the same vowel. Taste, faults: ../liked.pt, ../written.pt"""
import os,sys,json,numpy as np,torch,soxr; from concurrent.futures import ThreadPoolExecutor
HERE=os.path.dirname(os.path.abspath(__file__)); sys.path[:0]=[os.path.dirname(HERE),os.path.dirname(os.path.dirname(os.path.dirname(HERE)))]; from net import load; from measure import read,R; from earshot import faults
def batches(X,size=24):
    o=np.argsort([-len(x) for x in X])
    for k in range(0,len(X),size): i=o[k:k+size]; n=max(len(X[j]) for j in i); yield i,torch.tensor(np.stack([np.pad(X[j],(0,n-len(X[j]))) for j in i]).astype('f4')).cuda(),[len(X[j]) for j in i]
def windows(I,names,least=.3):
    "[(clip, vowel, sex, from, to)] the middle of every note that is long enough, at most five a line"
    W=[]
    for i,n in enumerate(names):
        q=[(a,b) for a,b,_ in I[n]['notes'] if b-a>=least]; q=q[::max(1,int(np.ceil(len(q)/5)))]
        for a,b in q:
            for u in ((.5,) if b-a<1.4 else (.25,.5,.75)): c=a+(b-a)*u; d=min(.2,(b-a)*.3); W.append((i,I[n]['vowel'],I[n]['sex'],c-d,c+d))
    return W
class Thoughts:
    def __init__(s,p='before_writing.pt'): s.m=load(os.path.dirname(HERE)+'/'+p)
    @torch.no_grad()
    def __call__(s,X,W):
        "mean and spread of every thought in every window"
        O=torch.zeros(len(W),4224,device='cuda'); by={}
        for j,w in enumerate(W): by.setdefault(w[0],[]).append(j)
        for i,x,L in batches(X,16):
            js=[(b,j) for b,q in enumerate(i) for j in by.get(int(q),())]
            if not js: continue
            k=s.m.thoughts(x)[0][:,:2112]; T=k.shape[2]; B=torch.tensor([b for b,_ in js]).cuda(); a=torch.tensor([min(T-3,max(0,int(W[j][3]*200.45))) for _,j in js]).cuda(); e=torch.minimum(torch.maximum(torch.tensor([int(W[j][4]*200.45) for _,j in js]).cuda(),a+2),torch.tensor(T).cuda()); n=(e-a)[:,None]; J=torch.tensor([j for _,j in js]).cuda()
            c=torch.nn.functional.pad(k.double().cumsum(2),(1,0)); m=(c[B,:,e]-c[B,:,a])/n; c=torch.nn.functional.pad((k**2).double().cumsum(2),(1,0)); v=(c[B,:,e]-c[B,:,a])/n-m*m; O[J]=torch.cat([m,v.clamp(min=0).sqrt()],1).float()
        return O
def loud(x): return x*.1/(np.sqrt((x**2).mean())+1e-9)
def probe(Z,y,k,like=.003):
    W=torch.zeros(Z.shape[1]+1,k,device='cuda',requires_grad=True); o=torch.optim.LBFGS([W],1.,120,history_size=10,line_search_fn='strong_wolfe'); y=torch.tensor(y).cuda()
    def f(): o.zero_grad(); l=torch.nn.functional.cross_entropy(Z@W[:-1]+W[-1],y)+like*W[:-1].pow(2).sum(); l.backward(); return l
    o.step(f); return W.detach()
class Vowel:
    def __init__(s,O,W,dims=160):
        s.mu=O.mean(0); s.sd=O.std(0)+1e-3; torch.manual_seed(1); U,z,V=torch.pca_lowrank((O-s.mu)/s.sd,dims,niter=6); s.V=V; s.sc=z/len(O)**.5; s.W=probe(s.z(O),['aeiou'.index(w[1]) for w in W],5)
    def z(s,O): return ((O-s.mu)/s.sd)@s.V/s.sc
    def __call__(s,O): return torch.softmax(s.z(O)@s.W[:-1]+s.W[-1],1).cpu().numpy()
class Near:
    def __init__(s,O,W,who,dims=48,k=5):
        s.k=k; s.sd=O.std(0)+1e-3; s.m={}; K=np.array([w[1]+w[2] for w in W]); who=np.array(who)
        for q in sorted(set(K)):
            i=np.where(K==q)[0]; A=O[torch.tensor(i).cuda()]/s.sd; mu=A.mean(0); torch.manual_seed(1); U,z,V=torch.pca_lowrank(A-mu,min(dims,len(i)//3),niter=6); sc=z/len(i)**.5; r=(A-mu)@V/sc; D=torch.cdist(r,r); w=who[i]; D[torch.tensor(w[:,None]==w[None]).cuda()]=1e9; s.m[q]=(mu,V,sc,r,float(D.topk(k,largest=False).values.mean()))       # nearest among OTHER singers
    def __call__(s,O,W):
        o=np.full(len(W),np.nan); K=np.array([w[1]+w[2] for w in W])
        for q,(mu,V,sc,r,own) in s.m.items():
            i=np.where(K==q)[0]
            if len(i): o[i]=(torch.cdist((O[torch.tensor(i).cuda()]/s.sd-mu)@V/sc,r).topk(s.k,largest=False).values.mean(1)/own).cpu().numpy()
        return o
def per(v,W,n): i=np.array([w[0] for w in W]); return np.bincount(i,np.nan_to_num(v),n)/np.maximum(1,np.bincount(i,minlength=n))
if __name__=='__main__':
    D=sys.argv[2]; I=json.load(open(D+'/index.json')); N=list(I)
    with ThreadPoolExecutor(6) as p: X=list(p.map(lambda n: loud(read(I[n]['file'],I[n]['a'],I[n]['long'])),N))
    W=windows(I,N); O=Thoughts()(X,W); held=np.array([I[N[w[0]]]['held'] for w in W]); who=[I[N[w[0]]]['who'] for w in W]; torch.save(dict(O=O.half().cpu(),W=W,held=held,who=who),D+'/ears.pt'); t=np.where(~held)[0]; h=np.where(held)[0]; pick=lambda i: O[torch.tensor(i).cuda()]
    v=Vowel(pick(t),[W[i] for i in t]); P=v(pick(h)); y=np.array(['aeiou'.index(W[i][1]) for i in h]); s=np.array([W[i][2] for i in h]); print(len(t),'windows to learn from,',len(h),'by four other singers: right vowel %.2f'%(P.argmax(1)==y).mean())
    for q in 'fm':
        for a,b in enumerate('aeiou'): j=(y==a)&(s==q); print(q,b,' '.join('%s %.2f'%(c,x) for c,x in zip('aeiou',np.bincount(P[j].argmax(1),minlength=5)/j.sum())))
    n=Near(pick(t),[W[i] for i in t],[who[i] for i in t]); d=n(pick(h),[W[i] for i in h]); print('distance of singers it never met (1 = as far as the others are from each other):',{w:round(float(d[[who[i]==w for i in h]].mean()),2) for w in sorted({who[i] for i in h})})
