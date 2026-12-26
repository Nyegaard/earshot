"""exam.py <net.pt> .. [folder of synthetic singing it never learned from]
One fault at a time on singers it never heard. Is more of it heard in the spoiled one, is the right fault named, and does the strength follow?"""
import sys, torch, songs, maker; from net import Net
@torch.no_grad()
def exam(m,src,k=6,by_strength=False):
    m.eval(); s=torch.get_rng_state(); g=torch.cuda.get_rng_state(); torch.manual_seed(7); C=torch.zeros(8,8); hit=torch.zeros(8,2); false=[]; rows=[]
    for _ in range(k):
        x=maker.crowd(songs.batch(*src,40)); on=torch.zeros(40,8,dtype=torch.bool,device='cuda'); on[torch.arange(40),torch.arange(40)%8]=True; y,L=maker.spoil(x,on); x,y=maker.room([x,y]); p,q=m(x).sigmoid(),m(y).sigmoid(); false.append(p.mean((0,2)))
        for i in range(40):
            f=i%8
            if L[i,f].max()>.35: hit[f,0]+=1; hit[f,1]+=float((q-p)[i,f].mean()>0); rows.append((f,(q-p)[i].clamp(0).mean(1),L[i,f].mean()))
    big=torch.stack([torch.stack([r[2] for r in rows if r[0]==f]).mean() if any(r[0]==f for r in rows) else torch.tensor(1.,device='cuda') for f in range(8)])          # hiss lasts, a click doesn't: compare each with its usual amount
    for f,v,_ in rows: C[f,int((v/big).argmax())]+=1
    torch.set_rng_state(s); torch.cuda.set_rng_state(g); m.train()
    if by_strength: from scipy.stats import spearmanr; return hit,C,[float(spearmanr([float(r[1][f]) for r in rows if r[0]==f],[float(r[2]) for r in rows if r[0]==f])[0]) for f in range(8)]
    return hit,C,torch.stack(false).mean(0)
if __name__=='__main__':
    nets=[a for a in sys.argv[1:] if a.endswith('.pt')]; syn=[a for a in sys.argv[1:] if not a.endswith('.pt')]; S={'people':songs.load(True)[:3]}
    if syn: S['synthetic']=songs.load_synth(syn[0])[:3]
    for n in nets:
        m=Net().cuda(); m.load_state_dict(torch.load(n,weights_only=True))
        for k,src in S.items(): h,C,r=exam(m,src,12,True); print(f'{n[-9:]} {k:9s} found {float(h[:,1].sum()/h[:,0].sum()):.3f} named {float(C.diag().sum()/C.sum()):.2f} |',' '.join(f'{f[:5]} {float(a[1]/max(1,a[0])):.2f}/{float(C[i,i]/max(1,C[i].sum())):.2f}/{r[i]:.2f}' for i,(f,a) in enumerate(zip(maker.FAULTS,h))),flush=True)
