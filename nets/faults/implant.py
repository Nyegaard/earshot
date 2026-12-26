"""implant.py <in.pt> <out.pt> <pairs folder> [leave=kind,kind] [how=all|last] [hold=1] [like=3e-4] : teaches the net by writing into its weights, without training it.

The net already sees far more than it says. Every block has 192 thoughts about every 5 ms. Which mix of them tells a rejected consonant from a
picked one is a small convex problem with one best answer, held in place by the old lessons, so that nothing is forgotten. That mix is then
written into the net as one new channel per fault: each block adds its part to it, no block listens to it, and the last layer reads it."""
import sys, time, torch, torch.nn.functional as F, maker, songs; from net import Net,load; from pairs import Pairs
@torch.no_grad()
def old_lessons(m,n,seed,keep=40):
    "human singing, clean and spoiled, as before"
    a,st,w,_=songs.load(False); torch.manual_seed(seed); K,O,Y=[],[],[]
    for _ in range(n):
        x=maker.crowd(songs.batch(a,st,w,24)); on=torch.rand(24,8,device='cuda')<.22; on[:,7]&=~on[:,2]; y,L=maker.spoil(x,on); x,y=maker.room([x,y])
        for s,l in ((x,torch.zeros_like(L)),(y,L)):
            k,o=m.thoughts(s); T=min(k.shape[2],l.shape[2]); i=torch.randint(0,T,(24,keep),device='cuda'); hot=torch.multinomial(l[:,:,:T].amax(1)+1e-3,keep); i=torch.cat([i,hot],1)
            g=lambda z: z[:,:,:T].gather(2,i[:,None].expand(-1,z.shape[1],-1)).transpose(1,2).reshape(-1,z.shape[1]); K.append(g(k).half().cpu()); O.append(g(o).cpu()); Y.append(g(l).cpu())
    return torch.cat(K),torch.cat(O),torch.cat(Y)
@torch.no_grad()
def sung(m,P,n,seed,keep=24):
    "the picked and the rejected one at the same moments, each time in another room"
    torch.manual_seed(seed); K,O,Y,W,D=[],[],[],[],[]
    for _ in range(n):
        x,y,L,i=P.batch(24); x,y=maker.room([x,y]); ks=[]
        for s in (x,y): ks.append(m.thoughts(s))
        T=min(ks[0][0].shape[2],L.shape[2]); l=L[:,:,:T].amax(1); at=torch.cat([torch.multinomial(l+1e-3,keep),torch.randint(0,T,(24,keep//2),device='cuda')],1); g=lambda z: z[:,:,:T].gather(2,at[:,None].expand(-1,z.shape[1],-1)).transpose(1,2).reshape(-1,z.shape[1])
        for (k,o),q in zip(ks,(torch.zeros_like(L),L)): K.append(g(k).half().cpu()); O.append(g(o).cpu()); Y.append(g(q).cpu()); D.append(i[:,None].expand(-1,at.shape[1]).reshape(-1).cpu())
    return torch.cat(K),torch.cat(O),torch.cat(Y),torch.cat(D)
def solve(old,new,hold=1.,like=3e-4,steps=60,which=None,most=110000):
    "the one best mix: right about the sung pairs, right about the old lessons, and no bigger than it has to be"
    g=torch.Generator().manual_seed(1); old,new=[[v[i] for v in s[:3]] for s in (old,new) for i in (torch.randperm(len(s[0]),generator=g)[:most],)]
    K=torch.cat([old[0],new[0]]); K=(K if which is None else K[:,which.cpu()]).cuda(); O=torch.cat([old[1],new[1]]).cuda(); Y=torch.cat([old[2],new[2]]).cuda(); n=len(old[0]); w=torch.cat([torch.full((n,),hold/n),torch.full((len(new[0]),),1/len(new[0]))]).cuda(); C=K.split(16384)
    mu=sum(c.float().sum(0) for c in C)/len(K); sd=(sum((c.float()-mu).pow(2).sum(0) for c in C)/len(K)).sqrt()+1e-3
    for c in C: c.copy_(((c.float()-mu)/sd).clamp(-12,12))
    V=torch.zeros(K.shape[1],8,device='cuda',requires_grad=True); b=torch.zeros(8,device='cuda',requires_grad=True); opt=torch.optim.LBFGS([V,b],1.,steps,history_size=12,line_search_fn='strong_wolfe'); os_,ys,ws=O.split(16384),Y.split(16384),w.split(16384)
    def f():
        opt.zero_grad(); t=like*V.pow(2).sum(); t.backward(); t=t.detach()
        for c,o,y,q in zip(C,os_,ys,ws): l=(F.binary_cross_entropy_with_logits(o+c.float()@V+b,y,reduction='none').sum(1)*q).sum(); l.backward(); t=t+l.detach()
        return t
    first=float(f()); opt.step(f); last=float(f()); V=V.detach()/sd[:,None]; return V,b.detach()-mu@V,first,last
@torch.no_grad()
def write(m,V,b,which=None,room=60.):
    "V [2112, 8] becomes weights: 8 new channels"
    if which is not None: q=torch.zeros(2112,8,device='cuda'); q[which]=V; V=q
    s=m.state_dict(); e=s['i.weight'].shape[0]-192; n=Net(e=e+8).cuda().eval(); t=n.state_dict(); C=192+e
    for k,v in s.items():
        if k in t and t[k].shape==v.shape: t[k]=v.clone()
    def grow(name,dim,fill=0.): v=s[name]; z=list(v.shape); z[dim]=8; t[name]=torch.cat([v,torch.full(z,fill,device=v.device,dtype=v.dtype)],dim)
    for k in ('i.weight','i.bias'): grow(k,0)
    for i in range(10):
        for k in ('weight','bias','running_mean'): grow(f'b.{i}.n.{k}',0)
        grow(f'b.{i}.n.running_var',0,1.); grow(f'b.{i}.a.weight',1); grow(f'b.{i}.b.weight',0); grow(f'b.{i}.b.bias',0); t[f'b.{i}.b.weight'][C:,:,0]=V[i*192:(i+1)*192].T
    grow('n.weight',0,1.); grow('n.bias',0,room); grow('n.running_mean',0); grow('n.running_var',0,1-1e-5); grow('o.weight',1); t['o.weight'][torch.arange(8),C+torch.arange(8),0]=1.; t['o.weight'][:,:192,0]+=V[1920:2112].T; t['o.bias']=s['o.bias']+b-room
    n.load_state_dict(t); return n
def study(m,path,folder):
    "what the net thinks of the old lessons and of the sung pairs. Kept in a file next to the net, because it takes the longest"
    import os; f=path[:-3]+'_thoughts.pt'
    if os.path.exists(f) and os.path.getmtime(f)>max(os.path.getmtime(path),os.path.getmtime(folder+'/pairs.json')): return torch.load(f,weights_only=True)
    P=Pairs(folder,m.ears,False); r=dict(old=old_lessons(m,60,5),new=sung(m,P,130,6),kinds=P.fam); torch.save(r,f); return r
def implant(m,r,leave=(),how='all',hold=1.,like=3e-4):
    ok=torch.tensor([k not in leave for k in r['kinds']])[r['new'][3]]; torch.cuda.empty_cache(); which=torch.arange(1920,2112,device='cuda') if how=='last' else None; new=tuple(v[ok] for v in r['new'][:3]); V,b,a,z=solve(r['old'],new,hold,like,which=which); return write(m,V,b,which),'%d old and %d new moments, loss %.4f -> %.4f'%(len(r['old'][0]),len(new[0]),a,z),(V,b,which)
if __name__=='__main__':
    opt=dict(a.split('=',1) for a in sys.argv[4:]); t=time.time(); m=load(sys.argv[1]); r=study(m,sys.argv[1],sys.argv[3]); u=time.time(); n,told,(V,b,which)=implant(m,r,opt.get('leave','').split(','),opt.get('how','all'),float(opt.get('hold',1)),float(opt.get('like',3e-4))); torch.save(n.state_dict(),sys.argv[2])
    with torch.no_grad(): x=torch.randn(2,132300,device='cuda')*.1; k,o=m.thoughts(x); k=k if which is None else k[:,which]; e=float((n(x)-(o+torch.einsum('bkt,kf->bft',k,V)+b[None,:,None])).abs().max())
    print(f'{told}; studied {u-t:.0f} s, solved and written in {time.time()-u:.0f} s, as meant to within {e:.1e}')
