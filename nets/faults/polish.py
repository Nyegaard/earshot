"""polish.py <in.pt> <out.pt> <pairs folder> [steps] : a little ordinary training after the writing, on both kinds of lessons at once. The running means stay as they are, because the written channels count on them."""
import sys, time, math, torch, torch.nn as nn, torch.nn.functional as F, songs, maker; from net import load; from exam import exam; from pairs import Pairs; from pairs_exam import pairs_exam,show
torch.manual_seed(12); torch.backends.cudnn.benchmark=True; torch.set_float32_matmul_precision('high'); N=int(sys.argv[4]) if len(sys.argv)>4 else 1200
a,st,w,_=songs.load(False); A,ST,W,_=songs.load(True); m=load(sys.argv[1]); P=Pairs(sys.argv[3],m.ears,False); H=Pairs(sys.argv[3],m.ears,True); ema={k:v.clone() for k,v in m.state_dict().items()}; opt=torch.optim.AdamW(m.parameters(),3e-4,weight_decay=0.); t=time.time()
bce=F.binary_cross_entropy_with_logits
def still(m):
    m.train()
    for q in m.modules():
        if isinstance(q,nn.BatchNorm1d): q.eval()
still(m)
for i in range(1,N+1):
    for q in opt.param_groups: q['lr']=3e-4*min(1,i/100)*(.5+.5*math.cos(math.pi*i/N))+1e-6
    with torch.no_grad():
        x=maker.crowd(songs.batch(a,st,w,16)); on=torch.rand(16,8,device='cuda')<.22; on[:,7]&=~on[:,2]; y,L=maker.spoil(x,on); x,y=maker.room([x,y]); X,Y,M,_=P.batch(12); X,Y=maker.room([X,Y]); L,M=L[:,:,:601],M[:,:,:601]
    c,d=m(torch.cat([x,X,y,Y])).float().chunk(2); T=min(c.shape[2],601); c,d,l=c[:,:,:T],d[:,:,:T],torch.cat([L,M])[:,:,:T]; n=16
    loss=8*bce(d[:n],l[:n])+4*bce(c[:n],torch.zeros_like(l[:n]))+3*bce(d[n:],l[n:])+3*bce(c[n:],torch.zeros_like(l[n:]))+20*F.mse_loss(d.sigmoid()-c.sigmoid(),l*(1-c.sigmoid().detach()))
    opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(),1.); opt.step()
    with torch.no_grad():
        for k,v in m.state_dict().items(): ema[k]=v.clone() if not v.is_floating_point() else ema[k].lerp(v,.01)
    if i%100==0: print(i,'%.0fs %.1f GB'%(time.time()-t,torch.cuda.max_memory_reserved()/1e9),flush=True)
    if i==N:
        m.load_state_dict(ema); m.eval(); torch.save(ema,sys.argv[2]); hit,C,fa=exam(m,(A,ST,W)); m.eval(); print(f'{sys.argv[2][-12:]} {time.time()-t:.0f}s people found %.3f named %.2f'%(hit[:,1].sum()/hit[:,0].sum(),C.diag().sum()/C.sum()),'| pairs',show(pairs_exam(m,H)),flush=True)
