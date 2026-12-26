"""train.py <out.pt> <steps> [start.pt|-] [folder of synthetic singing]   About 0.15 s a step on an RTX 4070.
Human singing teaches what is wrong and what is not. Synthetic singing may be faulty to begin with, so there only the difference counts."""
import sys, time, math, torch, torch.nn.functional as F, songs, maker; from net import Net; from exam import exam
out,N=sys.argv[1],int(sys.argv[2]); torch.manual_seed(int(time.time())%9999); torch.backends.cudnn.benchmark=True
a,st,w,h=songs.load(False); A,ST,W,H=songs.load(True); print('lessons %.1f h, held out %.1f h'%(h,H),flush=True)
m=Net().cuda()
SY=songs.load_synth(sys.argv[4]) if len(sys.argv)>4 else None
if SY: print('synthetic %.1f h'%SY[3],flush=True)
if len(sys.argv)>3 and sys.argv[3]!='-': m.load_state_dict(torch.load(sys.argv[3],weights_only=True))
ema={k:v.clone() for k,v in m.state_dict().items()}; opt=torch.optim.AdamW(m.parameters(),1.5e-3,weight_decay=.01)
def pair(a,st,w,n,p=.22):
    x=maker.crowd(songs.batch(a,st,w,n)); on=torch.rand(n,8,device='cuda')<p; on[:,7]&=~on[:,2]; y,L=maker.spoil(x,on); x,y=maker.room([x,y]); return x,y,L[:,:,:601],on
t=time.time(); run=0
for i in range(1,N+1):
    for q in opt.param_groups: q['lr']=1.5e-3*min(1,i/300)*(.5+.5*math.cos(math.pi*i/N))+1e-5
    x,y,L,_=pair(a,st,w,40 if not SY else 26); n=len(x)
    if SY: X,Y,LL,_=pair(*SY[:3],14); x,y,L=torch.cat([x,X]),torch.cat([y,Y]),torch.cat([L,LL])
    with torch.autocast('cuda',torch.bfloat16): o=m(torch.cat([x,y]))
    c,d=o.float().chunk(2); L=L[:,:,:c.shape[2]]; loss=8*F.binary_cross_entropy_with_logits(d[:n],L[:n])+4*F.binary_cross_entropy_with_logits(c[:n],torch.zeros_like(c[:n]))+20*F.mse_loss(d.sigmoid()-c.sigmoid(),L*(1-(c.sigmoid().detach() if SY else 0)))
    opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(),1.); opt.step(); run+=loss.item()
    with torch.no_grad():
        for k,v in m.state_dict().items(): ema[k]=v.clone() if not v.is_floating_point() else ema[k].lerp(v,.002 if i>500 else .05)
    if i%max(1,N//10)==0 or i==N:
        keep={k:v.clone() for k,v in m.state_dict().items()}; m.load_state_dict(ema); hit,C,fa=exam(m,(A,ST,W)); torch.save(ema,out); m.load_state_dict(keep)
        print(f'{i} {time.time()-t:.0f}s loss {run/max(1,N//10):.3f} | heard more in the spoiled one:',' '.join(f'{n[:5]} {h[1]/max(1,h[0]):.2f}' for n,h in zip(maker.FAULTS,hit)),'| named right %.2f'%(C.diag().sum()/C.sum()),'| in clean',' '.join('%.3f'%k for k in fa.tolist()),flush=True); run=0
print(maker.FAULTS); print(C.int())
