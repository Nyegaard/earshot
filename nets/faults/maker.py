"""Takes clean singing and spoils it in seven known ways, on the graphics card, so that a net can learn to hear what is wrong and where.
Every fault comes with its strength, 200 times a second: 0 = not there, 1 = sticks out by 17 dB or more (or as much is missing)."""
import math, torch, torch.nn.functional as F
R=44100; HOP=220
FAULTS=['click','pop','hiss','puff','maraca','lisp','swallowed','muffled']
def U(n,a,b,d): return a+(b-a)*torch.rand(n,device=d)
def logU(n,a,b,d): return torch.exp(U(n,math.log(a),math.log(b),d))
def db(g): return 10**(g/20)
def pool(p,w):                                                        # running mean over w samples, same length
    c=F.pad(torch.cumsum(p.double(),-1),(1,0)); T=p.shape[-1]; h=w//2; i=torch.arange(T,device=p.device); a=(i-h).clamp(0); b=(i+h+1).clamp(max=T); return ((c[...,b]-c[...,a])/(b-a)).float().clamp(0)
def frames(e): return e[...,::HOP]
def band(n,lo,hi,d,w=.08,tilt=None):                                    # [B, n/2+1] amplitude shapes with soft sides
    f=torch.log(torch.fft.rfftfreq(n,1/R,device=d).clamp(20))[None]; H=torch.sigmoid((f-torch.log(lo)[:,None])/w)*torch.sigmoid((torch.log(hi)[:,None]-f)/w)
    return H if tilt is None else H*torch.exp(tilt[:,None]*(f-7.5))
def onsets(x):                                                        # where the bright sounds begin: weights [B, frames of 110]
    B,T=x.shape; d=x.device; n=T; h=torch.fft.irfft(torch.fft.rfft(x)*band(n,torch.full((B,),3000.,device=d),torch.full((B,),16000.,device=d),d),n)
    e=10*torch.log10(F.avg_pool1d((h**2)[:,None],110)[:,0]+1e-10); past=-F.max_pool1d(F.pad(-e,(8,0))[:,None],8,1)[:,0,:e.shape[1]]
    c=((e-past)>12)&(e>e.amax(1,keepdim=True)-32); first=c&~F.pad(c,(1,0))[:,:-1]; first[:,:20]=False; first[:,-40:]=False; return first.float(), e
def pick(w,n):                                                         # n places per clip; a clip without any gives none
    has=w.sum(1)>0; i=torch.multinomial(w+(~has)[:,None]*1.,n,replacement=True); return i*110, has
def spoil(x,on,rng=None):
    """x [B,T] clean, about 0.1 rms. on [B,8] bool: which faults. Gives the spoiled sound and [B,8,frames] strengths."""
    B,T=x.shape; d=x.device; t=torch.arange(T,device=d)[None]/R; L=torch.zeros(B,len(FAULTS),(T+HOP-1)//HOP,device=d); y=x.clone(); w,e=onsets(x)
    loud=pool(x**2,2205); top=loud.amax(1,keepdim=True); active=(loud>top*1e-3)
    # --- things missing: a mask over the spectrogram
    N,H=1024,256; win=torch.hann_window(N,device=d); X=torch.stft(x,N,H,window=win,return_complex=True); f=torch.fft.rfftfreq(N,1/R,device=d); P=X.abs()**2; tt=torch.arange(X.shape[2],device=d)[None]*H/R
    M=torch.zeros(B,len(f),X.shape[2],device=d); at=lambda s: F.interpolate(s[:,None],size=L.shape[2],mode='linear',align_corners=True)[:,0]
    hi,lo=P[:,f>4000].sum(1),P[:,(f>100)&(f<3000)].sum(1); ess=((hi>lo*.7)&(hi>hi.amax(1,keepdim=True)*1e-3)).float(); ess=F.avg_pool1d(ess[:,None],5,1,2)[:,0]
    g=U(B,4,22,d)*on[:,5]; fc=logU(B,6500,11000,d); M-=(g[:,None,None]*torch.sigmoid((f[None,:,None]-fc[:,None,None])/400)*ess[:,None]); L[:,5]=at(ess*(g/17).clamp(max=1)[:,None])
    s,has=pick(w,6); g=U((B,6),10,34,d)*(on[:,6]&has)[:,None]*(torch.rand(B,6,device=d)<.7); f1=logU(B,400,1500,d)
    for k in range(6):
        a=s[:,k:k+1]/R; q=torch.sigmoid((tt-a+.012)/.003)*torch.sigmoid((a+U((B,1),.02,.07,d)-tt)/.006); m=(g[:,k,None]*q); M=torch.minimum(M,-m[:,None]*torch.sigmoid((f[None,:,None]-f1[:,None,None])/150)); L[:,6]=torch.maximum(L[:,6],at((m/22).clamp(max=1)))
    g=U(B,5,22,d)*on[:,7]; fc=logU(B,1200,4500,d); M-=g[:,None,None]*torch.sigmoid((f[None,:,None].clamp(20).log()-fc[:,None,None].log())/.25); L[:,7]=(g/17).clamp(max=1)[:,None]*frames(active.float())
    y=torch.istft(X*db(M),N,H,window=win,length=T)
    # --- things added: noise of some colour with some shape in time
    def add(i,lo,hi,env,g,floor,tilt=None,like=None):
        nonlocal y
        h=band(T,lo,hi,d,tilt=tilt); nz=torch.fft.irfft(torch.fft.rfft(torch.randn(B,T,device=d))*h,T); nz=nz/nz.pow(2).mean(1,keepdim=True).sqrt()
        flat=band(T,lo,hi,d); xb=torch.fft.irfft(torch.fft.rfft(x)*flat,T)**2; near=pool(xb,1764); mean=xb.mean(1,keepdim=True); ref=torch.maximum(near,mean*floor)
        return nz,ref,pool(xb,440)
    def put(i,nz,amp,pb):
        nonlocal y
        amp=amp*on[:,i,None]; y=y+nz*amp; pf=pool((nz*amp)**2,220); l=((10*torch.log10((pf+1e-12)/(pb+top*1e-6))+3)/20).clamp(0,1)*(pf>top*3e-7); L[:,i]=torch.maximum(L[:,i],frames(l))
    any_=(frames(active.float())[:,:w.shape[1]//2].repeat_interleave(2,1)); any_=F.pad(any_,(0,w.shape[1]-any_.shape[1]))*.02
    any_[:,:20]=0; any_[:,-60:]=0
    # click: a bright, short tick, mostly sitting on a consonant
    nz,ref,pb=add(0,logU(B,1200,3500,d),logU(B,6000,16000,d),0,0,.3); s,_=pick(w*4+any_*(torch.rand(B,1,device=d)<.5),5); env=0
    for k in range(5):
        u=t-s[:,k:k+1]/R; r=logU((B,1),.0002,.002,d); q=logU((B,1),.002,.012,d); a=db(U((B,1),2,24,d))*(torch.rand(B,1,device=d)<.6)*ref.gather(1,s[:,k:k+1]).sqrt(); env=env+(u>=0)*(1-torch.exp(-u.clamp(0)/r))*torch.exp(-u.clamp(0)/q)*a
    put(0,nz,env,pb)
    # pop: all over the spectrum, anywhere
    nz,ref,pb=add(1,logU(B,30,200,d),logU(B,2500,17000,d),0,0,1,tilt=U(B,-.7,-.2,d)); s,_=pick(any_+1e-6,3); env=0
    for k in range(3):
        u=t-s[:,k:k+1]/R; q=logU((B,1),.002,.025,d); env=env+(u>=0)*torch.exp(-u.clamp(0)/q)*db(U((B,1),0,20,d))*(torch.rand(B,1,device=d)<.6)*ref.gather(1,s[:,k:k+1]).sqrt()
    put(1,nz,env,pb)
    # hiss: noise that goes with the voice, where clear air should be
    nz,ref,pb=add(2,logU(B,1500,5000,d),logU(B,8000,17000,d),0,0,.1,tilt=U(B,-.6,.3,d)); a=U((B,1),0,1,d); follow=(loud/top).sqrt().clamp(1e-3)**a; b=(xb_mean(x,3000,12000))[:,None]
    part=(torch.rand(B,1,device=d)<.35); s=U((B,1),0,T/R-1,d); part_env=torch.where(part,torch.sigmoid((t-s)/.03)*torch.sigmoid((s+U((B,1),.6,2,d)-t)/.03),torch.ones_like(t)); put(2,nz,follow*part_env*b.sqrt()*db(U((B,1),-14,14,d)),pool(pb,4410))
    # puff: breath where the mouth should be shut
    nz,ref,pb=add(3,logU(B,500,1500,d),logU(B,4000,8000,d),0,0,.5,tilt=U(B,-.6,0,d)); s,_=pick(w+any_,4); env=0
    for k in range(4):
        u=t-s[:,k:k+1]/R; r=logU((B,1),.003,.012,d); env=env+torch.sigmoid(u/r)*torch.sigmoid((logU((B,1),.05,.18,d)-u)/(2*r))*db(U((B,1),-2,18,d))*(torch.rand(B,1,device=d)<.6)*ref.gather(1,s[:,k:k+1]).sqrt()
    put(3,nz,env,pb)
    # maraca: a tss that hangs on after the consonant
    nz,ref,pb=add(4,logU(B,4500,7000,d),logU(B,13000,18000,d),0,0,.3); s,has=pick(w,5); env=0
    for k in range(5):
        u=t-s[:,k:k+1]/R-U((B,1),.004,.015,d); env=env+torch.sigmoid(u/.001)*torch.exp(-u.clamp(0)/logU((B,1),.02,.06,d))*db(U((B,1),0,18,d))*(torch.rand(B,1,device=d)<.7)*has[:,None]*ref.gather(1,s[:,k:k+1]).sqrt()
    put(4,nz,env,pb)
    return y,L
def xb_mean(x,lo,hi):
    B=len(x); d=x.device; h=torch.fft.irfft(torch.fft.rfft(x)*band(x.shape[1],torch.full((B,),float(lo),device=d),torch.full((B,),float(hi),device=d),d),x.shape[1]); return h.pow(2).mean(1)
def crowd(x):                                                         # some clips become a small group: the same singer, detuned and late
    B,T=x.shape; d=x.device; y=x.clone(); g=(torch.rand(B,device=d)<.3).float()[:,None]
    for k in range(4):
        p=torch.arange(T,device=d)[None]*(1+U((B,1),-.012,.012,d))+U((B,1),-1300,1300,d); p=p.clamp(0,T-2); i=p.long(); r=p-i; y=y+g*(x.gather(1,i)*(1-r)+x.gather(1,i+1)*r)*(torch.rand(B,1,device=d)<.7)
    return y/y.pow(2).mean(1,keepdim=True).sqrt().clamp(1e-5)*.1
def room(xs):                                                         # the same room, tone and hum for the clean and the spoiled one
    B,T=xs[0].shape; d=xs[0].device; n=2*T; t=torch.arange(T,device=d)[None]/R; rt=logU((B,1),.3,3,d); ir=torch.randn(B,T,device=d)*torch.exp(-6.9*t/rt)*(t>U((B,1),.002,.04,d))
    I=torch.fft.rfft(ir,n)*band(n,torch.full((B,),150.,device=d),logU(B,2500,12000,d),d,.4); ir=torch.fft.irfft(I,n)[:,:T]; ir=ir/ir.pow(2).sum(1,keepdim=True).sqrt()
    I=1+torch.fft.rfft(ir,n)*db(U((B,1),-22,-1,d))*(torch.rand(B,1,device=d)<.6); f=torch.fft.rfftfreq(n,1/R,device=d).clamp(40).log()[None]-7; I=I*db(U((B,1),-1.5,1.5,d)*f+U((B,1),-2.5,2.5,d)*torch.sin(f*2+U((B,1),0,6,d)))
    hum=torch.randn(B,T,device=d)*.1*db(U((B,1),-95,-60,d)); return [torch.fft.irfft(torch.fft.rfft(x,n)*I,n)[:,:T]+hum for x in xs]
