"""The fault net: 5 ms steps, 112 numbers a step in (64 bands seen slowly, 24 seen quickly twice), 8 strengths a step out."""
import math, numpy as np, torch, torch.nn as nn
R=44100; HOP=220
def bank(n,k,lo,hi):                                                    # triangles, evenly spaced on the ERB scale
    e=lambda f: 21.4*np.log10(1+.00437*f); c=(10**(np.linspace(e(lo),e(hi),k+2)/21.4)-1)/.00437; f=np.arange(n//2+1)*R/n; W=np.zeros((k,len(f)),np.float32)
    for i in range(k):
        a,b,z=c[i],c[i+1],c[i+2]; w=max(b-a,R/n); v=max(z-b,R/n); W[i]=np.clip(np.minimum(1-(b-f)/w,1-(f-b)/v),0,1)
    return W/np.maximum(W.sum(1,keepdims=True),1e-9)
class Ears(nn.Module):
    def __init__(s):
        super().__init__(); s.register_buffer('A',torch.tensor(bank(1024,64,60,18000)),False); s.register_buffer('B',torch.tensor(bank(256,24,700,18000)),False); s.register_buffer('wa',torch.hann_window(1024),False); s.register_buffer('wb',torch.hann_window(160),False)
    def forward(s,x):
        p=x.unfold(1,2205,1102).pow(2).mean(2); lev=torch.quantile(p,.9,dim=1).clamp(1e-10); x=x/lev.sqrt()[:,None]*.1
        a=torch.stft(x,1024,HOP,window=s.wa,center=True,pad_mode='constant',return_complex=True); a=torch.einsum('kf,bft->bkt',s.A,a.real**2+a.imag**2)/s.wa.pow(2).sum()
        b=torch.stft(x,256,HOP//2,160,window=s.wb,center=True,pad_mode='constant',return_complex=True); b=torch.einsum('kf,bft->bkt',s.B,b.real**2+b.imag**2)/s.wb.pow(2).sum()
        T=min(a.shape[2],b.shape[2]//2); b=torch.cat([b[:,:,0:2*T:2],b[:,:,1:2*T:2]],1); return torch.log10(torch.cat([a[:,:,:T],b],1)+1e-10)*.5+2.5
class Block(nn.Module):                                                 # e: extra channels that a block may write to, but does not listen to unless it is taught to
    def __init__(s,c,d,e=0): super().__init__(); s.n=nn.BatchNorm1d(c+e); s.a=nn.Conv1d(c+e,c,3,padding=d,dilation=d); s.m=nn.BatchNorm1d(c); s.b=nn.Conv1d(c,c+e,1)
    def key(s,x): return torch.relu(s.m(s.a(torch.relu(s.n(x)))))
    def forward(s,x): return x+s.b(s.key(x))
class Net(nn.Module):
    def __init__(s,c=192,k=8,e=0): super().__init__(); s.ears=Ears(); s.i=nn.Conv1d(112,c+e,5,padding=2); s.b=nn.ModuleList([Block(c,d,e) for d in (1,2,4,8,16,32,1,2,4,8)]); s.n=nn.BatchNorm1d(c+e); s.o=nn.Conv1d(c+e,k,1); nn.init.constant_(s.o.bias,-4)
    def forward(s,x):
        z=s.i(s.ears(x))
        for b in s.b: z=b(z)
        return s.o(torch.relu(s.n(z)))
    def thoughts(s,x):
        "what every block has in mind [B, 10*192+192, steps], and the answer"
        z=s.i(s.ears(x)); K=[]
        for b in s.b: k=b.key(z); K.append(k); z=z+b.b(k)
        h=torch.relu(s.n(z)); return torch.cat(K+[h],1),s.o(h)
def load(path,dev='cuda'):
    w=torch.load(path,weights_only=True,map_location=dev); m=Net(e=w['i.weight'].shape[0]-192,k=w['o.weight'].shape[0]).to(dev); m.load_state_dict(w); return m.eval()
