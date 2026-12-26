"export.py <net.pt> [out.npz]: the weights as half-precision numpy for earshot/faults.py, and a check that both give the same answer"
import sys, os, numpy as np, torch; H=os.path.dirname(os.path.abspath(__file__)); sys.path[:0]=[H,H+'/../..']
from net import Net; from rounds_test import usual; import songs
s=torch.load(sys.argv[1],weights_only=True,map_location='cpu'); w={}
for k,v in s.items():
    if k.endswith('running_var') or k.endswith('num_batches_tracked'): continue
    if k.endswith('running_mean'):
        n=k[:-13]; g=s[n+'.weight']/torch.sqrt(s[n+'.running_var']+1e-5); w[n+'.g']=g; w[n+'.o']=s[n+'.bias']-v*g
    elif k[:-7]+'.running_mean' in s or k[:-5]+'.running_mean' in s: continue
    else: w[k]=v
w={k:v.numpy().astype(np.float16 if v.dim()==3 else np.float32) for k,v in w.items()}; out=sys.argv[2] if len(sys.argv)>2 else H+'/../../earshot/faults.npz'; np.savez_compressed(out,usual=usual().astype(np.float32),**w)
from earshot.faults import Faults; import time
a,st,q,_=songs.load(True); torch.manual_seed(1); x=songs.batch(a,st,q,1,16*44100); m=Net().cuda().eval(); m.load_state_dict(s)
with torch.no_grad(): p=m(x)[0].sigmoid().cpu().numpy()
F=Faults(out); t=time.time(); r=F(x[0].cpu().numpy(),44100); print('numpy %.2f s for 16 s of sound, biggest difference %.4f, file %.1f MB'%(time.time()-t,np.abs(r[:,:p.shape[1]]-p[:,:r.shape[1]]).max(),os.path.getsize(out)/1e6))
