"""Does CDPAM (Manocha et al. 2021) rank the old rounds the way the user heard them? cdpam_rounds.py <clips> <key.json>
Heard: 0 nothing, 1 hardly or marginal, 2 clear, 3 huge. The grades are Claude's reading of verdicts/rounds.json."""
import sys, json, os, importlib.util, numpy as np, soundfile as sf, soxr, torch, torch.nn.functional as F
from scipy.signal import correlate
from scipy.stats import spearmanr
H=os.path.dirname(os.path.abspath(__file__)); C=sys.argv[1]; key=json.load(open(sys.argv[2]))
sp=importlib.util.spec_from_file_location('m',H+'/cdpam-src/x/cdpam/models.py'); m=importlib.util.module_from_spec(sp); sp.loader.exec_module(m)
# The weights are an old pickle. Looked through on 26 Dec 2026: only tensors in it, nothing that runs.
net=m.FINnet(dev='cuda:0',encoder_layers=16,encoder_filters=64,ndim=[16,6],classif_dp=.05,classif_BN=0,classif_act='no',input_size=512)
net.load_state_dict(torch.load(H+'/cdpam-src/x/cdpam/CDPAM_trained/scratchJNDdefault_best_model.pth',map_location='cpu',weights_only=False)['state']); net.cuda().eval()
R=22050
def load(n,t):
    x,r=sf.read(f'{C}/{n}_{t}.wav',always_2d=True); return soxr.resample(x.mean(1),r,R)
def off(a,b):
    e=lambda x: np.log(np.add.reduceat(x**2,np.arange(0,len(x)-109,110))+1e-7)          # 5 ms energy
    p,q=e(a),e(b); n=min(len(p),len(q)); p,q=p[:n]-p[:n].mean(),q[:n]-q[:n].mean(); c=correlate(p,q,'full','fft'); w=30; return (int(np.argmax(c[n-1-w:n+w]))-w)*110
def dist(a,b,w,hop):
    s=np.arange(0,max(1,len(a)-w+1),hop); A=np.stack([a[i:i+w] for i in s]); B=np.stack([b[i:i+w] for i in s]); o=[]
    for i in range(0,len(s),16):
        x,y=[torch.tensor(np.round(z[i:i+16]*32768),dtype=torch.float32).cuda() for z in (A,B)]
        with torch.no_grad():
            u,v=[F.normalize(net.base_encoder(k[:,None])[1],dim=1) for k in (x,y)]; o.append(net.model_dist(u,v).cpu().numpy())
    return np.concatenate(o)
def rounds():
    G=[('listen-click','2','1',3),('listen-click','1','3',0),('net_5','1','2',2),('listen-maraca','1','2',2),('listen-puffs','2','1',2),('listen-tees/','2','3',2),('listen-tees2','2','3',3),('blind_1_pie','2','1',2),
       ('blind_2_choir_sing','1','2',3),('listen-final','2','1',2),('blind_3_english_line','2','1',1),('blind_4_slow','2','1',1),('listen-firm','1','2',1),('net_1','2','1',0),('net_2','1','2',0)]
    for f,a,b,h in G:
        n=[k for k in key if f in key[k]['file']][0]; t={str(v):k for k,v in key[n]['takes'].items()}; yield n,t[a],t[b],h,f+' '+a+'-'+b
rows=[]
for n,a,b,h,lab in rounds():
    x,y=load(n,a),load(n,b); d=off(x,y); x,y=(x[d:],y) if d>0 else (x,y[-d:]); k=min(len(x),len(y)); x,y=x[:k],y[:k]; y=y*np.sqrt((x**2).mean()/(y**2).mean())
    r=[dist(x,y,k,k)[0]]
    for w in (R,R//4): z=dist(x,y,w,w//2); r+=[z.mean(),np.percentile(z,95),z.max()]
    rows.append((h,lab,d*1000//R,r))
print('heard | whole | 1 s: mean p95 max | 1/4 s: mean p95 max | offset ms')
for h,lab,d,r in sorted(rows,key=lambda q:-q[0]): print(h,' '.join('%.4f'%k for k in r),d,lab)
g=[q[0] for q in rows]; print('rank correlation',' '.join('%.2f'%spearmanr(g,[q[3][i] for q in rows])[0] for i in range(7)),'n',len(g))
