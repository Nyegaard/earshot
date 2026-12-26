"""the judges of a voice, everything in batches on the graphics card. ours get the quiet background of the recordings, and the recordings' microphone, before anybody compares.
Judges: faults around t k p s; how far each sound is from the nearest ones by people (thoughts of the net from before any verdict); how surely t k p s are recognised.
Four: + VocalSet's vowels + the listener's taste in throats. Flat: every candidate is first brought back to the tone of the first, so that no judge can be bought with a darker sound"""
import sys,os,json,numpy as np,soundfile as sf,soxr,torch; from concurrent.futures import ThreadPoolExecutor
from where import *; from net import load; from earshot import faults
W2V=need('VOICE_WORDS'); USUAL=faults.Faults().usual
CONS={'w':'w ʋ','y':'j ʎ','r':'ɹ r ɾ ʁ ɻ r̝ ɹ̩','l':'l ɫ ɭ ʎ l̩','m':'m mʲ','n':'n ɲ n̩ nʲ','ng':'ŋ','p':'p ph pʰ pː','b':'b bː bʲ','t':'t th t̪ tː tʲ ʈ tʰ','d':'d d̪ dː dʲ ɖ','k':'k kh kʰ kː c'}
def read(f,a=None,long=None):
    r=sf.info(f).samplerate; x,_=sf.read(f,dtype='float32',always_2d=True,**({} if a is None else dict(start=int(a*r),frames=int(long*r)))); return x.mean(1),r
def many(items,rate):
    "[(file) or (file,from,long)] -> list of float32 at rate, equally loud"
    def one(i): x,r=read(*(i if isinstance(i,tuple) else (i,))); x=soxr.resample(x,r,rate) if r!=rate else x; return (x*.1/(np.sqrt((x**2).mean())+1e-9)).astype('float32')
    with ThreadPoolExecutor(6) as p: return list(p.map(one,items))
def batches(X,size=24):
    o=np.argsort([-len(x) for x in X])
    for k in range(0,len(X),size): i=o[k:k+size]; n=max(len(X[j]) for j in i); yield i,torch.tensor(np.stack([np.pad(X[j],(0,n-len(X[j]))) for j in i])).cuda(),[len(X[j]) for j in i]
class FaultEar:
    def __init__(s,p=FAULTS+'/written.pt'): s.m=load(p)
    @torch.no_grad()
    def __call__(s,X):
        out=np.zeros((len(X),8))
        for i,x,L in batches(X):
            p=s.m(x).sigmoid()
            for j,q,l in zip(i,p,L): out[j]=(q[:8,:l//220].mean(1).cpu().numpy())
        return out/USUAL
class WordEar:
    def __init__(s):
        from transformers import Wav2Vec2ForCTC; v=json.load(open(W2V+'/vocab.json',encoding='utf8')); s.blank=v['<pad>']; s.m=Wav2Vec2ForCTC.from_pretrained(W2V,torch_dtype=torch.float16).cuda().eval()
        src=open(W2V+'/words.py',encoding='utf8').read(); g={}; a=src.index('CONS = {'); b=src.index('KIND ='); exec(src[a:b],g); s.C,s.V=g['CONS'],g['VOWS']; s.ph=list(s.C)+list(s.V); s.at={k:i+1 for i,k in enumerate(s.ph)}; s.mem=[[s.blank]]+[[v[q] for q in {**s.C,**s.V}[k].split() if q in v] for k in s.ph]
    @torch.no_grad()
    def lp(s,X):
        "-> per clip log probabilities [frames, sounds]"
        out=[None]*len(X); Y=[np.concatenate([np.zeros(4800,'f'),(x-x.mean())/(x.std()+1e-7),np.zeros(4800,'f')]).astype('float32') for x in X]
        for i,x,L in batches(Y,16):
            l=torch.log_softmax(s.m(x.half()).logits.float(),-1); q=torch.stack([torch.logsumexp(l[...,m],-1) for m in s.mem],-1)
            for j,z,n in zip(i,q,L): out[j]=z[:n//320]
        return out
    def loss(s,LP,PH):
        "surprise per intended sound"
        out=np.zeros(len(LP))
        for k in range(0,len(LP),64):
            z=LP[k:k+64]; t=[torch.tensor([s.at[p] for p in q]) for q in PH[k:k+64]]; T=max(map(len,z)); pad=torch.stack([torch.nn.functional.pad(a,(0,0,0,T-len(a)),value=0.) for a in z],1)
            c=torch.nn.functional.ctc_loss(pad,torch.nn.utils.rnn.pad_sequence(t,True).cuda(),torch.tensor([len(a) for a in z]).cuda(),torch.tensor([len(a) for a in t]).cuda(),blank=0,reduction='none',zero_infinity=True); out[k:k+64]=c.cpu().numpy()/[len(a) for a in t]
        return out
    def greedy(s,LP):
        o=[]
        for z in LP: b=z.argmax(1).tolist(); o.append([s.ph[q-1] for i,q in enumerate(b) if q and (i==0 or b[i-1]!=q)])
        return o
