"""the line of a phrase, for people and for ours: how loud, how bright and how breathy it is at every moment, and what that is made of.
A phrase = words on notes, the same in both. All of it is against the phrase's own middle, so neither the room, the microphone nor the singer's colour counts"""
from people import *
from scipy.signal import stft
HOP=441; LATE=pairs.LATE; V=set(pairs.V)
def bands(x):
    "K-weighted loudness, 200-1000 Hz, 1-2 kHz, 2-5 kHz, 5-10 kHz: power every 10 ms"
    f=np.pad(x,(1024,1024)); f=np.lib.stride_tricks.sliding_window_view(f,2048)[::HOP]*np.hanning(2048).astype('f'); p=np.abs(np.fft.rfft(f,axis=1))**2; hz=np.fft.rfftfreq(2048,1/44100); k=(1+(10**.4-1)/(1+(1500/np.maximum(hz,1))**4))*(hz>60); k=np.where(hz>60,k,0)
    return np.stack([(p*k).sum(1)]+[p[:,(hz>=a)&(hz<b)].sum(1) for a,b in ((200,1000),(1000,2000),(2000,5000),(5000,10000))])
def lines(files,names):
    "-> per clip [5, frames] in dB"
    X=as_they_are(files,44100)
    with ThreadPoolExecutor(5) as p: return [10*np.log10(b+1e-9*b.max()) for b in p.map(bands,X)]
def notes(n):
    "(from, to, key, light word, length to the next vowel) of every sung vowel, seconds"
    ph=I[n]['ph']; v=[k for k,p in enumerate(ph) if p['p'] in V]; o=[]
    for m,k in enumerate(v):
        if m>=len(I[n]['notes']): break
        a=ph[k]['at']-LATE; b=(ph[k+1]['at']-LATE) if k+1<len(ph) else min(a+.6,I[n]['long']); nx=ph[v[m+1]]['at'] if m+1<len(v) else ph[k]['at']+.6; o.append((max(0,a),max(a+.06,b),I[n]['notes'][m][2],I[n]['words'][ph[k]['w']],nx-ph[k]['at'],ph[k]['p']))
    return o
def syllables(B,n):
    "-> [syllables, (loud, tilt = 2-5k against 200-1000, place 0..1, key, seconds)] ; loud and tilt against the phrase's mean"
    o=[]; N=notes(n)
    for a,b,key,w,long,p in N:
        i,j=int((a+.15*(b-a))*100),int((a+.85*(b-a))*100)+1; q=B[:,i:j]
        if q.shape[1]<2: o.append([np.nan]*5); continue
        o.append([np.median(q[0]),np.median(q[3]-q[1]),a,key,long])
    o=np.array(o); ok=~np.isnan(o[:,0]); o=o[ok]; o[:,:2]-=o[:,:2].mean(0); o[:,2]=(o[:,2]-o[0,2])/max(.3,o[-1,2]-o[0,2]); return o
