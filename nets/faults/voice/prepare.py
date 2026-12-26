"""prepare.py : once per engine. The quiet of each singer's recordings, what their microphone does to today's engine (one tone curve), and what the net thinks of VocalSet's vowels.
Why: silence in a synth is empty and a room is not, which the fault net heard as clicks; and one tone curve brought ours closer to Larynx than all numbers together, and further from
VocalSet. That was a microphone, not a voice"""
import glob,re; from people import *; from space import B0
if __name__=='__main__':
    real=lambda L: as_they_are([(I[n]['file'],I[n]['a'],I[n]['long']) for n in L],44100); Q={}
    for w in sorted({i['who'] for i in I.values()}):
        P=[]; L=[]
        for x in real([n for n in ALL if I[n]['who']==w][:60]): f=np.lib.stride_tricks.sliding_window_view(x,2048)[::1024]*np.hanning(2048); P.append(np.abs(np.fft.rfft(f,axis=1))**2); L.append((x**2).mean())
        P=np.concatenate(P); e=P.sum(1); Q[w]=np.r_[P[e<=np.quantile(e,.02)].mean(0)/(np.hanning(2048)**2).sum(),np.mean(L)]
    np.savez(H+'/quiet.npz',**Q); script(ALL,H+'/all.txt'); Singers(5).run([(H+'/base',H+'/all.txt',ENGINE+'/shadow.exe',B0)],parts=5)
    ED2=np.unique(np.round(np.r_[0,2048*np.geomspace(100,22050,33)/44100]).astype(int)); ED2[-1]=1025; hz=(ED2[:-1]+ED2[1:]-1)/2*44100/2048; D={}
    def per(x,P):
        "dB in bands, sound by sound"
        n=len(x)//441; f=np.stack([x[max(0,k*441-1024):][:2048] if k*441>=1024 and k*441+1024<=len(x) else np.zeros(2048) for k in range(n)])*np.hanning(2048); p=np.abs(np.fft.rfft(f,axis=1))**2; e=np.stack([p[:,a:b].sum(1) for a,b in zip(ED2,ED2[1:])]); e=10*np.log10(e+e.sum(0).mean()*1e-6); k=np.searchsorted([q['at'] for q in P],np.arange(n)*.01+.005)-1; return {j:e[:,k==j].mean(1) for j in range(len(P)) if (k==j).sum()>=3}
    for n,o,r in zip(TRAIN,as_they_are([f'{H}/base/{n}.wav' for n in TRAIN],44100),real(TRAIN)):
        a,b=per(o,I[n]['ph']),per(r,I[n]['ph']); [D.setdefault((I[n]['who'],I[n]['ph'][j]['p']),[]).append(b[j]-a[j]) for j in a if j in b]
    who=sorted({w for w,_ in D}); c=np.mean([np.mean([np.mean(v,0) for (q,_),v in D.items() if q==w],0) for w in who],0); c-=np.average(c,weights=hz<1000); np.savez(H+'/mic.npz',hz=hz,db=c); print('microphone',' '.join(f'{h/1000:.1f}k {v:+.0f}' for h,v in zip(hz,c) if h>900))
    f=[x for x in sorted(glob.glob(need('VOICE_VOCALSET')+'/**/*.wav',recursive=True)) if re.search(r'(straight|vibrato|long_tones|slow_forte|slow_piano|fast_forte|scales|arpeggios).*_([aeiou])\.wav$',x.replace('\\','/'))]; g=np.random.default_rng(1); f=[f[j] for j in g.permutation(len(f))[:420]]; it=[(x,g.uniform(.3,max(.31,sf.info(x).duration-2.5)),2.) for x in f]; W=[(i,x[-5],.3+.5*q,.6+.5*q) for i,x in enumerate(f) for q in range(3)]
    s=Judges(words=False); O=s.hear(as_they_are(it,44100),W)[0]; np.savez(H+'/vocalset.npz',O=O.half().cpu(),k=[w[1] for w in W]); print(len(W),'VocalSet vowels')
