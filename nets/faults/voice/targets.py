"""targets.py <to.tsv> : how real singers sing a consonant between two vowels. How long, how deep, how the burst and the hiss lie. For whoever builds consonants (needs what where.py says, and LETTERS_NET)
targets.py <to.tsv> <list.tsv> : the same for any singer, from a list as letters.py wants it (sex and name unknown: everybody is "all")
targets.py --test : sounds whose answers are known

to.tsv: letter, who (m, f, or one singer), n, measure, unit, a quarter below, median, a quarter above.    (tabs)
Only places where letters.py hears the letter that was meant. A vowel is measured where it is loudest, between its own neighbours. The letter is compared with the mean of the two vowels around it, so the microphone drops out (not for hiss_*).

  into, held, out, whole   ms. The sound's way from vowel to letter in six bands, 0 % the vowel, 100 % the letter: into 20 to 80 %, held while over 80 %, out 80 to 20 %, whole all of it. Windows of 24 ms: held and whole come out about 15 ms short of what one would draw by hand (--test)
  depth, depth_100_350 ..  dB, the held letter against the vowels, whole (100-14k) and in bands. For p t k this is the closed mouth, and the room's own noise is the bottom
  silent                   ms from the voice 15 dB down until the burst
  burst, burst_350_1000 .. dB, the loudest 5 ms within 12 ms of its start against the vowels (later it is often the voice), whole and in bands.  burst_hz: where it is strongest above 500 Hz
  voice_back               ms from the burst until 100-800 Hz is within 8 dB of the next vowel
  hiss_hz, _from, _to      strongest place of the hiss above 1 kHz (smoothed over 500 Hz), and where it has fallen by 10 dB on both sides; hiss_mean its centre of gravity. The recording's own noise is taken off, its microphone is not"""
import sys,os,numpy as np; from collections import defaultdict
SR=44100; EDGE=(100,350,1000,2600,5200,9000,14000); NAMES=[f'{a}_{b}' for a,b in zip(EDGE,EDGE[1:])]; STOP='ptk'; HISS=('s','sh','f','h'); ASKED=('l','m','n','r','h','f','s','sh','p','t','k','w','y','v','b','d','g')
db=lambda p: 10*np.log10(p+1e-12)
def bands(x,win,hop,edge=EDGE):
    "-> power [frames, bands], the middle of frame k is k*hop seconds"
    n=int(win*SR); n+=n%2; m=int(round(len(x)/SR/hop)); y=np.pad(x,(n,n)); at=(np.arange(m)*hop*SR).astype(int)+n-n//2; w=np.hanning(n); N=max(n,2048); F=np.abs(np.fft.rfft(y[at[:,None]+np.arange(n)]*w,N))**2/(w**2).sum()/N*2; h=(np.array(edge)*N/SR).astype(int); return np.stack([F[:,a:max(a+1,b)].sum(1) for a,b in zip(h,h[1:])],1)
def cross(p,k,over,step):
    "from frame k in direction step while p stays over: the last frame that does"
    while 0<=k+step<len(p) and p[k+step]>over: k+=step
    return k
def one(x,at,letter,noise=None):
    "x: sound at 44.1 kHz. at: seconds of (end of the sound before, vowel, letter, vowel, begin of the sound after). -> {measure: value} or None"
    H=.002; P=bands(x,.024,H); T=P.sum(1); lo,a,t,c,hi=[min(len(P)-1,max(0,int(round(q/H)))) for q in at]; S=lambda q: int(q/H)
    if c-a<S(.06): return None
    def vowel(i,j):
        if j-i<S(.02): return None
        k=np.arange(i,j); q=k[T[k]>=np.quantile(T[k],.6)]; return P[q].mean(0)
    A,B=vowel(max(lo,t-S(.4)),max(a+S(.02),t-S(.05))),vowel(min(c-S(.02),t+S(.05)),min(hi,t+S(.45)))
    if A is None or B is None: return None
    D=np.maximum(db(P),db(max(A.sum(),B.sum()))-60); a0,b0=np.maximum(db(A),D.min()),np.maximum(db(B),D.min()); w=np.arange(max(a,t-S(.09)),min(c,t+S(.07)))
    if len(w)<5: return None
    if letter in STOP: w=np.arange(max(a,t-S(.13)),min(c,t+S(.04))); k=w[np.argmin(T[w])]
    else: far=np.minimum(np.linalg.norm(D-a0,axis=1),np.linalg.norm(D-b0,axis=1)); far=np.convolve(far,np.ones(9)/9,'same'); k=w[np.argmax(far[w])]
    L=np.median(D[max(0,k-4):k+5],0); o={}; v=(db(A)+db(B))/2; o['depth']=float(np.median(db(T[max(0,k-4):k+5]))-(db(A.sum())+db(B.sum()))/2)
    for n,q,u in zip(NAMES,np.median(db(P[max(0,k-4):k+5]),0),v): o['depth_'+n]=float(q-u)
    pa,pb=[((D-z)@(L-z))/max(1e-9,((L-z)**2).sum()) for z in (a0,b0)]
    if min(np.linalg.norm(L-a0),np.linalg.norm(L-b0))>6:      # as far as two sounds must lie apart before "half way" means anything
        i8,i2,j8,j2=cross(pa,k,.8,-1),cross(pa,k,.2,-1),cross(pb,k,.8,1),cross(pb,k,.2,1)
        if i2>max(0,lo) and j2<min(len(P)-1,hi+S(.05)): o.update(into=(i8-i2)*2.,held=(j8-i8+1)*2.,out=(j2-j8)*2.,whole=(j2-i2)*2.)
    if letter in STOP:
        G=bands(x,.005,.001,(350,1000,2600,5200,9000,14000)); K=2*k; V=bands(x,.012,.001,(100,800))[:,0]; up=db(G[:,1:].sum(1)); fl=np.median(up[max(0,K-8):K+9]); e=min(len(up),2*c+60); r=np.where(up[K:e]>fl+10)[0]; s=np.where(db(V[:K+1])>db(bands(x,.012,.001,(100,800))[2*max(a,0):K+1,0].max())-15)[0]
        if len(r) and len(s):
            r=K+r[0]; q=r+int(np.argmax(G[r:r+12].sum(1))); m=(db(A.sum())+db(B.sum()))/2; o['silent']=float(r-s[-1]); o['burst']=float(db(G[q].sum())-m)
            for n,g,u in zip(NAMES[1:],db(G[q]),v[1:]): o['burst_'+n]=float(g-u)
            z=x[max(0,int((q*.001-.005)*SR)):][:int(.010*SR)]; f=np.abs(np.fft.rfft(z*np.hanning(len(z)),4096))**2; hz=np.arange(2049)*SR/4096; f=np.convolve(f,np.ones(47)/47,'same'); u=(hz>500)&(hz<14000); o['burst_hz']=float(hz[u][np.argmax(f[u])])
            back=db(V)>db(B[:2].sum())-8; j=next((j for j in range(r,min(len(V)-15,r+300)) if back[j:j+15].all()),None)
            if j is not None: o['voice_back']=float(j-r)
    if letter in HISS and letter!='h':
        i=max(0,int((k*H-.02)*SR)); z=x[i:i+int(.04*SR)]
        if len(z)>1500:
            f=np.mean([np.abs(np.fft.rfft(z[j:j+512]*np.hanning(512),2048))**2 for j in range(0,len(z)-511,128)],0); hz=np.arange(1025)*SR/2048; f=np.maximum(f-(noise if noise is not None else 0),f*1e-3); g=np.convolve(f,np.ones(23)/23,'same'); u=np.where((hz>1000)&(hz<17000))[0]; q=u[np.argmax(g[u])]; lim=g[q]*.1; i=j=q
            while i-1>=u[0] and g[i-1]>lim: i-=1
            while j+1<=u[-1] and g[j+1]>lim: j+=1
            o.update(hiss_hz=float(hz[q]),hiss_from=float(hz[i]),hiss_to=float(hz[j]),hiss_mean=float((f[u]*hz[u]).sum()/f[u].sum()))
    return o
UNIT=lambda m: 'Hz' if m.startswith('hiss') or m=='burst_hz' else 'dB' if m.startswith(('depth','burst')) else 'ms'
def quiet(X):
    "the recording's own noise as one() wants it: the quietest twentieth of all short windows"
    F=np.concatenate([np.abs(np.fft.rfft(x[:len(x)//512*512].reshape(-1,512)*np.hanning(512),2048,axis=1))**2 for x in X]); e=F[:,46:].sum(1); return F[e<=np.quantile(e,.05)].mean(0)
def write(R,to):
    "R: [(letter, [who ..], {measure: value})]"
    G=defaultdict(lambda: defaultdict(list)); [G[l,w][m].append(v) for l,W,o in R if o for w in W for m,v in o.items()]; O=['letter\twho\tn\tmeasure\tunit\tquarter\tmedian\tthree_quarters\n']
    for l in ASKED:
        for w in sorted({k[1] for k in G if k[0]==l},key=lambda w: (len(w)>1,w)):
            for m,v in G[l,w].items():
                if len(v)>=4: O.append(f'{l}\t{w}\t{len(v)}\t{m}\t{UNIT(m)}\t'+'\t'.join('%.1f'%q for q in np.quantile(v,(.25,.5,.75)))+'\n')
    open(to,'w',encoding='utf8',newline='\n').writelines(O); print(len(O)-1,'rows ->',to); return G
def test():
    r=np.random.default_rng(1); N=int(.9*SR); t=np.arange(N)/SR; ok=True
    def voice(f0,gain): return sum(np.sin(2*np.pi*f0*h*t+h*h)*gain(f0*h) for h in range(1,int(14000/f0)))
    def ramp(P): return np.interp(t,[p[0] for p in P],[p[1] for p in P])
    def say(n,got,want,by): good=abs(got-want)<=by; print(f'  {n:16} {got:8.1f}   should be {want:8.1f}   {"" if good else "WRONG"}'); return good
    for f0 in (120,240):
        v=voice(f0,lambda f: 10**(-f/6000)/(1+(f/900)**2)**.5); m=voice(f0,lambda f: 10**(-f/6000)/(1+(f/900)**2)**.5*(1 if f<350 else .1)); g=ramp([(0,0),(.40,0),(.44,1),(.52,1),(.57,0),(.9,0)]); o=one(v*(1-g)+m*g+r.normal(0,1e-4,N),(.05,.3,.48,.68,.85),'m'); print(f'm at {f0} Hz'); ok&=say('depth_350_1000',o['depth_350_1000'],-20,2)&say('depth_100_350',o['depth_100_350'],0,1.5)&say('held',o['held'],100,30)&say('whole',o['whole'],150,35)
        g=ramp([(0,1),(.40,1),(.41,0),(.55,0),(.56,1),(.9,1)]); b=r.normal(0,.5,N)*np.where((t>.49)&(t<.50),1,0); o=one(v*g+b+r.normal(0,1e-3,N),(.05,.3,.49,.65,.85),'t'); print(f't at {f0} Hz'); ok&=say('silent',o['silent'],82,10)&say('voice_back',o['voice_back'],65,10)&say('burst',o['burst'],10*np.log10(.25*(14000-350)/22050/((v**2).mean())),3)
        F=np.fft.rfft(r.normal(0,1,N)); h=np.fft.rfftfreq(N,1/SR); F*=np.exp(-((h-7000)/1500)**2/2); s=np.fft.irfft(F,N)*3; g=ramp([(0,0),(.38,0),(.42,1),(.54,1),(.58,0),(.9,0)]); o=one(v*(1-g)+s*g+r.normal(0,1e-3,N),(.05,.3,.48,.7,.85),'s'); print(f's at {f0} Hz'); ok&=say('hiss_hz',o['hiss_hz'],7000,900)&say('width',o['hiss_to']-o['hiss_from'],2*1500*np.log(10)**.5,1200)&say('whole',o['whole'],160,45)
    print('all as it should be' if ok else 'SOMETHING IS WRONG'); return ok
if __name__=='__main__':
    sys.stdout.reconfigure(encoding='utf8')
    if '--test' in sys.argv: sys.exit(0 if test() else 1)
    if len(sys.argv)<2: sys.exit(__doc__)
    import soundfile as sf,soxr; from concurrent.futures import ProcessPoolExecutor
    from letters import Letters,CONS,VOWS,clips; J=[]       # file, from (s), at (five times from there), letter, sounds, who
    if len(sys.argv)>2:
        for l in open(sys.argv[2],encoding='utf8'):
            q=l.rstrip('\n').split('\t'); a,b=float(q[1]),float(q[2])
            if q[4]!='-': J.append((q[0],a,(a-.3,a,(a+b)/2,b,b+.3),q[3].split(),['all'],None))
    else:
        import people
        for i in people.I.values():
            P=i['ph']; at=[p['at'] for p in P]
            for k in range(1,len(P)-1):
                if P[k]['p'] in CONS and P[k]['p'] in ASKED and P[k-1]['p'] in VOWS and P[k+1]['p'] in VOWS and at[k+1]-at[k-1]<1.2:
                    J.append((i['file'],i['a'],(i['a']+(at[k-2]+.05 if k>1 else 0),i['a']+at[k-1],i['a']+at[k],i['a']+at[k+1],i['a']+(at[k+2]-.05 if k+2<len(P) else i['long'])),[P[k-1]['p'],P[k]['p'],P[k+1]['p']],[i['sex'],i['who']],i['who']))
    s=Letters(); X,W=clips([(j[0],j[2][1]-.04,j[2][3]+.04) for j in J]); Z=s.think(X); keep=[j for j,z,(a,b) in zip(J,Z,W) if s.ask(z[a:b],j[3],1)[0]==j[3][1]]; print(len(keep),'of',len(J),'places are heard as meant')
    def cut(j): r=sf.info(j[0]).samplerate; a=max(0,j[2][0]-.05); x,_=sf.read(j[0],start=int(a*r),frames=int((j[2][4]+.1-a)*r),dtype='float32',always_2d=True); return soxr.resample(x.mean(1),r,SR) if r!=SR else x.mean(1),tuple(q-a for q in j[2])
    C=[cut(j) for j in keep]; N={w: quiet([c[0] for c,j in zip(C,keep) if j[5]==w]) for w in {j[5] for j in keep}} if len(sys.argv)<3 else {None:None}
    with ProcessPoolExecutor(5) as p: O=list(p.map(one,[c[0] for c in C],[c[1] for c in C],[j[3][1] for j in keep],[N[j[5]] for j in keep],chunksize=16))
    G=write([(j[3][1],j[4],o) for j,o in zip(keep,O)],sys.argv[1]); print(sum(o is None for o in O),'could not be measured')
    for l in ASKED:
        for w in ('m','f','all'):
            if (l,w) in G and len(G[l,w].get('depth',[]))>=4: g=G[l,w]; print(f'{l:3}{w:4}{len(g["depth"]):4}  '+'  '.join(f'{m} {np.median(g[m]):.0f}' for m in ('whole','held','depth','depth_100_350','depth_1000_2600','depth_2600_5200','depth_5200_9000','silent','burst','voice_back','burst_hz','hiss_hz','hiss_from','hiss_to') if m in g and len(g[m])>=4))
