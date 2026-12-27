"""together.py <folder of the Choral Singing Dataset> : how deep singers of a choir swing, and whether they swing together. Four singers per part, each with a microphone and a corrected pitch curve, so nothing is trained and nothing is sung here
Common swing: the vibrato that is left in the mean pitch of the four. If everybody swings on their own it is 1/2 of one singer's (the root of 1/4)"""
import sys,glob,os,numpy as np; from scipy.signal import butter,sosfiltfilt,hilbert
D=sys.argv[1]; H=.01; SOS=butter(2,[3.5,8.],'band',fs=1/H,output='sos'); med=lambda v: float(np.median(v)) if len(v) else np.nan
def curve(f):
    q=np.loadtxt(f,delimiter=None if '\t' in (t:=open(f).readline()) or ',' not in t else ','); t=np.arange(0,q[-1,0],H); hz=np.interp(t,q[:,0],np.maximum(q[:,1],0)); j=np.searchsorted(q[:,0],t).clip(1,len(q)-1); return np.where((q[j,1]>0)&(q[j-1,1]>0)&(q[j,0]-q[j-1,0]<.05),1200*np.log2(np.maximum(hz,1)/55),np.nan)
if __name__=='__main__':
    P={}
    for lab in sorted(glob.glob(D+'/*_notes.lab')):
        k=os.path.basename(lab)[4:-10]; F=[curve(f) for f in sorted(glob.glob(lab.replace('_notes.lab','_?.f0')))]; n=min(map(len,F)); F=np.array([f[:n] for f in F]); N=np.loadtxt(lab,delimiter=None if ',' not in open(lab).readline() else ',')
        for i,(a,hz,long) in enumerate(N):
            if long<1.: continue
            s=slice(int(a/H),int((a+long)/H)); X=F[:,s]; 
            if X.shape[1]<90: continue
            tied=i>0 and a-(N[i-1,0]+N[i-1,2])<.06 and abs(1200*np.log2(hz/N[i-1,1]))>50; V=[]
            for x in X:
                m=np.isnan(x[8:-8]); 
                if m.mean()>.03: V.append(None); continue
                y=x.copy(); b=np.isnan(y); y[b]=np.interp(np.where(b)[0],np.where(~b)[0],y[~b]); v=sosfiltfilt(SOS,y[8:-8]-np.median(y)); V.append(v if np.abs(y[20:-20]-np.median(y)).max()<200 else None)
            G=[v for v in V if v is not None]
            for w,v in enumerate(V):
                if v is not None: h=hilbert(v)[15:-15]; e=np.abs(h); P.setdefault((k.split('_')[1],k.split('_')[1]+str(w+1)),[]).append((float(np.sqrt(2)*v[15:-15].std()),float(np.median(np.diff(np.unwrap(np.angle(h))))/(2*np.pi*H)),long))
            if len(G)==4:
                G=np.array(G); early,late=G[:,10:45],G[:,45:]; P.setdefault('together',[]).append((k.split('_')[1],tied,*[f(z) for z in (early,late) for f in (lambda z: np.sqrt(2)*np.sqrt((z.mean(0)**2).mean()),lambda z: np.sqrt(2)*np.sqrt((z**2).mean()))]))
    for part in ('soprano','alto','tenor','bass'):
        print(part,'  '.join('%s: depth %.0f cents (quarter to three quarters %.0f-%.0f), %.1f a second, %d notes'%(k[1][-1],med([q[0] for q in v]),*np.percentile([q[0] for q in v],[25,75]),med([q[1] for q in v if q[0]>12]) ,len(v)) for k,v in sorted((k,v) for k,v in P.items() if k[0]==part)))
    S=[med([q[0] for q in v]) for k,v in P.items() if k!='together']; print('all 16: middle singer %.0f, quarter to three quarters %.0f-%.0f, deepest %.0f'%(np.median(S),*np.percentile(S,[25,75]),max(S)))
    T=P['together']
    for name,q in (('all long notes',T),('after a tied step',[t for t in T if t[1]]),('fresh notes',[t for t in T if not t[1]])):
        if not q: continue
        q=np.array([t[2:] for t in q]); print('%-18s %3d notes. first .1-.5 s: one singer %.0f, the four together %.0f (share %.2f)  later: one %.0f, together %.0f (share %.2f)   on their own the share would be .50'%(name,len(q),np.sqrt((q[:,1]**2).mean()),np.sqrt((q[:,0]**2).mean()),np.sqrt((q[:,0]**2).mean()/(q[:,1]**2).mean()),np.sqrt((q[:,3]**2).mean()),np.sqrt((q[:,2]**2).mean()),np.sqrt((q[:,2]**2).mean()/(q[:,3]**2).mean())))
