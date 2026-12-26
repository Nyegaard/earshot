"""kept.py <name=landed.json> .. [--quick] : on phrases no climb ever sang (songs and one singer kept aside). The judges of the climb, and two that had no say: the recogniser's own inner layers, and how much
the intended words surprise it. The second one found what the climb had broken: kGlideEarly alone cost the words their clarity"""
import sys; from people import *; from space import *
class Inner:
    "thoughts of the word net halfway (layer 8 and 16), mean and spread in windows"
    def __init__(s,w): s.m=w.m
    @torch.no_grad()
    def __call__(s,X,win):
        Y=[np.concatenate([np.zeros(4800,'f'),(x-x.mean())/(x.std()+1e-7),np.zeros(4800,'f')]).astype('float32') for x in X]; O=torch.zeros(len(win),4*1024,device='cuda'); by={}
        for j,(i,*_) in enumerate(win): by.setdefault(i,[]).append(j)
        for i,x,L in batches(Y,16):
            hs=s.m.wav2vec2(x.half(),output_hidden_states=True).hidden_states; h=torch.cat([hs[8],hs[16]],2).float(); T=h.shape[1]
            js=[(b,j) for b,q in enumerate(i) for j in by.get(int(q),())]
            if not js: continue
            B=torch.tensor([b for b,_ in js]).cuda(); a=torch.tensor([min(T-3,max(0,int((win[j][2]+.3)/.02))) for _,j in js]).cuda(); e=torch.maximum(torch.tensor([min(T,int((win[j][3]+.3)/.02)+1) for _,j in js]).cuda(),a+2); n=(e-a)[:,None]; J=torch.tensor([j for _,j in js]).cuda(); cum=lambda z: torch.nn.functional.pad(z.double().cumsum(1),(0,0,1,0)); c=cum(h); m=(c[B,e]-c[B,a])/n; c=cum(h**2); v=(c[B,e]-c[B,a])/n-m*m; O[J]=torch.cat([m,v.clamp(min=0).sqrt()],1).float()
        return O
class Others:
    def __init__(s):
        s.w=WordEar(); s.i=Inner(s.w); W=windows(ALL)+vowels(ALL); X=as_they_are([(I[n]['file'],I[n]['a'],I[n]['long']) for n in ALL],16000); O=s.i(X,W); s.who=np.array([I[ALL[w[0]]]['who'] for w in W]); s.near=Near(O,[w[1] for w in W]); s.real=X
    def __call__(s,files,names):
        N=len(names); W1=windows(names)+vowels(names); fl=[f for c in files for f in c]; X=as_they_are(fl,16000); q=[x+np.float32(np.sqrt(np.dot(x,x)/len(x)))*soxr.resample(room(f.split('/')[-1][:-4],int(len(x)*2.76)+9),44100,16000)[:len(x)] for f,x in zip(fl,X)]
        W=[(i+c*N,*w) for c in range(len(files)) for i,*w in W1]; d=s.near(s.i(q,W),[w[1] for w in W]).reshape(len(files),-1); K=np.array([w[1] for w in W1]); l=s.w.loss(s.w.lp(q),[[p['p'] for p in I[n]['ph']] for n in names]*len(files)).reshape(len(files),N); return d,K,l
names=HELD[::2] if '--quick' in sys.argv else HELD; T={'today':dict(kRows=1)}
for q in sys.argv[1:]:
    if '=' in q: n,f=q.split('=',1); T[n]=json.load(open(f))['landed']
script(names,H+'/fin.txt'); Singers(5).run([(f'{H}/fin/{i}',H+'/fin.txt',ENGINE+'/shadow.exe',v) for i,v in enumerate(T.values())],parts=3); f=[[f'{H}/fin/{i}/{n}.wav' for n in names] for i in range(len(T))]; J=Four(); R=J(f,names); O=Others(); d,K,l=O(f,names); V=np.char.str_len(K.astype(str))>1
P=J.J([[(I[n]['file'],I[n]['a'],I[n]['long']) for n in names]],names); print(len(names),'phrases kept aside'); L=[]
for i,n in enumerate(T):
    o=[]
    for k in ('faults','near','vowel','vocalset','liked','heard','swallowed'): q=R[k][i]-R[k][0]; o.append('%s %.3f%s'%(k,np.nanmean(R[k][i]),'' if i==0 else ' (%+.3f%s)'%(np.nanmean(q),'' if abs(np.nanmean(q))>2*np.nanstd(q)/len(q)**.5 else '~')))
    print('%-10s'%n,'  '.join(o)); print('%-10s'%'','  no say: word net, consonants %.3f vowels %.3f  surprise at the words %.3f'%(np.nanmean(d[i][~V]),np.nanmean(d[i][V]),l[i].mean()))
print('people     ','  '.join('%s %.3f'%(k,np.nanmean(P[k])) for k in ('faults','near','vowel','heard','swallowed')))
W=np.array([I[n]['who'] for n in names]); [print(w,' '.join('%s near %+.3f faults %+.3f |'%(n,np.nanmean((R['near'][i]-R['near'][0])[W==w]),np.nanmean((R['faults'][i]-R['faults'][0])[W==w])) for i,n in enumerate(T) if i)) for w in sorted(set(W))]
