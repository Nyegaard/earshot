"""rounds_test.py <net.pt> <voice-lab> dev|old|new|newer   Does the net hear in Evensong what the user heard?

Written on 26 December 2026 BEFORE any net had been run on any of these clips. What counts:
 1. TARGET: the take in which the user heard the fault has more of it (mean strength over the take). Chance is half.
 2. NAMED: the expected fault is the one that changed most, each measured in its usual amount. Chance is one in eight.
 3. FOLLOWS: rank correlation between all change together and how much the user heard (0 nothing .. 3 huge). Earshot's SUDDEN has 0.74, tuned.
'dev' may be looked at as often as needed. 'old' was used to build Earshot, not this net: run it once per finished net and write down every
run. 'new' came after everything: k and p, where the user called 'now' too sharp."""
import sys, os, math, numpy as np, soundfile as sf, soxr, torch
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); import maker; from net import load; from scipy.stats import spearmanr
#   file, takes in it, a, b, how much was heard, (fault, the take that has more of it)
DEV=[('listen-lisp/blind_1_english_words',2,1,2,2,('lisp',2)),('listen-lisp/blind_2_choir_sing_ahead',2,1,2,None,('lisp',2)),('listen-t/blind_1_english_words',3,1,2,2,('click',2)),('listen-t/blind_1_english_words',3,1,3,2,('click',3))]
OLD=[('listen-click/blind_1_english_words',3,2,1,3,('click',2)),('listen-click/blind_1_english_words',3,1,3,0,None),('listen-net/net_5_chords_on_words_context_strong',2,1,2,2,('pop',2)),('listen-maraca/blind_1_english_words',3,1,2,2,('maraca',1)),
     ('listen-puffs/blind_1_chords_on_words',2,2,1,2,('puff',2)),('listen-tees/blind_1_english_boat',3,2,3,2,('click',2)),('listen-tees2/blind_1_english_boat',3,2,3,3,('click',2)),('listen-breath3/blind_1_pie_jesu',2,2,1,2,('swallowed',2)),
     ('listen-air/blind_2_choir_sing_ahead',2,1,2,3,('swallowed',1)),('listen-final/blind_1_chords_on_words',2,2,1,2,('hiss',2)),('listen-breath3/blind_3_english_line',2,2,1,1,None),('listen-air/blind_4_slow_latin',2,2,1,1,None),
     ('listen-firm/blind_1_choir_chords',2,1,2,1,None),('listen-net/net_1_chords_on_words_dry',2,2,1,0,None),('listen-net/net_2_chords_on_words_context',2,1,2,0,None)]
NEW=[('listen-kp/blind_1_english_candle',3,3,1,2,('click',3)),('listen-kp/blind_1_english_candle',3,3,2,2,('click',3))]
# written down on 26 December 2026 before the net that had lessons from sung pairs was run on them. The user picked the take where the k and the voice after it were softest
NEWER=[('listen-kp3/blind_1_english_candle',3,1,3,1,('click',1)),('listen-kp3/blind_2_english_kings',3,3,2,1,('click',3))]
def take(lab,f,n,k):
    x,r=sf.read(f'{lab}/{f}.wav',always_2d=True); each=(len(x)-(n-1)*r)//n; x=x[(k-1)*(each+r):(k-1)*(each+r)+each]; return soxr.resample(x.mean(1),r,44100)
def usual():                                                             # how much of each fault a spoiled clip usually has
    import songs; a,st,w,_=songs.load(True); torch.manual_seed(3); L=[]
    for _ in range(4):
        x=songs.batch(a,st,w,40); on=torch.zeros(40,8,dtype=torch.bool,device='cuda'); on[torch.arange(40),torch.arange(40)%8]=True; L.append(maker.spoil(x,on)[1].mean(2))
    L=torch.stack(L).sum((0,1))/20; return L.cpu().numpy()
class Judge:
    def __init__(s,p): s.m=load(p); s.seen={}
    def __call__(s,lab,*k):
        if k not in s.seen:
            x=torch.tensor(take(lab,*k),dtype=torch.float32)[None].cuda()
            with torch.no_grad(): s.seen[k]=s.m(x)[0].sigmoid().cpu().numpy()
        return s.seen[k]
if __name__=='__main__':
    p,lab,which=sys.argv[1:4]; J=Judge(p); u=usual(); print('usual amounts',dict(zip(maker.FAULTS,u.round(3)))); H=[];D=[];t=[0,0];n=[0,0]
    for f,k,a,b,h,q in dict(dev=DEV,old=OLD,new=NEW,newer=NEWER)[which]:
        A,B=J(lab,f,k,a).mean(1),J(lab,f,k,b).mean(1); d=(A-B)/u; o=f'{f.split("/")[0][7:]}/{f.split("/")[1][:22]} {a}-{b} heard {h}: '
        if q:
            i=maker.FAULTS.index(q[0]); more=a if A[i]>B[i] else b; r=more==q[1]; w=maker.FAULTS[int(np.argmax(d if q[1]==a else -d))]; t[r]+=1; n[w==q[0]]+=1; o+=f'{q[0]} {A[i]:.4f} / {B[i]:.4f} '+('RIGHT' if r else 'wrong')+f', named {w}'
        if h is not None: H.append(h); D.append(np.abs(d).sum())
        print(o,'| change',' '.join(f'{m[:4]}{v:+.2f}' for m,v in zip(maker.FAULTS,d)),'| all %.2f'%np.abs(d).sum())
    print('TARGET',t[1],'of',sum(t),' NAMED',n[1],'of',sum(n),' FOLLOWS',('%.2f'%spearmanr(H,D)[0]) if len(set(H))>1 else '-')
