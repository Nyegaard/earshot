"""letters.py <list.tsv> [more.tsv ..] : is the letter heard? Any singer, one table per list. LETTERS_NET is a folder with wav2vec2-lv-60-espeak-cv-ft (Apache 2.0, huggingface.co/facebook)
list: wav, from s, to s, the sounds in it ("aa l aa"), which of them is asked about (0 = first), or - when there is no consonant in it: then the table says what is heard all the same.    (tabs)
    From and to: from the middle of the vowel before to the middle of the one after, or about a third of a second around the letter. The net hears a second and a half more on both sides, but only this much
    counts. Give it that surrounding if there is any: cut off at the vowels, real singers' l falls from 96 to 77 %
Heard right: of 24 consonants and none at all, the right one fits best. There at all: it fits better than nothing.
letters.py --people <to.tsv> : the list of real singers it was tried on, a consonant between two vowels (needs what where.py says)

A GUARD, NOT A GUIDE. It knows whether a letter is there. How sure it is says nothing about which one sounds better: 10 right of the listener's 18 picks, which is chance. So ask for "as often as real singers" and stop there"""
import sys,os,json,numpy as np
CONS={'w':'w ʋ','y':'j ʎ','r':'ɹ r ɾ ʁ ɻ r̝ ɹ̩','l':'l ɫ ɭ ʎ l̩','m':'m mʲ','n':'n ɲ n̩ nʲ','ng':'ŋ','p':'p ph pʰ pː','b':'b bː bʲ','t':'t th t̪ tː tʲ ʈ tʰ','d':'d d̪ dː dʲ ɖ','k':'k kh kʰ kː c','g':'ɡ ɟ ɡː','f':'f fː pf','v':'v ʋ vʲ','th':'θ','dh':'ð','s':'s s̪ sː sʲ','z':'z','sh':'ʃ ɕ ʂ','zh':'ʒ ʑ ʐ','h':'h ħ x','ch':'tʃ tɕ tʃʲ ts. tɕh','jh':'dʒ dʑ dZ dʑʲ dʒː'}
VOWS={'iy':'i iː ɪ ᵻ y yː','ih':'ɪ i iː ᵻ ɨ ə ɛ','ee':'e eː ɪ i iː ɛ eɪ','ey':'eɪ e eː ɛ ei5 æ','eh':'ɛ e eː ɛː æ ə','ae':'æ a aː ɛ ɑː','a':'a aː ɑː ɑ æ ʌ ɐ','aa':'ɑː a aː ɑ ʌ ɔː ɔ ɐ ɒ','ao':'ɔː ɔ o oː ɑː ɑ ɒ ɔːɹ','ow':'oʊ o oː ɔ əʊ ɔː','oh':'o oː oʊ ɔ ɔː','uh':'ʊ u uː ə ʌ','uw':'uː u ʊ ʉ o ɯ','ah':'ʌ ɐ ə a aː ɑː ɑ ɔ','ax':'ə ɐ ʌ ɪ ᵻ ɛ a aː ɚ','er':'ɚ ɜː ə ɐ ʌ ɜ aː a ɛ','ay':'aɪ ai a aː ɑː','aw':'aʊ a aː ɑː au','oy':'ɔɪ oɪ ɔ o','oe':'ø øː œ ɜː ə','yy':'y yː i iː u'}
class Letters:
    def __init__(s,where=None):
        import torch; from transformers import Wav2Vec2ForCTC; where=where or os.environ.get('LETTERS_NET') or os.environ.get('VOICE_WORDS') or sys.exit('LETTERS_NET is not set. '+__doc__); s.t=torch; v=json.load(open(where+'/vocab.json',encoding='utf8'))
        s.net=Wav2Vec2ForCTC.from_pretrained(where,torch_dtype=torch.float16).cuda().eval(); s.ph=list(CONS)+list(VOWS); s.at={k:i+1 for i,k in enumerate(s.ph)}; s.mem=[[v['<pad>']]]+[[v[q] for q in {**CONS,**VOWS}[k].split() if q in v] for k in s.ph]
    def think(s,X):
        "[16 kHz clips] -> log probabilities every 20 ms, .3 s of silence at both ends"
        out=[None]*len(X); Y=[np.concatenate([np.zeros(4800,'f'),(x-x.mean())/(x.std()+1e-7),np.zeros(4800,'f')]).astype('float32') for x in X]; o=np.argsort([-len(y) for y in Y])
        with s.t.no_grad():
            for k in range(0,len(o),16):
                i=o[k:k+16]; n=len(Y[i[0]]); l=s.t.log_softmax(s.net(s.t.tensor(np.stack([np.pad(Y[j],(0,n-len(Y[j]))) for j in i])).cuda().half()).logits.float(),-1); q=s.t.stack([s.t.logsumexp(l[...,m],-1) for m in s.mem],-1)
                for j,z in zip(i,q): out[j]=z[:len(Y[j])//320]
        return out
    def ask(s,z,sounds,which):
        "-> what is heard, by how much the right one leads, by how much it leads over nothing (for which=None: over the best consonant)"
        a=[s.at[p] for p in sounds]; C=list(CONS)
        if which is None: k=len(a)//2; Q=[a[:k]+[s.at[c]]+a[k:] for c in C]+[a,a[:1]]
        else: Q=[a[:which]+[s.at[c]]+a[which+1:] for c in C]+[a[:which]+a[which+1:]]
        n=s.t.tensor([len(q) for q in Q]).cuda(); L=-s.t.nn.functional.ctc_loss(z[:,None].expand(-1,len(Q),-1),s.t.nn.utils.rnn.pad_sequence([s.t.tensor(q) for q in Q],True).cuda(),s.t.full((len(Q),),len(z)).cuda(),n,blank=0,reduction='none').cpu().numpy(); L=np.where(np.isfinite(L),L,-1e9); k=int(L.argmax()); name=C[k] if k<len(C) else 'none'
        if which is None: return name,float(L[len(C):].max()-L[:len(C)].max()),0.
        i=C.index(sounds[which]); return name,float(L[i]-np.delete(L,i).max()),float(L[i]-L[len(C):].max())
def clips(rows,more=1.5):
    "-> [clip with its surroundings at 16 kHz], [(first, last frame that counts)]"
    import soundfile as sf,soxr; o=[]; w=[]
    for f,a,b in rows: r=sf.info(f).samplerate; a=max(0,a); k=max(0,a-more); x,_=sf.read(f,start=int(k*r),frames=int((b+more-k)*r),dtype='float32',always_2d=True); o.append(soxr.resample(x.mean(1),r,16000).astype('float32')); w.append((0 if a<.05 else int((a-k+.3)*50),int((b-k+.3)*50)+1))
    return o,w
def table(R,title):
    "R: [(asked, heard, lead, over nothing)]"
    from collections import Counter; H=Counter(r[1] for r in R); print(f'\n{title}, {len(R)} places')
    for c in [*CONS,'none']:
        q=[r for r in R if r[0]==c]
        if not q: continue
        ok=sum(r[1]==c for r in q); w=', '.join(f'{a} {b}' for a,b in Counter(r[1] for r in q if r[1]!=c).most_common(4))
        print(f'  {c:4} {len(q):5}   heard right {ok/len(q):4.0%}'+(f'   there at all {np.mean([r[3]>0 for r in q]):4.0%}   when it says {c}, it is {ok/max(1,H[c]):4.0%}' if c!='none' else '   (no consonant there)')+f'   lead {np.median([r[2] for r in q]):5.1f}   else: {w}')
if __name__=='__main__':
    sys.stdout.reconfigure(encoding='utf8')
    if sys.argv[1:2]==['--people']:
        import people; o=[]
        for i in people.I.values():
            P=[p for p in i['ph'] if p['p'] in {**CONS,**VOWS}]
            for a,b,c in zip(P,P[1:],P[2:]):
                if a['p'] in VOWS and b['p'] in CONS and c['p'] in VOWS and c['at']-a['at']<1.2: o.append(f"{i['file']}\t{i['a']+a['at']-.04:.3f}\t{i['a']+c['at']+.04:.3f}\t{a['p']} {b['p']} {c['p']}\t1\n")
        open(sys.argv[2],'w',encoding='utf8',newline='\n').writelines(o); print(len(o),'places'); sys.exit()
    if len(sys.argv)<2: sys.exit(__doc__)
    s=Letters()
    for f in sys.argv[1:]:
        L=[l.rstrip('\n').split('\t') for l in open(f,encoding='utf8') if l.strip()]; X,W=clips([(q[0],float(q[1]),float(q[2])) for q in L]); Z=[z[a:b] for z,(a,b) in zip(s.think(X),W)]; R=[]
        for q,z in zip(L,Z): w=None if q[4]=='-' else int(q[4]); p=q[3].split(); R.append(('none' if w is None else p[w],*s.ask(z,p,w)))
        table(R,os.path.basename(f))
