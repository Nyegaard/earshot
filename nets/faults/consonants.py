"""consonants.py <engine.exe> <out folder> [phrases] : a synthetic singer that sings the same words well and badly, on the same notes and dice.

What "badly" is comes from listening rounds: consonants that the listener turned down, against the one they picked. The engine has to be
Evensong built with EV_TUNE (numbers from a file). No word that is sung in a listening round is used here, so that the rounds stay a test.
Writes <out>/<setting>/<phrase>.wav, 'good' among them, and pairs.json: [phrase, setting, family, fault, how much, held out]"""
import sys, os, json, random, subprocess
from concurrent.futures import ThreadPoolExecutor
WORDS=dict(t='tiger table tender tango temper ticket tulip tunnel today toffee tea two time tell town touch butter water matter better city pretty beauty letter bitter native tomato guitar hotel return into until after actor doctor victor motor',
 s='stay star stand stair stable steady stolen story station storm steam steel stick sting student study master sister faster mystery custom destiny question western pastor history stream straight strike string struggle',
 k='carry castle cold come colour corner cattle canyon cosy kitten kettle key kind kiss kingdom karma because bacon pocketbook lucky monkey second record across october recover walking looking baker market echo accord become',
 p='pay pearl path poem poet patient pony pillow pilot puppy open happy apple pepper supper upon april appear repair opal',
 o='my your her his moon river mellow summer morning never harbour heaven garden shadow yellow world love home dream remember over under green golden evening hollow silver sleeping falling rose sorrow window mountain wonder lonely away alone nobody maybe the a in on of with')
LATIN='gloria kyrie agnus dei lux aeterna requiem salve regina stabat mater ecce corda exultate deus noster tibi cantate quoniam virgo gratia plena benedicta jubilate'.split()
ROUNDS=set('''and strong winds from north stripped last leaves street stood still first frost by old stone bridge we took little boat to tall white tower at ten waited winter light for late tide turn keep candle burning all people
passing copper cup coffee piece pie kings queens captains came pick pocket full pennies them paper sanctus christe pacem terra corpus credo et laudamus lauda pie jesu domine dona silent night holy calm bright'''.split())
W={k:[w for w in v.split() if w not in ROUNDS] for k,v in WORDS.items()}; LATIN=[w for w in LATIN if w not in ROUNDS]
T1=dict(kSoftT=0,kThudT=1,kLongT=1,kPuffT=1,kTopT=1,kUpT=1,kDarkT=1,kLoudT=1,kBackT=.0055); T0=dict(kSoftT=.0035,kThudT=.27,kLongT=2,kPuffT=.6,kTopT=.6,kUpT=1.26,kDarkT=.44,kLoudT=1.15,kBackT=.009)
S1=dict(kSoftS=0,kThudS=1,kLongS=1,kPuffS=1,kTopS=1,kUpS=1,kDarkS=1,kLoudS=1); S0=dict(kSoftS=.0031,kThudS=.2,kLongS=2,kPuffS=.6,kTopS=.93,kUpS=1.6,kDarkS=.53,kLoudS=1.25)
K1=dict(kSoftK=0,kLongK=1,kLoudK=1,kDarkK=1,kTopK=1,kPuffK=1); K0=dict(kSoftK=.003,kLongK=1.7,kLoudK=.8,kDarkK=.7,kTopK=3,kPuffK=2)
#   family, words it needs, fault, how much at full size, (good end, bad end) of the settings
FAMILIES=[('knock','t','click',.7,(T0,T1)), ('fitted','t','click',.9,(dict(kSoftT=.0035,kLongT=2,kPuffT=.6,kLoudT=1.15),dict(kSoftT=.0017,kLongT=3.34,kPuffT=4,kLoudT=1.69))),
 ('zippo','s','click',.9,(S0,S1)), ('maraca','s','maraca',.7,(dict(kLongS=2,kPuffS=.6,kLoudS=1.25),dict(kLongS=4,kPuffS=2.2,kLoudS=1.47))),
 ('sharpk','k','click',.7,(dict(K0,kSoftP=.0014),dict(K1,kSoftP=0))), ('switch','k','click',.7,(dict(kWaitK=.6,kBackK=.012),dict(kWaitK=1,kBackK=0))),
 ('sthreet','s','lisp',.7,(dict(kShutS=.06,kWaitS=.016,kFirmS=1.7),dict(kShutS=.034,kWaitS=.008,kFirmS=1))),
 ('swallowed','tkp','swallowed',.8,(dict(kLoudT=1.15,kLoudS=1.25,kLoudK=.8,kLoudP=1),dict(kLoudT=.2,kLoudS=.25,kLoudK=.15,kLoudP=.15)))]
SIZES=(.35,.65,1.)
def settings():
    out={'good':{}}
    for n,_,_,_,(g,b) in FAMILIES:
        for a in SIZES: out[f'{n}_{int(a*100)}']={k:g[k]+(b[k]-g[k])*a for k in b}
    return out
def phrase(i,r):
    fam=FAMILIES[i%len(FAMILIES)]; latin=r.random()<.12; n=r.randint(5,8)
    if latin: ws=[r.choice(LATIN) for _ in range(n)]
    else: ws=[r.choice(W[r.choice(fam[1])]) if r.random()<.55 else r.choice(W[r.choice('tskpooo')]) for _ in range(n)]
    held=i%7==6; body=2.6 if held else r.choice((-1.8,-1,0,0,2,3)); low={-1.8:43,-1:46,0:50,2:57,2.6:60,3:62}[body]; key=low+r.randint(0,10); beat=r.choice((.32,.42,.55,.75)); t=.15; notes=[]
    for _ in range(int(7.4/beat)): d=beat*r.choice((1,1,1,1.5,2)); key=min(low+17,max(low,key+r.choice((-4,-3,-2,-1,0,1,2,3,4)))); notes.append((t,t+d-(.02 if r.random()<.15 else -.004),key,round(r.uniform(.5,.9),2))); t+=d; 
    L=['text '+' '.join(ws)]+(['latin'] if latin else [])+[f'solo {body:g}','knob hands 2']*(r.random()<.8)+[f'knob effort {r.uniform(.3,.7):.2f}',f'knob breath {r.uniform(.1,.4):.2f}']+(['knob ahead 1'] if r.random()<.3 else [])
    for k,(a,b,key,v) in enumerate(notes):
        if k+1<len(notes) and notes[k+1][2]==key: b=notes[k+1][0]-.005
        L+=[f'on {a:.4f} {key} {v}',f'off {b:.4f} {key}']
    return L+[f'long {min(8.,t+.4):.3f}'],ws,held
def make(exe,out,N):
    r=random.Random(11); S=settings(); jobs={k:[] for k in S}; pairs=[]; os.makedirs(out,exist_ok=True)
    for i in range(N):
        L,ws,held=phrase(i,r); fit=[f for f in FAMILIES if any(w in W[c] for w in ws for c in f[1])] or FAMILIES[-1:]; first=[f for f in fit if f is FAMILIES[i%len(FAMILIES)]]; rest=[f for f in fit if f not in first]; r.shuffle(rest)
        jobs['good'].append((i,L))
        for f in (first+rest)[:4]: a=r.choice(SIZES); k=f'{f[0]}_{int(a*100)}'; jobs[k].append((i,L)); pairs.append([f'p{i:04d}',k,f[0],f[2],round(f[3]*a,3),held])
    todo=[]
    for k,js in jobs.items():
        d=os.path.join(out,k); os.makedirs(d,exist_ok=True); open(d+'/tune.txt','w').write('\n'.join(f'{a} {b:.6g}' for a,b in S[k].items())+'\n'); n=8 if k=='good' else 2
        for q in range(n):
            if js[q::n]: f=f'{d}/part{q}.txt'; open(f,'w').write('\n'.join('\n'.join([f'item p{i:04d}']+L) for i,L in js[q::n])+'\n'); todo.append((d,f))
    json.dump(pairs,open(out+'/pairs.json','w'))
    def go(q): p=subprocess.run([exe,q[1],q[0],'0/1','--set','volume=-14'],env=dict(os.environ,EV_TUNE=q[0]+'/tune.txt'),capture_output=True,text=True); return p.returncode,p.stderr[-200:]
    with ThreadPoolExecutor(7) as p: bad=[x for x in p.map(go,todo) if x[0]]
    lost=[f'{k}/p{i:04d}' for k,js in jobs.items() for i,_ in js if not os.path.exists(f'{out}/{k}/p{i:04d}.wav')]; assert not lost,(len(lost),lost[:3],bad[:2])
    print(len(pairs),'pairs,',N,'phrases,',len(bad),'failed',bad[:2])
if __name__=='__main__': make(os.path.abspath(sys.argv[1]),os.path.abspath(sys.argv[2]),int(sys.argv[3]) if len(sys.argv)>3 else 420)
