"""round.py <engine.exe> <out folder> <takes.json> : one blind round of any takes. The same lines, sung with each take's numbers, equally loud, in an order nobody sees (it is in answers.txt).
takes.json: {"take's name": {"told": "what the listener reads afterwards", "tune": {number: value}, "eq": [Hz, dB]}, ..}   (eq: a high shelf on the finished sound, may be left out)   names without commas or semicolons. clips=man,woman,choir-slow,choir-words,man-go,woman-go,choir-go picks lines. --check: sings and measures, writes no answers"""
def shelf(x,sr,hz,db):
    from scipy.signal import lfilter; A=10**(db/40); w=2*np.pi*hz/sr; c=np.cos(w); q=2*np.sqrt(A)*np.sin(w)/2*2**.5; b=[A*(A+1+(A-1)*c+q),-2*A*(A-1+(A+1)*c),A*(A+1+(A-1)*c-q)]; a=[A+1-(A-1)*c+q,2*(A-1-(A+1)*c),A+1-(A-1)*c-q]; return lfilter(b,a,x,axis=0)
import sys, os, json, subprocess, random, numpy as np, soundfile as sf; sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','..')); from earshot import ear
exe,out=os.path.abspath(sys.argv[1]),os.path.abspath(sys.argv[2]); T=json.load(open(sys.argv[3],encoding='utf8')); ROUND=os.path.basename(out); AHEAD=.32; os.makedirs(out+'/raw',exist_ok=True); assert not any(c in n for n in T for c in ',;')
CH=[(50,57,62,65),(48,55,64,67),(45,57,60,64),(53,57,60,65),(46,53,62,65),(43,55,58,62),(45,52,61,64),(50,57,62,66),(48,55,60,64)]
LINES=[
 ('blind_1_man','man','Him','over the quiet water the evening bells are ringing','o ver the qui et wa ter the eve ning bells are ring ing',[(50,1.5),(53,.5),(55,1),(57,1.5),(55,.5),(53,1.5),(52,.5),(50,1),(53,1.5),(55,.5),(58,2),(57,1),(55,1),(50,3.5)],.46,['solo 0','knob hands 2'],'Listen to the voice itself. Which one would you rather hear a whole song from?'),
 ('blind_2_woman','woman','Her','I will remember the river and the morning on the hill','I will re mem ber the ri ver and the morn ing on the hill',[(62,.5),(64,.5),(65,.5),(69,1.5),(67,.5),(65,.5),(67,1.5),(64,1),(62,.5),(60,.5),(65,1.5),(67,.5),(69,.5),(70,.5),(69,3.5)],.46,['solo 2.4','knob hands 2'],'Listen to the voice itself. Which one would you rather hear a whole song from?'),
 ('blind_3_choir','choir-slow','Choir, slow Latin','sanctus dominus deus','sanc tus do mi nus de us',[(c,1) for c in CH[:7]],1.7,['latin'],'Slow chords. Which choir sounds most like people in a room?'),
 ('blind_4_choir','choir-words','Choir, in English','silent the snow is falling over the town','si lent the snow is fall ing o ver the town',[(c,1) for c in (CH[3:]+CH)[:10]]+[(CH[7],2)],.8,[],'Can you follow the words, and does it still sound like singing?'),
 ('blind_1_him','man-go','Him','go and tell her that the moon is over the road','go and tell her that the moon is o ver the road',[(50,1.5),(52,.5),(53,1),(57,2),(55,.5),(53,.5),(60,2.5),(58,.5),(57,1),(55,.5),(52,.5),(50,4.5)],.5,['solo 0','knob hands 2'],'Listen to the whole line, and to how it ends. Which one sounds most like a person singing?'),
 ('blind_2_her','woman-go','Her','and you could hear her song go home across the snow','and you could hear her song go home a cross the snow',[(62,.5),(69,2),(67,.5),(65,1.5),(64,1),(67,2),(69,1),(72,2.5),(70,.5),(67,1),(64,.5),(65,4.5)],.5,['solo 2.4','knob hands 2'],'Listen to the whole line, and to how it ends. Which one sounds most like a person singing?'),
 ('blind_3_words','man-soft','Him, soft words','still the stars are soft and far and the city sleeps','still the stars are soft and far and the ci ty sleeps',[(50,1.5),(52,.5),(53,1.5),(55,.5),(57,2),(55,.5),(60,2),(58,.5),(57,.5),(55,1),(53,.5),(50,4)],.5,['solo 0','knob hands 2'],'Listen to s, t and f. Which one is crisp without being sharp?'),
 ('blind_3_choir','choir-go','Choir, in English','you know the night is long and you are going home','you know the night is long and you are go ing home',[(CH[0],2),(CH[1],2),(CH[2],1),(CH[3],2),(CH[4],1),(CH[5],2),(CH[6],1),(CH[2],2),(CH[1],1),(CH[0],1),(CH[8],1),(CH[7],4)],.6,[],'Listen to the vowels. Which choir sings the words most naturally?')]
ONLY=next((a[6:].split(',') for a in sys.argv if a.startswith('clips=')),['man','woman','choir-slow','choir-words']); LINES=[l for l in LINES if not ONLY or l[1] in ONLY]; rnd=random.SystemRandom(); ans=[]; clips=[]; size=[]
for f,id,title,text,sy,notes,B,extra,ask in LINES:
    sy=sy.split(); assert len(sy)==len(notes),f; t=.12; many=isinstance(notes[0][0],tuple); I=['text '+text]+extra+['knob space 0.25','knob air 0.15','knob lowcut 60','knob ahead 1']; at=[]
    for k,(key,d) in enumerate(notes):
        d*=B; keys=key if many else (key,); nxt=notes[k+1][0] if k+1<len(notes) else (); nxt=nxt if many or nxt==() else (nxt,); at.append(round(t+AHEAD,2))
        for q in keys: I+=[f'on {t:.4f} {q} 0.72',f'off {t+d-(.006 if q in nxt else -.004):.4f} {q}']
        t+=d
    long=round(t+AHEAD+1.6,1); X={}
    for j,(n,v) in enumerate(T.items()):
        d=f"{out}/raw/{j}"; os.makedirs(d,exist_ok=True); open(d+'/tune.txt','w').write('\n'.join(f'{a} {b:.6g}' for a,b in v['tune'].items())+'\n'); open(d+'/s.txt','w').write('\n'.join([f'item {f}']+I+[f'long {long}','stereo'])+'\n')
        r=subprocess.run([v.get('engine',exe),d+'/s.txt',d,'0/1','--set','volume=-16'],env=dict(os.environ,EV_TUNE=d+'/tune.txt'),capture_output=True,text=True); assert r.returncode==0,r.stderr; x,sr=sf.read(f'{d}/{f}.wav',always_2d=True); x=x[:int(long*sr)]; X[n]=np.pad(shelf(x,sr,*v['eq']) if 'eq' in v else x,((0,int(long*sr)-len(x)),(0,0)))
    loud={n:ear.lufs(x.T)[0] for n,x in X.items()}; g=min(-20,min(l-20*np.log10(np.abs(X[n]).max()/.85) for n,l in loud.items())); X={n:x*10**((g-loud[n])/20) for n,x in X.items()}; [sf.write(f'{out}/raw/{list(T).index(n)}/{f}-even.wav',x,sr,subtype='PCM_24') for n,x in X.items()]; size.append((f,round(max(loud.values())-min(loud.values()),1)))
    if '--check' in sys.argv: continue
    o=list(X); rnd.shuffle(o); ans.append(f+': '+', '.join(f'{k+1} {n}' for k,n in enumerate(o))); gap=np.zeros((sr,2)); sf.write(f'{out}/{f}.wav',np.concatenate([y for k,n in enumerate(o) for y in ([gap] if k else [])+[X[n]]]),sr,subtype='PCM_24')
    h=len(sy)//2; clips.append(dict(file=f,id=f'{ROUND}-{id}',title=title,ask=ask,hint='“Can’t tell” is a real answer.',words=' '.join(sy),at=at,parts=[[0,h-1],[h,len(sy)-1]]))
if '--check' not in sys.argv: open(out+'/answers.txt','w',encoding='utf8').write('\n'.join(ans)+'\n'); json.dump(dict(round=ROUND,**{'is':{n:v['told'] for n,v in T.items()}},clips=clips),open(out+'/takes.json','w',encoding='utf8'),indent=1,ensure_ascii=False)
print('loudness evened by at most',size)
