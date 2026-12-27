"""cut.py <VocalSet folder> <out folder> : cuts VocalSet (with Annotated VocalSet, both CC BY 4.0) into short lines of vowels on notes, so that a synth can sing exactly what a real singer sang.
Writes lines.tsv (name, m|f, vowel, effort, length, notes from,to,key;.., pitch file or -), pitch/*.f32 (Hz every 10 ms, 0 = not singing) and index.json (where the recording is, who sings, what is kept aside).
Every line comes twice: name = on the singer's own pitch curve, name~ = notes only, so the synth moves by itself"""
import sys,os,csv,glob,json,re,collections,numpy as np,soundfile as sf,parselmouth; from concurrent.futures import ProcessPoolExecutor
STYLES={'long_tones/straight':(.5,'long'),'long_tones/vibrato':(.5,'long'),'long_tones/forte':(.75,'long'),'long_tones/pp':(.2,'long'),'long_tones/messa':(.5,'long')}
STYLES.update({f'{a}/{b}':(e,'tune') for a in ('scales','arpeggios') for b,e in dict(straight=.5,vibrato=.5,slow_forte=.75,slow_piano=.3,fast_forte=.75,fast_piano=.3).items()})
HELD={'female8','female9','male9','male8'}; LONGEST=5.
def pitch(x,r,lo,hi):
    s=parselmouth.Sound(x.astype('f8'),r); p=s.to_pitch_ac(time_step=.01,pitch_floor=lo,pitch_ceiling=hi,voicing_threshold=.35,octave_jump_cost=.6); t=p.xs(); f=p.selected_array['frequency']; n=int(len(x)/r*100)+1; i=np.clip(np.round((np.arange(n)*.01-t[0])/.01).astype(int),0,len(t)-1); return f[i].astype('f4')
def one(q):
    f,rows,style=q; name=os.path.basename(f)[:-4]; who=f.split('/FULL/')[1].split('/')[0]; vowel=name[-1]; x,r=sf.read(f,dtype='float32',always_2d=True); x=x.mean(1); N=[]
    for a in rows:
        s,e,kind,hz,truth=float(a[9]),float(a[10]),a[12].strip(),float(a[14] or a[13] or 0),a[22].strip()
        if kind=='Sound' and hz>50: N.append([s,e,69+12*np.log2(hz/440),float(truth) if truth else np.nan])
    if not N: return
    # a glide belongs half to the note before and half to the next. more than .25 s without a note is a breath
    for p,n in zip(N,N[1:]):
        if n[0]-p[1]<.25: p[1]=n[0]=(p[1]+n[0])/2
    k=0; best=None
    while k<len(N):          # the longest piece of whole notes that fits, preferring the start of a breath
        j=k
        while j+1<len(N) and N[j+1][1]-N[k][0]<=LONGEST-.6: j+=1
        starts=k==0 or N[k][0]-N[k-1][1]>=.25; v=min(N[j][1]-N[k][0],LONGEST)+(1. if starts else 0)
        if best is None or v>best[0]+.05: best=(v,k,j)
        k+=1
    _,k,j=best; a=max(0,N[k][0]-.25); long=min(len(x)/r-a,N[j][1]-a+.4,LONGEST+.3); S=[[s-a,min(e-a,long-.05),q,t] for s,e,q,t in N[k:j+1]]; y=x[int(a*r):int((a+long)*r)]
    if long<1 or np.abs(y).max()<1e-4: return         # the annotation is of another recording
    mid=np.nanmedian([q for *_,q,_ in S]); lo,hi=440*2**((mid-14-69)/12),440*2**((mid+14-69)/12); F=pitch(y,r,max(60,lo),min(1500,hi)); t=np.arange(len(F))*.01; o=[]
    for s,e,q,truth in S:
        z=F[(t>s+.04)&(t<e-.04)]; z=z[z>0]
        if len(z)<5: return
        m=69+12*np.log2(np.median(z)/440); o.append((round(float(s),3),round(float(e),3),round(float(m),2)))
    on=np.zeros(len(F),bool)
    for s,e,_ in o: on|=(t>=s-.03)&(t<=e+.03)
    if (F[on]>0).mean()<.93: return
    G=np.where(on,F,0); g=np.where(G>0)[0]
    for s,e,_ in o: i=np.where((t>=s)&(t<=e))[0]; G[i]=np.where(G[i]>0,G[i],np.interp(i,g,G[g]))
    if np.abs(np.diff(12*np.log2(np.maximum(G[(G>0)],1)))).max()>4: return       # the tracker jumped
    return dict(name=name,file=f,a=round(float(a),4),long=round(float(long),3),who=who,sex=who[0],vowel=vowel,style=style,effort=STYLES[style][0],kind=STYLES[style][1],notes=o,held=who in HELD),G
if __name__=='__main__':
    D,O=sys.argv[1].replace('\\','/').rstrip('/'),sys.argv[2].replace('\\','/').rstrip('/'); os.makedirs(O+'/pitch',exist_ok=True); rows=collections.defaultdict(list)
    for a in csv.reader(open(D+'/annotations/extended 1/all files.csv',encoding='utf8',errors='replace')): rows[a[0].strip()].append(a)
    W=[]
    for f in sorted(glob.glob(D+'/FULL/**/*.wav',recursive=True)):
        f=f.replace('\\','/'); s='/'.join(f.split('/FULL/')[1].split('/')[1:3]); n=os.path.basename(f)[:-4]
        if s in STYLES and n in rows and re.search('_[aeiou]$',n): W.append((f,rows[n],s))
    print(len(W),'recordings to cut'); I={}
    with ProcessPoolExecutor(5) as p:
        for q in p.map(one,W,chunksize=16):
            if q: i,G=q; I[i['name']]=i; G.tofile(f"{O}/pitch/{i['name']}.f32")
    json.dump(I,open(O+'/index.json','w'),indent=0)
    with open(O+'/lines.tsv','w',newline='\n') as f:
        for n,i in I.items():
            for own in (0,1): f.write('\t'.join([n+'~'*own,i['sex'],i['vowel'],str(i['effort']),str(i['long']),';'.join(f'{a},{b},{k}' for a,b,k in i['notes']),'-' if own else f'{O}/pitch/{n}.f32'])+'\n')
    c=collections.Counter; print(len(I),'lines,',round(sum(i['long'] for i in I.values())/60),'minutes; kept aside',sum(i['held'] for i in I.values())); print(c(i['style'] for i in I.values())); print(c(i['vowel'] for i in I.values()))
    for w in sorted({i['who'] for i in I.values()}): k=[m for i in I.values() if i['who']==w for *_,m in i['notes']]; print(w,len([1 for i in I.values() if i['who']==w]),'keys %.0f to %.0f'%(min(k),max(k)),end=' | ')
