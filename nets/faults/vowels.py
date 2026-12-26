"""vowels.py <TgTest.exe> <folder of .bin throats> <out folder> [phrases] : Throng sings the same vowels on the same notes with every throat in the folder. One take at a time, because the card is shared.
Only Throng's own numbers differ. What the listener picked among them is in verdicts/rounds.json (throng-1, throng-2)."""
import sys, os, json, random, subprocess, glob
exe,bins,out=[os.path.abspath(a) for a in sys.argv[1:4]]; N=int(sys.argv[4]) if len(sys.argv)>4 else 70; r=random.Random(5); B=sorted(os.path.basename(b)[:-4] for b in glob.glob(bins+'/*.bin')); P=[]
SPOT=dict(i=(0,0),y=(.5,0),u=(1,0),e=(0,.5),oe=(.5,.5),o=(1,.5),E=(0,1),a=(.5,1),O=(1,1))
for i in range(N):
    lady=i%2; choir=r.random()<.2; t=0.; path=[]; v=r.choice(list(SPOT))
    while t<4.6:
        x,y=SPOT[v]; x=min(1,max(0,x+r.uniform(-.08,.08))); y=min(1,max(0,y+r.uniform(-.08,.08))); long=r.choice((.3,.5,.8,1.2)); path+=[(x,y,t),(x,y,t+long)]; t+=long+r.choice((.06,.12,.2)); v=r.choice([k for k in SPOT if k!=v])
    key=r.randint(57,76) if lady else r.randint(40,60); keys=[key]+([key+r.choice((3,4,5)),key+r.choice((7,8,9))] if choir else [])
    a=['+'.join(map(str,keys)),'path='+';'.join(f'{x:.2f},{y:.2f},{q:.2f}' for x,y,q in path),f'body={1+lady}',f'size={r.uniform(.9,1.12):.3f}',f'effort={r.uniform(.3,.7):.2f}',f'vibrato={r.choice((0,.3,.5,.7))}',f'breath={r.choice((0,0,.1,.2))}','hold=4.7']+(['people=4','spread=0.5','wander=0.2'] if choir else [])
    P.append(dict(id=f'v{i:03d}',body='woman' if lady else 'man',choir=choir,held=i%7==6,args=a))
os.makedirs(out,exist_ok=True); json.dump(dict(throats=B,phrases=P),open(out+'/vowels.json','w'),indent=0)
for b in B: os.makedirs(f'{out}/{b}',exist_ok=True)
for k,p in enumerate(P):
    for b in B:
        q=subprocess.run([exe,f'{bins}/{b}.bin',f'{out}/{b}/{p["id"]}.wav','5']+p['args'],capture_output=True,text=True); assert q.returncode==0 and q.stdout.startswith('ok'),(b,p['id'],q.stdout[:200])
    if k%10==9: print(k+1,'of',N,flush=True)
