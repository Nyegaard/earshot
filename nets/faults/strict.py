"""strict.py <in.pt> <pairs folder> <voice-lab> : every round about a consonant, judged by a net that never had a lesson with that consonant. Written before it was run, 26 December 2026."""
import sys, torch, numpy as np, soxr; from net import load; from implant import study,implant; import rounds_test as Q, maker
m=load(sys.argv[1]); r=study(m,sys.argv[1],sys.argv[2]); u=Q.usual(); n=[0,0,0]
KIND={'listen-click':('s','t'),'listen-maraca':('s',),'listen-tees':('t','s'),'listen-tees2':('t','s'),'listen-t':('s','t'),'listen-kp':('k',),'listen-kp3':('k',)}; OUT=dict(t=('knock','fitted'),s=('zippo','maraca','sthreet'),k=('sharpk','switch')); nets={}
for f,k,a,b,h,q in Q.OLD+Q.DEV+Q.NEW+Q.NEWER:
    c=KIND.get(f.split('/')[0])
    if not c or not q: continue
    if c not in nets: nets[c]=implant(m,r,sum((OUT[x] for x in c),()))[0]
    with torch.no_grad(): A,B=[nets[c](torch.tensor(Q.take(sys.argv[3],f,k,t),dtype=torch.float32)[None].cuda())[0].sigmoid().mean(1).cpu().numpy() for t in (a,b)]
    d=(A-B)/u; i=maker.FAULTS.index(q[0]); more=a if A[i]>B[i] else b; w=maker.FAULTS[int(np.argmax(d if q[1]==a else -d))]; n[0]+=1; n[1]+=more==q[1]; n[2]+=w==q[0]; print(f'{f[7:30]:24s} {a}-{b} never taught {"+".join(c):4s} {q[0]} {A[i]:.4f} / {B[i]:.4f}','RIGHT' if more==q[1] else 'wrong','named',w)
print('right take %d of %d, right name %d'%(n[1],n[0],n[2]))
