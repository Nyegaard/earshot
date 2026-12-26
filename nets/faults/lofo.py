"""lofo.py <in.pt> <pairs folder> : does what it learned from some consonants help with others? Leaves out every lesson with a t, with an s or with a k, writes the rest in, and examines what was left out."""
import sys, torch; from net import load; from pairs import Pairs; from implant import study,implant; from pairs_exam import pairs_exam,show
m=load(sys.argv[1]); r=study(m,sys.argv[1],sys.argv[2]); H=Pairs(sys.argv[2],m.ears,True)
print('before        ',show(pairs_exam(m,H)),flush=True)
for name,out in (('t',('knock','fitted')),('s',('zippo','maraca','sthreet')),('k',('sharpk','switch'))):
    n,_,_=implant(m,r,out); q=pairs_exam(n,H); print(f'never taught {name}',' '.join(f'{k} {q[k][0]:.2f}/{q[k][1]:.2f}' for k in out),flush=True)
