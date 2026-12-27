"""ring.py <lines folder> <name=file.json|today[+number:value+..]> .. : where the ring is. The sound of sung lines in narrow bands against .2-1 kHz, for the same lines sung by people and by us, and how loud each vowel is"""
import sys,json; from sing import *
B=(200,1000,1500,2000,2400,2800,3200,3600,4200,5000,6500,8000)
def bands(x): c=np.r_[0,np.cumsum(np.abs(np.fft.rfft(x))**2)]; e=np.diff(c[(np.array(B)*len(x)/44100).astype(int)])/np.diff(B)**0; return 10*np.log10(e[1:]/e[0]+1e-9)
def fileband(f): return bands(read(f))
if __name__=='__main__':
    O=sys.argv[1]; C=[]; N=[]
    for a in sys.argv[2:]:
        n,f=a.split('=',1); f,*more=f.split('+'); C.append({**({} if f=='today' else json.load(open(f))['landed']),**{k:float(v) for k,v in (q.split(':') for q in more)}}); N.append(n)
    s=Stage(O,O+'/feel-follow.tsv',nets=False); D=O+'/tmp/ring'; s.sing(D,C); who=np.array([s.I[n.rstrip('~')]['who'] for n in s.names]); print('                   '+' '.join('%6.1f'%(b/1000) for b in B[1:-1]),' kHz and up')
    R=[bands(read((i:=s.I[n.rstrip('~')])['file'],i['a'],i['long'])) for n in s.names]; Y=[list(s.p.map(fileband,[f'{D}/{k}/{n}.wav' for n in s.names],chunksize=8)) for k in range(len(C))]
    for x in 'mf':
        g=lambda Z: np.median([np.mean(np.array(Z)[who==w],0) for w in sorted(set(who[s.sex==x]))],0); sp=np.std([np.mean(np.array(R)[who==w],0) for w in sorted(set(who[s.sex==x]))],0); print(x,'people         ',' '.join('%6.1f'%v for v in g(R))); print(x,'  their spread ',' '.join('%6.1f'%v for v in sp))
        for n,z in zip(N,Y): print(x,'%-15s'%n,' '.join('%6.1f'%v for v in g(z)))
    shutil.rmtree(D,ignore_errors=True)
