"MiDashengLM on the old rounds. Every pair in both orders, so that a liking for 'first' or 'second' cancels. mida_rounds.py <clips> <key.json>"
import sys, math; from scipy.stats import spearmanr; from mida import Mida, load; from rounds import pairs
m=Mida(); W=('first','second'); E=' Answer with one word: first or second.'
def which(x,y,q):
    a,c=m.choose([x,y],q+E,W); b,d=m.choose([y,x],q+E,W); return (a-b)/2,(a+b)/2,(c+d)/2          # >0: x; the pull to 'first'; how much of its mind these two words hold
D='Do the two recordings sound the same or different? Answer with one word: different or same.'
H=[];Z=[];ok=[0,0];like=[0,0];solo=[0,0]
for f,a,b,pa,pb,h,q,p in pairs(*sys.argv[1:]):
    x,y=load(pa),load(pb); s=(m.choose([x,y],D,('different','same'))[0]+m.choose([y,x],D,('different','same'))[0])/2; H.append(h);Z.append(s); o=f'{h} {f} {a}-{b}: different {s:+.2f}'
    if q:
        v,bias,c=which(x,y,f'Which recording has more {q[0].rstrip(",")}?'); r=(v>0)==(q[1]==a); ok[r]+=1; o+=f' | {q[0][:26]} {v:+.2f} (pull {bias:+.1f}, {c:.2f}) '+('right' if r else 'WRONG')
        t=f'Are there {q[0].rstrip(",")} in this recording? Answer with one word: yes or no.'.replace('Are there hiss','Is there hiss'); v=m.choose([x],t,('yes','no'))[0]-m.choose([y],t,('yes','no'))[0]; r=(v>0)==(q[1]==a); solo[r]+=1; o+=f' | one at a time {v:+.2f} '+('right' if r else 'WRONG')
    if p: v,bias,c=which(x,y,'Which recording sounds better and more natural?'); r=(v>0)==(p==a); like[r]+=1; o+=f' | liked {v:+.2f} '+('right' if r else 'WRONG')
    print(o,flush=True)
print('same/different against heard: rank correlation %.2f'%spearmanr(H,Z)[0],'| which has more: right',ok[1],'of',sum(ok),'| one at a time: right',solo[1],'of',sum(solo),'| liked: right',like[1],'of',sum(like))
