"What MiDashengLM says about each take on its own. mida_words.py <clips> <key.json>"
import sys; from mida import Mida, load; from rounds import pairs
m=Mida(); Q='Describe the sound quality of this singing in one or two sentences. Mention anything that sounds wrong, such as clicks, pops, hiss, noise or unclear consonants.'
seen={}
for f,a,b,pa,pb,h,q,p in pairs(*sys.argv[1:]):
    print(f'\n{f} (heard {h}'+(f', {q[1]} has the {q[0]}' if q else '')+')')
    for k,w in ((a,pa),(b,pb)):
        if w not in seen: seen[w]=m.say([load(w)],Q,60)
        print(f'  {k}: {seen[w]}',flush=True)
