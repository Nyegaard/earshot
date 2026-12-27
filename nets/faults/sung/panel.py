"""panel.py <lines folder> <out.tsv> [held] : a set of lines in which every singer sings all five vowels softly and loudly, slowly and fast, and holds one long note. held: only the singers kept aside"""
import sys,json; O=sys.argv[1]; I=json.load(open(O+'/index.json')); held=len(sys.argv)>3; by={}
for n,i in I.items():
    if i['held']==held and 'messa' not in i['style']: by.setdefault(i['who'],{}).setdefault(i['style'],{})[i['vowel']]=n
S=set()
for w,q in by.items():
    for group in (('scales/slow','arpeggios/slow'),('scales/fast','arpeggios/fast'),('long_tones/forte','long_tones/straight','long_tones/pp','long_tones/vibrato')):
        if 'long' in group[0]: best=max(group,key=lambda g: len(q.get(g,{}))); S|=set(q.get(best,{}).values()); continue
        best=max(group,key=lambda g: len(set(q.get(g+'_forte',{}))&set(q.get(g+'_piano',{})))); S|={n for d in ('_forte','_piano') for n in q.get(best+d,{}).values()}
L=[l for l in open(O+'/lines.tsv') if l.split('\t')[0].rstrip('~') in S]; open(sys.argv[2],'w',newline='\n').writelines(L); print(len(S),'lines, each twice')
