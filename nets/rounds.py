"The old rounds as pairs, with what the user heard. Grades (0 nothing, 1 hardly, 2 clear, 3 huge) are Claude's reading of verdicts/rounds.json."
import json
#   file, take a, take b, heard, which has more of what, the take they liked better ('' = no clear favourite)
G=[('listen-click','2','1',3,('sharp clicks','2'),'1'),('listen-click','1','3',0,None,''),('net_5','1','2',2,('popping noises','2'),'1'),('listen-maraca','1','2',2,('hiss right after the consonants, like a shaker,','1'),'2'),
 ('listen-puffs','2','1',2,('sharp puffs of breath noise','2'),'1'),('listen-tees/','2','3',2,('sharp clicks','2'),'3'),('listen-tees2','2','3',3,('sharp clicks','2'),'3'),('blind_1_pie','2','1',2,('clearly pronounced consonants','1'),'1'),
 ('blind_2_choir_sing','1','2',3,('clearly pronounced consonants','2'),'2'),('listen-final','2','1',2,('hiss and noise','2'),'1'),('blind_3_english_line','2','1',1,None,''),('blind_4_slow','2','1',1,None,''),
 ('listen-firm','1','2',1,None,''),('net_1','2','1',0,None,''),('net_2','1','2',0,None,'')]
def pairs(clips,key):
    key=json.load(open(key))
    for f,a,b,h,q,p in G:
        n=[k for k in key if f in key[k]['file']][0]; t={str(v):k for k,v in key[n]['takes'].items()}; yield f,a,b,f'{clips}/{n}_{t[a]}.wav',f'{clips}/{n}_{t[b]}.wav',h,q,p
