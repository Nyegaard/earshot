"""provisional.py : which picks were made in surroundings that are gone? Those are the ones to ask about again, oldest first"""
import json, os
P = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'picks.json'), encoding='utf8'))['picks']; last = {(p['instrument'], p['part']): i for i, p in enumerate(P)}
for i, p in enumerate(P):
    if last[p['instrument'], p['part']] != i: continue                       # picked again since
    new = [q['part'] for q in P[i + 1:] if q['instrument'] == p['instrument'] and q['part'] != p['part']]
    print(f"{p['instrument']}, {p['part']}: '{p['picked']}' ({p['round']})  " + (f"provisional, changed since: {', '.join(dict.fromkeys(new))}" if new else 'holds: nothing around it has changed'))
