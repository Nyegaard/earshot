"""make_blind.py <voice-lab> <out> <key.json>: old listening rounds cut into takes with names that say nothing, in shuffled order. The key goes elsewhere"""
import json, random, sys
import soundfile as sf
R = [('listen-tees/blind_1_english_boat', 3), ('listen-tees2/blind_1_english_boat', 3), ('listen-click/blind_1_english_words', 3), ('listen-maraca/blind_1_english_words', 3), ('listen-puffs/blind_1_chords_on_words', 2), ('listen-net/net_1_chords_on_words_dry', 2), ('listen-net/net_5_chords_on_words_context_strong', 2),
     ('listen-breath3/blind_3_english_line', 2), ('listen-breath3/blind_1_pie_jesu', 2), ('listen-firm/blind_1_choir_chords', 2), ('listen-air/blind_2_choir_sing_ahead', 2), ('listen-final/blind_1_chords_on_words', 2), ('listen-net/net_2_chords_on_words_context', 2), ('listen-air/blind_4_slow_latin', 2)]
src, out, key = sys.argv[1:4]; rnd = random.Random(26122026); R = R[:]; rnd.shuffle(R); K = {}
for i, (f, n) in enumerate(R, 1):
    x, sr = sf.read(f'{src}/{f}.wav'); each = (len(x) - (n - 1) * sr) // n; order = list(range(n)); rnd.shuffle(order); K[f'clip{i:02d}'] = dict(file=f, takes={'XYZ'[k]: o + 1 for k, o in enumerate(order)})
    for k, o in enumerate(order): sf.write(f'{out}/clip{i:02d}_{"XYZ"[k]}.wav', x[o * (each + sr):o * (each + sr) + each], sr, subtype='PCM_24')
json.dump(K, open(key, 'w'), indent=1)
