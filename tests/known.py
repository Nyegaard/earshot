"""Sounds whose every detail is known: does the ear find it, in the right place, at the right size, and does it keep quiet about the rest?
known.py [part ..]   parts: events gaps notes ticks quiet compare gate"""
import os, sys; sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), os.path.dirname(os.path.dirname(os.path.abspath(__file__)))]
import numpy as np, synth
from synth import *
from earshot import ear, compare as C
from earshot.events import Scene
bad = 0

def check(what, got, want, off):
    global bad; ok = got is not None and abs(got - want) <= off; bad += not ok; print(f"  {'ok  ' if ok else 'FAIL'} {what}: {'nothing' if got is None else f'{got:.4g}'}, should be {want:g} within {off:g}")
def truth(what, ok, said=''): global bad; bad += not ok; print(f"  {'ok  ' if ok else 'FAIL'} {what} {said}")
def near(L, t, kind=None, w=.02): q = [e for e in L if abs(e['t'] - t) < w and (kind is None or e['kind'] == kind)]; return max(q, key=lambda e: e.get('over', e.get('drop', 0))) if q else None
def of(e, k, f=1.): return None if e is None else e[k] * f
def hum(x, dB=-94, seed=5): return x + 10 ** (dB / 20) * np.random.default_rng(seed).standard_normal(len(x))

def line(shut=.014, s=-30, b=-32, rise=.002, tail=.012, seed=1, late=0., top=(5000, 10000), e=0.):
    """five times: a vowel, an s of 110 ms, a silence, a burst of 25 ms, a vowel"""
    synth.rng = np.random.default_rng(seed); x = silence(6.2)
    for k in range(5):
        o = .2 + 1.15 * k + (late if k > 2 else 0); f = (220, 247, 262, 196, 220)[k]
        put(x, saw(f, .45, rise=.03, tilt=-9 + e, vib=(5.5, 25)), o, -20); put(x, noise(.110, *top, .01, .004), o + .47, s); put(x, noise(.025, 2500, 9000, rise, tail), o + .58 + shut, b); put(x, saw(f * 1.12, .4, rise=.02, tilt=-9), o + .58 + shut + .03, -20)
    return hum(x, -100, seed + 99)

def events():
    x = silence(5); put(x, noise(.150, 5000, 9000), .5, -30); put(x, noise(.020, 1500, 4000, .002, .01), 1.2, -26); put(x, saw(220, 1.5, tilt=-9), 2., -20); put(x, noise(.100, 6000, 11000, .02), 2.7, -34); put(x, noise(.6, 300, 700, .1, .2), 4., -30); S = Scene(hum(x)); E = S.events
    a, b, c, d = near(E, .5, 'hiss'), near(E, 1.2, 'hit'), near(E, 2.71, 'hiss'), near(E, 4.05, 'breath', .08); check('hiss: length ms', of(a, 'dur', 1e3), 148, 8); check('hiss: middle Hz', of(a, 'mid'), 6900, 500); check('hiss: level dB', of(a, 'level'), -30, 1.5); check('hit: length ms', of(b, 'dur', 1e3), 18, 5); check('hit: middle Hz', of(b, 'mid'), 2600, 400); check('hit: rise ms', of(b, 'rise', 1e3), 3, 2)
    check('hiss on top of a held note: length ms', of(c, 'dur', 1e3), 92, 10); check('... rise ms', of(c, 'rise', 1e3), 12, 8); check('breath: middle Hz', of(d, 'mid'), 480, 90); check('how much like noise: the hiss', of(a, 'noise'), 1, .15); truth('nothing else', len([e for e in E if e['kind'] != 'tone' and e['heard'] > 0]) == 4, [(round(e['t'], 2), e['kind']) for e in E])

def gaps():
    for shut in (.012, .020, .040, .070):
        S = Scene(line(shut)); q = [near(S.gaps, .78 + 1.15 * k) for k in range(5)]; check(f'silence of {shut * 1e3:.0f} ms before a burst, found (of 5)', sum(g is not None for g in q), 5, 0); check('... length ms', np.median([g['dur'] for g in q if g]) * 1e3 if any(q) else None, shut * 1e3, 5)
    x = saw(330, 3, tilt=-9) * .1; x[48000:48000 + 4320] *= .1; S = Scene(hum(x)); g = near(S.gaps, 1.); check('a note that drops 20 dB for 90 ms: length ms', of(g, 'dur', 1e3), 90, 8); check('... depth dB', of(g, 'drop'), 20, 3)

def notes():
    x = silence(9); put(x, saw(220, 1), .5, -20); put(x, saw(247.5, 1.2, vib=(5.5, 40)), 1.6, -20)
    for f in (130.8, 164.8, 196.): put(x, saw(f, 1.5, tilt=-9), 3., -26)
    put(x, saw(55, 1, tilt=-3), 5., -24); put(x, saw(880, 1, tilt=-12), 6.5, -24); S = Scene(hum(x)); N = S.notes; said = [(n['name'], round(n['t'], 2)) for n in N]
    truth('A3 B3 C3+E3+G3 A1 A5 and nothing else', sorted(n for n, _ in said) == sorted(['A3', 'B3', 'C3', 'E3', 'G3', 'A1', 'A5']), said); v = next((n for n in N if n['name'] == 'B3'), None); check('vibrato rate', v and v['vib'] and v['vib'][0], 5.5, .3); check('vibrato depth, cents', v and v['vib'] and v['vib'][1], 40, 6); check('cents off', v and v['cents'], 4, 3); check('length s', of(v, 'dur'), 1.2, .04)

def ticks():
    x = saw(110, 3, tilt=-9) * .1; x[48000] += .05; x[96000:] = np.roll(x[96000:], 100); T = ear.ticks(np.atleast_2d(hum(x))); truth('one bad sample at 1.0 s and a jump at 2.0 s', [round(t, 2) for t, _ in T] == [1., 2.], [(round(t, 3), round(o)) for t, o in T])
    truth('no ticks in noise, a hiss or sharp bursts', not ear.ticks(np.atleast_2d(line())), ear.ticks(np.atleast_2d(line())))

def quiet():
    for nm, x in (('steady noise', noise(6, 100, 15000) * .1), ('a held note', hum(saw(196, 5, tilt=-9, vib=(5.5, 30)) * .1)), ('a low man, pulsing', hum(saw(82, 5, tilt=-4, vib=(5, 30)) * .1)), ('silence', silence(3))): S = Scene(x); E = [e for e in S.events if e['heard'] > 0 and e['kind'] not in ('tone',)]; truth(f'nothing happens in {nm}', len(E) <= 1 and len([g for g in S.gaps if g['drop'] > 6]) == 0, f"{[(round(e['t'], 2), e['kind'], round(e['over'])) for e in E]} {[(round(g['t'], 2), round(g['drop'])) for g in S.gaps][:5]}")

def compare():
    a = np.atleast_2d(line()); D = lambda **k: C.Diff(a, np.atleast_2d(line(**{'seed': 2, **k}))); med = lambda d, kind, f: float(np.median([f(q) - f(p) for p, q in d.pairs([e for e in d.A.events if e['kind'] == kind], [e for e in d.B.events if e['kind'] == kind])[0]]))
    d = D(); check('the same thing sung again: % that differs', d.size, 0, .06); check('... strongest moment %', d.moment.max(), 0, 2.5); d = C.Diff(a, a * .5); check('only softer: % that differs', d.size, 0, .02); check('... dB', d.louder, -6.02, .05)
    d = D(s=-34); check('s 4 dB softer', med(d, 'hiss', lambda e: e['level']), -4, .8); d = D(b=-26); check('burst 6 dB louder', med(d, 'hit', lambda e: e['level']), 6, 1); d = D(rise=.012); check('burst that comes in softly: snap, times', 2 ** med(d, 'hit', lambda e: np.log2(e['snap'])), .7, .15)
    d = D(shut=.06); G = [(p, q) for p, q in d.pairs([g for g in d.A.gaps if g['dur'] < .1], [g for g in d.B.gaps if g['dur'] < .1], .05)[0] if q['dur'] > 1.5 * p['dur']]; check('silences 46 ms longer, found', len(G), 5, 0); check('... by ms', np.median([q['dur'] - p['dur'] for p, q in G]) * 1e3 if G else None, 46, 4)
    d = D(late=.03); check('30 ms late from the fourth on', np.median(d.lag[4000:]), 30, 3); check('... and on time before', np.median(d.lag[:3000]), 0, 2); check('... which is no other difference: %', d.size, 0, .08); d = D(e=3); s = d.spots(); truth('brighter vowel: the biggest place is above 1 kHz, more, in a vowel', bool(s) and s[0]['lo'] > 700 and s[0]['dB'] > 0 and min(abs(s[0]['t'] - .2 - 1.15 * k) for k in range(5)) < .3, s and {k: round(v, 2) for k, v in s[0].items()})

def gate():
    """the verdict of --gate on made-up strengths, and the liked direction stays out of the faults"""
    from earshot import gate as G, faults; g = np.random.default_rng(4); a = g.gamma(2, .3, (40, 8)); wob = lambda s: g.normal(0, s, a.shape); up = lambda k, x: np.eye(8)[k] * x; v = lambda b: G.judge(a, b)[0]
    for what, b, want in (('nothing but dice', a + wob(.02), 'SAME'), ('more click', a + wob(.1) + up(0, .4), 'WORSE'), ('less click', a + wob(.1) - up(0, .4), 'BETTER'), ('less click, because the consonants are gone', a + wob(.1) - up(0, .2) + up(6, .3), 'WORSE'),
                          ('less click for more hiss', a + wob(.05) - up(0, .3) + up(2, .3), 'UNSURE'), ('dice too wild to tell', a + wob(1.5), 'UNSURE')): r = v(b); truth(f'{what}: {want}', r == want, r)
    F = faults.Faults(); p = F(noise(1.5, 200, 8000) * .1, 48000); truth('eight faults, and a ninth answer next to them', len(p) == 8 and F.liked is not None, f'{len(p)}, {F.liked:.1f}')

if __name__ == '__main__':
    for p in sys.argv[1:] or ('events', 'gaps', 'notes', 'ticks', 'quiet', 'compare', 'gate'): print(p); globals()[p]()
    print('ALL GOOD' if not bad else f'{bad} WRONG'); sys.exit(bad > 0)
