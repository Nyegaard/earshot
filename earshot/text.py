"""The transcript: what was found, in lines short enough to read many of."""
import numpy as np
from . import ear
from .ear import db
from .events import OCT, OCT_OF, ZONES, BANDS_OF

KEY = """\
time    seconds from the start of the file          note   name, cents off, length, level, vibrato (rate/depth in cents), colour
hit     shorter than 45 ms                          hiss   noise, longer        tone   clear pitch, not caught as a note
breath  noise, mostly below 900 Hz                  rumble noise, mostly below 250 Hz
gap     sound lets go and comes back                dip    only some of it does (zone length/depth)
@       middle of the sound in Hz (10%..90% of its power)     dB  level of the new sound alone, 0 = full-scale sine
up      ms from 12 dB under the top to 2 dB under it          out ms to 20 dB under the top, or into what is around it
+n      dB it stands above what was there           snap   sones that arrive within 6 ms: how sudden it is to the ear
tail    dB against the top, 10 20 40 80 ms after it colour eight octaves from 60 Hz (60 120 240 480 960 1.9k 3.8k 7.7k-17k), dB against the whole
air     0 = clear tones, 1 = pure noise             (faint) barely above what covers it      (covered) probably not heard
zones   """ + '  '.join(f'{n} {a}-{b}' for n, a, b, _ in ZONES)


def hz(f): return f'{f / 1000:.1f}k' if f >= 1000 else f'{f:.0f}'
def ms(s): return f'{s * 1000:.0f}ms'
def colour(c): return ' '.join('.' if v < -45 else f'{v:.0f}' for v in c)


def event_line(e, detail=False):
    mark = ' (covered)' if e['heard'] < 0 else ' (faint)' if e['heard'] < 5 else ''
    s = f"{e['kind']:6s} {ms(e['dur']):>6s}  @{hz(e['mid'])} ({hz(e['lo'])}..{hz(e['hi'])})  {e['level']:.0f}dB  up {e['rise'] * 1000:.0f} out {e['fall'] * 1000:.0f}  +{e['over']:.0f}  snap {e['snap']:.1f}"
    if .3 <= e['noise'] < .7: s += f"  air {e['noise']:.1f}"
    if e['kind'] != 'tone' and e['dur'] < .2: s += f"  tail {' '.join(f'{v:.0f}' for v in e['tail'])}"
    if detail: s += f"  colour {colour(e['colour'])}"
    return s + mark


def gap_line(g):
    return f"{g['kind']:6s} {ms(g['dur']):>6s}  -{g['drop']:.0f}dB in all;  " + '  '.join(f'{z} {d}/-{q}' for z, (d, q) in g['zones'].items())


def note_line(S, n, attack=None):
    c, level = S.shape(n['t'] + min(.05, n['dur'] * .2), n['t'] + n['dur']); s = f"note   {ms(n['dur']):>6s}  {n['name']}{n['cents']:+d}c  {n['level']:.0f}dB"
    if n['vib']: s += f"  vib {n['vib'][0]:.1f}/{n['vib'][1]:.0f}"
    if abs(n['drift']) > 25: s += f"  slides {n['drift']:+.0f}c"
    if attack: s += f"  up {attack['rise'] * 1000:.0f}  snap {attack['snap']:.1f}"
    return s, colour(c)


def lines(S, detail=False, everything=False, offset=0.):
    """[(time, text)] of the whole scene, with the start of a note and the note told as one"""
    out = []; used = set(); chords = []; whole = db(S.map.power.sum(0))
    for n in S.notes:
        if not everything and n['level'] < np.median(whole[int(n['t'] * 1000):int((n['t'] + n['dur']) * 1000) + 1]) - 24: continue                  # a tone found inside a cymbal
        if chords and abs(n['t'] - chords[-1][0]['t']) < .06 and abs(n['dur'] - chords[-1][0]['dur']) < .35 * n['dur'] + .1: chords[-1].append(n)
        else: chords.append([n])
    for c in chords:
        a = next((k for k, e in enumerate(S.events) if k not in used and e['kind'] == 'tone' and abs(e['t'] - c[0]['t']) < .07), None)
        if a is not None: used.add(a)
        s, col = note_line(S, c[0], S.events[a] if a is not None else None)
        if len(c) > 1: s = f"chord  {ms(max(n['dur'] for n in c)):>6s}  " + ' '.join(f"{n['name']}{n['cents']:+d}" for n in sorted(c, key=lambda n: n['hz'])) + f"  {max(n['level'] for n in c):.0f}dB" + (f"  up {S.events[a]['rise'] * 1000:.0f}  snap {S.events[a]['snap']:.1f}" if a is not None else '')
        out.append((c[0]['t'], s + f'  colour {col}'))
    for k, e in enumerate(S.events):
        if k in used: continue
        if not everything:
            if e['heard'] < 0 or (e['heard'] < 5 and e['over'] < 9) or (e['over'] < 9 and e['noise'] < .3 and e['snap'] < .8): continue        # partials that beat against each other are no hits
            if e['kind'] == 'tone' and any(n['t'] - .08 < e['t'] < n['t'] + n['dur'] for n in S.notes): continue
        out.append((e['t'], event_line(e, detail)))
    for g in S.gaps:
        next_ = any(-.015 < e['t'] - g['end'] < .03 for e in S.events) and any(-.03 < g['t'] - e['end'] < .03 for e in S.events)        # between two things: how long it was shut
        if everything or (g['drop'] > 9 and g['dur'] < .2) or (g['dur'] < .07 and next_ and max((d for z, (_, d) in g['zones'].items() if z in ('high', 'top')), default=0) > 11): out.append((g['t'], gap_line(g)))
    for t, over in ear.ticks(S.x): out.append((t, f'TICK   a break in the waveform itself, {over:.0f}x the usual step nearby' + (', where a hit begins' if any(abs(e['t'] - t) < .006 and e['over'] > 9 for e in S.events) else '')))
    return [(t + offset, s) for t, s in sorted(out, key=lambda v: v[0])]


def head(S, name, about):
    x = S.x; whole, most = ear.lufs(x); L = db(S.map.power.sum(0)); c, _ = S.shape(0, S.n / 1000); quiet = float(np.percentile(L, 2)); out = [f"{name}: {about['seconds']:.2f} s, {about['rate']} Hz, {about['channels']} ch, {about['kind']}" + (f"  (heard {about['start']:.2f} to {about['start'] + x.shape[1] / ear.SR:.2f})" if x.shape[1] / ear.SR < about['seconds'] - .05 else '')]
    s = f'loudness {whole:.1f} LUFS, loudest moment {most:.1f}, true peak {ear.true_peak(x):.1f} dB, quietest 2% {quiet:.0f} dB'
    if x.shape[0] == 2:
        m, d = np.square(x.sum(0) / 2).mean(), np.square((x[0] - x[1]) / 2).mean(); s += ', really mono' if d < 1e-9 * (m + 1e-12) else f', sides {db(np.array([d / max(m, 1e-14)]))[0]:+.0f} dB against middle'
    clip = int(sum((np.abs(ch) > .9995).sum() for ch in x)); dc = float(np.abs(x.mean(1)).max())
    if clip > 3: s += f', {clip} samples at full scale'
    if dc > .002: s += f', DC {dc:.3f}'
    out.append(s); air = [zone_air(S, z) for z in range(len(ZONES))]
    out.append(f'colour {colour(c)}   air ' + ' '.join(f'{n} {a:.1f}' for (n, *_), a in zip(ZONES, air) if a is not None)); kinds = {}
    for e in S.events: kinds.setdefault(e['kind'], []).append(e)
    if S.notes: ns = S.notes; v = [n for n in ns if n['vib']]; out.append(f"notes: {len(ns)}, {min(ns, key=lambda n: n['hz'])['name']} to {max(ns, key=lambda n: n['hz'])['name']}, median {ms(np.median([n['dur'] for n in ns]))}, {np.median([abs(n['cents']) for n in ns]):.0f} cents off, vibrato in {len(v)}" + (f" ({np.median([n['vib'][0] for n in v]):.1f}/{np.median([n['vib'][1] for n in v]):.0f})" if v else ''))
    for k in ('hit', 'hiss', 'breath', 'rumble'):
        q = [e for e in kinds.get(k, []) if e['heard'] >= 0]
        if q: m = lambda f: float(np.median([e[f] for e in q])); out.append(f"{k}: {len(q)}, median {ms(m('dur'))} @{hz(m('mid'))} {m('level'):.0f}dB, up {m('rise') * 1000:.0f}, snap {m('snap'):.1f} (most {max(e['snap'] for e in q):.1f} at {max(q, key=lambda e: e['snap'])['t'] + about['start']:.2f})")
    return out


def zone_air(S, z):
    """how much like noise a zone is while something goes on in it"""
    _, a, b, _ = ZONES[z]; Z = S.zone[z]; on = np.flatnonzero(Z > max(-85, np.percentile(Z, 95) - 25))
    if len(on) < 60: return None
    pick = on[np.linspace(20, len(on) - 21, 24).astype(int)]; return float(np.median([S._noise(max(0, i - 40), i + 40, a, b) for i in pick]))
