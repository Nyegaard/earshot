"""What is different between two sounds of the same thing: first how much and where, then thing by thing, then patterns.

B is shifted, stretched where it has to be, and set equally loud, so that what is left is a real difference. A noise never comes out
the same twice; what two takes of one noise would differ by is worked out and taken off."""
import json as js, os
import numpy as np
from scipy import ndimage
from . import ear, faults, text
from .ear import BANDS, HZ, WIDTH, db
from .events import OCT_OF, ZONES, BANDS_OF, Scene, runs
from .text import colour, hz, ms

REGIONS = (('60-250', 60, 250), ('250-1k', 250, 1000), ('1-2.5k', 1000, 2500), ('2.5-6k', 2500, 6000), ('6-17k', 6000, 17000))


def features(S): Z = np.array([ndimage.uniform_filter1d(z, 7)[::5] for z in S.raw]); return np.clip(Z, np.percentile(Z, 98, axis=1, keepdims=True) - 45, None)


def align(A, B, reach=.4):
    """-> per millisecond of A, how many ms later the same thing is in B"""
    a, b = features(A), features(B); n = a.shape[1]; best = None; k = int(reach * 200); da, db_ = (np.maximum(0, np.diff(f, axis=1)) for f in (a, b)); m = min(da.shape[1], db_.shape[1])
    for o in range(-k, k + 1):
        u, v = da[:, max(0, -o):m - max(0, o)], db_[:, max(0, o):m - max(0, -o)]; c = (u * v).sum() / np.sqrt((u ** 2).sum() * (v ** 2).sum() + 1e-9)
        if best is None or c > best[0] + 1e-9: best = (c, o)
    mid = best[1]; w = 24; off = np.arange(-w, w + 1) + mid; idx = np.clip(np.arange(n)[:, None] + off, 0, b.shape[1] - 1); cost = np.minimum(np.abs(a.T[:, None, :] - b.T[idx]), 25).mean(2) + .02 * np.abs(off - mid); back = np.zeros((n, len(off)), np.int8); d = cost[0].copy()       # the cheapest path that rarely changes its mind
    for t in range(1, n):
        up, dn = np.concatenate([[1e9], d[:-1]]) + 9, np.concatenate([d[1:], [1e9]]) + 9; c = np.stack([up, d, dn]); g = c.argmin(0); back[t] = g - 1; d = c[g, np.arange(len(off))] + cost[t]
    j = int(d.argmin()); path = np.zeros(n)
    for t in range(n - 1, -1, -1): path[t] = off[j]; j = int(np.clip(j + back[t, j], 0, len(off) - 1))
    return np.interp(np.arange(A.n), np.arange(n) * 5, ndimage.median_filter(path, 9, mode='nearest') * 5), best[0], mid * 5


class Diff:
    """xa, xb: sound, (channels, samples)"""
    def __init__(self, xa, xb):
        la, lb = ear.lufs(xa)[0], ear.lufs(xb)[0]; self.louder = lb - la if min(la, lb) > -70 else 0.; self.peaks = ear.true_peak(xa), ear.true_peak(xb); A, B = self.A, self.B = Scene(xa), Scene(xb * 10 ** (-self.louder / 20)); self.lag, self.likeness, self.offset = align(A, B); t = np.arange(0, A.n, 2); at = np.clip(np.round((t + self.lag[t]) / 2).astype(int), 0, B.excited.shape[1] - 1); self.t = t
        inside = (t + self.lag[t] >= 0) & (t + self.lag[t] < B.n)
        # what gets through of each, spread and covered as in the ear
        def through(S): q = np.maximum(S.excited, S.before - 3); return ndimage.uniform_filter1d(10 ** (.1 * q), 5, axis=1)
        E = [db(through(A)), db(through(B)[:, at])]; E = [e[:, :len(t)] for e in E]; self.level = E
        # how much of the difference could be the dice: the unevenness of each band just there, averaged over the time looked at
        def dice(S, idx): p = S.map.power[:, ::2]; m1 = ndimage.uniform_filter1d(p, 25, axis=1); m2 = ndimage.uniform_filter1d(p ** 2, 25, axis=1); cv = np.clip(m2 / np.maximum(m1 ** 2, 1e-24) - 1, 0, 1.5); return (cv / (1 + 2 * WIDTH[:, None] * .010))[:, idx]
        sd = 4.34 * np.sqrt(dice(A, np.arange(len(t))) + dice(B, at)); d = np.where(inside, E[1] - E[0], 0); s3 = ndimage.uniform_filter1d
        self.d = s3(d, 3, axis=0, mode='nearest'); self.sd = s3(sd, 3, axis=0, mode='nearest') / 1.4; N = [ear.loudness_of(e) for e in E]; self.N = N; whole = N[0].sum(0); self.dN = np.where(inside, N[1] - N[0], 0)
        self.sure = np.abs(self.d) / np.maximum(1.2, 3 * self.sd); self.floor = np.percentile(np.maximum(*[n.sum(0) for n in N]), 90) * .004
        real = np.where(self.sure > 1, np.abs(self.dN) * (1 - 1 / np.maximum(self.sure, 1) ** 2), 0); self.real = real; self.size = 100 * real.sum() / max(1e-9, .5 * (N[0].sum() + N[1].sum())); self.per_time = real.sum(0) / max(1e-9, np.percentile(np.maximum(N[0].sum(0), N[1].sum(0)), 75)) * 100; self.moment = ndimage.uniform_filter1d(self.per_time, 20)      # 40 ms

    # ------------------------------------------------------------------ places on the map
    def spots(self):
        """the patches of the map where the two part, biggest first"""
        out = []
        for sign in (1, -1):
            strong = (self.sure > 1.4) & (self.d * sign > 0) & (np.maximum(*self.N) > self.floor); strong = ndimage.binary_opening(strong, np.ones((2, 3))); L, n = ndimage.label(ndimage.binary_closing(np.pad(strong, 6), np.ones((3, 11)))[6:-6, 6:-6], np.ones((3, 3)))
            for k, (sb, st) in enumerate(ndimage.find_objects(L), 1):
                m = (L[sb, st] == k) & strong[sb, st]; w = self.real[sb, st] * m
                if w.sum() <= 0: continue
                tw, bw = w.sum(0), w.sum(1); c = np.cumsum(tw) / tw.sum(); a, b = np.searchsorted(c, [.05, .95]); q = np.cumsum(bw) / bw.sum(); lo, hi = np.searchsorted(q, [.08, .92])
                out.append(dict(t=float(self.t[st.start + a]) / 1000, end=float(self.t[min(len(self.t) - 1, st.start + b)] + 2) / 1000, lo=float(ear.EDGE[sb.start + lo]), hi=float(ear.EDGE[sb.start + min(hi, sb.stop - sb.start - 1) + 1]), dB=float((self.d[sb, st] * w).sum() / w.sum()), size=float(w.sum() * 2)))
        return sorted(out, key=lambda s: -s['size'])

    def place(self, t, end):
        """what goes on there, by A's transcript"""
        m = .5 * (t + end); best = None
        if end - t > .45: return 'over a longer stretch'
        for e in self.A.events:
            if e['heard'] < 0 or e['kind'] == 'tone': continue
            o = min(end, e['end'] + .004) - max(t, e['t'] - .006)
            if o > .3 * (end - t): k = 'in ' + e['kind']; q = 1 + o / max(end - t, e['dur'])
            elif 0 <= m - e['end'] < .06: k = 'just after ' + e['kind']; q = .6
            elif 0 <= e['t'] - m < .05: k = 'just before ' + e['kind']; q = .5
            else: continue
            if best is None or q > best[0]: best = (q, k)
        if best: return best[1]
        n = [n for n in self.A.notes if n['t'] - .02 <= m <= n['t'] + n['dur']]
        if n: q = min(n, key=lambda n: abs(m - n['t'])); return 'at the start of a note' if m - q['t'] < .06 else 'in a note'
        return 'between things'

    def really(self, e, mine):
        """an event found in only one of the two (mine = 0: A, 1: B): do the sounds differ there, or did only the finding of it?"""
        t = e['t'] - (0 if mine == 0 else float(np.interp(e['t'] * 1000, np.arange(len(self.lag)) + self.lag, self.lag)) / 1000); a = max(0, int(t * 500) - 1); b = max(a + 2, int((t + min(e['dur'], .15)) * 500) + 1)
        if 'lo' in e: bands = (HZ > e['lo'] * .85) & (HZ < e['hi'] * 1.15); d = self.d[bands, a:b]; s = self.sure[bands, a:b]; more = d if mine else -d; return bool(d.size) and float(((more > 2.5) & (s > .8)).mean()) > .35 and float(np.median(more)) > 2
        z = np.concatenate([BANDS_OF[[n for n, *_ in ZONES].index(k)] for k in e['zones']]); d = self.d[z, a:b]; more = -d if mine else d; return bool(d.size) and float(((more > 4) & (self.sure[z, a:b] > .8)).mean()) > .3

    def sudden(self):
        """moments where sound arrives far more suddenly in one than in the other, by more than what a small shift in time explains"""
        fa = self.A.flux[:len(self.t)]; at = np.clip(np.round((self.t[:len(fa)] + self.lag[self.t[:len(fa)]]) / 2).astype(int), 0, len(self.B.flux) - 1); fb = self.B.flux[at]; wide = lambda f: ndimage.maximum_filter1d(f, 41); out = []
        for mine, f, g in ((0, fa, wide(fb)), (1, fb, wide(fa))):
            over = f - g; over[(f < 1.6 * g) | (f < 1.5)] = 0
            for a, b in runs(over > 1, 20): i = a + int(over[a:b].argmax()); out.append((float(over[i]), self.t[i] / 1000, float(f[i]), float(g[i]), mine))
        return sorted(out, reverse=True)

    # ------------------------------------------------------------------ thing by thing
    def pairs(self, a, b, near=.06):
        """events of A and B that are the same thing -> [(a, b)], only A, only B"""
        left = list(b); out, alone = [], []
        for e in sorted(a, key=lambda e: -e['over'] if 'over' in e else 0):
            lag = self.lag[min(self.A.n - 1, int(e['t'] * 1000))] / 1000; best = None
            for f in left:
                dt = abs(f['t'] - e['t'] - lag)
                if dt > near or ('mid' in e and abs(np.log2(f['mid'] / e['mid'])) > 1.6 and dt > .012): continue
                s = dt / near + ('mid' in e and .5 * abs(np.log2(f['mid'] / e['mid'])) + (.4 if e['kind'] != f['kind'] else 0))
                if best is None or s < best[0]: best = (s, f)
            if best: out.append((e, best[1])); left.remove(best[1])
            else: alone.append(e)
        return sorted(out, key=lambda p: p[0]['t']), alone, left


def shift(values):
    """median of the changes, and whether nearly all go the same way"""
    v = np.array(values, float); m = float(np.median(v)); return m, (float((np.sign(v) == np.sign(m)).mean()) if m else 0.), len(v)


MEASURES = (('level', 'level', 'dB', 1.5, lambda e: e['level']), ('up', 'time to rise', 'ms', 2, lambda e: e['rise'] * 1000), ('dur', 'length', 'ms', 4, lambda e: e['dur'] * 1000), ('mid', 'middle', '%', 8, lambda e: np.log2(e['mid']) * 69.3),
            ('low', 'share below 960 Hz', 'dB', 2, lambda e: float(db(sum(10 ** (.1 * c) for c in e['colour'][:4])))), ('t20', 'after 20 ms', 'dB', 2, lambda e: max(-40, e['tail'][1])), ('t40', 'after 40 ms', 'dB', 2, lambda e: max(-40, e['tail'][2])), ('t80', 'after 80 ms', 'dB', 2, lambda e: max(-40, e['tail'][3])), ('snap', 'snap', '%', 12, lambda e: np.log2(max(.05, e['snap'])) * 69.3))


def main(parts, o):
    (pa, a0, a1), (pb, b0, b1) = parts; (xa, ia), (xb, ib) = ear.load(pa, a0, a1), ear.load(pb, b0, b1)
    if o.at: from . import closeup; closeup.main([(pa, xa, ia), (pb, xb, ib)], o); return
    D = Diff(xa, xb); A, B = D.A, D.B; out = report(D, ia, ib, os.path.basename(pa), os.path.basename(pb), o); print('\n'.join(out))
    if o.png:
        from . import closeup; closeup.main([(pa, xa, ia), (pb, xb, ib)], o)
    if o.json: js.dump(dict(size=D.size, louder=D.louder, spots=D.spots(), a=dict(events=A.events, gaps=A.gaps, notes=A.notes), b=dict(events=B.events, gaps=B.gaps, notes=B.notes)), open(o.json, 'w'), default=float, indent=1)


def report(D, ia, ib, na, nb, o=None):
    A, B = D.A, D.B; s0 = ia['start']; most = 40 if o is not None and o.all else 14; out = [f'A {na}  {A.n / 1000:.2f} s' + (f' from {s0:.2f}' if s0 else ''), f"B {nb}  {B.n / 1000:.2f} s" + (f" from {ib['start']:.2f}" if ib['start'] else ''), 'Everything is told as B against A (+ = more in B), times are those of A.', '']
    i = int(D.moment.argmax()); most_ = float(D.moment[i]); touched = 100 * float((D.moment > 5).mean())
    lag = D.lag; swing = np.percentile(lag, [2, 98]); out.append(f'SIZE {D.size:.2f}% of all loudness differs for certain; at the strongest moment {most_:.0f}% (at {D.t[i] / 1000 + s0:.2f}); more than 5% differs for {touched:.0f}% of the time')
    steps = [(t0, v) for t0, v in ((k / 1000, float(np.median(lag[k:k + 250]))) for k in range(0, A.n, 250))]; steps = [q for k, q in enumerate(steps) if k == 0 or abs(q[1] - steps[k - 1][1]) >= 8]
    if len(steps) > 1: out.append('TIMING B later (+) or earlier (-), ms: ' + ' '.join(f'{t0 + s0:.1f}s {v:+.0f}' for t0, v in steps[:14]) + (' ..' if len(steps) > 14 else ''))
    out.append(f'B {D.louder:+.1f} dB (evened out below), peak {D.peaks[1] - D.peaks[0]:+.1f} dB' + (f', {np.median(lag):+.0f} ms' if abs(np.median(lag)) >= 4 else '') + (f'; timing {swing[0]:+.0f}..{swing[1]:+.0f} ms' if swing[1] - swing[0] >= 10 else '') + ('' if D.likeness > .5 else f'. These may not be the same performance (likeness {D.likeness:.2f}): trust the summaries, not the places'))
    ca, cb = A.shape(0, A.n / 1000), B.shape(0, B.n / 1000); la, lb = [np.array(c[0]) + c[1] for c in (ca, cb)]; out.append('colour B-A ' + ' '.join(f'{v:+.1f}' for v in lb - la)); za, zb = [[text.zone_air(S, z) for z in range(len(ZONES))] for S in (A, B)]; air = [f'{n} {q - p:+.2f}' for (n, *_), p, q in zip(ZONES, za, zb) if p is not None and q is not None and abs(q - p) > .08]
    if air: out.append('more like noise (+) or like tones (-): ' + '  '.join(air))
    # ---- patterns
    S = D.spots(); total = sum(s['size'] for s in S) or 1; groups = {}
    for s in S:
        s['where'] = D.place(s['t'], s['end']); s['region'] = next((n for n, a, b in REGIONS if a <= np.sqrt(s['lo'] * s['hi']) < b), REGIONS[0][0]); groups.setdefault((s['where'], s['region'], s['dB'] > 0), []).append(s)
    weight = lambda g: sum(s['size'] for s in g); rows = []
    for (where, region, up), g in groups.items():
        other = groups.get((where, region, not up), [])
        if other and min(weight(g), weight(other)) > .4 * max(weight(g), weight(other)) and len(g) + len(other) > 5:
            if up: rows.append((where, region, 'both', g + other))
        else: rows.append((where, region, 'up' if up else 'down', g))
    J = D.sudden()
    if J: out += ['', 'SUDDEN (loudness that arrives at once in only one of them, sones: A / B)'] + [f"  {t + s0:7.3f}  {(f if not mine else g):.1f} / {(g if not mine else f):.1f}" for _, t, f, g, mine in J[:8 if most < 20 else 40]] + ([f'  .. and {len(J) - 8} more; in all {sum(j[4] == 0 for j in J)} more sudden in A, {sum(j[4] == 1 for j in J)} in B'] if len(J) > 8 and most < 20 else [])
    if o is not None and o.faults:
        W = faults.differ(A.x.mean(0), B.x.mean(0), ear.SR, D.lag, s0)
        out += ['', 'FAULTS (for singing. A / B: mean strength, and at each place 0..100. Lists small things nobody hears too, `swallowed` most of all)'] + (W or ['  no more in one than in the other'])
    out += ['', 'WHERE (share of all that differs)']
    if not S: out.append('  nowhere')
    for k, (where, region, way, g) in enumerate(sorted(rows, key=lambda r: -weight(r[3]) * (.35 if r[2] == 'both' else 1))[:most]):
        part = 100 * weight(g) / total
        if part < 2 and k > 5: break
        g.sort(key=lambda s: -s['size']); w = [s['size'] for s in g]; amount = f"{np.average([abs(s['dB']) for s in g], weights=w):.1f}dB up and down" if way == 'both' else f"{np.average([s['dB'] for s in g], weights=w):+5.1f}dB"
        out.append(f"  {part:3.0f}%  {amount}  {region:>6s} Hz  {where}, x{len(g)}, {ms(np.average([s['end'] - s['t'] for s in g], weights=w))} each: " + ' '.join(f"{s['t'] + s0:.2f}" for s in g[:6]) + (' ..' if len(g) > 6 else ''))
    # ---- things
    heard = lambda S: [e for e in S.events if e['heard'] >= 0 and e['kind'] != 'tone']; P, gone, new = D.pairs(heard(A), heard(B)); rows = []
    for kind in ('hit', 'hiss', 'breath', 'rumble'):
        q = [(a, b) for a, b in P if a['kind'] == kind]
        if not q: continue
        def told(q):
            said = []
            for key, name, unit, least, f in MEASURES:
                m, same, n = shift([f(b) - f(a) for a, b in q])
                if abs(m) >= least and (same >= .7 or n < 4): base = float(np.median([f(a) for a, _ in q])); said.append(f'{name} {m:+.0f}{unit}' + (f' ({base:.0f} -> {base + m:.0f})' if unit == 'ms' else '') + (f' in {round(same * n)} of {n}' if n >= 4 and same < .9 else ''))
            return ', '.join(said)
        def much(a, b): return abs(b['level'] - a['level']) / 4 + abs(np.log2(max(.05, b['snap']) / max(.05, a['snap']))) / .6 + abs(np.log2(b['dur'] / a['dur'])) / .8
        rows.append(f"  {kind} x{len(q)}: " + (told(q) or 'no change that they all share')); changed = [p for p in q if much(*p) > 1]
        if 1 < len(changed) < .8 * len(q): rows.append(f'      {len(changed)} of them changed more: ' + (told(changed) or 'each its own way'))
        for a, b in sorted(changed, key=lambda p: -much(*p))[:6 if most < 20 else 30]: rows.append(f"      {a['t'] + s0:.3f} {b['level'] - a['level']:+.0f}dB, {a['dur'] * 1000:.0f} -> {b['dur'] * 1000:.0f} ms, up {a['rise'] * 1000:.0f} -> {b['rise'] * 1000:.0f}, snap {a['snap']:.1f} -> {b['snap']:.1f}, @{hz(a['mid'])} -> {hz(b['mid'])}")
    for name, L in (('only in A', gone), ('only in B', new)):
        L = sorted((e for e in L if e['heard'] > 4 and D.really(e, int(name == 'only in B'))), key=lambda e: -e['snap'] * min(1, e['over'] / 12))[:8 if most < 20 else 40]
        if L: rows.append(f'  {name}: ' + '; '.join(f"{e['t'] + s0:.2f} {e['kind']} {ms(e['dur'])} @{hz(e['mid'])} {e['level']:.0f}dB" for e in L))
    # ---- gaps, above all the short ones between two sounds
    tight = lambda S: [g for g in S.gaps if g['dur'] < .16 and (g['drop'] > 6 or max(d for _, d in g['zones'].values()) > 12)]; G, ga, gb = D.pairs(tight(A), tight(B), .05); big = [(a, b) for a, b in G if abs(a['dur'] - b['dur']) > max(.008, .25 * a['dur']) or abs(a['drop'] - b['drop']) > 5]
    if G:
        rows.append(f'  gaps x{len(G)}, changed in {len(big)}')
        for word, q in (('longer', [p for p in big if p[1]['dur'] > p[0]['dur'] * 1.25 and p[1]['dur'] - p[0]['dur'] > .008]), ('shorter', [p for p in big if p[1]['dur'] < p[0]['dur'] * .8 and p[0]['dur'] - p[1]['dur'] > .008])):
            for size, r in (('short', [p for p in q if min(p[0]['dur'], p[1]['dur']) < .05]), ('long', [p for p in q if min(p[0]['dur'], p[1]['dur']) >= .05])):
                if r: rows.append(f"      {word} x{len(r)}, {np.median([a['dur'] for a, _ in r]) * 1000:.0f} -> {np.median([b['dur'] for _, b in r]) * 1000:.0f} ms: " + '; '.join(f"{a['t'] + s0:.2f} {a['dur'] * 1000:.0f}->{b['dur'] * 1000:.0f} ({'+'.join(a['zones'])})" for a, b in r[:7]))
        for word, r in (('deeper', [p for p in big if p[1]['drop'] - p[0]['drop'] > 5]), ('shallower', [p for p in big if p[0]['drop'] - p[1]['drop'] > 5])):
            if r: rows.append(f"      {word} x{len(r)}, " + '; '.join(f"{a['t'] + s0:.2f} -{a['drop']:.0f}->-{b['drop']:.0f}dB" for a, b in r[:7]))
    for name, L in (('gaps only in A', ga), ('gaps only in B', gb)):
        L = sorted((g for g in L if D.really(g, int(name == 'gaps only in B'))), key=lambda g: -g['drop'] - .5 * max(d for _, d in g['zones'].values()))[:6]
        if L: rows.append(f'  {name}: ' + '; '.join(f"{g['t'] + s0:.2f} {ms(g['dur'])} -{g['drop']:.0f}dB (" + ' '.join(f'{z} -{d}' for z, (_, d) in g['zones'].items()) + ')' for g in L))
    # ---- notes
    N, na_, nb_ = note_pairs(D)
    if N:
        said = []
        for name, unit, least, f in (('start', 'ms', 8, lambda a, b: (b['t'] - a['t']) * 1000 - D.lag[min(A.n - 1, int(a['t'] * 1000))]), ('pitch', ' cents', 4, lambda a, b: 1200 * np.log2(b['hz'] / a['hz'])), ('level', 'dB', 1, lambda a, b: b['level'] - a['level']), ('vibrato depth', ' cents', 4, lambda a, b: b['vib'][1] - a['vib'][1] if a['vib'] and b['vib'] else 0)):
            m, same, n = shift([f(a, b) for a, b in N])
            if abs(m) >= least and same >= .7: said.append(f'{name} {m:+.0f}{unit}')
        cols = np.array([np.array(B.shape(*[float(np.interp(q * 1000, np.arange(A.n), np.arange(A.n) + D.lag)) / 1000 for q in (a['t'] + .03, a['t'] + a['dur'])])[0]) - np.array(A.shape(a['t'] + .03, a['t'] + a['dur'])[0]) for a, b in N if a['dur'] > .12]); steady = np.median(cols, 0) if len(cols) else np.zeros(8); rows.append(f'  notes x{len(N)}: ' + (', '.join(said) if said else 'pitch, start and level the same') + '; colour ' + ' '.join(f'{v:+.1f}' for v in steady))
        far = sorted(((np.abs(np.clip(c, -12, 12) * (np.maximum(A.shape(a['t'], a['t'] + a['dur'])[0], -30) > -29)).max(), a, c) for (a, b), c in zip([p for p in N if p[0]['dur'] > .12], cols)), key=lambda v: -v[0])[:4]
        rows += [f"      {a['t'] + s0:.2f} {a['name']} {ms(a['dur'])}: colour " + ' '.join(f'{v:+.0f}' for v in c) for r, a, c in far if r > 3.5]
        for name, L in (('notes only in A', na_), ('notes only in B', nb_)):
            L = [n for n in L if n['dur'] > .15 and n['level'] > max(q['level'] for q in A.notes) - 25]
            if L: rows.append(f'  {name}: ' + ' '.join(f"{n['name']}@{n['t'] + s0:.2f}" for n in L[:10]))
    out += ['', 'WHAT'] + (rows or ['  no separate events to compare'])
    # ---- the single biggest places
    if S: out += ['', 'BIGGEST PLACES'] + [f"  {s['t'] + s0:7.3f}..{s['end'] + s0:.3f}  {hz(s['lo'])}..{hz(s['hi'])}  {s['dB']:+.1f}dB  {100 * s['size'] / total:.0f}%  {s['where']}" for s in S[:10 if most < 20 else 40]]
    ta, tb = ear.ticks(A.x), ear.ticks(B.x)
    if ta or tb: out += ['', f'TICKS in the waveform: A {len(ta)}, B {len(tb)}' + (': ' + ' '.join(f'{t + s0:.3f}' for t, _ in ta[:8]) + ' in A; ' + ' '.join(f'{t + ib["start"]:.3f}' for t, _ in tb[:8]) + ' in B')]
    return out


def note_pairs(D):
    left = list(D.B.notes); out, alone = [], []
    for a in D.A.notes:
        lag = D.lag[min(D.A.n - 1, int(a['t'] * 1000))] / 1000; c = [b for b in left if abs(b['t'] - a['t'] - lag) < .12 and abs(1200 * np.log2(b['hz'] / a['hz'])) < 80]
        if c: b = min(c, key=lambda b: abs(b['t'] - a['t'] - lag)); left.remove(b); out.append((a, b))
        else: alone.append(a)
    return out, alone, left
