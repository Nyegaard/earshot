"""What happens: hits, hisses, short tones, gaps and dips, each with its time, length, place in the spectrum and shape.

The spectrum is watched in five zones. In each, the level is split into short things, middling things, long things and what goes
on underneath (an opening removes whatever is shorter than a given time and leaves the edges of the rest alone). Things that
start together in several zones are one thing."""
import math
import numpy as np
from scipy import ndimage, signal
from . import ear
from .ear import db, HZ, BANDS, QUIET, SR

ZONES = (('low', 40, 250, .012), ('body', 250, 1000, .007), ('mid', 1000, 2500, .004), ('high', 2500, 6000, .003), ('top', 6000, 17000, .002))
BANDS_OF = [np.flatnonzero((HZ >= a) & (HZ < b)) for _, a, b, _ in ZONES]
SCALES = ((50, 5.5), (320, 6.), (2500, 7.))                 # ms, and how far something must stand out, dB
OCT = (60, 120, 240, 480, 960, 1920, 3840, 7680, 17000)     # eight octaves for the colour of a sound
OCT_OF = [np.flatnonzero((HZ >= a) & (HZ < b)) for a, b in zip(OCT, OCT[1:])]
SOFT = -95.


def opening(v, n): return ndimage.maximum_filter1d(ndimage.minimum_filter1d(v, n, mode='constant', cval=SOFT), n, mode='constant', cval=SOFT)
def closing(v, n): return ndimage.minimum_filter1d(ndimage.maximum_filter1d(v, n, mode='nearest'), n, mode='nearest')


def runs(mask, join=0):
    """[(from, to)] where the mask holds, bridging holes of up to `join`"""
    d = np.diff(np.concatenate([[0], mask.astype(np.int8), [0]])); out = []
    for a, b in zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)):
        if out and a - out[-1][1] <= join: out[-1][1] = b
        else: out.append([a, b])
    return out


class Scene:
    """Everything measured of one sound: the map, the pitches, zone levels, events"""
    def __init__(self, x, pitches=None):
        from . import notes as N
        self.x = np.atleast_2d(x); self.map = m = ear.Map(self.x); self.n = m.frames; self.mono = np.pad(self.x.mean(0), 2048); self.pitch = P = pitches or N.Pitches(self.x); self.notes = N.notes(P)
        self.excited, self.before = m.heard(); self.loud = N2 = ear.loudness_of(np.maximum(self.excited, self.before - 3)); step = np.maximum(0, N2 - np.pad(N2, ((0, 0), (3, 0)), mode='edge')[:, :-3]); step[self.excited < self.before] = 0; self.flux = step.sum(0)      # how suddenly loudness arrives, sones within 6 ms
        per = P.period(self.n) * 1000                      # ms per cycle where there is a voice or a string
        self.raw = [db(m.band_sum(b, s)) for b, (_, _, _, s) in zip(BANDS_OF, ZONES)]; self.zone = []
        for z in self.raw:                                                                        # a low voice pulses: the valleys between its beats are no gaps
            y = z
            for lo, hi in ((0, 5), (5, 8), (8, 12), (12, 18), (18, 26)):
                here = (per > lo) & (per <= hi)
                if here.any(): y = np.where(ndimage.binary_erosion(here, iterations=20), closing(z, int(hi * 1.15) + 1), y)
            self.zone.append(np.maximum(y, SOFT))
        self.events = self._events(); self.gaps = self._gaps()

    # ------------------------------------------------------------------ hits, hisses and tones
    def _events(self):
        parts = []
        for z, Z in enumerate(self.zone):
            rest = Z; loud = np.percentile(Z, 99)
            for size, out in SCALES:
                under = opening(rest, size); over = rest - under
                for a, b in runs((over > out) & (rest > max(-88, loud - 58)), 3):
                    if b - a < 3 or (size > 50 and b - a < 35): continue
                    parts += self._measure(z, Z if size == 50 else rest, under, a, b, size)
                rest = under
        parts.sort(key=lambda p: p['t']); groups = []
        for p in parts:
            slack = .009 + (.012 if p['z'] == 0 else .004 if p['z'] == 1 else 0) + min(.02, .25 * p['rise'])
            g = next((g for g in reversed(groups[-12:]) if p['t'] - g[0]['t'] < slack and all(q['z'] != p['z'] for q in g) and (g[0]['size'] == p['size'] or max(p['dur'], g[0]['dur']) < max(.04, 4 * min(p['dur'], g[0]['dur'])))), None)
            if g is None: groups.append([p])
            else: g.append(p)
        kept = []; faintest = np.percentile(db(self.map.power.sum(0)), 95) - 58
        for e in sorted((e for e in (self._describe(g) for g in groups) if e), key=lambda e: -e['over']):       # one thing seen on two time scales is told once
            twin = any(abs(k['t'] - e['t']) < .02 and .5 < k['dur'] / e['dur'] < 2 and abs(math.log2(k['mid'] / e['mid'])) < 1 for k in kept) or any(set(k['zones']) & set(e['zones']) and min(k['end'], e['end']) - max(k['t'], e['t']) > .7 * min(k['dur'], e['dur']) and min(k['dur'], e['dur']) > .3 * max(k['dur'], e['dur']) for k in kept)
            if not twin and e['level'] > faintest: kept.append(e)
        return sorted(kept, key=lambda e: e['t'])

    def _measure(self, z, Z, under, a, b, size):
        """one stretch where a zone stands out, cut where it dips and comes back"""
        a0, b0 = max(0, a - 12), min(self.n, b + 12); y = Z[a0:b0]; pk, _ = signal.find_peaks(np.concatenate([[SOFT], y, [SOFT]]), prominence=4.5 if size == 50 else 6); pk = pk - 1
        pk = [p for p in pk if a - 3 <= p + a0 < b + 3] or [int(np.argmax(y))]; cuts = [0] + [p + int(np.argmin(y[p:q])) for p, q in zip(pk, pk[1:])] + [len(y)]; out = []
        for p, l, r in zip(pk, cuts, cuts[1:]):
            top = float(y[p]); base = float(under[a0 + p]); over = top - base
            if over < 5: continue
            edge = max(top - 10, top - .6 * over); i = p
            while i > l and y[i - 1] > edge: i -= 1
            j = p
            while j < r - 1 and y[j + 1] > edge: j += 1
            foot = max(top - 12, base + 1.5); k = p
            while k > l and y[k] > foot: k -= 1
            crest = p
            while crest > k and y[crest - 1] > top - 2: crest -= 1
            tail = p
            while tail < r - 1 and y[tail] > max(top - 20, base + 1.5): tail += 1
            out.append(dict(z=z, size=size, t=(a0 + i) / 1000, end=(a0 + j + 1) / 1000, dur=(j - i + 1) / 1000, peak=(a0 + p) / 1000, level=top, over=over, rise=max(1, crest - k) / 1000, fall=max(1, tail - p) / 1000))
        return out

    def _describe(self, g):
        weigh = lambda p: p['level'] - .5 * max(0, 12 - p['over'])
        lead = max(g, key=weigh); e = dict(t=lead['t'], dur=lead['dur'], end=lead['end'], peak=lead['peak'], rise=lead['rise'], fall=lead['fall'], over=lead['over'], size=lead['size'], zones={ZONES[p['z']][0]: p for p in g})
        a, b = int(e['t'] * 1000), max(int(e['t'] * 1000) + 2, int(e['end'] * 1000)); m = self.map; i = int(e['peak'] * 1000)
        zone = np.concatenate([BANDS_OF[p['z']] for p in g]); w = slice(max(a, i - 40), min(b, i + 40)); now = m.power[:, w].mean(1)
        # what was there just before and just after, so that only the new sound is described
        pre = m.power[:, max(0, a - 25):max(1, a - 6)].mean(1) if a > 8 else np.zeros(BANDS); post = m.power[:, min(self.n - 1, b + 8):b + 30].mean(1) if b + 9 < self.n else np.zeros(BANDS)
        own = np.maximum(now - np.minimum(pre, post), 0); keep = np.zeros(BANDS, bool); keep[zone] = True; own = np.where(keep | (now > 2.5 * np.minimum(pre, post)), own, 0)
        if own.sum() <= 0: return None
        e['level'] = float(db(own.sum())); acc = np.cumsum(own) / own.sum(); lo, mid, hi = (float(np.interp(q, acc, ear.EDGE[1:])) for q in (.1, .5, .9)); e.update(lo=lo, mid=mid, hi=hi)
        e['colour'] = [float(db(own[o].sum() / own.sum(), 1e-5)) for o in OCT_OF]
        # does it stand clear of what is covered at that moment, by the sound before it and by whatever else goes on?
        h = min(self.excited.shape[1] - 1, i // 2); span = slice(max(0, h - 4), h + 5); inside = own > own.max() * .03
        rest = db(ear.spread(np.minimum(pre, post)[:, None]))[:, 0]; covered = np.maximum(np.maximum(rest, self.before[:, max(0, a // 2 - 1)] - 3), QUIET)
        e['heard'] = float((self.excited[:, span].max(1) - covered)[inside].max())
        e['noise'] = self._noise(a, b, lo, hi)
        if mid < 1500 and np.median(self.pitch.clear[a // 10:b // 10 + 1]) > .5: e['noise'] = min(e['noise'], .2)     # several players on one note are uneven, but no noise
        if e['over'] < e['noise'] * self.wobble(lead['z'], a, b): return None                      # a noise is never quite even: that alone is not an event
        f = self.flux[max(0, a // 2 - 5):i // 2 + 3]; e['snap'] = float(f.max()) if len(f) else 0.
        Y = db(m.band_sum(zone, .002, i, i + 90)); e['tail'] = [float(Y[min(len(Y) - 1, d)] - Y[0]) for d in (10, 20, 40, 80)]
        d = e['dur']; tonal = e['noise'] < .3
        if m.side is not None: s = m.side[:, w][inside].sum(); e['wide'] = float(s / max(1e-14, m.power[:, w][inside].sum()))
        if d > .6 and mid < 3000 and np.median(self.pitch.clear[a // 10:b // 10 + 1]) > .35: tonal = True          # a choir on a long chord is uneven, but no hiss
        e['kind'] = 'hit' if d < .045 else ('tone' if tonal else 'hiss') if e['mid'] > 1500 or not tonal else 'tone'
        if e['kind'] == 'hiss' and e['mid'] < 900: e['kind'] = 'rumble' if e['mid'] < 250 else 'breath'
        return e

    def wobble(self, z, a, b):
        """how far the level of a pure noise in this zone strays by itself, dB: the narrower and the shorter, the more"""
        p = self.map.power[BANDS_OF[z], max(0, a - 20):b + 20].mean(1) + 1e-15; wide = p.sum() ** 2 / (p ** 2 / ear.WIDTH[BANDS_OF[z]]).sum(); return 4.6 * 4.34 / math.sqrt(max(1., wide * ZONES[z][3]))

    def _noise(self, a, b, lo, hi):
        """0 = clear tones, 1 = as even as pure noise, between lo and hi"""
        n = 2048; c = (a + b) // 2 * SR // 1000; hop = 512; k = max(1, min(12, ((b - a) * SR // 1000 - n) // hop + 1)); x = self.mono; s = c + n - n // 2 - (k - 1) * hop // 2
        i = np.arange(k)[:, None] * hop + np.arange(n) + s; i = np.clip(i, 0, len(x) - 1); S = np.abs(np.fft.rfft(x[i] * np.hanning(n), axis=1)) ** 2; f = np.arange(S.shape[1]) * SR / n; l, h = np.searchsorted(f, [lo * .9, hi * 1.1]); h = min(h, S.shape[1]); q = S[:, l:max(h, l + 6)] + 1e-16; g = min(16, q.shape[1]); r = q[:, :q.shape[1] // g * g].reshape(len(q), -1, g); v = np.stack([r.sum((0, 2)), (np.exp(np.log(r).mean(2)) / r.mean(2)).mean(0)], 1); return float(np.clip(((v[:, 0] * v[:, 1]).sum() / v[:, 0].sum() - .12) / .42, 0, 1))

    # ------------------------------------------------------------------ gaps and dips
    def _gaps(self):
        """where the sound lets go for a moment and comes back: all of it (gap), or some of it (dip)"""
        found = []
        for z, Z in enumerate(self.zone):
            Y = np.maximum(Z, np.percentile(Z, 99) - 45); D = np.minimum(closing(Y, 300), np.percentile(Y, 99)) - Y
            for a, b in runs(D > 6, 2):
                i = a + int(D[a:b].argmax()); deep = float(D[i])
                left, right = Y[max(0, a - 60):a + 1].max(), Y[b - 1:b + 60].max(); edge = min(left, right) - max(4, min(6, .5 * (min(left, right) - Y[i]))); l = i
                while l > 0 and Y[l - 1] < edge: l -= 1
                r = i
                while r < self.n - 1 and Y[r + 1] < edge: r += 1
                if l > 2 and r < self.n - 3 and 4 <= r - l < 290 and min(left, right) > max(-70, np.percentile(Z, 99) - 32) and (min(left, right) - Z[i] > 14 or min(left, right) - Z[i] > self.wobble(z, l, r) * self._noise(max(0, l - 30), r + 30, *ZONES[z][1:3])): found.append(dict(z=z, t=l / 1000, end=(r + 1) / 1000, dur=(r - l + 1) / 1000, deep=float(min(left, right) - Z[i])))
        found.sort(key=lambda g: g['t']); groups = []
        for f in found:
            g = next((g for g in reversed(groups[-6:]) if min(f['end'], max(q['end'] for q in g)) - max(f['t'], min(q['t'] for q in g)) > .55 * max(f['dur'], max(q['dur'] for q in g)) and all(q['z'] != f['z'] for q in g)), None)
            if g is None: groups.append([f])
            else: g.append(f)
        out = []; whole = db(self.map.power.sum(0))
        for g in groups:
            t, end = min(q['t'] for q in g), max(q['end'] for q in g); zones = {ZONES[q['z']][0]: (round(q['dur'] * 1000), round(q['deep'])) for q in g}; a, b = int(t * 1000), int(end * 1000); i = a + int(whole[a:b].argmin())
            drop = float(min(whole[max(0, a - 40):a + 1].max(), whole[b - 1:b + 40].max()) - whole[i]); longest = max((q for q in g if q['deep'] > .6 * max(r['deep'] for r in g if r['z'] or len(g) == 1)), key=lambda q: q['z'])      # the higher the zone, the better it tells time
            out.append(dict(kind='gap' if drop > 9 else 'dip', t=longest['t'], end=longest['end'], dur=longest['dur'], drop=drop, zones=zones))
        return [g for g in out if g['drop'] > 3 or max(d for _, d in g['zones'].values()) > 9]

    def shape(self, a, b):
        """colour of a stretch: eight octaves, dB against the whole of it"""
        p = self.map.power[:, int(a * 1000):max(int(a * 1000) + 1, int(b * 1000))].mean(1); return [float(db(p[o].sum() / max(p.sum(), 1e-14), 1e-6)) for o in OCT_OF], float(db(p.sum()))
