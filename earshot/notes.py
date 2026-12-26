"""Which notes sound, when, how steady. Several at once if need be.

Every 10 ms the clear peaks of the spectrum are added up along the overtone series of every possible note (after Klapuri), the
strongest note is taken, its overtones are taken away, and so on. What lasts becomes a note."""
import math
import numpy as np
from scipy import ndimage
from .ear import SR, db

HOP = 480                       # 10 ms
WIN = 4096
CENTS = 10                      # grid of possible notes
F_LOW, F_HIGH = 40.0, 2200.0
TOP = 6000.0
NAMES = ('C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B')
MOST = 6


def name(hz):
    k = 69 + 12 * math.log2(hz / 440); n = int(round(k)); c = int(round((k - n) * 100))
    return f'{NAMES[n % 12]}{n // 12 - 1}', c


def spectra(x, win=WIN, hop=HOP):
    x = np.pad(x, (win // 2, win)); k = (len(x) - win) // hop
    w = np.hanning(win + 1)[:-1]; out = np.empty((k, win // 2 + 1), np.float32)
    for a in range(0, k, 512):
        i = np.arange(a, min(k, a + 512))[:, None] * hop + np.arange(win); out[a:a + len(i)] = np.abs(np.fft.rfft(x[i] * w, axis=1)) * (2 / w.sum())
    return out


class Pitches:
    """hz[t, v], weight[t, v] for up to six notes at once, strongest first; clear[t]: share of the sound (below 6 kHz) that is overtones of them"""
    def __init__(self, x):
        mono = x.mean(0) if x.shape[0] > 1 and np.square(x.mean(0)).sum() > .1 * np.square(x).mean(0).sum() else x[0]
        S = spectra(mono); bin_hz = SR / WIN; top = int(TOP / bin_hz); S = S[:, :top + 2]; T = len(S); self.times = np.arange(T) * HOP / SR
        self.total = (S[:, 3:] ** 2).sum(1) / 1.5
        # clear peaks only, each as one point on a fine grid of cents
        dB = 20 * np.log10(S + 1e-9); floor = ndimage.median_filter(dB, (1, 25))
        up = np.zeros(S.shape, bool); up[:, 1:-1] = (S[:, 1:-1] > S[:, :-2]) & (S[:, 1:-1] >= S[:, 2:]); up &= (dB > floor + 7) & (dB > dB.max(1, keepdims=True) - 62) & (dB > -100); up[:, :2] = False
        t, k = np.nonzero(up); a, b, c = dB[t, k - 1], dB[t, k], dB[t, k + 1]; d = .5 * (a - c) / (a - 2 * b + c - 1e-9); hz = (k + d) * bin_hz; amp = 10 ** ((b - .25 * (a - c) * d) / 20)
        keep = (hz > F_LOW * .97) & (hz < TOP); t, hz, amp = t[keep], hz[keep], amp[keep]
        G = int(round(1200 * math.log2(TOP / F_LOW) / CENTS)) + 8; self.grid = F_LOW * 2 ** (np.arange(G) * CENTS / 1200); g = np.clip(np.round(1200 / CENTS * np.log2(hz / F_LOW)).astype(int), 0, G - 1)
        # the ear evens out loud and soft regions: weigh each peak by what is around it, on a scale of ears and not of Hz
        P = np.zeros((T, G), np.float32); np.maximum.at(P, (t, g), amp); E = np.sqrt(ndimage.gaussian_filter1d(P ** 2, 60 / CENTS * 4, axis=1) + 1e-12); W = P / E ** .67; exact = np.zeros((T, G), np.float32); exact[t, g] = hz
        near = 3                                                      # an overtone may be off by 30 cents
        N = int(round(1200 * math.log2(F_HIGH / F_LOW) / CENTS)); H, ALL = 16, 64; f0 = self.grid[:N]; hs = np.arange(1, ALL + 1); at = np.round(1200 / CENTS * np.log2(hs)).astype(int)
        gain = (f0[:, None] + 27) / (f0[:, None] * hs + 320)          # Klapuri's weights: they keep a note from losing to the one an octave below
        self.hz = np.zeros((T, MOST)); self.weight = np.zeros((T, MOST)); self.power = np.zeros((T, MOST)); left = W.copy(); rows = np.arange(T); explained = np.zeros(T); taken = np.zeros((T, G), bool)
        for v in range(MOST):
            M = ndimage.maximum_filter1d(left, 2 * near + 1, axis=1); sal = np.zeros((T, N), np.float32)
            for h in range(H):
                a = at[h]; n = min(N, G - a); sal[:, :n] += gain[:n, h] * M[:, a:a + n]
            j = sal.argmax(1); s = sal[rows, j]; self.weight[:, v] = s; num = np.zeros(T); den = np.zeros(T) + 1e-20; got = np.zeros(T); prev = None
            amps = np.zeros((T, ALL)); where = np.zeros((T, ALL), int)      # found by sixteen overtones, but all of them belong to it
            for h in range(ALL):
                c = np.clip(j + at[h], near, G - 1 - near); idx = c[:, None] + np.arange(-near, near + 1); q = idx[rows, left[rows[:, None], idx].argmax(1)]; w = left[rows, q] * (j + at[h] < G - near); amps[:, h] = w; where[:, h] = q
                hzq = exact[rows, q]; p = P[rows, q] ** 2 * (w > 0); num += np.where(w > 0, hzq / (h + 1), 0) * p; den += p; got += p * ~taken[rows, q]; taken[rows, q] |= w > 0
            self.hz[:, v] = np.where(den > 1e-18, num / den, 0); self.power[:, v] = den; explained += got
            smooth = np.minimum(amps, ndimage.uniform_filter1d(amps, 3, axis=1, mode='nearest') * 1.1)        # take away only as much as its neighbours vouch for: two notes may share an overtone
            for h in range(ALL): left[rows, where[:, h]] = np.maximum(0, left[rows, where[:, h]] - smooth[:, h])
        self.clear = np.clip(explained / np.maximum(self.total, 1e-12), 0, 1); self.clear[self.total < 1e-9] = 0

    def period(self, frames):
        """seconds per cycle of the lowest strong note, 0 where there is none, one value per millisecond"""
        ok = (self.clear > .5) & (self.hz[:, 0] > 0); f = np.where(ok, self.hz[:, 0], 0); strong = self.weight > .5 * self.weight[:, :1]
        low = np.where(strong & (self.hz > 0), self.hz, 1e9).min(1); f = np.where(ok, np.minimum(f, low), 0); i = np.minimum(np.arange(frames) // 10, len(f) - 1); f = f[i]
        return np.where(f > 0, 1 / np.maximum(f, 20), 0)


def tracks(P, least=.07):
    """Join up pitches that go on from one moment to the next -> [(first frame, hz per frame, power per frame)]"""
    alive, done = [], []; T = len(P.times); first = np.maximum(P.weight[:, :1], 1e-12); loud = db(P.total); peak = loud.max() if T else 0
    for t in range(T):
        now = []
        if P.clear[t] > .35 and loud[t] > max(-85, peak - 55):
            share = P.power[t].sum() + 1e-20
            now = [(P.hz[t, v], P.power[t, v], P.weight[t, v] / first[t, 0]) for v in range(MOST) if P.hz[t, v] > 0 and (v == 0 or P.weight[t, v] > .42 * first[t, 0] or (P.weight[t, v] > .2 * first[t, 0] and P.power[t, v] > .08 * P.power[t, 0])) and P.power[t, v] > .004 * share]
        used = set()
        for tr in sorted(alive, key=lambda q: -len(q[1])):
            best = min(((abs(1200 * math.log2(h / tr[1][-1])), i) for i, (h, _, _) in enumerate(now) if i not in used), default=(1e9, 0))
            if best[0] < 65: used.add(best[1]); tr[1].append(now[best[1]][0]); tr[2].append(now[best[1]][1]); tr[3] = 0; tr[4].append(now[best[1]][2])
            else: tr[3] += 1; tr[1].append(tr[1][-1]); tr[2].append(0.); tr[4].append(0.)
        for tr in alive:
            if tr[3] > 4: k = len(tr[1]) - tr[3]; done.append((tr[0], np.array(tr[1][:k]), np.array(tr[2][:k]), np.array(tr[4][:k])))
        alive = [q for q in alive if q[3] <= 4] + [[t, [h], [p], 0, [w]] for i, (h, p, w) in enumerate(now) if i not in used]
    for tr in alive: k = len(tr[1]) - tr[3]; done.append((tr[0], np.array(tr[1][:k]), np.array(tr[2][:k]), np.array(tr[4][:k])))
    return [q for q in done if len(q[1]) * HOP / SR >= least and (q[2] > 0).mean() > .6]


def notes(P):
    """-> [dict(t, dur, hz, name, cents, drift, vib=(rate, depth) or None, level, weight)]"""
    out = []
    for first, hz, power, weight in tracks(P):
        c = 1200 * np.log2(hz / 440); n = len(c); mid = ndimage.median_filter(c, min(n | 1, 17), mode='nearest'); cuts = [0]; here = np.median(mid[:8])
        for i in range(n):                                            # a new note where the pitch leaves for good
            if abs(mid[i] - here) > 60 and np.all(np.abs(mid[i:i + 6] - here) > 55): cuts.append(i); here = np.median(mid[i + 2:i + 10]) if i + 2 < n else mid[i]
            elif i - cuts[-1] > 8: here = np.median(mid[max(cuts[-1], i - 40):i + 1])
        cuts.append(n)
        for a, b in zip(cuts, cuts[1:]):
            if b - a < 7: continue
            seg = c[a:b]; q = seg[2:-2] if len(seg) > 12 else seg; w = np.hanning(len(q) + 2)[1:-1]; m = float(np.median(q)) if len(q) < 40 else float((np.clip(q, *np.percentile(q, [3, 97])) * w).sum() / w.sum()); f = 440 * 2 ** (m / 1200); nm, off = name(f); p = power[a:b]; p = p[p > 0]
            line = np.polyval(np.polyfit(np.arange(len(q)), q, 1), np.arange(len(q))) if len(q) > 5 else q
            out.append(dict(t=(first + a) * HOP / SR, dur=(b - a) * HOP / SR, hz=f, name=nm, cents=off, drift=float(line[-1] - line[0]), vib=vibrato(q), level=float(db(np.mean(p))) if len(p) else -99., weight=float(np.mean(weight[a:b]))))
    out.sort(key=lambda n: n['t']); whole = []
    for n in out:                                                     # the same note picked up twice, or dropped for a moment
        same = next((q for q in whole if abs(1200 * math.log2(q['hz'] / n['hz'])) < 45 and n['t'] < q['t'] + q['dur'] + .03 and (n['t'] - q['t'] > .15 or n['dur'] < q['dur'] * .5) and (n['t'] < q['t'] + q['dur'] - .02)), None)
        if same is None: whole.append(n)
        else: same['dur'] = max(same['dur'], n['t'] + n['dur'] - same['t'])
    return sorted(whole, key=lambda n: (round(n['t'], 2), n['hz']))


def vibrato(c):
    """rate in Hz and depth in cents either way, if the pitch swings regularly"""
    if len(c) < 35: return None
    r = SR / HOP; x = np.arange(len(c)); y = c - np.polyval(np.polyfit(x, c, min(3, len(c) // 30 + 1)), x); w = np.hanning(len(c)); S = np.abs(np.fft.rfft(y * w, 4096)) ** 2; f = np.arange(len(S)) * r / 4096; band = (f > 3.5) & (f < 9)
    if S[1:].sum() <= 0: return None
    i = np.flatnonzero(band)[S[band].argmax()]; own = (abs(f - f[i]) < 3 / (len(c) / r)); share = S[own].sum() / S[(f > .5) & (f < 20)].sum(); depth = math.sqrt(2 * np.mean(y ** 2) * share)
    return (float(f[i]), float(depth)) if share > .5 and depth > 6 else None
