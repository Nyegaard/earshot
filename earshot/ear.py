"""The ear: sound in, level per band per millisecond out, together with what could be heard of it.

Forty bands, one ERB wide, the same ones as Penumbra (Hearing.h), and the same masking numbers. Every band is a filter with no
delay and no ringing to speak of, so times read straight off the map. Low bands are slow and high bands are quick, as in the ear."""
import math
import numpy as np, soundfile as sf, soxr
from scipy import fft as sfft, ndimage, signal

SR = 48000
BANDS = 40
FULL_SCALE_SPL = 90.0           # how loud a full-scale sine is taken to be played, as in Penumbra
LOW, HIGH = 25.0, 17000.0
FINE = 8000                     # rate of the band envelopes before smoothing
HOP = 0.001                     # one frame per millisecond


def erb_rate(hz): return 21.4 * np.log10(1 + 0.00437 * np.asarray(hz, float))
def erb_hz(e): return (10 ** (np.asarray(e, float) / 21.4) - 1) / 0.00437
def db(p, floor=1e-14): return 10 * np.log10(np.maximum(p, floor))


_a, _b = erb_rate(LOW), erb_rate(HIGH)
EDGE = erb_hz(_a + (_b - _a) * np.arange(BANDS + 1) / BANDS)
HZ = erb_hz(_a + (_b - _a) * (np.arange(BANDS) + .5) / BANDS)
WIDTH = EDGE[1:] - EDGE[:-1]
BARK = 26.81 * HZ / (1960 + HZ) - 0.53
_k = HZ / 1000
QUIET = 3.64 * _k ** -.8 - 6.5 * np.exp(-.6 * (_k - 3.3) ** 2) + .001 * _k ** 4 - FULL_SCALE_SPL     # softest audible level, dB full scale


def load(path, start=None, end=None):
    """-> (channels, samples) at 48 kHz, and what the file was"""
    info = sf.info(path)
    a = 0 if start is None else max(0, int(start * info.samplerate))
    b = None if end is None else int(end * info.samplerate)
    x, sr = sf.read(path, dtype='float64', always_2d=True, start=a, stop=b)
    x = np.nan_to_num(x[:, :2])
    if sr != SR: x = soxr.resample(x, sr, SR, 'VHQ')
    return x.T.copy(), dict(rate=info.samplerate, channels=info.channels, kind=info.subtype, seconds=info.duration, start=a / info.samplerate)


class Map:
    """What the ear gets. power[b, t] is the two ears together, 1 = full-scale sine. One frame per millisecond."""
    def __init__(self, x):
        x = np.atleast_2d(x); self.x = x; n = x.shape[1]
        self.frames = max(1, n * 1000 // SR)
        pad = SR // 5; size = sfft.next_fast_len(n + 2 * pad); size += (-size) % (SR // FINE)       # so the bands come out at exactly FINE
        while size % (SR // FINE): size += 1
        out = size // (SR // FINE); bins = sfft.rfftfreq(size, 1 / SR); step = SR / size
        spec = sfft.rfft(np.pad(x, ((0, 0), (pad, size - n - pad))), axis=1, workers=4)
        self.fine = np.zeros((BANDS, n * FINE // SR + 1), np.float32); side = np.zeros(self.fine.shape, np.float32)
        at = pad * FINE // SR
        for b in range(BANDS):
            s = WIDTH[b] / math.sqrt(2 * math.pi)                                                    # so that the power passed is one band's worth
            lo, hi = max(1, int((HZ[b] - 4.5 * s) / step)), min(len(bins) - 1, int((HZ[b] + 4.5 * s) / step) + 1)
            g = np.exp(-.25 * ((bins[lo:hi] - HZ[b]) / s) ** 2); c = int(round(HZ[b] / step)); k = (np.arange(lo, hi) - c) % out
            z = np.zeros((x.shape[0], out), complex); z[:, k] = spec[:, lo:hi] * g
            y = sfft.ifft(z, axis=1, workers=4) * (out / size) * 2
            p = np.abs(y) ** 2; m = p.mean(0); self.fine[b] = m[at:at + self.fine.shape[1]]
            if x.shape[0] == 2: side[b] = (np.abs(y[0] - y[1]) ** 2 / 4)[at:at + side.shape[1]]
        self.side = self._smooth(side, .02) if x.shape[0] == 2 else None
        self.power = self._smooth(self.fine, .0015)
        self.level = db(self.power)

    def _smooth(self, fine, seconds):
        """a soft window over time, then one value per millisecond"""
        k = FINE // 1000; s = seconds * FINE / 2.507; n = self.frames
        if s > 3 * k: m = fine[:, :fine.shape[1] // k * k].reshape(len(fine), -1, k).mean(2); m = ndimage.gaussian_filter1d(m, s / k, axis=1, mode='nearest', truncate=3); return np.pad(m, ((0, 0), (0, max(0, n - m.shape[1]))), mode='edge')[:, :n]
        r = int(3 * s + .5); w = np.exp(-.5 * (np.arange(-r, r + 1) / s) ** 2); w = (w / w.sum()).astype(np.float32); y = np.pad(fine, ((0, 0), (r, r + n * k - fine.shape[1] + k if n * k > fine.shape[1] else r)), mode='edge'); out = np.zeros((len(fine), n), np.float32)
        for j in range(2 * r + 1): out += w[j] * y[:, j:j + n * k:k][:, :n]
        return out

    def band_sum(self, bands, seconds=.0015, a=0, b=None):
        """power of some bands together, smoothed over `seconds`, for frames a to b"""
        k = FINE // 1000; b = self.frames if b is None else min(b, self.frames); s = seconds * FINE / 2.507; pad = min(a, int(3 * s) // k + 1)
        return ndimage.gaussian_filter1d(self.fine[bands, (a - pad) * k:(b + int(3 * s) // k + 1) * k].sum(0), s, mode='nearest', truncate=3)[pad * k::k][:b - a]

    def heard(self, hop=2):
        """How the excitation spreads over the bands and hangs on in time -> (spread dB, what is still covered from before, dB)"""
        p = self.power[:, ::hop]; E = spread(p); quiet = QUIET[:, None]
        L = np.maximum(db(E), quiet); before = np.empty_like(L); m = L[:, 0].copy(); q = QUIET; give = 1 - math.exp(-hop / 35)
        for t in range(L.shape[1]):                                  # what you just heard covers for a while longer, and lets go faster the louder it was
            before[:, t] = m; m = np.maximum(m - give * (m - q), L[:, t])
        return L, before


def spread(p):
    """each band also reaches its neighbours: 2.7 bark-slopes down, and further up the louder it is (Terhardt)"""
    out = p.astype(np.float64).copy(); L = db(p) + FULL_SCALE_SPL
    for b in range(BANDS):
        up = np.clip(24 + 230 / HZ[b] - .2 * L[b], 5, 40)
        for c in range(b + 1, min(BANDS, b + 9)): out[c] += p[b] * 10 ** (-.1 * up * (BARK[c] - BARK[b]))
        for c in range(max(0, b - 4), b): out[c] += p[b] * 10 ** (-2.7 * (BARK[b] - BARK[c]))
    return out


def loudness_of(L):
    """specific loudness (sones per band, near enough) from excitation in dB full scale: Moore and Glasberg's compressed power"""
    low = 10 ** (.1 * (QUIET + 3.1))[:, None]; a = .2
    return np.maximum(0, (10 ** (.1 * L) + low) ** a - (2 * low) ** a) * 10 ** (.1 * FULL_SCALE_SPL * a) * .047


# ------------------------------------------------------------------ about the whole file
def k_weight(x):
    y = signal.sosfilt([[1.53512485958697, -2.69169618940638, 1.19839281085285, 1, -1.69065929318241, .73248077421585], [1, -2, 1, 1, -1.99004745483398, .99007225036621]], x, axis=-1)
    return y


def lufs(x):
    """(whole file, loudest 400 ms), BS.1770"""
    y = (k_weight(x) ** 2).sum(0); n = int(.4 * SR); c = np.concatenate([[0], np.cumsum(y)])
    if len(y) <= n: v = -.691 + db(np.array([y.mean()])) if len(y) else np.array([-99.]); return float(v[0]), float(v[0])
    s = np.arange(0, len(y) - n + 1, n // 4); p = (c[s + n] - c[s]) / n
    l = -.691 + db(p); keep = l > -70
    if not keep.any(): return -99., float(l.max())
    keep &= l > -.691 + db(p[keep].mean()) - 10
    return float(-.691 + db(p[keep].mean())), float(l.max())


def true_peak(x): return float(20 * np.log10(max(1e-9, np.abs(soxr.resample(x.T, SR, SR * 4, 'HQ')).max(), np.abs(x).max())))


def ticks(x, over=14.):
    """Breaks in the waveform itself, shorter than a millisecond: what a bug makes, and hardly ever an instrument.
    -> [(time, times its surroundings)]"""
    out = []
    d = np.abs(np.diff(x, 3, axis=1)).max(0); n = len(d)
    if n < SR // 20: return out
    near = ndimage.maximum_filter1d(d, 5); step = 24
    blocks = d[:n // step * step].reshape(-1, step).max(1)             # loudest half-milliseconds: the usual size of them nearby
    usual = ndimage.percentile_filter(blocks, 80, size=41)
    ratio = near[:len(blocks) * step].reshape(-1, step).max(1) / np.maximum(usual, 2e-5)
    for i in np.flatnonzero(ratio > over):
        if out and i * step / SR - out[-1][0] < .003: out[-1] = max(out[-1], (i * step / SR, float(ratio[i])), key=lambda v: v[1]); continue
        out.append((i * step / SR, float(ratio[i])))
    return out
