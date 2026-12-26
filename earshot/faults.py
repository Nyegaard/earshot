"""Eight things that can be wrong with singing, found by a small net that learned them from real singing that was spoiled on purpose
(see nets/faults). Plain numpy, so nothing has to be installed for it. 200 steps a second, 0 = not there .. 1 = sticks out."""
import os
import numpy as np
import soxr
NAMES = ['click', 'pop', 'hiss', 'puff', 'maraca', 'lisp', 'swallowed', 'muffled']
R, HOP = 44100, 220
FILE = os.environ.get('EARSHOT_FAULTS') or os.path.join(os.path.dirname(os.path.abspath(__file__)), 'faults.npz')


def _bank(n, k, lo, hi):
    e = lambda f: 21.4 * np.log10(1 + .00437 * f)
    c = (10 ** (np.linspace(e(lo), e(hi), k + 2) / 21.4) - 1) / .00437; f = np.arange(n // 2 + 1) * R / n; W = np.zeros((k, len(f)), np.float32)
    for i in range(k):
        a, b, z = c[i], c[i + 1], c[i + 2]; w = max(b - a, R / n); v = max(z - b, R / n); W[i] = np.clip(np.minimum(1 - (b - f) / w, 1 - (f - b) / v), 0, 1)
    return W / np.maximum(W.sum(1, keepdims=True), 1e-9)


def _power(x, n, hop, width, W):
    win = .5 - .5 * np.cos(2 * np.pi * np.arange(width) / width); pad = (n - width) // 2; full = np.zeros(n); full[pad:pad + width] = win
    y = np.pad(x, n // 2); T = 1 + (len(y) - n) // hop; out = np.empty((len(W), T), np.float32)
    for a in range(0, T, 2000):
        i = np.arange(a, min(T, a + 2000)); X = np.fft.rfft(y[i[:, None] * hop + np.arange(n)] * full, axis=1); out[:, i] = W @ (X.real ** 2 + X.imag ** 2).T
    return out / (win ** 2).sum()


def _see(x):
    k = (len(x) - 2205) // 1102 + 1; p = (x[np.arange(k)[:, None] * 1102 + np.arange(2205)] ** 2).mean(1); x = x / np.sqrt(max(1e-10, np.quantile(p, .9))) * .1
    a = _power(x, 1024, HOP, 1024, _bank(1024, 64, 60, 18000)); b = _power(x, 256, HOP // 2, 160, _bank(256, 24, 700, 18000)); T = min(a.shape[1], b.shape[1] // 2)
    return (np.log10(np.concatenate([a[:, :T], b[:, 0:2 * T:2], b[:, 1:2 * T:2]]) + 1e-10) * .5 + 2.5).astype(np.float32)


def _conv(x, w, b, d=1):
    C, c, k = w.shape; T = x.shape[1]; h = d * (k // 2); y = np.pad(x, ((0, 0), (h, h))) if h else x; out = np.repeat(b[:, None], T, 1)
    for j in range(k): out += w[:, :, j] @ y[:, j * d:j * d + T]
    return out


class Faults:
    def __init__(s, path=FILE):
        z = np.load(path); s.w = {k: z[k].astype(np.float32) for k in z.files}; s.usual = s.w.pop('usual')

    def __call__(s, x, rate):
        """x mono at any rate -> strengths [8, steps]"""
        w = s.w; x = soxr.resample(np.asarray(x, np.float64), rate, R) if rate != R else np.asarray(x, np.float64)
        if len(x) < 4410 or not np.any(x): return np.zeros((8, max(1, len(x) // HOP)), np.float32)
        norm = lambda z, n: np.maximum(0, z * w[n + '.g'][:, None] + w[n + '.o'][:, None]); z = _conv(_see(x), w['i.weight'], w['i.bias'])
        for k, d in enumerate((1, 2, 4, 8, 16, 32, 1, 2, 4, 8)): z = z + _conv(norm(_conv(norm(z, f'b.{k}.n'), w[f'b.{k}.a.weight'], w[f'b.{k}.a.bias'], d), f'b.{k}.m'), w[f'b.{k}.b.weight'], w[f'b.{k}.b.bias'])
        o = _conv(norm(z, 'n'), w['o.weight'], w['o.bias']); s.liked = None
        if len(o) > len(NAMES):                                              # a ninth answer: how far a sung vowel lies in the direction the listener picked. The mean while there is sound
            e = np.add.reduceat(x ** 2, np.arange(0, len(x), HOP)); e = np.convolve(e, np.ones(10), 'full')[9:][:o.shape[1]]; on = np.flatnonzero(e > e.max() * 1e-3); s.liked = float(o[8, on[on < o.shape[1]]].mean())
        return 1 / (1 + np.exp(-o[:len(NAMES)]))


def moments(p, least=.12, apart=30):
    """[(step, strength)] of the places where a strength stands out, strongest first"""
    out = []; q = p.copy()
    while len(out) < 40:
        i = int(q.argmax())
        if q[i] < least: break
        out.append((i, float(p[i]))); q[max(0, i - apart):i + apart] = 0
    return out


def tell(x, rate, start=0., most=6):
    """lines about one sound"""
    F = Faults(); p = F(x, rate); m = p.mean(1); out = []
    for i in np.argsort(-m / F.usual):
        w = moments(p[i])
        if w and (m[i] > .1 * F.usual[i] or w[0][1] > .3): out.append(f'  {NAMES[i]:9s} {100 * m[i]:5.2f}  strongest {100 * w[0][1]:.0f}, x{len(w)}: ' + ' '.join(f'{k * HOP / R + start:.2f}' for k, _ in w[:most]))
    return out


def differ(xa, xb, rate, lag=None, start=0., most=6):
    """lines about what is more in one of two. lag: ms that B is late, one value per ms of A"""
    F = Faults(); a = F(xa, rate); la = F.liked; b = F(xb, rate); lb = F.liked; ta = np.arange(a.shape[1]) * HOP / R; late = 0 if lag is None else np.interp(ta * 1000, np.arange(len(lag)), lag) / 1000
    b_ = np.stack([np.interp(ta + late, np.arange(b.shape[1]) * HOP / R, q) for q in b]); wide = lambda p: np.max([np.roll(p, k, 1) for k in range(-4, 5)], 0); ma, mb = a.mean(1), b.mean(1); d = (mb - ma) / F.usual; out = []
    for i in np.argsort(-np.abs(d)):
        up = d[i] > 0; more, less = (b_[i], wide(a)[i]) if up else (a[i], wide(b_)[i]); w = moments(more - less, .08)
        if abs(d[i]) > .02 and w: out.append(f"  {NAMES[i]:9s} more in {'B' if up else 'A'}   {100 * ma[i]:.2f} / {100 * mb[i]:.2f}   at " + ' '.join(f'{ta[k] + start:.2f} ({100 * a[i, max(0, k - 4):k + 5].max():.0f}/{100 * b_[i, max(0, k - 4):k + 5].max():.0f})' for k, _ in w[:most]) + (f' .. x{len(w)}' if len(w) > most else ''))
    if la is not None and abs(lb - la) > .15: out.append(f"  vowels: {'B' if lb > la else 'A'} lies {abs(lb - la):.1f} further towards the throat the listener picked (1 = the step they picked; learned from Throng's vowels only)")
    return out
