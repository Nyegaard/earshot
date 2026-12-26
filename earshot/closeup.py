"""One moment, close up: levels every few milliseconds as numbers, and a picture if asked for."""
import numpy as np
from . import ear, text
from .ear import BANDS, HZ, SR, db
from .events import Scene, ZONES, BANDS_OF

ROWS = (60, 120, 250, 500, 800, 1250, 2000, 3150, 5000, 8000, 11000, 17000)


def window(at, seconds):
    if not at: return 0., seconds
    if ':' in at: a, b = at.split(':'); return float(a), float(b)
    return float(at) - .08, float(at) + .08


def grid(S, start, a, b, columns=26):
    """levels in eleven bands of the spectrum, `columns` moments from a to b"""
    n = max(1, int(round((b - a) * 1000 / columns))); t = np.arange(int((a - start) * 1000), int((b - start) * 1000), n); t = t[(t >= 0) & (t < S.n)]; out = [f'  ms from {a:.3f}  ' + ' '.join(f'{(q - int((a - start) * 1000)):4d}' for q in t)]
    for lo, hi in zip(ROWS, ROWS[1:]):
        bands = np.flatnonzero((HZ >= lo) & (HZ < hi)); p = S.map.power[bands].sum(0); v = [db(np.array([p[q:q + n].mean()]))[0] for q in t]; out.append(f'  {text.hz(lo):>5s}-{text.hz(hi):<5s} ' + ' '.join('   .' if q < -90 else f'{q:4.0f}' for q in v))
    out.append('  sones       ' + ' '.join(f'{S.loud[:, q // 2:max(q // 2 + 1, (q + n) // 2)].mean(1).sum():4.1f}' for q in t)); out.append('  arriving    ' + ' '.join(f'{S.flux[q // 2:max(q // 2 + 1, (q + n) // 2)].max():4.1f}' for q in t)); return out


def main(parts, o):
    scenes = [Scene(x) for _, x, _ in parts]; a, b = window(o.at, parts[0][1].shape[1] / SR + parts[0][2]['start']); lag = 0.
    if len(parts) == 2 and o.at:
        from .compare import align
        L, _, _ = align(*scenes); s = parts[0][2]['start']; lag = float(np.median(L[max(0, int((a - s) * 1000)):max(1, int((b - s) * 1000))])) / 1000 + parts[1][2]['start'] - s
    shifts = [0., lag]
    if o.at:
        for (path, x, about), S, d, nm in zip(parts, scenes, shifts, 'AB'):
            print(f"\n{nm + ' ' if len(parts) > 1 else ''}{path}, {a + d:.3f} to {b + d:.3f} s, dB (0 = full-scale sine)"); print('\n'.join(grid(S, about['start'], a + d, b + d)))
            for t, l in text.lines(S, True, True, about['start']):
                if a + d - .03 <= t <= b + d: print(f'  {t:8.3f}  {l}')
    if o.png: picture(parts, scenes, a, b, shifts, o.png); print(f'\npicture: {o.png}')


def picture(parts, scenes, a, b, shifts, path):
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    n = len(parts); fig, ax = plt.subplots(2 * n, 1, figsize=(15, 4.6 * n), height_ratios=[3, 1.1] * n, sharex=False, constrained_layout=True); top = max(S.map.level.max() for S in scenes); short = b - a < 2
    for i, ((name, x, about), S, d) in enumerate(zip(parts, scenes, shifts)):
        s = about['start']; A, B = max(0, int((a + d - s) * 1000)), min(S.n, int((b + d - s) * 1000)); step = max(1, (B - A) // 3000); m = S.map.level[:, A:B:step]; u, v = ax[2 * i], ax[2 * i + 1]; box = [A / 1000 + s, B / 1000 + s, 0, BANDS]
        u.imshow(np.maximum(m, top - 75), origin='lower', aspect='auto', extent=box, cmap='magma', vmin=top - 75, vmax=top, interpolation='nearest'); marks = [60, 120, 250, 500, 1000, 2000, 4000, 8000, 16000]; u.set_yticks([np.interp(q, ear.EDGE, np.arange(BANDS + 1)) for q in marks], [text.hz(q) for q in marks]); u.set_title(name, fontsize=9, loc='left'); y = lambda f: np.interp(f, ear.EDGE, np.arange(BANDS + 1))
        for e in S.events:
            if e['heard'] < 0 or e['kind'] == 'tone' or not box[0] <= e['t'] + s <= box[1]: continue
            u.add_patch(plt.Rectangle((e['t'] + s, y(e['lo'])), e['dur'], y(e['hi']) - y(e['lo']), fill=False, lw=.9, color='cyan' if e['kind'] == 'hit' else 'lime')); short and u.text(e['t'] + s, y(e['hi']) + .3, f"{e['kind']} {e['dur'] * 1000:.0f}", color='white', fontsize=7)
        for q in S.notes:
            if q['t'] + s < box[1] and q['t'] + q['dur'] + s > box[0]: u.plot([q['t'] + s, q['t'] + q['dur'] + s], [y(q['hz'])] * 2, color='white', lw=.8, alpha=.7); short and u.text(max(box[0], q['t'] + s), y(q['hz']) + .3, q['name'], color='white', fontsize=7, clip_on=True)
        t = np.arange(A, B, step) / 1000 + s
        for z, (nm, *_), c in zip(S.raw, ZONES, ('#5b3', '#2a7', '#27b', '#83c', '#d33')): v.plot(t, z[A:B:step], lw=.9, color=c, label=nm)
        v.set_xlim(*box[:2]); v.set_ylim(top - 70, top + 8); v.grid(alpha=.3); v.legend(fontsize=7, ncol=5, loc='lower right'); u.set_xlim(*box[:2])
    fig.savefig(path, dpi=95); plt.close(fig)
