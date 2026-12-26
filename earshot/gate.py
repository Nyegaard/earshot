"""Pass or fail for sound. `hear old_folder new_folder --gate` takes every file that is in both (the same words, notes and dice, sung by the old
and the new version) and says whether the new one is BETTER, the SAME, WORSE or UNSURE. Exit code 0, 0, 1 and 2, for scripts that improve something
without anybody listening. One pair of takes flakes, because some faults only show on some words. So it is the mean over all pairs that counts,
and how sure that is: if it isn't, it says so, and the answer is to sing more phrases, not to try again."""
import glob, os
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import soundfile as sf
from . import faults
WEIGH = np.array([1, 1, 1, 1, 1, 1, 2, 1.])                              # swallowed twice, see judge
CLEAR = .06                                                              # of the usual amount of a fault. Less than that nobody has remarked on yet


def strengths(path, F=None):
    F = F or faults.Faults(); x, r = sf.read(path, dtype='float32', always_2d=True); return F(x.mean(1), r).mean(1) / F.usual, F.liked or 0.


def bounds(d, draws=4000):
    """the mean of paired differences [pairs, faults], and where it lies in 95 of 100 other choices of phrases"""
    k = np.random.default_rng(1).integers(0, len(d), (draws, len(d))); m = d[k].mean(1); return d.mean(0), np.percentile(m, 2.5, axis=0), np.percentile(m, 97.5, axis=0)


def judge(a, b, clear=CLEAR):
    """strengths of the old and the new [pairs, faults] -> verdict, lines. The last column is all of them together.
    A consonant that is there always has a bit of click, and one that is gone has none. So a lost one counts double, or leaving them out would win"""
    d = np.asarray(b) - np.asarray(a); d = np.concatenate([d, (d * WEIGH).sum(1, keepdims=True)], 1); m, lo, hi = bounds(d); names = faults.NAMES + ['together']; o = []
    for i in np.argsort(-np.abs(m)):
        if max(abs(lo[i]), abs(hi[i])) > clear / 2: o.append(f"  {names[i]:9s} {m[i]:+.2f}  ({lo[i]:+.2f} to {hi[i]:+.2f})  {'worse' if lo[i] > clear else 'better' if hi[i] < -clear else 'the same' if lo[i] > -clear and hi[i] < clear else 'unsure'}, worse in {int((d[:, i] > 0).sum())} of {len(d)}")
    up, down = lo > clear, hi < -clear; more, less = up[:-1].any(), down[:-1].any()
    if up[-1] or (more and not less and lo[-1] > 0): v = 'WORSE'
    elif down[-1] or (less and not more and hi[-1] < 0): v = 'BETTER'
    elif not more and not less and (lo > -clear).all() and (hi < clear).all(): v = 'SAME'
    else: v = 'UNSURE'
    return v, o


def main(old, new):
    names = sorted(set(map(os.path.basename, glob.glob(old + '/*.wav'))) & set(map(os.path.basename, glob.glob(new + '/*.wav'))))
    if len(names) < 6: print(f'UNSURE: only {len(names)} files are in both folders, it takes 6 or more'); return 2
    with ThreadPoolExecutor(4) as p: R = [list(p.map(lambda n: strengths(os.path.join(d, n)), names)) for d in (old, new)]
    a, b = [np.stack([q[0] for q in r]) for r in R]; m, lo, hi = bounds(np.array([[y[1] - x[1]] for x, y in zip(*R)]))
    v, o = judge(a, b); print(f'{v}: new against old, {len(names)} pairs, faults in singing in their usual amounts (mean, and how sure)'); print('\n'.join(o) or '  no fault changes')
    if abs(m[0]) > .1: print(f'  vowels lie {m[0]:+.2f} ({lo[0]:+.2f} to {hi[0]:+.2f}) towards the throat the listener picked. Not counted: how far is too far is not known')
    if v == 'UNSURE': print('  Some faults go up and others down, or there are too few phrases to tell. Sing more, or let somebody listen.')
    return dict(BETTER=0, SAME=0, WORSE=1, UNSURE=2)[v]
