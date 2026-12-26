"""Sounds whose every detail is known, to check the ear against."""
import numpy as np
from scipy import signal
SR = 48000
rng = np.random.default_rng(7)

def env(n, rise, fall):
    e = np.ones(n); a, b = max(1, int(rise * SR)), max(1, int(fall * SR)); e[:a] = .5 - .5 * np.cos(np.pi * np.arange(a) / a); e[-b:] *= (.5 + .5 * np.cos(np.pi * np.arange(b) / b)); return e
def silence(sec): return np.zeros(int(sec * SR))
def put(x, y, at, dB=0.):
    a = int(round(at * SR)); y = y[:max(0, len(x) - a)]; x[a:a + len(y)] += y * 10 ** (dB / 20); return x
def noise(sec, lo, hi, rise=.005, fall=.005):
    n = int(sec * SR); y = signal.sosfilt(signal.butter(4, [lo, hi], 'band', fs=SR, output='sos'), rng.standard_normal(n + 4000))[4000:]; return y / np.sqrt(np.mean(y ** 2)) * env(n, rise, fall) * .7071
def saw(f, sec, rise=.01, fall=.02, tilt=-6., vib=None, top=16000.):
    """overtones falling by `tilt` dB per octave, 0 dB = the first at full scale"""
    n = int(sec * SR); t = np.arange(n) / SR; c = np.zeros(n) if vib is None else vib[1] * np.sin(2 * np.pi * vib[0] * t); ph = 2 * np.pi * np.cumsum(f * 2 ** (c / 1200)) / SR; y = np.zeros(n)
    for h in range(1, int(top / f) + 1): y += 10 ** (tilt * np.log2(h) / 20) * np.sin(h * ph + h * h)
    return y * env(n, rise, fall)
def click(): y = np.zeros(8); y[0] = 1; return y
