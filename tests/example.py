"""example.py [folder] : two short tunes to try Earshot on, old.wav and new.wav. In the new one a click has crept into the second note, and the third note is duller"""
import os, sys, numpy as np, soundfile as sf
to = sys.argv[1] if len(sys.argv) > 1 else '.'; SR = 48000; t = np.arange(3 * SR) / SR; dice = np.random.default_rng(3)

def note(hz, start, end, dull=0.):
    env = np.clip((t - start) / .03, 0, 1) * np.clip((end - t) / .12, 0, 1); vibrato = 1 + .006 * np.sin(2 * np.pi * 5.4 * t) * np.clip((t - start - .3) / .3, 0, 1); phase = 2 * np.pi * np.cumsum(hz * vibrato) / SR
    return .12 * env * sum(np.sin(h * phase) / h ** (1.2 + dull) for h in range(1, 30))

two = note(262, .1, 1.) + note(330, 1., 1.9); air = dice.normal(0, 2e-4, len(t)); old = two + note(392, 1.9, 2.9) + air; new = two + note(392, 1.9, 2.9, dull=.5) + air
i = int(1.42 * SR); new[i:i + 96] += .25 * np.hanning(96) * dice.normal(0, 1, 96)
os.makedirs(to, exist_ok=True); sf.write(os.path.join(to, 'old.wav'), old, SR); sf.write(os.path.join(to, 'new.wav'), new, SR); print('old.wav and new.wav written. Now: hear old.wav new.wav')
