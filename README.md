# Earshot

A stand-in for ears, for language models that can read but not listen. It turns a sound file into text that Claude (or another model)
can read: what happens, when, how long, where in the spectrum, how sudden, and whether
it can be heard at all. Give it two files and it says what is different between them. It points at things; it doesn't judge them.

It was made while building singing synthesizers with Claude, so that the person doing the listening doesn't have to find words for every
click and hiss. It knows most about voices, but the transcript works for any sound.

```
pip install git+https://github.com/Nyegaard/earshot
hear old.wav new.wav
```

## What you get

Two takes of a short tune. In the new one a click has crept into the second note, and the third note has become duller. Part of what `hear old.wav new.wav` says:

```
SUDDEN (loudness that arrives at once in only one of them, sones: A / B)
    1.420  0.1 / 6.6

WHERE (share of all that differs)
   98%   -9.4dB  2.5-6k Hz  over a longer stretch, x1, 844ms each: 1.96
    2%  +14.6dB   6-17k Hz  in a note, x1, 28ms each: 1.42

  notes x3: pitch, start and level the same
      1.89 G4 1030ms: colour +0 +0 +1 -2 -4 -7 -10 -13
```

The click is at 1.42 seconds. The G4 that starts at 1.89 has the same pitch and level, but loses more and more towards the top: the eight colours go from the lowest band to the highest.
A model that reads this can go and look in the code for both. `python tests/example.py` in a clone writes these two files, to try it yourself.

If you use it for something, an issue saying what it got right or wrong is very welcome.

## Starting it

Installed as above, the command is `hear`. Or clone the repository, `pip install numpy scipy soundfile soxr` (and `matplotlib` for pictures), and start it from the folder:

```
./hear song.wav                          what is in it
./hear song.wav@17:33                    only seconds 17 to 33
./hear old.wav new.wav                   what is different (B against A)
./hear old.wav new.wav --at 2.65:2.92    a close-up, both side by side, in numbers every few ms
./hear old.wav new.wav --at 2.7 --png p.png    ... and as a picture
./hear old_folder new_folder --gate      a test for a script: BETTER, SAME, WORSE or UNSURE
./hear --key                             what the words mean
```

`--faults` what a small net hears wrong with singing, `--brief` summary only, `--detail` colour of every event, `--all` also what is probably covered, `--json out.json` everything as data.
In PowerShell it is `.\hear.cmd`. 16 seconds of sound take about 3 seconds, a comparison about 6.

## How to read it (for Claude)

1. **Compare rather than describe.** Two takes of the same thing say far more than one take alone. If there is a real recording to
   hold ours against, do that too.
2. **Start at WHERE**, then WHAT. WHERE says which part of all the difference sits where. WHAT says which hits, hisses, gaps and
   notes changed, and by how much.
3. **Don't go by SIZE alone.** A t lasts 10 ms, so a change that the listener finds "significantly better" can be 0.3% of the
   loudness. Look at the strongest moment, and at `snap`.
4. **Then a close-up** of one place, before any averages.
5. `snap` is how much loudness arrives within 6 ms. Clicks, pops and knocks are high snap.
6. SUDDEN lists moments where sound arrives at once in only one of the two: clicks, pops, a t that is too hard. Read it before WHERE.
7. Keep in mind what is being sung or played. "A hit at 2.42 only in B" means nothing until you know that it is the c of "sanctus".
8. Read `verdicts/words.md` before saying what the listener will think. The user's ears outrank all of it. After every listening
   round, add what they said there and in `verdicts/rounds.json`, in their own words.

## How it works

- `ear.py` forty bands one ERB wide, one value per millisecond, the same bands and masking numbers as Penumbra (`Hearing.h`).
- `notes.py` which notes sound, several at once, with vibrato.
- `events.py` hits, hisses, breaths, tones, gaps and dips, found in five zones and on three time scales, then joined up.
- `compare.py` lines two sounds up in time and in level, takes off what two takes of the same noise would differ by, and tells the rest.
- `closeup.py` numbers and pictures of one moment. `text.py` the wording.

- `faults.py` a small neural net that was taught eight faults of singing (`nets/faults`). Plain numpy, no torch needed.
- `gate.py` that net as a test with a verdict, over a folder of phrases.

## How far to trust it

Tested once, on 26 December 2026: a Claude that knew nothing of the rounds read only the text of 14 old listening rounds, and its
answers were held against what the user had heard.

- **What is different, and where:** right in 7 rounds, half right in 3, wrong in 4. Wrong twice by calling a slow change of tone
  noticeable when the user heard nothing, once by missing swallowed consonants in a choir, once by reading "hissy" as "muffled".
- **Which one they would like:** 5 of 9, no better than a guess. That is what `verdicts/words.md` is for.

The misses led to SUDDEN, to closer pairing and to checking that "only in A" is true. In the choir round it now names the missing
consonant, and the pop is the first line. But those rounds have been used to repair it, so only new ones can test it.

It does not know words, reverb from voice, or beauty.

Neural nets were tried on the same rounds, three ready-made ones and one of our own: `nets/README.md`. The ready-made ones didn't help. Our own
is in here as `--faults`, for singing. It puts the fault in the right take in 8 of 9 old rounds and names it right in 3. It also lists small
things that nobody hears, so it is off unless asked for: read it next to SUDDEN, and believe it most where the two agree.

## Improving a voice with nobody listening

`./hear old_folder new_folder --gate` takes every wav that is in both folders: the same words, notes and dice, sung by the old and the new
version. Exit code 0 for BETTER and SAME, 1 for WORSE, 2 for UNSURE. Use 24 phrases or more. For singing only.

1. **Keep a second test that the thing still does its job.** A loop that only knew faults ended with a voice that sang almost no t: what
   isn't there can't be wrong. With a speech recogniser as second judge it kept them. That is a code test suite too: no bugs, *and* it works.
2. **UNSURE is not a pass.** Sing more phrases, or keep the old one. In 3,200 trials with something changed (choices from some fifty
   phrases) none came out the wrong way round, and small faults came out UNSURE. With nothing changed it says UNSURE more often than SAME.
3. **It knows eight faults, not beauty.** It can take a voice away from what was turned down before. The listener chooses between what is left.
4. **A pick is true in its surroundings.** A take can win because of something else that was wrong that day. So every pick in
   `verdicts/picks.json` is provisional, and `python verdicts/provisional.py` lists those whose surroundings have changed since.
   Then ask again: the pick against what it beat, as everything sounds today.
5. "Vowels lie towards the throat the listener picked" is a direction, learned from one instrument. It is never counted, for nobody has said
   how far to go.

6. **Give the loop every kind of phrase the instrument is for**, and look at the numbers it left at their limit. A loop that only heard single
   singers made a t that was a touch too weak in a choir.

It works: started from a t they had turned down, a loop found one in three minutes that the listener took over their own earlier pick, blind
(three clips so far). How, and what it missed: `nets/README.md`.

## Checks

`python tests/known.py` makes sounds whose every detail is known and checks that they are found. The parts can run
side by side: `events gaps`, `notes ticks quiet`, `compare`, `gate`.

## Licence and thanks

Free software: the [GNU AGPL, version 3 or later](LICENSE), like the instruments it was made for.

The net in `earshot/faults.npz` learned from two collections of real singing, both [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/),
spoiled on purpose by `nets/faults/maker.py`, and from our own synthetic singer. Neither collection is included here.

- [VocalSet](https://zenodo.org/records/1442513) by Julia Wilkins, Prem Seetharaman, Alison Wahl and Bryan Pardo, 2018, in the edition with
  [Annotated VocalSet](https://zenodo.org/records/10200775) by Santiago Donaher, 2023.
- [Larynx Microphone Singer-Songwriter Dataset](https://zenodo.org/records/20287765) by Simon Schwär, Michael Krause, Michael Fast,
  Sebastian Rosenzweig, Frank Scherbaum and Meinard Müller, 2024.
