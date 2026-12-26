# Neural nets tried as ears

26 December 2026, on 15 pairs of takes from the old rounds. "Follows" is the rank correlation between a tool's difference and how much
the user heard (0 nothing to 3 huge, graded by Claude from `verdicts/rounds.json`): 1 is perfect, 0 is chance. 15 pairs is few, so
small differences between these numbers mean nothing.

| Tool | Follows what the user heard | Verdict |
|---|---|---|
| Earshot, how many SUDDEN lines | 0.74 | flattering: SUDDEN was made because of these rounds |
| Earshot, SIZE | 0.04 | never judge by SIZE |
| CDPAM (trained on "do these two sound the same?") | -0.09 to 0.15 | not used |
| wav2vec2 phonemes (in the voice lab) | 0.06 to 0.26 | not used for the choir. Follows solo English well enough to name moments |
| MiDashengLM-7B, 4 bit, "same or different?" | -0.05: says "same" to all 15 | not used |
| MiDashengLM, which one has more clicks, hiss .. | 6 of 9, one at a time 5 of 9 | chance. Mostly answers "first" |
| MiDashengLM, which one is better | 5 of 9 | chance |
| Our own fault net (`faults/`), all change together | 0.60, not tuned on them | which take has the fault: 5 of 9. Which fault: 1 of 9 |

In its own words MiDashengLM heard two faults that Earshot had already found (the pops, the puffs) and raised no false alarm where the
user heard nothing. It called both takes of `listen-final` equally noisy, and found the zippo t "great".

wav2vec2 and MiDashengLM hear nothing above 8 kHz, CDPAM nothing above 11.

## Our own fault net

`faults/` takes real singing, spoils it in eight known ways (click, pop, hiss, puff, maraca, lisp, swallowed, muffled) and teaches a small
net (1.6 million numbers, 3 MB) to say which, where and how much. 5.6 hours of people and 1.6 hours of Evensong's test words, about 14
minutes on an RTX 4070. `train.py`, `exam.py`, `rounds_test.py`, `export.py`, in that order; `SINGING` says where the recordings are.

| Test, 26 December 2026 | Fault found in the right take | Right fault named |
|---|---|---|
| Made-up faults, four singers it never heard | 99.5% | 95% |
| Made-up faults, a version of Evensong it never heard | 99.8% | 95% |
| Real faults, development rounds (few) | 4 of 4 | 3 of 4 |
| **Real faults, old rounds, run once with the answers fixed before** | **5 of 9**, one of them by a hair | **1 of 9** |
| k and p, a new round (one clip, two pairs) | 2 of 2 | 2 of 2, but with next to no strength |

Why it fails: in the zippo round it marks six of the very moments that SUDDEN lists, and then calls the *soft* t the clicky one. Its made-up
click is a bright tick added to a consonant; the real one is a t that arrives too fast. In the choir round it marks the c of "sanctus" at
2.44, the right place, again the wrong way round. And a net that learns from real singers takes real singers for right, but this listener
found the t that was fitted to real singers the worst of three.

What would help is not more singing but real examples: the engine can sing any words with the t they rejected and the t they picked.

- `rounds.py` the pairs, for testing the next one. `cdpam_rounds.py`, `mida_rounds.py`, `mida_words.py` the tests; clips come from
  `tests/make_blind.py`. `mida.py a.wav "question"` asks MiDashengLM something.
- The two models themselves are not in the repo: MiDashengLM goes in `midasheng/` (huggingface.co/mispeech/midashenglm-7b-0804-4bit-bnb,
  6.2 GB, Apache 2.0), CDPAM's wheel unpacked in `cdpam-src/x/` (pypi.org/project/cdpam, 98 MB, MIT). Nothing in Earshot needs them.

## Recordings for a net of our own

| What | How much | Licence |
|---|---|---|
| VocalSet | 10 hours, 20 singers | CC BY 4.0 |
| Larynx Microphone Singer-Songwriter | 4 singers | CC BY 4.0 |
| URSing | 16.8 GB with video | CC BY 4.0, zenodo 6404999 |
| SingBAP | 14 singers, 11.6 GB with video | CC BY 4.0, zenodo 20744738 |
| VCTK (speech, 48 kHz) | 110 speakers | CC BY 4.0 |
| GTSinger | 81 hours, 20 singers, nine languages | CC BY-NC-SA 4.0 |
| Dagstuhl ChoirSet, ESMUC Choir, Cantoria | small choirs, separate microphones | non-commercial (NC-SA, NC, NC) |
| Choral Singing Dataset | 16 singers | the version of 2018 says CC BY, that of 2019 CC BY-NC: treat it as non-commercial |

Earshot is free software, and a net that learned from non-commercial recordings could not be given away with it. So only the CC BY ones are
used, here as in the plugins.
