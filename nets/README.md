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
| Our own fault net (`faults/`), all change together | 0.64, not tuned on them | which take has the fault: 8 of 9. Which fault: 3 of 9 |

In its own words MiDashengLM heard two faults that Earshot had already found (the pops, the puffs) and raised no false alarm where the
user heard nothing. It called both takes of `listen-final` equally noisy, and found the zippo t "great".

wav2vec2 and MiDashengLM hear nothing above 8 kHz, CDPAM nothing above 11.

## Our own fault net

`faults/` takes real singing, spoils it in eight known ways (click, pop, hiss, puff, maraca, lisp, swallowed, muffled) and teaches a small
net (1.6 million numbers, 3 MB) to say which, where and how much. 5.6 hours of people and 1.6 hours of Evensong's test words, about 14
minutes on an RTX 4070. `train.py`, `exam.py`, `rounds_test.py`, `export.py`, in that order; `SINGING` says where the recordings are.

It heard almost every made-up fault and then called the wrong take the worse one in the real rounds: 5 of 9. In the zippo round it marked
the right moments and blamed the *soft* t. Its made-up click is a bright tick added to a consonant; the real one is a t that arrives too fast.

### Written, not trained

`consonants.py` lets Evensong sing 560 phrases twice on the same notes and dice, with the consonants the listener rejected and the ones they
picked (1,910 pairs; none of the words of the listening rounds). The two are the same sample for sample except where the fault is.

Looking inside the old net showed that it saw the difference all along: in every one of its layers, one straight line tells rejected from
picked in 82 to 100 % of the pairs of a singer it never met. It only drew the wrong conclusion. So `implant.py` doesn't train it. It looks for
the one best mix of its 2,112 thoughts, held in place by the old lessons (a convex problem, 5 seconds), and writes that mix into the weights
as eight new channels: every block adds its part, no block listens to them, the last layer reads them.

| Test, 26 December 2026. Fault in the right take / right name | Before | Written | Two minutes of training instead |
|---|---|---|---|
| Sung pairs, a singer and phrases it never met (260) | 63 % / 33 % | **96 % / 91 %** | 96 % / 82 % |
| Made-up faults, four people it never heard | 99.5 % / 95 % | 99 % / 89 % | 99 % / 93 % |
| **Real faults, old rounds, answers fixed before** | 5 / 1 of 9 | **8 / 3 of 9** | not run |
| k and p, two newer rounds (4 pairs) | 2 / 2 of 2, two not run | 4 / 4 of 4 | not run |
| Rounds about a consonant, judged by a net that never had a click, maraca or lisp lesson with that consonant (`strict.py`) | | **9 / 8 of 10** | |

What it learned from some consonants holds for others (`lofo.py`): never taught a t, it finds the knocking t in 96 %; never taught an s or a k,
the zippo and the sharp k in all of them. It doesn't carry over to the lisp ("sthreet", 42 %) or to the t that was fitted to real singers (54 %).

Be careful with it all the same:
- Four of the nine old rounds are about settings it had lessons in, with other words. Of the other five it has four right, most of them by a
  hair, and names none.
- It lists small things in pairs where the listener heard no difference, `swallowed` most of all. That one also marks a consonant that is
  only softer, and this listener *likes* softer.
- It has now been looked at on all of these rounds. Only new ones can test it.

In order: `train.py`, `consonants.py`, `implant.py`, `pairs_exam.py`, `exam.py`, `lofo.py`, `strict.py`, `rounds_test.py`, `export.py`. `polish.py` is the ordinary
training it was compared with. `consonants.py` needs Evensong built with `EV_TUNE`.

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
