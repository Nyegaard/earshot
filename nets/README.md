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

### A like, next to the faults

The faults had no word for what the listener picked in `throng-2`: a throat narrowed the way singers do it. Inside, the net saw it. `taste.py`
learns it from comparisons ("this one rather than that one"), from 70 phrases that Throng sang with six throats, and writes it in as a ninth
answer. The faults don't change by it.

| Which throat is the picked one, 26 December 2026 | Right |
|---|---|
| New phrases, the same two singers, picked against scanned / against one with the mouth opened too | 10 of 10 / 10 of 10 |
| Learned from one singer, asked about a choir | 89 % / 94 % |
| Learned from the man, asked about the woman, and the other way round | **54 % and 46 %** / 86 % and 100 % |
| The clips the listener really heard, `throng-2` | 4 of 4, also when it had only met one of the two singers |
| `throng-1`, where they leaned towards the scanned one | 3 of 4 |

So it knows this throat in these singers. For a stranger, scanned against picked is a coin flip. It goes the right way step by step (half the narrowing gets
0.6 of the way), but it doesn't know where to stop.

### A test, and a loop that climbs with nobody listening

`gate_exam.py` asks `hear --gate` about versions whose answer is known, 40 choices of phrases each, a singer that was in no lesson:

| Phrases | Right | UNSURE | Wrong way round |
|---|---|---|---|
| 6 | 77 % | 23 % | 0 |
| 12 | 82 % | 18 % | 0 |
| 24 | 86 % | 14 % | 0 |
| 48 | 87 % | 13 % | 0 |

A light switch in the k at a third of its strength stays UNSURE at any number. Its first version called swallowed consonants an
improvement, because a consonant that is gone doesn't click. Now a swallowed one counts double; that was set after seeing the mistake, on these same phrases.
The net that never had a t lesson still gets the swallowed ones the wrong way round.

`climb.py` starts from Evensong's t with the knock and turns nine numbers, 20 rounds of 10, two to three minutes (`landings/` has where they ended,
`all3` is the one the listener took). `landed.py` was
written before any climb had finished. 24 new phrases:

| | Faults together | From the pick (1 = the start) | t's a recogniser hears |
|---|---|---|---|
| The start | 3.34 | 1.00 | 86 |
| **The listener's pick** | 1.26 | 0 | 105 |
| Net that never had a t lesson, three climbs | 2.00, 2.57, 2.19 | 0.73, 0.79, 0.64 | 102, 99, 102 |
| Net with t lessons | 1.15 | 0.67 | 104 |
| ... without the recogniser | 1.14 | 0.76 | 95 |

- Every climb gets rid of a good part of the knock. Without t lessons it takes 37 to 64 % of the way that the listener's pick took.
- The judge in this table did have t lessons, from this very pick, so a hair better than the pick could have meant that they learned the judge.
  **The blind round says no** (`climb_round.py`, `climb-1`: the pick, the fourth row, and the first climb without t lessons). The listener took the
  loop's t over their own pick for the man and the woman, and preferred it in the choir too, though they first gave that one to the
  climb without t lessons. Three clips, and it happened to be take A in all three, so this is a good sign and no proof.
- What the loop missed: the choir's t was "a smudge too silent". It had only listened to single singers, and had turned the breath after the t down
  as far as it was allowed, for no judge asked for clarity. `climb.py` now says which numbers ended at their limit: listen there first.
  With that breath at 0.4 and 0.65 in place of 0.2 (`climb-2`) they took 0.65 in one choir clip and 0.4 in the other, so about 0.5 for a choir. One singer keeps
  0.2, as picked: there 0.5 adds nothing the gate calls worse, but the recogniser hears 98 t's in place of 100, and 92 at 0.65.
- None ends up at the pick itself. There are many t's without a knock, and they don't sound alike.
- The very first climb, without lessons in the t and without a recogniser, turned the t's loudness down to the lowest it was allowed.

`context.py` asks whether the best t depends on what is around it: 16 t's among the old s and k and among the new. The order is the same (1.00),
and so is the best one. So the net does not have the listener's problem of one fault colouring another. It can't stand in for them there either: they hear the whole.

In order: `train.py`, `consonants.py`, `implant.py`, `pairs_exam.py`, `exam.py`, `lofo.py`, `strict.py`, `rounds_test.py`, `export.py`. `polish.py` is the ordinary
training it was compared with. Then `vowels.py`, `taste.py`, `export.py`, `gate_exam.py`, `climb.py`, `landed.py`, `context.py`. `consonants.py` needs Evensong built with `EV_TUNE`.

- `rounds.py` the pairs, for testing the next one. `cdpam_rounds.py`, `mida_rounds.py`, `mida_words.py` the tests; clips come from
  `tests/make_blind.py`. `mida.py a.wav "question"` asks MiDashengLM something.
- The two models themselves are not in the repo: MiDashengLM goes in `midasheng/` (huggingface.co/mispeech/midashenglm-7b-0804-4bit-bnb,
  6.2 GB, Apache 2.0), CDPAM's wheel unpacked in `cdpam-src/x/` (pypi.org/project/cdpam, 98 MB, MIT). Nothing in Earshot needs them.

### A voice, not a consonant: the big climb

`faults/voice/`: two Claude sessions with a few hours, nobody listening, and all of Evensong's voice to turn. It sings the same 408 phrases as real singers do (Larynx, CC BY),
on the pitch they sang. A third of them (whole songs and one singer) are kept aside and only looked at in the end. What we learned, in the order it went wrong:

- **Ask the judges about old verdicts first.** Against 18 picks about consonants: the fault net 17 right (it learned from them, so no proof), distance to the nearest sounds by people 14,
  how surely a recogniser hears the consonant 10, a person-or-synth line through the net's thoughts 5, a recogniser's inner layers 5. The two obvious ideas would have climbed the wrong way.
- **Silence is not a room.** Half of the "clicks" the net heard in our t's were the empty silence before them. Ours now get the recordings' own background before anybody compares.
- **A microphone is not a voice.** One fixed tone curve, learned on three singers and tried on the fourth, brought ours closer to people than all numbers together (1.65 to 1.55; people are at 1.28). VocalSet's 20
  singers, from another room, found it further away. It was the microphone. It is now taken out, and distance to people then gets only 11 of the 18 right: part of what it "knew" about consonants was dullness.
- **What is safe can't be heard.** Every agreed change at the end of its safe range, together: .01 to .9 % of the loudness. So `space.py` goes far outside.
- **Judges can be bought.** The first wide climb looked splendid (all four judges, 11 to 20 % difference). Three quarters of its gain was a darker sound, 7 dB less at 2 to 3k. Now every candidate is brought back to
  today's tone before it is judged, and straying costs.
- **Keep a judge out of it.** The second one held on the phrases kept aside, but the words surprised a recogniser that had no say (1.07 against .90, people .91). `earns.py` puts every number back, one at a
  time: a single one of 28 had done all of it. Without it, and without 12 that earned nothing, the words are clearer than before.

| 150 phrases kept aside | today | climbed | people |
|---|---|---|---|
| faults around t k p s | 1.66 | 1.54 | 1.92 |
| distance to Larynx's singers | 1.56 | 1.50 | 1.28 |
| distance to VocalSet's vowels | 1.31 | 1.27 | |
| like the throats they picked in Throng | -3.1 | -2.3 | |
| surprise at the words (no say) | .89 | .86 | .91 (another set) |

- The rest of the distance is mostly not in these numbers. `swap.py` puts one property at a time from the real recording into ours: pitch, breath and loudness change nothing (1.68 to 1.74, 1.69 without a swap),
  each sound's own tone nearly everything (1.49, and 1.37 with its movement), and that is mostly the singer's own colour. A real singer whom the judge never heard is at 1.31 for vowels, ours at 1.56.
- More ring in the throat splits the judges: the listener's taste wants it, Larynx's singers don't have it. That is a question for ears, so it became the third take of `climb-3`.
- **The blind round** (`climb-3`: today, climbed, climbed with ring): the climbed voice picked for him, for her and for a slow Latin choir. "They're both like good icecream and both make b sound a lot worse", b being
  today's. The ring was good too, but lost all three times. So the judges were right about better than today, distance to people was right about the ring, and the taste learned from another instrument was wrong
  about it. My own guess, written down before, was wrong in all three.
- They also heard that one choir take was louder. True: `round.py` evened the loudest moment and not the whole take, so today's choir was .6 dB louder and today's man .6 dB quieter than the pick. Mended. For her it was
  within .1 dB, and in the choir they took the quieter one.

**Is the letter there?** (`letters.py`) A phoneme recogniser without a dictionary, asked which of 24 consonants, or none, fits best between two vowels. On the real singers of Larynx (113 to 353 Hz, 1,682 places) it hears m, h, f, n and y right in 97 to 100 %,
k, g and l in 96 to 98, s 87 (else z), p 80 (else b), and t 46: singers make that one an r or a d between vowels. Where people sing one plain vowel from note to note it imagines a consonant in 5 %, mostly an h. It is a guard and not a guide: how sure it is
was at chance about which consonant the listener likes. Not tried above 353 Hz.

**How do people sing it?** (`targets.py`, numbers in `targets.tsv`) The same places, measured: how long the way in, the letter and the way out are, how deep it dips in six bands, how long a stop is silent, how loud its burst is and when the voice is back, where a
hiss lies. By man, woman and singer. Two men and two women, so a man's number is mostly one man's: look at the single singers, they differ by more than the sexes do (s strongest at 5.9 kHz in one man, 9.2 in the other).

In order: `prepare.py`, `climb.py`, `earns.py`, `kept.py`, `swap.py`; `where.py` says what they need. `../round.py` makes a blind round of any takes. What landed: `landings/voice.json`, `voice-ring.json`.

### A whole phrase

The net hears short windows, so it can't say how a phrase swells. `line.py` measures that instead: how loud and how bright every sung vowel is, against the rest of its own phrase, for the real singer and for
ours on the same words and notes. Neither the microphone nor the singer's own colour is in it. Four things came out:

- **From syllable to syllable there was little to climb** (`follows.py`). Of three lines, the one the listener had picked by ear is the nearest to the singers (6.4; an evener one 6.9, a more uneven one 6.8). Putting right which
  words weigh too much changes nothing on another song. A line from words and notes alone is nearer still (5.3), but only because it has no accidents in it, and singers have more of those than we do.
- **A held note went the wrong way** (`shape.py`). Singers start it at its height and go down by 2 to 3 dB. Ours grew until it was cut. Fitted on some songs and tried on others: 6.5 off before, 1.5 after, and the words surprise the
  recogniser less (.89 to .81).
- **Our vowels lay further apart than theirs** (`colour.py`). "And" stuck out of every line, and "go", "you" and "her" sank away: up to 5 dB too bright or too dark at 2 to 5 kHz, nearly always the same way for all four singers.
- **The same tone can be had in a wrong way.** Moving the resonances until the tone fitted looked best of all (3.3 dB apart to 2.3). But the recogniser that had no say was more surprised by every word (.89 to .99): the vowels had become
  other vowels. Raising or lowering everything above 1.1 kHz leaves them alone (.89 to .90) and still helps on songs kept aside (3.2 dB apart to 2.8). That one landed.

Two mistakes of my own, for whoever fits something like this: turning all vowels up at once does nothing against the phrase's own mean, so half of them have to go down; and what people do after a note has ended differed so much
between songs that it was thrown out.

**The blind round** (`climb-4`): one voice, him and her: today, eases, eases and vowels. The last one picked both times ("sounds better all in all"), with a wish for "a touch more crisp at the top". The choir, vowels only: the dark
ones brighter was picked, and taking the bright ones down as well was not. "This took like 30 listens. It's very close but once you notice it's nicer and worth doing." So one voice and a choir get different numbers.

**"A touch more crisp"** (`climb-5-words`, and two rounds of the Evensong session): ring alone was not it. Consonants as loud as real singers' was not it either. The middle between those consonants and 5 dB more above 4.5 kHz was picked. The
first test line had almost no s or t in it ("go and tell her"), so it could not have told: look whether a line contains the sound a change is about.

The patch that carried this into the engine had two mistakes that no clip showed: the first key of a chord could be taken for a line of its own, and the extra singers behind each part had none of the new brightness. They came
out only when the choir was sung with every other setting that shares a key among people. Try those before calling an engine change done.

In order: `follows.py`, `shape.py fit`, `colour.py fit`, `takes.py` (any takes, on songs kept aside). What landed: `landings/phrase.json`, `vowels.json`.

### Vowels only: singing without words

`faults/sung/`: the same idea for Throng, an instrument that sings vowels through computed throats and has no words. So the fault net has nothing to say here, and the judge is mostly a
table of plain measurements: 1,304 lines by VocalSet's 20 singers (CC BY, cut by the notes in Annotated VocalSet), each sung again by ours, once on the singer's own pitch curve and once from the notes alone. Four singers are kept aside.
How it moves (drift, how a note begins, vibrato across a step) is fitted apart from how it sounds (vowels, folds, throat). What went wrong on the way:

- **Short notes can't show a steady vibrato.** People's looked uneven (.42 against our .95) and a whole fit was built on that. On long notes theirs is .95 (women) and .89 (men). That fit was thrown away.
- **Steadiness goes with vibrato.** Jitter, shimmer and flutter are three to ten times larger in a singer with deep vibrato than in one without. Compared with all singers together, ours looked far too steady; compared at
  the same depth of vibrato, it nearly passes. `people.py` now answers for the depth ours has.
- **A small room explains a dip.** Real notes seem to dip and to have noise between their overtones at every step. Most of it is the room they were sung in, so ours is measured in one too.
- **Two judges at chance were found by asking first** (`exam.py`): a probe that names vowels got 7 of 12 old picks about throats, the measured table 22 of 56. They guard, they don't steer.
- **Fewer numbers did better.** The tone fit turned 18 numbers. Seven of them alone were nearly as good on the singers it was fitted to and far better on the men kept aside. Choosing the seven used those men up as a test, so the
  blind round is the only fresh one left.
- **A band that no number moves means that something is missing.** Men drop 16 dB just above the ring at 2.4 to 3.2k, ours did not drop at all, whatever was turned. It was the two small pockets beside the larynx: the scans had them,
  but narrowing the throat had pressed them shut. And the ring sat too high because the narrow part was too short, not too wide.
- **Try one number against six.** Six numbers of the folds were fitted for the ring. One of them, how far they stay open at the back, did nearly all of it, and the other five cost him his vowels.
- **Two runs must not share a folder.** A check that ran beside the end of a fit read half of the other's files. The numbers looked fine.

In order: `cut.py`, `people.py`, `panel.py`, `ears.py`, `feel.py` (every number alone), `effects.py`, `solve.py` (all together), `earns.py`, `compare.py`, `ring.py`, `ringfit.py`, `levels.py`, `places.py` (whole sets of numbers, vowel by vowel). The singer is any program that takes
`lines.tsv` and `jobs.tsv`, named in `SUNG_EXE`.

**The blind round** (`throng-climb`), in two parts so that every pick answers one question:

| | him | her | choir (men only, by mistake) |
|---|---|---|---|
| today's movement or the new one | new | new | new, on second thoughts, "BUT the vibrato feels too in sync still" |
| today's tone, the new one, or that with more ring | with ring: "a new clarity that is awesome" | new tone, without the ring | with ring |

- So movement and tone held everywhere, and the ring for him, alone and as a choir. My guesses were right in five of six; the choir's ring I had put second.
- **Closer to people lost once.** Side pockets 7 mm deeper brought her nearest to the measured women at 3.6 to 5k, and took 5 dB off at 2.5 to 6k. She was picked without them.
- **Look at who sings before you believe a clip.** Both choir clips were made from a preset for one man, so there was no woman in them. It came out after the picks. A mixed choir gets a round of its own.
- **A soloist's vibrato is not a chorister's.** Everything was fitted on soloists. `together.py` asks the Choral Singing Dataset (16 singers with a microphone each; CC BY-NC, so it is only measured, never trained on): the middle singer swings 12
  cents, most of them 9 to 16, the deepest 30, where the middle soloist of VocalSet swings 55 (men) to 80 (women) in a line. And everybody swings on their own: four of them together keep .56 of one singer's swing, where chance alone gives .50, and only a little more
  right after a step (.60). It is one amateur choir and three slow pieces.
- **And then the ears wanted the soloist's vibrato** (`throng-choir`, men and women). Full, less and least depth were there, and full was picked in both clips, though real choristers swing less. The complaint about sync had been about
  twelve men with a deeper vibrato, and it did not come back. So the measure explained the complaint and was wrong about the cure.
- **Body and clarity are two things.** Her voice with the deeper pockets lost again, five of five, for its missing 3 to 6 dB at 2.6 to 5.2k. But they heard "a hint of more body" in it: half a dB at 150 to 350 Hz. The new voices beat the plugin
  from before the climb.
- **So she got both** (`throng-body`): gentler folds with 1.9 dB more at the bottom and the same clarity, picked in three of four. That moved her a little away from the measured women, who have less down there. People are where a climb
  starts, not where it has to end. What landed: `landings/throng.json`.
- **An average over vowels hides the fault** (`places.py`, `throng-warm`). "Her voice is 3 dB too weak at 1 to 1.5k" was true of none of them: eh and oo lacked 8 and 11 dB, oh 5, ee nothing, and ah had too much. Moving eh, oh and oo on the
  vowel chart brought each nearer to the women (7.05 to 6.48, 6.86 to 6.55, 7.98 to 7.45 dB over third octaves), and her eh is now taken for an eh (.41 to .69, women .59) and no longer for an ee. Going further was no nearer, and eh and oh got duller. The
  listener heard a difference, had no favourite, and said that then the nearest to real singers should win. The oh that moved was heard as an oh less often (.47 to .37), so her oh stayed.
  What landed: right vowel .51 to .56 over all five, 1.2 to 2.7 dB less at 100 to 350 Hz on oo and eh, clarity as it was. Her ah (.36, women .78) is the largest gap left.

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
