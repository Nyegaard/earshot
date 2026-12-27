# The listener's words, and what was measured where they said them

Measured with Earshot on the old clips, 26 December 2026. Numbers belong to those clips (Evensong, about -16 LUFS), so use them as a
feeling for size, not as limits. Add a line after every listening round.

| They said | What it was | In numbers |
|---|---|---|
| "a zippo lighter being opened", clicky | a t that arrives all at once | snap about 8 sones; the version without it 3 to 4 (`listen-click`) |
| "by far", "significantly better" | the t that arrives most gently | snap 4.2 -> 2.1, 6-17k in the t 9 dB down; only 0.2% of all loudness (`listen-tees2`) |
| "a very muted single shake of a maraca" | hiss that hangs on after the t | 6-17k about 10 dB more for some 36 ms than in the one they picked (`listen-maraca`) |
| "streetSTHHHH", a lisp | no silence between s and t | shut 11 to 26 ms; after the fix 48 (`listen-t`) |
| "a bit of a lisp at the top" | an s that is weak at the very top | 5 to 6 dB missing from 9 to 14k (`listen-lisp`) |
| "swallowed" c of sanctus | one burst where there should be two | the k at 2.42 and the silence after it are only in the version they called "a world of difference" (`listen-air`) |
| sharp puffs, bright breath | noise where the mouth should be shut | 1-6k 18 to 26 dB more for about 95 ms, in some ten places (`listen-puffs`) |
| "popping" | one moment, all over the spectrum | 14.9 sones against 1.3 at 5.0 s (`listen-net`, net_5) |
| "hissy, as if there was noise instead of clear air" | the old voices: no overtones above 2k, so what is left there is noise | the good one has 10 dB more at 1.9-3.8k. Earshot by itself reads this as "muffled": **it does not show the hissiness** (`listen-final`) |
| "too sharp" (picked first, then taken back) | the k and p that snap on | snap 5 to 6.6 in come, candle, copper, cup, coffee (`listen-kp`, English line) |
| "a tad too soft" | the same k and p swelling in 10 ms, and 6 dB quieter | snap 1.7 to 3. As loud as before with the same swell (2.1 to 4) was better but not there either: "somewhere between" that and the sharp one, so about 3.5 to 4.5 |
| "just a smudge too silent", "a tiiiiny more clarity on the t", about the take they liked best | a choir's t between two vowels ("mater") | 1.5 to 2 dB less above 1.5k than in the other two takes. It is the breath right after the t: more of that gives clarity without a click, a longer puff brings the click back, and a louder t changes nothing (`climb-1`). Blind they then took 2.5 dB more in one clip and 1.2 dB more in the other, never none (`climb-2`) |
| no difference heard | a tone 5 dB brighter for two seconds at a time | 2.7% of all loudness: ten times the t they found "by far" better (`listen-net`, net_1) |
| "both like good icecream and both make b sound a lot worse" (one voice), and the same take picked for her and for a slow Latin choir | a voice whose first two resonances in a vowel are much narrower, that swells more within a note and has 4 dB more breath in it | SIZE 8 and 9 % (him, her), 3 % (choir); 1 to 2 dB more at 1 to 2k and 1 to 4 dB less at 2.5 to 8k. The same with 3 to 6 dB more ring on top was good too, but not the pick (`climb-3`) |
| "sounds better all in all", after going back and forth a lot; the same take picked for her | a held note that starts at its height and eases off by 2 to 3 dB instead of growing, and vowels closer together in brightness | SIZE 8 % (him), 7 % (her) (`climb-4`) |
| "took like 30 listens. It's very close but once you notice it's nicer and worth doing" | a choir whose dark vowels (go, you, her, long) have 3 to 7 dB more above 1.1k; with the bright ones (and, night) taken down as well it was not the pick | SIZE .8 %, at most 5 % at one moment (`climb-4-choir`) |
| "maybe it should be between b and c", and then the exact middle picked from three | s, t and f 3 dB louder (b); everything above 4.5k 5 dB louder, vowels too (c) | the middle: vowels +2.5 dB above 4.5k, s t f +4 dB (`climb-5-words`, `listen-between`). "Between" meant just that |
| "it has a new clarity that is awesome", on second thoughts, one man | his folds closing further back (gap .06 mm instead of .16) and the narrow part of his throat longer | 6.5 dB more at 2.5-6k nearly all the time, SIZE 7 %. Taken for a choir of sixteen men too. Her take with 5 dB less at 2.5-6k was not the pick (`throng-climb`, Throng) |
| "nicer BUT the vibrato feels too in sync still" | twelve men (no women, by mistake), vibrato at 50 %, that runs on through tied notes | four on one key still swing 16 cents together, against 10 in the take before. In a real choir one singer swings about 12 cents, a soloist 55 (men) to 80 (women), and four together 10 (`throng-climb`, `nets/faults/sung/together.py`) |
| "clarity", "crispness", and "a hint of more body in the less bright ones", about a woman's sung vowels | clarity: 3 to 6 dB more at 2.6-5.2k. Body: only .3 to .7 dB more at 150-350 Hz, equally loud | the clear one picked in five of five, but "there is no universe where I wouldn't want the mix of both" (`throng-choir` 5 to 9, Throng, side pockets of the throat 7 mm deeper or not) |

**What follows from it**

- This listener hears *when and how suddenly* far better than *how bright*. Weigh SUDDEN, snap, gaps and tails above SIZE.
- With t's they took the gentler or shorter one in all four rounds about it (click, maraca, tees, tees2). Whoever reads only the numbers
  tends to like the crisper one. But a t has to be there: a missing silence or a missing burst is "swallowed" or a "lisp".
- **Alone and in a choir are two things** (`climb-1`): the same t was the best one from one singer and slightly too weak from many. Whatever is improved on one voice has to be heard in a choir too.
- That does not go for k and p (`listen-kp`): the gentlest was too soft. A k is a harder sound than a t, and they want to hear it: less snap, but not little.
- "No difference" was said about clips played one after the other. With takes in sync they hear more.
