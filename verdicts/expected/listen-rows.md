# listen-rows: the singers behind each mask (Evensong, 26 December 2026)

Written before the listener heard it, and before anybody looked at which letter is which take.
SPOILERS: the listener should not read this until the round is over.

A code review found that only the singer in front of each mask got the softer t, k and p of the last rounds. The ones behind still start theirs in 1 ms. The voices, the notes and the words are the same in all three takes.
- **now**: in the plugin. The back rows have the old, sudden start
- **soft rows**: `kRows 1`, the back rows start as softly as the front
- **soft and clearer**: the same, and the breath behind a t about 5 dB louder at 2.5-6k (`kDarkT 1.3 kLoudT 1.3`), because of what they said about a choir's t in climb-1 and climb-2

Click in sones (how suddenly the consonant arrives), now / soft rows / clearer t:

| where | now | soft | clearer |
|---|---|---|---|
| big choir (8 masks of 3): t, middle | 2.6 | 2.1 | 2.2 |
| big choir: k of come | 3.6 | 3.0 | 3.0 |
| small group (2 masks of 4): t, middle | 2.1 | 1.5 | 1.6 |
| small group: k of keep | 3.1 | 2.3 | 2.3 |

SIZE: now against soft 0.00 % in both; soft against clearer 0.06 and 0.02 %. Half as soft (`kRows 0.5`) measured the same as soft, so it is not in the round.

## What I expect

1. **"Can't tell" now from soft rows** (65 %), in both clips. Many singers never start at the same moment, so the choir itself has softened its consonants already.
2. If they pick, **"clearer t" in the big choir** (45 %; soft 25 %, now 10 %, no pick 20 %), as in climb-2.
3. In the small group the pick is **soft or clearer**, not now (60 %).
4. If something is wrong with "clearer", it is a puff or a bit of maraca behind the t (20 %).
