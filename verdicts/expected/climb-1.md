# climb-1: can a loop find a good t with nobody listening? (Evensong, 26 December 2026)

Written before the listener heard it, and before anybody looked at which letter is which take.
SPOILERS: the listener should not read this until the round is over.

Three takes everywhere, same singers, notes and dice, equally loud. Only the t differs, and only where no s is next to it:
- **your pick**: the t they picked in listen-tees2, as it is in Evensong now
- **climbed**: 20 rounds of `nets/faults/climb.py` from the old t with the knock. Its judge had lessons in the t
- **climbed, never taught a t**: the same, but its judge had lessons in s and k only

What the net says on 24 other phrases, all faults together: the old t 3.34, the pick 1.26, climbed 1.15, never taught 2.00.
A speech recogniser hears 86, 105, 104 and 102 t's.

What I expect:
1. The pick and "climbed" are hard to tell apart; between them the pick wins in the two solo lines (55 %).
2. "Never taught" loses against the pick in the solo lines (75 %): longer, with a big puff, so a bit of a tss again.
3. Choir: can't tell (60 %).

Context: the engine of commit 0cdb349, with the soft s, k and p that were picked since. The pick was made while the k was still sharp.
If "climbed" wins, either the loop found something better or the best t has moved because the sounds around it have.
