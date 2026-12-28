# LEAD-1216 A24: same score, richer reference (synthetic only)

Bence: "fix the false alarms". No real labels are read. Written before any A24 number.

Serves: LEAD-1216, whether a test with learned settings reaches the information A20 found.
Pre-flight: synthetic only, unit = simulated set, no labels read, A/B/C sealed and unspent, script lead1216_a24.py.

## Why
A23: with a cutoff from true no-effect sets, the A22 score with 4 classes finds 78 of 80 planted effects, with 14 classes 63 of 80. Against its own bootstrap, 4 classes gives far too many false alarms, consistent with reference sets from a 4-class model lacking structure the world has (cause not established). So the score and the reference are now separated.

## Procedure for one set
1. Reference model: 14 founder classes plus diagonal pairs, fitted to the set as in A21 (penalised).
2. Score: T of A22 with a fixed number of classes, 4 or 8, 20 information draws.
3. Draw 39 sets from the reference model. Compute T on each with the same number of classes, everything refitted.
4. p = (1 + number of reference T at or above T) / 40. Call if p is at most 0.05.

## Sets and rule
- 200 fresh sets with no effect (W0a) and 40 with the planted effect (W1), the same sets for both scores (data stream 24 and fits on stream 23, both with indices 3000 onwards).
- A failed fit counts as a call with no effect and as a miss with the effect.
- A score qualifies with at most 15 calls of 200 and at least 30 finds of 40. A test at exactly 5% has at most 15 calls 95.6% of the time, a test at 10% 14% of the time.
- If both qualify, take the one with more finds; on a tie, 4.
- If one qualifies it goes to the full gate, registered separately on fresh sets (200 per world, W0b and an effect of another shape). If neither does, this reference is stopped and the mean T of the sets against the mean reference T is reported for each score.

## Known risk
The 14-class model may absorb part of a planted effect, which raises the reference and lowers the find rate. It may also be shrunk, which leaves false alarms: A23 with 14 classes on both sides still had 10%.

## Limits
Simulated worlds only, one planted shape, diagonal pairs only. The real clones stay under the owner stop.
