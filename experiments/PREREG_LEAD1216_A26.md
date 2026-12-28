# LEAD-1216 A26: false alarms of the frozen test when the no-effect world is messier (synthetic only)

Bence: "fix the false alarms". No real labels are read. Written before any A26 number.
Serves: LEAD-1216, whether a call on clones of this layout could come from complications the test does not model.
Pre-flight: synthetic only, unit = simulated set, no labels read, A/B/C sealed and unspent, script lead1216_a26.py.

## Test
The frozen A24/A25 test, unchanged: 8-class score, 39 reference sets from the 14-class fit with diagonal pairs, call if p is at most 0.05.

## Worlds, none has a three-way term; 200 fresh sets each (indices 6000 onwards)
All start from W0a (r = 0.18, j = 2.65).
| World | Added complication |
|---|---|
| OFF | Pairs of different labels also attract or repel: each of the 55 label pairs gets a normal strength with SD 1, redrawn per set |
| SIZE | The pair strength depends on clone size: j = 1.65 up to 4 cells, 3.65 above |
| ERR | Label errors shared within a clone: in half of the clones each cell is mistaken with probability 0.4 for a fixed partner label (0-1, 2-3, 4-5, 6-7, 8-9; label 10 has none) |

OFF is drawn by 3,000 independence Metropolis steps per clone with W0a clones as proposals, so it is close to the target, not exact. SIZE and ERR are drawn directly. The strengths are choices made for a stress test, not estimates from the real clones.

## Rule
At most 15 calls of 200 in a world = the test tolerates that complication at that strength. A failed fit counts as a call.
- All three tolerated: the test is ready for a plan on the real training clones.
- A world above 15: a call on real clones could come from that complication. The test is not used on real clones until its no-effect model contains it and the changed test passes again.
Nothing is tuned here.

## Limits
One strength per complication, one at a time. Barcode collisions and other error patterns are not covered.
