# LEAD-1216 A25: full simulated gate for the A24 test (synthetic only)

Bence: "fix the false alarms". No real labels are read. Written before any A25 number.
Serves: LEAD-1216, whether a test with learned settings is fit for use on clones of this layout.
Pre-flight: synthetic only, unit = simulated set, no labels read, A/B/C sealed and unspent, script lead1216_a25.py.

## Test
Exactly the A24 version that was chosen: score with 8 classes, 39 reference sets from a penalised 14-class fit with diagonal pairs, everything refitted, call if p = (1 + number of reference T at or above T) / 40 is at most 0.05. Nothing is tuned here.

## Worlds, all fresh sets (indices 5000 onwards)
| World | r | j | three-way effect | Sets |
|---|---:|---:|---|---:|
| W0a | 0.18 | 2.65 | none | 200 |
| W0b | 0.58 | 0 | none, strong founder types instead of pairs | 200 |
| W1 | 0.18 | 2.65 | A19 shape, w = 0.475 | 200 |
| WX | 0.18 | 2.65 | one triple only: labels 0, 1 and 2 together, w = 3.828 | 200 |

WX multiplies the W0a weight of a clone by exp(w y0 y1 y2 / ((n-1)(n-2))), drawn exactly by rejection. Its w approximately matches the estimated information per clone of W1 at zero effect, after nuisance (0.0199, estimated on 40 simulated W0a sets with the known world).

## Rule
The A19 gate, unchanged: passes with at most 15 calls of 200 in W0a, at most 15 of 200 in W0b, and at least 160 finds of 200 in W1. A failed fit counts as a call without effect and as a miss with effect. These are acceptance limits, not proof of 5% size or 80% power.

WX is reported and does not decide the gate, because the score searches one family of shapes. It sets what a "no call" may mean: with fewer than 100 finds of 200, a no-call would speak only about shapes like W1.

## After it
Pass: the test is ready as a method. Using it on the real clones still needs Bence to lift the stop, a registered plan and the sealed groups untouched. Fail: the failing world is reported and the test is not used.

## Limits
Two no-effect worlds with 11 founder types and at most diagonal pairs. Real clones may have other pair structure, more types or label errors. A pass does not cover those.
