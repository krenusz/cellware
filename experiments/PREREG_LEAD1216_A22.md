# LEAD-1216 A22: the three-way test with simulated information (synthetic only)

Bence: "Build it", "be autonomous and choose the best next steps always". No real labels are read. Written before any A22 code or result. A21 was stopped by its own rule; A22 is a new version, not a second reading of A21.

## What changes from A21
A21 projected out the nuisance scores with the observed score products. Rare label pairs then reproduce a constant and the projection removes the signal. A22 takes the products from the fitted null instead:
- Draw 20 sets from the fitted null, same clones and covariates. A, B, C = mean summed products nuisance-nuisance, nuisance-triple, triple-triple.
- Coefficients c = (A + I)^-1 B, I = unit ridge on the unscaled scores.
- Summed score m = sum of triple scores - (sum of nuisance scores) c. Variance V = C - c'B - B'c + c'Ac.
- T = largest (m'u) / sqrt(u'Vu) over one-pattern shapes u.

Everything else is as in A21 with Amendment 1: null model, AIC over 4, 8, 11, 14 classes, all 66 pairs, the 1% label rule, 20 fixed search starts, 39 bootstrap sets each put through the whole procedure (now with its own 20 draws), call if p is at most 0.05.

## Why this repair
Chosen on 40 synthetic development sets (random stream 96) that are not reused: see the A21 log entry. Those numbers are not evidence for A22.

## Stage 1
20 sets from W0a and 20 from W1, fresh random stream (22). Same rules as A21:
- W0a: 4 or more calls stop this version.
- W1: 10 or fewer calls stop this version.
- A set with any failed fit counts against the test.
Passing both only opens a full gate (200 sets per world, including W0b and an effect that is not of the one-pattern shape), registered separately. The real clones stay under the owner stop.

## Limits
As in A21: the planted effect has the shape the test looks for, the planted pairs are diagonal, the amplitude is optimistic. This is the second version tried on these worlds, so a pass needs the full gate on fresh sets before it means anything.
