# LEAD-1216 A27: the A24 score against a reference with richer pairs (synthetic only)

Bence, 2026-12-31: "yes, start A27 from champ", offered to him as the last simulation round for this test. No real labels are read. Written before any A27 test result. Three practice sets (stream 97) were used only to check the fit and its speed.
Serves: LEAD-1216, whether a call on clones of this layout could come from pair structure the test does not model.
Pre-flight: synthetic only, unit = simulated set, no labels read, A/B/C sealed and unspent, script lead1216_a27.py.

## Why
A26: 20 of 200 false alarms with pairs of different labels, 18 of 200 with size-dependent pairs (limit 15). The reference sets had neither.

## What changes
Only the model the 39 reference sets are drawn from.
- Same 14 founder classes with covariates, now with all 66 label pairs, plus a change of each same-label strength in five clone-size bins (3, 4, 5, 6-9, 10+, the bins already used in lead1216_traintable). 121 pair parameters.
- Joint penalised fit, started at the A24 reference fit. Penalties as in A21, unit ridge on every pair parameter.
- The normaliser is exact up to 6 cells (all count vectors). Above that it uses weighted draws from the A24 reference fit, 4,000 per size for fitting and 20,000 new ones per size for drawing the reference sets.

The score is the frozen A24 one (8 classes, all 66 pairs projected out). The A26 log entry also proposed changing the score's correction. That is left out: the cutoff comes from the reference, so the score need not model the new terms. The cost may be a lower find rate.
Call if p = (1 + number of reference T at or above T) / 40 is at most 0.05, as before.

## Worlds
The four of A25 (W0a, W0b, W1, WX) and the three of A26 (OFF, SIZE, ERR), unchanged, on random stream 27.

## Stage dev, 40 sets per world (indices 7000 onwards)
Goes to the gate if every no-effect world has at most 5 calls of 40 and W1 has at least 28 finds of 40. If it does not, one repair is allowed, written as an amendment and checked on fresh dev sets. If that fails too, A27 stops without a gate.

## Stage gate, 200 fresh sets per world (indices 8000 onwards)
Passes with at most 15 calls of 200 in each of W0a, W0b, OFF, SIZE and ERR, and at least 160 finds of 200 in W1. A failed fit counts as a call without effect and as a miss with effect. WX is reported and does not decide, as in A25. Dev sets are not counted. Nothing changes between dev and gate.
With five no-effect worlds, a test at exactly 5% in all of them would pass that part about 80% of the time.

## After it
Pass: a plan for one run on the real training clones goes to Bence, who decides whether to lift the stop. Fail: this test is not repaired again; the search moves to data that also record division order or founder state.

## Limits
- The size bins contain the step of the SIZE world (4 to 5 cells) and the ridge has the spread of the OFF world, so these two worlds are favourable cases for the new model. Smoother or stronger patterns, and complications together, are not covered.
- Three-way effects that pairs, size and 14 classes can imitate may be missed.
- The weighted draws are approximate for large clones. The smallest effective number of draws per set is reported; it averages over classes, so it can hide poor cover of a rare class, and it says nothing about the fitting draws.
