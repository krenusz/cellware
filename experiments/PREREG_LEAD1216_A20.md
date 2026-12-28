# LEAD-1216 A20: the best any three-way test could do (synthetic only)

Bence: "go 1" (2026-12-28). No real labels are read. Written before any A20 number was seen.

## Question
At what number of clones could a three-way term be told apart from hidden founder types plus pair effects, if the estimation were perfect? Worlds W0a and W1, layout, size mix and exact sampler are those of A19 and stay unchanged.

## Quantities, all one-sided at 5%
- P1, everything known: exact likelihood ratio of W1 against W0a.
- P2, settings learned: score for the amplitude w along the true direction, after projecting out class intercepts and slopes, class emissions and all 66 pair terms (Fisher information at W0a). The direction of the three-way effect is still given.
- P3, direction also unknown: score test over the unrestricted three-way table with the same non-centrality as P2, at 220 degrees of freedom (286 terms minus 66 fixed by clone size). Benchmark, not a bound: a test that guesses the structure well can beat it.

P1 is an upper limit for these worlds. P2 is the local large-sample limit for tests that keep their false-positive rate whatever the class and pair settings are. Information scales with clone number at the A19 size mix. P1 and P2 are checked by direct simulation, 1,000 sets per world at 2,859 clones.

## Clone numbers
500, 1,000, 1,500, 2,000, 2,859 (current), 4,000, 6,402 (all multi-cell clones of the second set, an unreachable cap: clones of two cells do not count and part must stay sealed).

## Reading, fixed now
- P2 below 0.80 at 6,402: drop three-way tests of this kind on clone tables of this size, and do not ask for the second set for this purpose.
- P2 at least 0.80 at 2,859: the information is there, estimation is the bottleneck. A better estimator is worth designing, simulations first.
- Otherwise: report the clone number needed. The second set is worth asking for only if its usable training clones could plausibly reach it.
- P3 is reported beside it. If P2 passes and P3 fails, a new estimator must restrict the shape of the three-way effect in advance.

## Limits
The amplitude credits the whole excess on the real clones to a three-way effect, so it is optimistic. One direction and one set of class and pair settings. The second set's size mix is not published. Nothing here says whether the real clones have a three-way effect.

## Amendment 1 (2026-12-28, after adviser review, before any A20 number was seen)
Code unchanged. Reading rules corrected:
- P2 is a small-effect approximation. If simulated P2 and formula P2 at 2,859 clones differ by more than 0.10, the P2 reading is inconclusive. Simulated P2 uses the true class and pair settings, so it checks the approximation, not that learned settings would reach it.
- P2 below 0.80 at 6,402 is a reason to stop this approach, not proof that no test can work.
- P3 failing means a wholly unrestricted three-way table is too weak. It is an argument for restricting the shape in advance, not a requirement.
- P1 at other clone numbers is approximate, because it assumes equal spread in both worlds.
