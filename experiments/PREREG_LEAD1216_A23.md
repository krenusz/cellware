# LEAD-1216 A23: remove the false alarms of A22 (synthetic only)

Bence: "fix the false alarms". No real labels are read. Written before any A23 number. A22 found 19 of 20 planted effects but called 4 of 20 sets with no effect, and was stopped by its rule.

## Stage D: what causes them, and which repair
Guess to test: the fitted null has too few founder classes, so real class structure is left over and looks like a small three-way effect. A22 let AIC choose, and it took 4 or 8.

- 80 development sets with no effect and 80 with the planted effect (random stream 23, indices 1000 to 1079). They choose the repair and are not reused.
- For each set, fit 4, 8, 11 and 14 classes separately. For each number compute T as in A22 with 20 information draws, and 7 bootstrap sets fitted with the same number of classes. AIC is stored for each.
- Options: fixed 4, 8, 11 or 14 classes, or the AIC choice (reported only: its bootstrap here does not repeat the choice).
- For each option: gap = mean over sets of T minus the mean of its own 7 bootstrap T. False alarm rate = share of no-effect sets above the 95th percentile of all no-effect bootstrap T of that option. Find rate = the same for planted sets, against the bootstrap T of the planted sets.

Choice rule, fixed now: among the fixed class numbers with a false alarm rate of at most 5 of 80 and a gap of at most 0.15, take the one with the highest find rate; on a tie, the smaller number. If none qualifies, the guess is wrong or not enough, no stage 1 is run, and the cause is searched further. A set with a failed fit counts as a false alarm in no-effect sets and as a miss in planted sets.

Rates here use pooled bootstrap draws, so they are approximate and only choose the repair. The full test with 39 draws per set is judged in stage 1. The automatic class choice with the choice repeated in each bootstrap is A22 itself: 4 of 20 calls, mean T 0.36 above its bootstrap mean.

## Stage 1
Registered as an amendment with the chosen number, before it runs, on fresh sets. More no-effect sets than in A22, because 20 sets separate a 5% test from a 12% test poorly.

## Limits
Simulated worlds only, one planted shape, diagonal pairs only. The world's own class number is known to the simulation, so a number that works here need not be right for real clones. The real clones stay under the owner stop.
