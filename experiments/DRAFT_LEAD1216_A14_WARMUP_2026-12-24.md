# Amendment 14 warm-up check

Status — draft, development only, not registered

Use the same made-up layout and 50 pilot parameter sets in each of N0 through
N6 as devgate. Replay the observation but discard it. Use no pilot production
draw. Start each chain uniformly with a fresh SeedSequence tagged 0xA14DECAF
and keyed by test status, arm, set, purpose and chain. Keep every set and arm.
No replacement seeds and no rerun of a finished part. A job that stops for a
technical reason may be run again with the same code, seeds and settings.

Run six chains for 4,200 sweeps. Round to nine decimals. Use sweeps
2,201–4,200 from two chains only to fix modes and classify statistics as
sparse if at least 95% equals the mode. Use those sweeps of the other four
to estimate moments and departure fractions in 100-sweep blocks. Report
each arm's largest split-R-hat from these four. Above 1.01 prevents settlement
and requires investigation. Count dense set-statistic pairs with constant
estimates or nonpositive computed variance. Exclude them from standardisation
and keep them out of M. Read 64 fresh production chains at 200, 400 and 800.

For each arm and window, subtract each dense statistic's reference mean and
divide by its reference sample SD. Pool across the sets where it is dense.
Multiply each pooled mean by the square root of its production draw count.
D is the largest absolute score. Q sums squared scores for devgate label
totals. M is the absolute gap between the total sparse departures and the
expected count from reference departure fractions.

For each length use 20,000 centred draws per arm. Within sets resample
production chains jointly across windows for D and Q. For M independently
draw 64 estimation sweep departure totals per window centred on their mean.
Independently draw circular runs of two or four adjacent blocks within each
estimation chain. Ten short or five long runs retain local dependence and
check sensitivity to longer persistence. Multiply centred production chain
fluctuations by √(64/63) and reference fluctuations by √(10/9) or √(5/4).
Recalculate reference SD from the resampled moments, falling
back to the estimation SD for nonpositive variance. Use the same reference draw
for all windows.

Report each value and (1 + number at least as large) / 20,001. Report pooled
label deviations in SD units in mask order and the largest absolute pooled
mean with its sign and a 95% interval for the signed mean. Use the bootstrap
95th percentile of D divided by the square root of that draw count as the
half-width, simultaneous within the arm and window.

Flag p at or below 0.05/63 across seven arms, three windows and three tests.
Within an arm, any flag at both lengths gives “flagged”, even for different
metrics. A flag at only one length gives “undetermined”. Across arms,
undetermined takes precedence over flagged. Either blocks this and earlier
windows. Choose the earliest window clear there and later in every arm.
Any 800 flag requires investigation and leaves warm-up unsettled.

Settlement is a development choice. An absence of flags cannot establish zero
bias or show that N1 failed by chance. Shared trapping, long persistence,
cancellation across sets, single clones, tails and data generation errors can
escape detection.

## Synthetic calibration

Either-length flag rates divided by nominal, with standard errors. Require
each point estimate ≤2 through integrated time 7. This screen cannot prove
the family-wise rate. Compare 40,000 shared null draws with 30 independent
critical values per length (15th largest of 20,000 resamples). Estimate
variance across trials and across null draws, subtracting the interaction
counted twice. Hold classes fixed with two dense totals and one sparse
event. Persistence repeats innovations for 7 or 20 sweeps.

| Scenario | D | M | Q |
|---|---:|---:|---:|
| normal | 1.33 ± 0.20 | 1.09 ± 0.18 | 1.08 ± 0.18 |
| skewed | 1.04 ± 0.17 | 1.15 ± 0.18 | 0.90 ± 0.16 |
| correlated | 1.29 ± 0.20 | 1.09 ± 0.18 | 1.04 ± 0.18 |
| p=.001 | 1.59 ± 0.22 | 1.02 ± 0.18 | 1.57 ± 0.22 |
| p=.01 | 0.91 ± 0.16 | 1.10 ± 0.18 | 0.81 ± 0.15 |
| p=.04 | 1.18 ± 0.19 | 1.01 ± 0.17 | 1.06 ± 0.18 |
| Time 7 | 0.88 ± 0.16 | 0.85 ± 0.16 | 0.76 ± 0.15 |
| Time 20 | 0.73 ± 0.14 | 1.12 ± 0.18 | 0.81 ± 0.15 |

Shift one normal total and increase the .02 event probability by the same
number of respective SDs. Either-length power in percent (D/M/Q) was
24/31/22 at .05, 98/96/98 at .10 and 100/100/100 at .20.
