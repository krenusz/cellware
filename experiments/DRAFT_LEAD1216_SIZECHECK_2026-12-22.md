# DRAFT 2026-12-22, rev 2: LEAD-1216 synthetic sample-size check

Status: draft. Not registered, not in force, not run. Made-up clones only; no data file is read. Script: `lead1216_sizecheck.py`. Rev 2 follows supervisor round 96.

## Question

With 555 train and 556 confirmation clones (A+B), how large must the three-way gain on train be before the whole registered path passes? Does the test stay quiet when there is no three-way term, also when labels are wrong?

It answers "could this test work at this size, and what would train have to show?". It cannot answer "is the effect in real cells that large?". The formal H26 number needs a real train gain, so H26 stays open whatever the outcome.

## What comes first

The donor by library by clone-size count table. PREREG_LEAD1216.md (Amendment 4) already asks for the donor by library incidence before calibration. The table may end or reshape the lead at no compute cost, and it replaces two guesses in this check: libraries evenly crossed with donors, and the clone-size distribution. This plan is not registered before the table is in it.

## Why

The human set had 1,789 clones in A. The macaque union has 556. By the normal approximation the smallest detectable effect at 80% power rises from 0.059 to 0.105 SD, and with the 0.5 shrink the train effect must be at least 0.211 SD. This was never computed when the population changed, and the full count reads about 601 GB.

## What is simulated

- Four donors with the counted clone numbers: train 22/132/196/205, A+B 21/132/192/211. Each donor has one stage only, so the donor columns also carry stage; the two cannot be separated.
- Clones drawn from the pairwise model plus one frozen three-way direction, at five strengths (0 = none).
- Donor and library offsets, and library-specific label errors, shared by train and A+B. Eight guide groups. Ten libraries.
- The fitted model has size, donor, guide and library terms. Simplification: each clone sits in one library, so its library term is a 0/1 column. The registered form is library fractions; they differ only for clones that span libraries.
- The registered steps on every replicate: tuning on 20% per donor (seed 0), lambda choice, fold-local merging of rare types, cross-fitting, one-sided test, and the gates: 300 carriers, at least 3 types after merging, train rule, power with half the train gain. The power gate uses a normal approximation instead of the registered simulation, so this is an approximation of the registered path.
- 20 scenarios: type count (3, 6, 8, 12), skewed types, strong pair coupling, large offsets, small clones, two concentrated three-way directions, four kinds of label error (random, clone-wide, library-wide, one type unknown), half of each clone captured, 10% merged clones, and four "hard" combinations.

## Sampler check, before the lines run

The same truth is sampled from two opposite starts (random labels; one label per clone), 5,550 clones each, in every scenario without and with the strongest three-way term. Compared: the share of one-type clones, the within-clone concentration, the share of each type, and products of two and three types. All must agree at an overall error rate of 1%, corrected for the number of comparisons. Label errors and merging are off here; half capture stays on. A failure means more sweeps, not a result.

## Replicates and cost

400 per scenario without a three-way term, 100 per scenario and strength with one: 16,000 in total, 100 jobs. The earlier probe gave about 44 core-seconds per replicate, so about 200 core-hours. The nine library columns were added later and raise this by an unknown amount; it is measured again at the wiring test.

This is an exploratory screen. The registered S1b (2,000 null sets) and S1d (1,000 replicates) are not replaced. Running those numbers in all scenarios would cost about 1,470 core-hours. What the screen can miss: a false-positive share of 0.10 is flagged with probability 0.86, and 0.08 with only 0.38. So the wording is "no excess found", never "calibrated". Every share is reported with a 95% interval.

## Rules, fixed before the run

- **False positives:** a scenario shows an excess when 34 or more of 400 no-effect replicates reject (one-sided binomial test of 5%, corrected for 20 scenarios).
- **Feasible:** at some strength, and at every higher one, at least 80% of replicates pass all gates and the A+B test together. A failed fit counts as not passing. If it passes at some strength and fails at a higher one, that is reported as nonmonotone, not as "no power": a very strong term may leave too few clones with two types.
- **Reported for the lowest such strength:** the train gain in nats per cell, the same in SD units, and its ratio to the pairwise gain. The ratio is information, not a rule. The strength that the A+B test alone needs is also reported, as a description only.

The first matching verdict applies:

| Verdict | When | What follows |
|---|---|---|
| INVALID | a line is missing, duplicated or incomplete, or more than 1% of its fits failed | fix and rerun the same plan |
| STOP_TEST | excess false positives in any scenario with correct labels | the test needs repair before real counting |
| NO_POWER_IN_GRID | no scenario with correct labels passes at any strength | not feasible at the tested strengths; look at the design or a larger set before real counting |
| FIX_LABELS | excess false positives under a label or clone error | bound that error before real counting |
| NONMONOTONE | scenarios with correct labels pass at some strength, but none holds at all higher ones | find out why before real counting |
| NARROW | only easy scenarios are feasible | measure the real conditions first |
| CONDITIONAL_FEASIBILITY | at least one hard scenario is feasible too | the path can pass if train reaches the listed gain, on the stated conditions |

No verdict closes the question or approves the real count. Both stay Bence's decision.

## Known limits

- Culture label errors and the share of merged clones are not known. The scenarios bracket them; they don't measure them.
- Train and A+B share donors and libraries. The result does not speak for new donors.
- The carrier count here is clones with two or more recorded types.
- Each scenario uses one fixed pairwise setting, so the numbers hold for those settings.

## State of the script

A wiring test passed (17 s) on an earlier version. The current version has **not been run or linted**: the scope guard blocks every command that names this script until it is registered. First actions after approval: lint, wiring test, cost measurement, sampler check, then the 100 lines.

A probe with three replicates in some cells was run before the rules were written. It gave the cost estimate and showed 233 to 284 carriers in the hard scenarios, below the minimum of 300. It is not a result.

## Registration text (for the log, if approved)

- **Pre-flight:** unit = clone; readout = share of made-up clone sets that pass the registered path; used data first: none needed; power: this is the power check; exposure: none; cortical_clone A/B/C sealed.
- **Serves:** C12 CLOSED (LEAD-1216, the size check that was missed when Amendment 4 moved to macaque cells). Script: lead1216_sizecheck.py.
- **Compute:** GitHub Actions, the sampler check first, then 100 lines from `--list`.
