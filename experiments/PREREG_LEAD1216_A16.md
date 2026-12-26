# LEAD-1216 Amendment 16: one exploratory run on real training clones (macaque)

In force once committed. 2026-12-26, Bence: "Run macaque".

That answered: "Run the macaque test on the real training clones, reading the authors' cell types from the public file and lifting the 17 December stop for this one exploratory run?"

Kept in its own file because `lead1216_a14.py` pins the SHA256 of `PREREG_LEAD1216.md`. Everything not changed here stays as registered there, with Amendment 12 in force.

## 1. Question and status

In training clones, do clone cell-type compositions need three-way terms (M3) beyond the best pairwise model (M2)?

- **Exploratory.** The result is a lead, not a confirmation. No look follows from it without a separate approval.
- **Stop lifted for this run only.** S1a stopped because nothing public shows that the authors' `predictions` labels were made without clone information. That is still unresolved and is stated next to every result.
- **Scope.** Train rows of `cortical_clone` only. A, B and C stay sealed and unspent. No oracle call. Claims are limited to clones within these 4 animals.
- **Exposure before this text:** train clone sizes, animals, libraries and target codes. No label value or label statistic has been seen.

## 2. Data

1. Read with the existing train mask by HTTP ranges, as `lead1216_traintable.load` does, plus the `predictions` column for the same train rows.
2. Before any label filter the clones must reproduce the saved count table (555) and, as sorted layout rows, the layout SHA256 `70468991cd68485040063bdba2dc4beb96931723402c96981cc825e486a72c8e`. Otherwise stop.
3. Drop cells with a null label. Keep clones with at least 3 labelled cells. N is the number of labelled cells.
4. Order clones by clone key, in memory only. Label levels are the values seen in these cells, coded by sorted name.
5. Covariates are coded as in `lead1216_a12.Layout`: target (5 columns), animal (3), stage (2), library (4). No column is dropped.

## 3. Models and penalties

- M2 and M3 both have animal-specific pair offsets (Amendment 12). Offset penalty 10 for both, the value chosen on simulated data.
- **Tuning clones:** within each animal, a random 20% (rounded to the nearest whole clone; one generator with seed 0, animals in the fixed order E60, E75, E80-12, E80-19). The other clones are the scoring clones.
- Lambda for M2 and for M3 are each chosen on the tuning clones from 1e-3 to 1e2 (6 values) by 5-fold clone-grouped cross-validation, seed 0, with the offsets in both models. Score: summed held-out log-score over cells, as in `lead1216_core.tune`; ties go to the smaller value. Then frozen. A choice at the edge of the grid is reported.
- **Rare levels:** the registered 1% rule inside each training fold. Addition, fixed now: if the only rare level has no training cell in a fold, it is merged with the next rarest level in that fold.
- A failed fit is reported and stops the run. It is not repaired.

## 4. Output, in this order

1. **Structure:** number of label levels, null share, eligible clones per animal, cells per label code.
2. **Main result:** G, the mean over scoring clones of the held-out gain M3 minus M2 (5-fold clone-grouped, seed 0), its 95% interval and t. The interval is marked "not calibrated". No p-value is quoted from the t distribution, and the synthetic cutoff 0.8245 is not used.
3. **Checks, all reported, none a stop:**
   - G without 3-cell clones, per animal, for targeting and non-targeting clones, and by tertile of labelled cells / all cells. These are averages of the same held-out gains, without refitting.
   - G with the size-dependent pair term J' removed from both models.
   - G with one lambda for both models (the M2 value). This shows whether a gain comes only from different penalties.
   - G after shuffling labels between cells within each animal, 20 shuffles: mean and range. This is a floor check, not the null for the p-value, because it also removes the pair structure.

Public output holds aggregates only: label codes (L01, L02, … by falling frequency), no label names, clone ids, cell ids or rows per clone.

## 5. Calibrated p-value

Run after section 4 has been reported, whatever G is.

- Fit M2 at the frozen penalties on all scoring clones, with the rare rule applied to them. Simulate labels from it on the same clones (same sizes, covariates, order and folds). Score each set through the section 4 main analysis with the frozen penalties.
- Labels come from the registered Gibbs sampler: uniform random start, 1,000 sweeps, one draw. Mixing check: 100 C1 sets at 1,000 and 2,000 sweeps must give mean t values that differ by less than 3 Monte Carlo standard errors. Otherwise use longer runs, decided before any p-value is read.
- Scenarios C1 to C7 of the Amendment 12 test plan, section 4. C1: 1,000 sets. C2 to C7: 500 each. A set with a failed fit counts as t = infinity.
- p = (1 + number of sets with t at or above the observed t) / (1 + sets). Report C1 and the largest of the seven.
- **Reading.** Largest p below 0.05 and G > 0: a lead. C1 p below 0.05 but not all: a fragile lead. Otherwise: no three-way signal detected, reported together with the effect size that could have been missed.

## 6. Limits stated with every result

Train only; 4 animals; label provenance unresolved; the penalties and the fitted null come from the same animals.

## 7. Clarifications, fixed before any label was read

- Section 3, rare levels: the same merge applies if several rare levels together have no training cell in a fold.
- C4, C5 and C6 draw new offsets for every simulated set, projected and centred as in `lead1216_a12.truth`.
- C7, "baseline deviations": for each animal-library group, the sum of its animal, stage and library baseline coefficients minus the mean over the 4 animals (E60 counts as the mean of its two groups). That deviation is added once more.
- Seeds: calibration 28261216 + 100000 x scenario index + set index; shuffles 29261216 + i; mixing 30261216 + i.
- Tuning split: within each animal, `rng.permutation` of its clones in key order, the first rounded 20% taken, then key order restored.
- Rare-level ties: merge into the lowest integer code among the equally rare remaining levels.
- Scenario indices are 1 to 7 for C1 to C7. Set indices start at 0; ranges are half-open.
- Mixing: difference in mean t between 2,000 and 1,000 sweeps of the same chains, against 3 times the paired standard error of the 100 differences. Any failed fit in the mixing sets fails the check.
- Missed effect size, if no signal is detected: (c95 + 0.842) x SE, where c95 is the largest 95th percentile of t over C1 to C7 and SE is the observed standard error of G. It is a normal approximation of the G found 80% of the time, reported as approximate, next to the upper end of the uncalibrated 95% interval.
- G, SE and t use scoring clones only. Tuning clones never enter a mean, not even as zeros.
- Section 5, generating model: this replaces "rare rule" in the fit that generates simulated labels. M2 is fitted on all original levels that occur in the scoring clones, without merging. The rare rule is then applied inside each fold of each simulated set, exactly as in the observed run.
- Mixing, second condition: the share of sets with t at or above the 90th percentile of the pooled 200 values must also differ by less than 3 paired standard errors (a difference of 0 passes). Both conditions must hold.
- The p-value is called approximate: the simulating model is itself estimated from the scoring clones.
- First check to read after G: both models at the penalty of the pair model. If the gain disappears there, the three-way reading is materially weaker, and the report says so.

## 8. Change after the first run stopped (2026-12-26, approved by Bence: "go 1")

- Run 51947188844 read the labels and stopped with "M3 fit failed". No gain, tuning score or p-value was output or seen. Only the label counts in `structure.json` were seen.
- Likely cause, from simulated labels only: the optimiser's limit of 2,000 steps, at penalty 0.001. The run's log does not confirm it.
- Change: the step limit is 20,000 for every fit, observed and simulated. scipy's own limit of 15,000 function evaluations still applies and may be reached first. The models, penalties, grid, tolerances, seeds, splits and reading rules do not change.
- The stop rule of section 3 is lifted for this one rerun with this one change. A failed fit in the rerun again stops the run, and the optimiser's own message is now reported.
