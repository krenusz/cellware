# LEAD-1216 Amendment 17: one exploratory run on the human training clones

In force once committed. 2026-12-26, Bence: "Yes, run it on the human training clones".

That answered: "Run the same three-way test on the human training clones, reading the authors' cell types for those clones from the same public file, and lift the label stop for this one exploratory run?"

Everything not changed here is as in `PREREG_LEAD1216_A16.md`, sections 1 to 8, with "donor" for "animal". The script is `lead1216_a17.py`. The Amendment 16 script and its results do not change.

## 1. Why, and status

- The macaque run (445 scoring clones) found no three-way signal and could have missed a gain of about 0.008 nats per cell. The same file holds about 8 times as many human training clones.
- The human clones were set aside on 18 and 19 December only because our own labeller needed raw reads. The authors' labels do not need them.
- **Exploratory.** The result is a lead, not a confirmation. No look follows from it without a separate approval.
- **Label stop lifted for this run only.** Nothing public shows that the `predictions` labels were made without clone information. This is stated next to every result.
- **Scope.** Train rows of `cortical_clone` only. A, B and C stay sealed and unspent. No oracle call.
- **Exposure before this text:** the macaque result; registered human clone counts; library sizes; 11 label levels in the whole file. No label value of a human clone, and no statistic on one, has been seen in this line.

## 2. Data

1. Registered join without the donor rewrite, train mask, HTTP ranges, same public file.
2. Units: clones in the clone index with at least 3 cells in the merged table. This count must be 3,575 before any species filter. Otherwise stop.
3. Then keep cells with species human and clones that still have at least 3 cells. The number lost is reported. If more than 1% of the clones are lost, stop.
4. **Layout step first, without labels.** It reads no label column. It writes aggregate counts only: clones per donor, stage, library and target, the clone size table, the coding below, and a SHA256 of the sorted layout rows. The file is committed before any label is read. Every later step must reproduce it.
5. Labels: as Amendment 16 (null labels dropped, at least 3 labelled cells, levels coded by sorted name).

## 3. Coding of covariates, fixed before the layout is seen

- **Donor:** the clone table's `batch` with its `stage`, one level per pair, sorted by name. Donors with fewer than 20 eligible clones are pooled into one level, "small donors". If that pool has fewer than 20 clones, it is merged with the smallest donor that has at least 20.
- **Stage:** the clone table's `stage`. The small-donor pool has its own stage level.
- **Library:** the merged table's library with most cells of the clone; ties go to the first by name. Libraries with fewer than 20 clones are pooled by the same rule.
- **Target:** non-targeting is the reference. Targets with fewer than 20 clones are pooled into "other targets". A pool of fewer than 20 stays as it is.
- Each factor drops its first level. No other column is dropped. The baseline penalty handles overlap between factors, as in Amendment 16.
- Both models have donor-specific pair offsets, penalty 10, on an orthonormal sum-to-zero basis over the donor levels.
- If fewer than 2 donor levels remain, stop.

## 4. Models, penalties and output

As Amendment 16: 20% tuning clones within each donor, penalty grid 1e-3 to 1e2, 5 folds grouped by clone, seed 0, 1% rare-level rule, 20,000 optimiser steps, a failed fit stops the run. Output order: structure, G with its uncalibrated interval, then the same checks. Per-donor and per-target checks use the coded levels. Donors are written as D01, D02, … by falling clone count.

## 5. Calibration

- Scenarios C1 to C7, the same seeds and set numbers (C1: 1,000; C2 to C7: 500 each; mixing: 100), the same reading rule and the same missed-effect formula.
- C4 and C5 draw one offset per donor level, centred over the donor levels.
- C6 (library offsets): one draw for every library within a donor that has at least two filled donor-library groups, centred within the donor. If no donor has two, C6 is left out and this is reported.
- C7: for each filled donor-library group, the deviation of its donor, stage and library baseline from the mean over donor levels, added once more. A donor counts as the mean of its groups.
- If the measured time makes 4,100 sets longer than 6 hours of wall time on the runners, C2 to C7 drop to 250 sets each. This is decided from timing only, before any calibration value is read.

## 6. Limits stated with every result

Train only; few donors; label provenance unresolved; the penalties and the fitted null come from the same donors; second species of the same data set, so not an independent replication of the macaque run.

## 7. Clarifications, fixed before the layout or any label was read

- The layout step has its own reader, which never opens the label column. The coding is frozen on the clones of section 2, step 3, before any label filter.
- A donor merged into the small-donor pool also takes the pool's stage level. Ties in size go to the first by name.
- Non-targeting is never pooled, whatever its count.
- C6 and C7 use the coded donor-library groups that occur among the scoring clones. C7 averages the groups equally within a donor, then the donors equally.
- If C6 is left out, it enters neither the largest p nor the missed-effect cutoff.
- Differences left inside the small-donor pool can resemble three-way structure. If the pool exists, G without it is read next to the main result.
