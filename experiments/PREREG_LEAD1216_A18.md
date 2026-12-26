# LEAD-1216 A18: does the human lead survive its ordinary explanations?

Bence (2026-12-26), asked to allow a second read of the same labels for three checks with A/B/C closed: "be sure this read, run a novelty check and after go forward".
Exploratory and post hoc: the checks were chosen after seeing A17. Frozen A17 layout, same human training clones, 'predictions' labels, tuning and scoring split, folds and penalties (1.0 and 1.0). A/B/C stay closed. Every gain is judged against its own refitted null, never against zero.

## Novelty (2026-12-26)
Exact claim not found in any tissue. Known in kind: lineage motifs tested beyond pairs on reconstructed trees (10.1016/j.devcel.2024.01.017); composition-defined clone classes in the source paper (10.1038/s41586-025-09997-7, Fig. 3f, five clusters). What would be new: a held-out gain of three-way terms in unordered clones that hidden classes do not reproduce.

## Common rules
A17's t, upper-tail plus-one p, failed-fit convention and frozen penalties throughout. Independent deterministic seed streams by check, omission, class count, start, fold and set index. Order of reading: F0, F3, F1, F2.

## F0. Longer sampling
200 C1 sets; t at 1,000, 2,000, 4,000 and 8,000 sweeps of the same chains.
Pass: p at 8,000 sweeps < 0.05 and the absolute difference in mean t between 4,000 and 8,000 sweeps is below 3 paired SE (zero difference passes). F1 and F2 use 8,000 sweeps. If F0 fails, stop and report that A17 fails the longer-sampling check.

## F3. Hidden clone classes (the deciding check)
- Model: each class has one categorical probability vector shared across clones; cells are independent given the class. Class membership: ridge softmax on the A17 baseline covariates (donor, stage, library, target, log size) plus intercept, unit ridge on non-intercept coefficients. Half-count smoothing per class and label.
- Fit: EM, 10 random starts, best penalised objective. Stop at relative change below 1e-8, at most 2,000 iterations. Discard unconverged starts; stop if none converges.
- C from 1 to 12, chosen by summed held-out conditional cell log score over the 5 folds inside the tuning clones only; ties favour the smaller C. For each predicted cell, class probabilities are inferred from the other cells of the clone only.
- (a) Fit the generator on all scoring clones with the original unmerged labels. Draw one class per clone, then its cells. 500 sets at the chosen C and 500 at C = 5 (descriptive; reused if equal), each scored with the full A17 M3 minus M2 gain, rare mapping inside each fold as in A17.
- (b) Delta = mean over clones of the held-out conditional score per cell, M3 minus class model at the chosen C, same folds and same rare mapping, with clone-level paired SE. Adequacy guard: passes if Delta <= 0, that is, the class model predicts real cells at least as well as M3.
- Reading at the chosen C. p >= 0.05 and guard passes: hidden classes are enough; the claim becomes "a few hidden clone classes", known in kind. p >= 0.05 and guard fails: inconclusive. p < 0.05: the fitted classes do not reproduce the gain. No outcome identifies biological progenitor classes.

## F1. Donors
Remove each of the 8 donors in turn from the scoring clones; the others keep their folds. Donor offset basis rebuilt over 7 donors, baseline coding and penalties frozen. For each omission: refit, then 500 C1 sets from its own refitted pair model.
Robust to every single-donor omission if all 8 p < 0.05. Otherwise list the omissions that lose detection, with G and p. Losing detection does not prove dependence on that donor, because power falls too.

## F2. Clone size
Replace J and J' by four symmetric label-centred pair matrices for clone sizes 3, 4-5, 6-9 and 10 or more, each with J's penalty 1. Baseline log size, shared donor pair offsets (penalty 10) and one common three-way tensor stay. 500 sets from the corresponding fitted M2.
p < 0.05: the gain persists beyond size-dependent pairs. p >= 0.05: not distinguishable from them. Sign of G reported separately.

## Overall
The three-way lead stands if F0 passes, F3 has p < 0.05, F1 is robust and F2 has p < 0.05. Any other result is reported with the explanation it leaves open. No other analysis is added after the labels are read again. Limits of A17 section 6 apply.
