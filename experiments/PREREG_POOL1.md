# POOL1: B-first look, pooled with QS4-D3 only if needed (FROZEN 2026-12-09, Bence: "go"; nothing read)

Origin: Bence 2026-12-09 "go forward" on pooling the two near-misses, then "make fixes" (advisor review). Approval covers design only. Any look spends chspctrack:B (parked by Bence, QS2-R1) and possibly celltag_reprog:C (last partition), so it needs a separate OK by name.

Disclosure: deviations from the QS5-H1 entry: the reliability estimator is split-half on the log scale, not the dispersion proposal there; C7-S7c's regularisation C was tuned with the condition feature, which is now dropped from the predictor. Written after both arms' power numbers and arm C's train result (r_p 0.637) were known. No B or C value was read.
Serves: the QS4-D3 / QS5 question (does early clone state predict later per-clone fate beyond early growth?), reserve search.
Novelty: partly (QS4-D3 partly, QS5-H1 partly).

## Claims
- B-alone look: "in human HSPC clones, day-3/5 state predicts day-10 fate class F beyond early clone size and condition" (QS5-H1's claim).
- Pooled look: "in at least one of the two systems, early state predicts later fate beyond early growth". It does not say both. z_B and z_C are reported next to Z. If Z passes mainly on z_C, the claim carries arm C's caveat: "beyond growth unless day-3 size reliability is below about 0.2" (arm C's R_lo 0.26 fails the 0.6 bar that arm B must meet).

## Arm B (chspctrack), full spec
- Units: as in c7s7_confirm.select_hspc U1 (clones with >= 2 day-10 fate cells and early features), train only via partitions.train_only("chspctrack").
- Fate class F: the class with the most day-10 cells on train labels, named in step 1 before any r_p. Readout: fraction_F = per-clone day-10 fraction in F.
- Predictor p: out-of-fold P(F) from the model and folds of c7s6_hspc.cv_gain (c7s3_carrier.fit_model, c7s6_hspc._fold, 5 folds, C as chosen by C7-S7c, not re-chosen), with the same early RNA features (c7s7_confirm._hspc_features). Exact rule: with feature matrix X and day-10 count matrix K, in each fold k, m = fit_model(X[fold != k], K[fold != k], C) and p[te] = the column of m.predict_proba(X[te]) for class F, mapped through m.classes_ as in cv_gain (P(F) = 1e-6 if F is absent from m.classes_). The condition one-hot is NOT a feature.
- Early size s: count of clone cells at day <= 5, log1p.
- Condition control: p, fraction_F and s are each ranked within stratum (experiment x condition, mid-ranks scaled to [0,1]) before the statistic. Condition alone cannot then make a pass.
- Statistic: qs4d3_size.partial_spearman(p, fraction_F, s) on the within-stratum ranks.
- Reliability R (log1p scale, matching s and N2, where R = corr(s, latent growth)^2): split each clone's early cells at random into two halves (the 50% harvest makes halves exchangeable), r_h = Spearman of log1p(half 1) vs log1p(half 2) within strata, pooled by unit count, then Spearman-Brown R = 2 r_h / (1 + r_h), median over 200 splits. R_lo = lower end of a 95% bootstrap over clones.
- Toy check (selftest, before any train number): skewed latent growth (lognormal, sd 1), true R defined as corr(log1p observed early count, latent log growth)^2 computed in the toy, targets near {0.3, 0.6, 0.8}, 50% thinning, the train strata sizes, and truncation to units with >= 1 early cell. The estimator must recover each R within 0.1, or step 1 stops with "estimator unfit".
- Growth-only null N2: copy of the QS4-D3 rule. sim/calibrate/null_dist from qs4d3_size on the real train day-10 counts. R = R_lo. target_rho = largest |end| of the 95% CI of rho(s, fraction_F). c = min(1, largest |end| of the 95% CI of rho(p, s) / sqrt(R_lo)). 10000 draws. Draws resample train late counts within the merged stratum; each draw keeps the real stratum labels and goes through the same within-stratum ranking as the observed statistic.
- Small strata: a stratum with fewer than 8 units (on train; on B, fewer than 4) is merged with the other condition strata of the same experiment; if still too small, with the experiment's other strata, so ranking runs per experiment. The merge map is fixed on train counts only, in step 1, and applied to B unchanged; a B unit in a stratum with no train units is ranked with its experiment's pooled strata. No B row is read before the look.
- Look rule (B): model refit on all train U1 units (same features, C); P(F) predicted for B units; same within-stratum ranking and statistic; one-sided p against N2 built on B-sized resampled train counts (k+1)/(n+1), 10000 draws. B-alone pass: p < 0.05 and N1/planted/condition-only selftests held. No other QS4-D3 flag is used.
- Selftest arms (must hold before any train number): N1 rejection <= 0.08; planted arm rejects; condition-only arm (fraction depends on stratum only, p from the stratum; merge map applied) rejection <= 0.08. Spread stop (as QS4-D3): if more than 60% of units share the modal fraction_F, step 1 stops (no spread).

## Arm C (celltag_reprog), as frozen in QS4-D3
- Statistic and null unchanged from qs4d3_size train (n_C 104 projected).
- In the simulation, arm C is drawn by a new script that imports qs4d3_size (frozen, not edited) and runs its pseudo-look routine (200 refits at n_C, shrink 0.90, N2 at n_C: mean 0.41, sd 0.087), not set to a fixed power. Step 2 re-runs `qs4d3_size.py train` on celltag_reprog train (a logged train re-read, no new exposure) and keeps the 200 pseudo-look r_p values. If its power is not 0.505 +/- 0.05, step 2 stops (arm C not reproduced) and only the B-alone branch remains.

## n for arm B
- n_B = 121, the logged B count of this unit (QS2-R1-P1, partitions.chspctrack prior_exposure; same definition as C7-S7c U1). No new B read. The weighted 76 belongs to the gain statistic and is not used here.
- Simulated late counts for B = train day-10 counts resampled to n_B.

## Combination (pooled look only)
- Per arm: one-sided p against its own N2, p = (k+1)/(n+1) with n = 10000 null draws; z = Phi^-1(1 - p) (max about 3.7).
- Stouffer, equal weights: Z = (z_B + z_C)/sqrt(2); reject at Z > 1.645 (one-sided alpha 0.05).

## Steps (H19: 3)
1. Train-only step on chspctrack train (Sonnet lane, script written to this spec plus selftest, reviewed by Opus before dispatch). Stops: toy check fails; any selftest arm fails; R_lo < 0.6; train r_p CI includes 0.
2. Power simulation (2000 sims; arm B pseudo-looks at n_B with shrink 0.60 = A/train G_early on this set (C7-S7c: A 0.398 / train 0.661; test_ledger and selection/C7-S7c.json), arm C as above).
   - If B-alone power >= 0.8: look on B only. celltag_reprog:C stays sealed. This look is QS5-H1's look and closes the QS5-H1 row.
   - Else if pooled power >= 0.8: pooled look on B + C. This closes QS5-H1 and QS4-D3 rows with POOL1.
   - Else: close POOL1, no look. B and C stay sealed.
3. Look via oracle, only after Bence's OK by name; the look function is registered in test_oracle.py to this spec (and reviewed) before any look.

## Forecast
- The likeliest outcome is a stop at step 1 (R_lo < 0.6) or step 2, with B and C unspent. Arm B needs about 0.6 beyond-growth power for the pooled test. The logged ceiling is 0.49-0.58 at the cautious readings, and that is for the whole gain on another statistic.

## Known weaknesses
- celltag_reprog passed the same design-level reliability rule and then measured R_lo 0.26, so arm B may share that weakness.
- Different systems and readouts: Z is a global test, not an effect size.
- Asks still to come, each by name: freeze and commit (this file), push, the Sonnet-written script and its selftest, dispatch.

## Amendment 1 (2026-12-09, before any read)
- Small strata: the "on B, fewer than 4" clause is void. The merge map is fixed on train counts only (threshold 8) and applied to B unchanged, as the next sentence says.
- Script: `pool1.py` (stages `selftest`, `train`, `power`; the look is added to test_oracle.py later, per step 3).

## Amendment 2 (2026-12-09, before any read)
- N1 and planted arms: qs4d3_size.sim arms "N1" and "planted" and qs4d3_size.arms (1000 N1 reps, 200 planted reps), with the planted effect exactly as defined there; run on the merged strata with the same within-stratum ranking. Planted rejects = rejection rate >= 0.8.
- Step 1 stops, full list: toy check fails ("estimator unfit"); any selftest arm fails (N1, planted, condition-only); spread stop (> 60% of units at the modal fraction_F); R_lo < 0.6; train r_p CI includes 0.
- The line "Asks still to come ... freeze and commit (this file)" is stale: freeze done (2d41ca4, a5dcc34). Remaining asks: push, the Sonnet-written pool1.py with selftest, Opus review, dispatch.

## Amendment 3 (2026-12-09, before any read; records choices made while writing pool1.py)
- Merge reading: per experiment, strata with < 8 train units go to "<exp>|merged"; if that pool is still < 8, all the experiment's strata go to "<exp>|ALL". A label with no train stratum is ranked in "<exp>|ALL". Strata are "<experiment>|<condition>" labels; the script stops if a label lacks the experiment.
- Reliability split: each early cell goes to one half by a fair coin flip (binomial 0.5 per unit); median over 200 splits. CI: bootstrap over units, 1000 reps x 20 splits, 2.5th percentile = R_lo.
- Toy check: scored on the mean of 20 toy reps (50 splits each) per target R (0.3, 0.6, 0.8), |mean est - mean true| <= 0.1. It tests bias only; variance is carried by R_lo.
- Selftest arm inputs (before any train number): synthetic late counts uniform 2-20, R 0.6, target rho 0.3, mean fraction 0.3, c = min(1, 0.3/sqrt(R)). The condition-only arm draws its effect per raw experiment x condition label and ranks on merged strata.
- Arms are run again at the train calibration (R_lo, a, b, c); N1 > 0.08 or planted fail stops step 1.
- Planted passes only if rejection >= 0.8 AND clears_3x_penalty (as in qs4d3_size).
- Calibration with no separable b on the grid stops step 1 ("not separable"). This adds to the step 1 stop list of amendment 2.
- Train r_p CI: bootstrap over units on within-stratum ranks fixed once on the full train set.
- Train unit count must equal the logged C7-S7c train n (265), or the stage exits.
- Arm C: qs4d3_size.stage_train is re-run unchanged; its 200 pseudo-look r_p and calibration are captured by temporary patching (restored after), its result file is not rewritten; it must reproduce power 0.505 +- 0.05. Arm C null: 10000 draws at n_C under the original sim.
- Arm B: null at n_B = 121 with train stratum shares scaled to 121 (largest remainder), 10000 draws; 2000 pseudo-looks holding out 121 train units, refit on the rest, statistic x 0.60.
- Condition-only arm: logit = a + 1.0 x u (u ~ N(0,1) per raw label), prediction = u + 0.5 x N(0,1) noise, size as in the arms (reliability R), 400 reps; rejection = statistic above qs4d3_size.fisher_cut(n). Pass at <= 0.08.
- Train stage exits if its unit count or merge map differs from the selftest stage, or if n is not 265. These two exits are script errors, fixed by amendment before any rerun; they are not POOL1 stops.
- Pooled test: Stouffer equal weights via scipy combine_pvalues; critical value from power.py z_crit(0.05, one-sided).

## Amendment 4 (2026-12-10, after the selftest stop, before any train read)
- Trigger: run 48528962265 stopped at step 1, "estimator unfit" (toy est 0.00 / 0.40 / ~0.79 vs true 0.29 / 0.60 / ~0.80). No train R, r_p or other train outcome was computed or seen; the only real-data read is the train stratum sizes.
- Cause (toy only, seeds 1000+): the >= 1 early-cell cut forces the two halves to trade off. Without the cut the old estimator read 0.36 / 0.63 / 0.82. The yardstick (rank vs squared Pearson truth) and 1-cell units alone were ruled out.
- Candidates tried: old estimator (fail); dropping units with 1 cell (fail, -0.42 r_h at 0.3); count-scale moments (miss 0.11 at two targets, ignores the cut); first-half >= 1 subset (adopted).
- Change: r_h is scored only on units whose first half has >= 1 cell; everything else as frozen (log1p, within-stratum Spearman pooled by count, Spearman-Brown, r_h <= 0 gives 0, median over 200 splits). It feeds R, the R_lo bootstrap, and through R_lo the calibration, arms and N2. Arm C (QS4-D3) keeps its frozen numbers.
- Toy check unchanged (targets 0.3 / 0.6 / 0.8, tolerance 0.1, truncation kept). Dev seeds: +0.02 / +0.02 / +0.01. Second latent shape (gamma, Poisson given latent): +0.02 / +0.04 / +0.03.
- Known limit: a persistent clone-level factor that is not growth (extra between-clone noise shared by both halves) inflated the estimate by about 0.2 in a toy, so R_lo can read high there and the 0.6 gate can wrongly pass. Split-half measures repeatability, not growth itself.
- Registered check, local runs (Opus, toy only): one seed +0.08 / +0.04 / +0.01; 24 seeds pass 21/24 at 0.3 (mean +0.08, max +0.14), 24/24 at 0.6 (mean +0.03), 24/24 at 0.8. At 0.3 the estimator reads high (the wrong-pass direction), and about 1 run in 8 fails the 0.1 tolerance.
- A fail on the rerun is a stop ("estimator unfit"); no reseeding.
- Rerun: selftest only (sweeps/pool1_selftest_2026_12_10.txt). Train and power each need a new OK.
