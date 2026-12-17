# Pre-registration: LEAD-1216-S1, higher-order sibling fate dependence (train only)

Status: APPROVED v5 2026-12-16 (Bence: "Pre-register it", then "Approve it"; Astra round 5: ready for approval). Binding for the train-only stages S1a-S1d. No sealed look is authorised by this document.

Serves: LEAD-1216-S1 (script lead1216_s1.py, estimator core lead1216_core.py)
Pre-flight: unit clone (cortical_clone seal); readout per-cell `predictions` label, clone-free provenance gated at S1a; used-data-first checked (C17-TCORT, QS3-CO1, 2026-12-13 rejection); power by simulation at S1d (A, with A+B reported); exposure train labels only, A/B/C counts via oracle; OA public (GEO, GitHub).

## Serves
LEAD-1216, the direction Astra picked on 2026-12-16 (EXPERIMENT_LOG "LEAD-1216"). Chapter question: does state beyond lineage and size predict fate? Here the question is whether sibling fates carry joint structure beyond pairwise.

## Preflight (H15)
- **Unit:** the clone, from the seal map `cortical_clone`. Clones are independent units, and cells within a clone are never counted as units.
- **Readout:** the per-cell `predictions` label, a reference-model prediction per cell. The provenance check (S1a) stops the lead if the label could depend on the clone.
- **Used-data-first:** this set was used before for instruction vs selection (C17-TCORT), clone size (QS3-CO1) and the stage reversal it was rejected for (2026-12-13). This is a different question, and the clone-own-cluster label is not used.
- **Power:** S1d, by simulation, for a look on A (with A+B reported as well).
- **Exposure:** train labels only. A, B and C give only unit counts, through the oracle.
- **OA:** the data are public on GEO and the code is public on GitHub.

## Question and interpretation
Within recovered lineage-barcoded clones, is the distribution of clone fate compositions better described with three-way terms than by the best pairwise maximum-entropy model? The pairwise model allows its couplings to change with clone size and its baseline rates to vary by batch and stage, and it adjusts for condition.

The test is whether a held-out cell's type is predicted better once three-way terms are added. A positive result means clone composition is not captured by a pairwise exponential family with these covariates, for example clones falling into distinct fate modes. It does not by itself show direct cell-cell interaction.

The result applies to recovered clones (≥3 labelled cells) only. Recovery selection cannot be removed, so it is stated as a limit.

## Data
- **Labels and join:** GEO GSE284197 `merged.h5ad` obs `predictions` (the label), `unique_clone` (the join key). Clone covariates come from `clones.h5ad`.
- **Eligible:** clones with ≥3 cells carrying a non-null `predictions` label.
- **Covariates:** log clone size N, donor batch, stage, and guide target as a factor (non-targeting is the reference level; there is no separate targeting indicator).
- **Rare levels:** inside each training fold, label levels with <1% of that fold's cells merge into "rare". The mapping is learned on the training fold and applied to its held-out fold.

## Model (a joint model by construction)
For a clone with N cells and label counts n = (n_1..n_K), the clone probability is proportional to the multinomial coefficient times:

exp( Σ_k h_k(x) n_k + Σ_{m≤l} J_ml(N) P_ml(n) /(N−1) + Σ_{m≤l≤k} W_mlk T_mlk(n) /((N−1)(N−2)) )

- **Pair and triple counts use falling factorials,** so a cell never pairs with itself and the three-way term carries no lower-order part:
  - pairs: P_ml = n_m n_l for m<l, and n_m(n_m−1)/2 for m=l;
  - triples: T_mlk = n_m n_l n_k for distinct labels; n_m(n_m−1)/2 · n_k when two labels match; n_m(n_m−1)(n_m−2)/6 when all three match.

- **Baseline h_k(x):** linear in batch, stage, guide target and log N.
- **Pairwise coupling:** J_ml(N) = J_ml + J'_ml · log N, with J symmetric by construction.
- **Three-way term:** W is fully symmetric by construction.
- **Identifiability:** sum-to-zero constraints over the label index for h, J, J' and W, with one reference level.
- **M2 vs M3:** M2 sets W = 0; M3 frees W.
- **Single-cell conditional:** the held-out cell's conditional given the other N−1 cells follows exactly from this joint, so the conditionals and the joint are consistent.
- **Fitting:** maximum pseudo-likelihood, which here is a multinomial logistic with these exact features, with an L2 penalty.
- **Tuning subset (no leakage into scores):** a random 20% of train clones (seed 0, stratified by batch) is set aside only for tuning. λ for M2 and λ for M3 are each chosen there by clone-grouped 5-fold CV, from the grid 10^{-3..2} (6 values), then frozen. G on train is scored only on the other 80% of train clones. The same frozen λ is used in S1b, S1d and the look.

## Primary statistic and test
- **Per-clone gain:** g_c = the within-clone mean, over cells, of the held-out log-score gain (M3 minus M2). Clones are held out by outer 5-fold clone-grouped cross-fitting, seed 0, on the scoring clones, so each clone is scored by models that never saw it.
- **G** = the mean of g_c over clones (clone-weighted). Its units are nats per cell.
- **Test:** one-sided one-sample t-test of mean(g_c) > 0 across clones, α = 0.05. One function, `g_test()`, implements it, and S1b, S1d and the look all call that same function.
- **No nested bootstrap.** Clones share fitted models within a fold, so the t-test's nominal level is not assumed. S1b checks the whole procedure's calibration directly at A size.

## Stages (any stop closes the lead with no look)
- **S1a, provenance and recount (Sonnet lane, then Opus adjudicates):**
  - Confirm from the deposited file and the authors' code that `predictions` uses no clone information. Stop if this stays unresolved.
  - Recount eligible clones with `predictions`. Stop if A < 501, taking the A count from the oracle.
- **S1b, null calibration (Actions):**
  - Fit M2 (frozen λ) on all train clones.
  - **A and B structure (oracle, counts only):** at S1a, the oracle returns the eligible clone counts per batch × stage stratum for A, and for A+B (used for the union power). These are covariates, not labels.
  - **Shared batch effects:** refit M2 within each batch on train. The between-batch variance τ² of the h and J coefficients is estimated by method of moments (the variance of the per-batch estimates minus their mean squared SE, floored at 0).
  - **Null sets at A size:** generate 2,000 null sets that match those A stratum counts, drawing clones with replacement from train within each stratum (real sizes and covariates).
    - Each null set replaces the fitted batch deviations with simulated offsets drawn from N(0, τ²) and keeps the population baseline. The offsets are shared by all clones in that batch, which builds residual within-batch dependence into the null without counting batch heterogeneity twice.
    - The offsets are drawn in the constrained (sum-to-zero) parameter space: draw them, then project onto the sum-to-zero constraint over the label index.
    - Labels come from the perturbed M2 joint by a Gibbs sampler on each clone's counts.
  - **Draws:** each set uses one draw, the state after 200 burn-in sweeps from a random start; there is no thinning.
  - **Convergence pilot:** on 50 sets, run 4 independent starts (observed, uniform, and two random) for 400 sweeps each. Split-R̂ on per-clone label counts over sweeps 201–400 must be ≤1.01, else stop.
  - Run the full pipeline on each set: rare merge, frozen λ, cross-fit and `g_test()`. Stop if FPR > 0.05; also report its Monte Carlo SE.
- **S1c, train effect:**
  - Report G, its 95% CI and its p on train.
  - Recompute G excluding 3-cell clones.
  - Recompute G with J'_ml = 0 removed from M2, as a check of how much the size-dependent coupling matters.
  - **Train confound battery** (program.md, 11-14b): recompute G within each batch, within targeting vs non-targeting clones, and by tertile of recovered fraction (labelled cells / clone size). Also report G net of the label-shuffle null mean, with labels shuffled within batch across clones. All are reported; no extra stop.
  - Continue only if p < 0.05, G > 0, and G excluding 3-cell clones > 0.
- **S1d, power (H26 with the decision-18 shrink):**
  - Simulate from M3 fitted on train, with W scaled so that the expected G equals 0.5× the train G.
  - Use the same Gibbs sampler, set construction (A stratum counts, then A+B), batch offsets and draw rule as S1b, with 1,000 replicates.
  - Each replicate runs the full pipeline and gives a one-sided `g_test()` p-value, transformed as z = Φ⁻¹(1 − p). Power comes from `sim_power` on these z values with null_sd = 1 and α = 0.05 (program.md, the power rule), so the rejection rule matches `g_test()` exactly.
  - Report power at n = the oracle A eligible count, and at A+B.
  - MDE80 is reported in G units (the smallest scaled G with power ≥0.80).
  - Continue only if power ≥0.80 at A with the half-train effect, so MDE80 ≤ 0.5× the train G.

## Look plan (not authorised here)
If S1a-S1d all pass, a later approval may unseal A only, with B and C staying sealed (H13). The A look uses the frozen λ, the same pipeline and the same t-test. A confirms only if p < 0.05 and G > 0.

## Compute
- **Fit counts:**
  - Per data set: 5 outer folds × 2 models = 10 penalised multinomial fits on about 10k cells (train) with at most ~300 features.
  - S1b: 2,000 sets → about 20k fits plus Gibbs.
  - S1d: 1,000 replicates → about 10k fits per scaling, with up to 6 scalings.
- **Before dispatch:** benchmark one set locally on synthetic data only (not real data); continue if ≤5 s per set. Then run S1b and S1d on GitHub Actions through sweeps/ and run_sweep.sh, with `--guard` early stop on the FPR rule.

## Code ownership
- **Opus** writes the estimator core: the feature map, the joint, the Gibbs sampler and the selftest on synthetic data with known W.
- **Sonnet** writes the data loader, the oracle counts and the sweep wiring to this spec, and runs the stages.

## Not part of this test
Whether the higher-order gain differs by perturbation. That is a separate hypothesis, which would need its own novelty, H22 and power gates.

## Amendment 1 (APPROVED 2026-12-17, revision 1; Bence: "Approve it"; Astra round 13: ACCEPT; in force for S1b)

Changes only the S1b convergence pilot rule. Everything else in v5 stands, including the 200-sweep burn-in and the one-draw rule for the 2,000 null sets.

- **Why:** the v5 rule checks per-clone label counts over sweeps 201–400 (200 draws per chain). That fails for three reasons.
  - **Multiplicity floor:** split-R̂ has a sampling floor. On synthetic iid chains (perfect mixing), 4 chains × 200 draws × 3,600 statistics × 50 sets fail ≤1.01 in 100% of sets (median max R̂ 1.015). With 2,000 retained draws they fail in 0% (median max 1.0015). Per-clone counts give about 20,000 statistics per set, so the v5 rule would stop the lead whatever the sampler does.
  - **Zero variance:** per-clone counts of rare labels are often constant within a chain, which leaves R̂ undefined.
  - **Wrong target:** per-clone counts do not track the pair and triple structure that the test depends on (Astra round 6).
- **New rule:**
  - **Pilot:** 50 sets, 4 starts as in v5 (observed, uniform, and two random), each run for 2,200 sweeps.
  - **Statistics:** per batch, the clone totals of
    1. label counts n_k;
    2. scaled pair counts P_ab/(N−1), for a ≤ b;
    3. log-N-weighted scaled pair counts P_ab·log N/(N−1), which track J′;
    4. scaled triple counts T_abc/((N−1)(N−2)), for a ≤ b ≤ c.
  - **Label mapping:** the statistics use one rare mapping, frozen across all chains and sets. It is the train mapping used for the S1b M2 fit.
  - **Check 1, mixing:** split-R̂ (each chain halved, 8 half-chains) over sweeps 201–2,200. Every statistic in every set must have R̂ ≤ 1.01.
  - **Check 2, burn-in (production draw at sweep 200):** one rule applies to the production draw and to each of 80 pseudo-production draws (sweeps 401, 411, …, 1,191). These are at least 500 sweeps before the late window 1,701–2,200.
    - **Dense and sparse statistics (Astra round 9):** per set, a statistic is SPARSE if its late window (4 chains × 500 draws) sits at its modal value in ≥ 95% of draws, otherwise DENSE. The class is fixed from the late window alone, before any production or pseudo draw is scored. Values are kept in float64 and rounded to 9 decimals, so equal totals summed in a different order count as equal.
    - **D_t (dense):** for each dense statistic, take the draw's standardised deviation from that set's late mean and SD, pooled over the 4 chains. Average it over the n_s set × chain cells where the statistic is dense. D_t = max_s |√n_s · mean_s|, keeping the joint dependence across statistics.
    - **M_t (sparse, two-sided):** the number of (set, sparse statistic, chain) cells whose value at draw t differs from the late mode, minus the expected number, 4 × Σ(1 − modal occupancy). M_t is the absolute value, so too few departures (chains stuck at the mode) count as well as too many. Production and pseudo draws are counted the same way.
    - **Q_t (label totals, Astra round 11, revision 1):** Q_t = Σ_{s∈L} z_st², where z_st = √n_s · mean_s is the D-scale standardised deviation of statistic s at draw t, and L is every batch-label total n_k (all K labels, every batch) with n_s > 0 dense cells. No selection by label or direction. Why: a shift spread over many label totals is diluted in the max D over about 4,300 statistics (A-size validation, planted bias failed 2 of 30) but adds up in Q.
    - **Score:** for each of the 81 draws, u_D(t) is the share of the 81 with D ≥ D_t, u_M(t) the share with M ≥ M_t, u_Q(t) the share with Q ≥ Q_t (ties count as ≥ for every draw), and T(t) = min(u_D, u_M, u_Q).
    - **Pass:** T(production) ≥ the lower empirical 5% quantile of T over the 80 pseudo draws (numpy `method="lower"`). This is an empirical diagnostic: pseudo draws are autocorrelated, so no exact 5% level is claimed.
    - **Report:** the lag-1 autocorrelation of D, M and Q across the pseudo draws, u_D, u_M and u_Q at the production draw (which component sets T), and the share of sparse statistics.
  - **Stop:** if either check fails.
  - **Zero variance in check 1:** a statistic with zero within-chain variance gets R̂ = 1 if all chains hold the same value, and R̂ = ∞ (fail) if they are stuck on different values.
  - **Code:**
    - `lead1216_core.PilotSet` streams the moments, so full traces are never stored.
    - `lead1216_core.pilot_gate` makes the decision (test_pilot_streamed_rhat_equals_split_rhat, test_pilot_gate_stationary_vs_biased, test_gate_draw_stats_match_direct, test_pilot_diffuse_label_shift_caught_by_q, test_pilot_too_few_departures_fails, test_pilot_float_noise_counts_as_constant).
  - **Synthetic validation**, so far descriptive only:
    - Before the symmetric mismatch rule (results_lead1216/gate_validation.json; K 4, 300 clones, 3 batches, 132 statistics, 50 sets per gate):
      - Stationary chains: passed 28 of 30 gates. These overlap (drawn from a pool of 150 sets), so they are about 3 disjoint gates.
      - Production draw at sweep 1: failed 3 of 3 gates on check 2, with check 1 passing (D 8.9 against a cutoff of 3.4).
      - Slow mixing (J_aa = 6): failed on both checks (max R̂ 3.07).
    - Sparse-label check with the dense/sparse rule (results_lead1216/gate_validation_sparse.json; K 6, 300 clones, 3 batches, 2 rare labels, 6 disjoint gates, stationary + production at sweep 1 + planted bias of 0.3 late SD on the common-label totals): stationary passed 6 of 6 (median D_prod 2.90 against a median pseudo 95th percentile of 3.77; before the split the pseudo cutoff was 11–44); production at sweep 1 failed 6 of 6 (median D 5.70); planted bias failed 6 of 6 (median D 6.12); check 1 passed in all 18. Median sparse share 21%; median lag-1 autocorrelation D −0.005, M −0.02.
    - No false-fail calibration is claimed until disjoint gates at A size and sparsity are validated.
  - **A-size validation (required before Bence's approval of this amendment; frozen before dispatch):**
    - Script `lead1216_gateval.py` (needs Bence's OK to add): K 11 (8 common labels, 3 rare at about 0.9% of cells), 1,789 clones, 10 batches, guide factor with 8 levels, per-batch baseline offsets (SD 0.3 on each label), W = 0, 4,290 statistics; 50 sets × 4 chains × 2,200 sweeps per gate; 30 disjoint gates (one Actions line each, seeds 20261216 + 1000·(g+1) + i), plus one summarise step.
    - Arms on the same chains. Gating: stationary (production at sweep 200), production at sweep 1, planted bias (+0.3 late SD on every common-label total at the production draw; a strong positive control, since √n_s is capped at √200 and the shift moves each affected standardised statistic by about 4.2). Descriptive only: +0.1 late SD on every common-label total, and +0.3 late SD on one common label's total. The planted shifts are diagnostic injections: moving label totals in one direction breaks the fixed per-batch cell totals.
    - **Integrity:** the summary requires exactly gate IDs 0–29, each with the frozen configuration, and exits nonzero if acceptance fails.
    - **Scope of the claim:** calibration holds for this synthetic generator (pairwise model, baseline batch offsets, sizes 3 + Poisson(2.3) capped at 23); it is not claimed for other structures.
    - **Acceptance (all required):** 30 gates complete; stationary fails ≤ 3 of 30; production-at-sweep-1 fails ≥ 27 of 30; planted bias fails ≥ 24 of 30. Descriptive only: 0 of 30 stationary fails still leaves a one-sided 95% upper bound of about 9.5%.
    - **If acceptance fails:** the amendment is not put to Bence as is; the rule goes back to Astra with the numbers. No S1b simulation runs in the meantime.
    - **Result (run 50026575941, 2026-12-16, D/M rule):** FAILED. Stationary 1 of 30 fails, production at sweep 1 28 of 30, planted bias 2 of 30 (needed ≥ 24); descriptive +0.1 SD 1 of 30, one label 2 of 30. Check 1 passed everywhere (max R̂ 1.0033). Astra round 11: dimension dilution (planted D rose in 29 of 30 gates but stayed below the pseudo 95th percentile in 21 of 30), so Q was added (above). Those 30 gates are spent for calibration and are not reused.
  - **A-size re-validation (revision 1, frozen before dispatch):**
    - Same script, generator, model seed (20261216), five arms and acceptance (stationary ≤ 3 fails, production at sweep 1 ≥ 27, planted bias ≥ 24, all of 30), with check 2 = min-p over D, M and Q.
    - 30 fresh gates with set seeds 21261216 + 1000·(g+1) + i, disjoint from the first validation; the configuration records `set_seed0` and `rule` "D_M_Q", so first-validation gate files fail the configuration check. Output `results_lead1216/gateval2/`.
    - **Report:** fails per arm, the one-sided 95% Clopper-Pearson upper bound on the stationary false-fail rate (for example 0 of 30 gives 9.5%, 3 of 30 gives 23.9%), per arm how often each of D, M, Q sets T, median u per component, median Q against the pseudo 95th percentile, lag-1 autocorrelations.
    - **If acceptance fails:** back to Astra; no third validation is run without a new frozen revision. No S1b simulation runs in the meantime.
    - **Result (run 50037783727, commit 105631d, 2026-12-17):** PASSED (gate_validation_A2.json; 30 gates, IDs and configuration OK). Fails of 30: stationary 2 (≤ 3), production at sweep 1 30 (≥ 27), planted bias 30 (≥ 24); descriptive +0.1 SD 30, one label 30. Check 1 failed in 0 stationary gates. Astra round 13: ACCEPT.
      - **Uncertainty:** stationary false-fail estimate 2/30 = 6.7%, one-sided 95% Clopper-Pearson upper bound 19.5%. Both stationary fails came from check 2, one set by D and one by M, neither by Q.
      - **Sensitivity limits:** Q set T in all 30 gates of every injected-bias arm. The injections are systematic label-total shifts that break the fixed per-batch totals; they show sensitivity to that kind of departure, not to every realistic convergence failure.
      - **Calibration scope:** median stationary Q 108 over 110 label totals and median pseudo 95th percentile 136, close to a χ² with 110 degrees of freedom. This is descriptive only: label totals are correlated, so the rule keeps empirical ranks and no χ² reference is used. Calibration holds for this synthetic generator only (above).
      - Lag-1 autocorrelation across pseudo draws (median): D −0.04, M −0.005, Q −0.01. Median sparse share 15%.
- **Compute (synthetic A size, K 11, 10 batches):**
  - Gibbs: 0.69 s per 200 sweeps.
  - Summaries: 3.5 ms per sweep.
  - Total: about 49 min for 50 sets × 4 chains × 2,200 sweeps on Actions (benchmark_core.json, pilot_amendment1). Measured with the full pilot bookkeeping (late window, three arms): about 195 s per set on one core of this PC, so about 41 min per gate on a 4-core runner.
- **Code:** `lead1216_core.chain_stats` computes the statistics (test_chain_stats_matches_loops). `split_rhat` and `PilotSet.rhat` apply the same zero-variance rule (test_rhat_stuck_chains).
- **Implementation clarification (not an amendment, Astra round 7):** if g has zero variance across clones (for example, only one label survives), `g_test` returns p = 1 and counts it as a non-rejection. Every replicate stays in the FPR denominator (test_g_test_zero_variance_is_non_rejection).
