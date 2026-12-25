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

## Amendment 2 (APPROVED rev 3 2026-12-17; Bence: "Yes, draft it", then "Approve, start R0"; Astra round 20: ready; route from Astra round 16; rev 1 applies Astra round 17, rev 2 Astra round 18, rev 3 Astra round 19)

Replaces the readout. S1a stopped the lead on the deposited `predictions` label: its provenance cannot be shown to be clone-free (EXPERIMENT_LOG, S1a STOP and rescue review). That stop stands for `predictions`. This amendment registers a new readout, clone-free by construction, before any statistic on it. Everything else in v5 and Amendment 1 stands unless changed below. A/B/C (cortical_clone) are sealed and unspent; no look is authorised here.

### Readout `ref_label`
Each cell's type comes from a frozen nearest-centroid classifier built only from an independent reference atlas.
- **Features are tracked by stable feature identifier, not by name. Everything below is saved with SHA256.**
- **Exclusion list:** fixed before any query expression is read, from design metadata independent of the deposited cell table:
  - lineage-barcode, vector and guide features;
  - the perturbation target features listed in the published guide-library design (the authors' repository at the frozen SHA, or the paper's design table).
- **Allowed sets:**
  - R_allowed = the reference features minus the exclusions.
  - D = R_allowed ∩ the query features. D comes from the query header only, with no expression values.
- **Marker set M0:** ranked on the reference alone, before any query intersection.
  - Data: build donors only, with each cell normalised over R_allowed.
  - Rule: the top 50 features per type by one-vs-rest difference in mean transformed expression, taking the union across types.
  - Ties: broken by ascending feature identifier.
  - M0 is frozen and is the denominator of the R4 overlap check.
- **Classifier features F:** M0 ∩ D. F is used for validation, the frozen object and labelling.
- **Per-cell transform (reference and query alike):**
  - exclusions are applied first;
  - the cell total is taken over D;
  - values are scaled to counts / total × 10⁴, then log1p, within the cell;
  - then restricted to F.
- **Classifier:** one centroid per reference type, the mean of transformed build-donor reference cells, centred by the build-donor feature means. A query cell, after the same centring, takes the type with the highest cosine similarity.
  - **Ties:** the lowest index in the frozen dictionary wins.
  - **Zero vector:** a cell whose total over D is zero, or whose centred vector on F has zero norm, gets a fixed fallback type, the most frequent build-donor type. The number of such cells is reported on train. A centroid with zero centred norm stops R3.
  - **No reject option:** every cell gets a label, so eligibility never depends on held-out expression.
- **Inputs:** one expression row and the frozen reference object. No clone ID, batch, guide, deposited label, latent coordinate (obsm) or graph is read, and nothing is fitted on the query.
- **Clone-blindness tests:**
  - Permuting or deleting every obs column leaves all labels unchanged.
  - A cell gets the same label alone as in any batch.
  - The labelling function's signature accepts only (row, reference object).
- **Eligibility:** clones with ≥3 cells in the merged file. This uses obs only and is unchanged from S0; covariates are unchanged. The recovered fraction for the S1c battery is recomputed under `ref_label` (labelled cells / clone size).

### Stages before S1b (any stop closes the lead with no look)
- **R0, reference choice (Bence approves):**
  - **Criteria:** published and open; same tissue and an overlapping developmental window; a different study with disjoint donors; a published cell-type dictionary with at least two levels; per-cell counts with donor IDs; size stated before download.
  - **Selection:** the lookup lane lists every candidate meeting the criteria, unfiltered. Opus ranks them and Bence picks.
  - **Frozen here:** accession, file, SHA256, both dictionary levels (fine, and the single predetermined fallback level) with the fine → fallback map. Stop if no candidate meets the criteria.
- **R1, sealed readers and structural recount:**
  - Register `cortical_clone` before any A/B/C count, with refusal tests:
    - in `sealed.py` HELDOUT_READERS, naming each reader script and function;
    - in `test_oracle.py` PARTITION_COUNTS.
  - Each downloaded file's SHA256 is verified against the frozen value before use.
  - Fix `lead1216_s1.py`: filter to train by default before decoding any obs category or expression row; no hard-coded target identifier; redacted printing. Add a refusal test showing that sealed rows cannot be decoded outside the oracle.
  - The oracle returns eligible clone counts per batch × stage stratum for A and A+B, from obs only. Stop if A < 501. The S1a counts, which were computed outside the oracle, are not used.
- **R2, expression provenance:**
  - **Pass condition:** affirmative evidence that links this deposited file's X to a documented matrix produced without clone information. Either the authors' code writes this file's X, or the methods or the deposit text name this file's X, and that matrix is raw per-cell counts or a documented per-cell transform of them, with no model correction, integration, denoising or imputation. Generic methods text that does not name this matrix is not enough.
  - **Documented transform:** it is inverted to counts before the registered transform is applied. The inversion must give non-negative integers exactly on train rows, or R2 stops.
  - **Supporting check only:** train rows are read (partition filter applied before decoding) to confirm that values are non-negative integers, or that they invert exactly to integers. Integers alone do not pass.
  - Stop if the evidence is missing or unresolved, even when the integer check passes.
- **R3, classifier built and validated on the reference only:**
  - **Feature sets:** M0 and F are formed as in the readout section (the query header is read, with no expression values), so validation uses the same features F as labelling. M0 is re-derived on the build donors of whichever split is used.
  - **Donor split:** half of the reference donors build the classifier and half test it. Seeds 0, 1, …, 99 are tried in order, and the first split in which every type at the level being scored has ≥20 cells on both sides is used. If none qualifies at the fine level, the fallback level is used. Stop if none qualifies there either.
  - **Markers, means and centroids** come from build donors only, by the rules in the readout section.
  - **Score:** balanced accuracy on the test donors.
    - Pass at the fine level if ≥0.70. Otherwise score the fallback level once, with its own split by the same rule. Stop if that also fails.
  - **Frozen object:** the build-donor object at the passing level (it is not rebuilt), with its SHA256.
- **R4, label train cells (Actions) and readout gate (H21):**
  - **Feature overlap:** stop if |F| < 0.70 · |M0|. This is fixed at R3 from headers and checked again here.
  - **Labelling:** train cells only.
  - **H21 items 1 and 4, reported from train:**
    - the label distribution;
    - the per-clone composition;
    - the carriers, defined as eligible clones with ≥2 distinct labels.
    - **Carrier sufficiency:** stop if fewer than 300 train carriers. Homogeneous clones also contribute to G through their conditional log-score differences, so this is a diversity safeguard, not a statement that only mixed clones carry G. The threshold is fixed here, before labelling.
    - **Reported at S1c:** per-clone gains g_c by composition class (homogeneous vs mixed) and their concentration (the share of G from the top 10% of clones).
  - **Rare merge:** <1% per fold, unchanged. At least 3 levels must remain on train, else stop. This is a conservative choice; three-way terms do not strictly need three labels.
  - **H21 item 3 (the statistic varies with the model), frozen now:**
    - **Generator:** the Amendment 1 rev 1 synthetic generator with K and frequencies from R4's full-train mapping, and the clone count equal to the train scoring set. That count is used directly; no further 20% tuning subset is set aside in the simulation.
    - **Arms:**
      - M2, with W = 0;
      - M3 along one W direction, at scales 0.5 and 1.0. The direction is built as follows: NumPy `default_rng(23261216)` draws independent standard normals over the full K×K×K tensor; the tensor is averaged over all six index permutations, each axis is projected onto the sum-to-zero subspace, and the result is scaled to unit Frobenius norm. The tensor's SHA256 is frozen before any simulation.
    - **Replicates:** 100 per arm, with seeds 24261216 + 1000·arm + i.
    - **Fit:** λ = 1 for both M2 and M3, then the full pipeline and `g_test()`.
    - **Pass:** each M3 scale beats M2 on G by a one-sided Mann-Whitney test at p < 0.01, and the median G at scale 1.0 is above the M2 95th percentile. Otherwise stop.
  - **Descriptive only, not gates:**
    - agreement with the deposited labels on train cells;
    - the within-clone identity rate against its within-batch permutation, as in S1a.
  - **Frozen here, with SHA256:** one full-train rare mapping (levels with <1% of all train cells merge into "rare") and its post-merge frequencies. These are used only by the H21 simulation and R5. Scoring in S1b–S1d keeps v5's fold-specific mappings.
- **R5, D/M/Q re-validation at the new dimensionality:**
  - **Unchanged from Amendment 1 rev 1:** the script `lead1216_gateval.py`, rule "D_M_Q", the five arms, the acceptance criteria (stationary ≤3 fails of 30, production at sweep 1 ≥27, planted bias ≥24) and the integrity check.
  - **Generator, set from train only:** K and rare shares from the R4 frozen frequencies; the clone count is the R1 oracle A eligible count; batches as in R1.
  - **Frozen before dispatch, with its SHA256 in the config:** the full generator configuration.
  - **Gates:** 30 fresh gates with set seeds 22261216 + 1000·(g+1) + i. The config records `readout` "ref_label", so earlier gate files fail the configuration check. Output goes to `results_lead1216/gateval3/`.
  - If acceptance fails: back to Astra with the numbers; no S1b runs.

### Then, unchanged
- λ is re-tuned on the new labels by the same tuning-subset rule (20% of train clones, seed 0, stratified by batch), then frozen.
- S1b, S1c and S1d run as in v5 with Amendment 1, on `ref_label`:
  - the confound battery stays at S1c;
  - power and MDE80 are recomputed at S1d at the R1 oracle counts;
  - the stops are as registered: FPR > 0.05; the train rule on p, G and G excluding 3-cell clones; power < 0.80 at A with half the train gain.
- The look plan is unchanged and not authorised.

### What carries over and what does not
- **Carries over:** the estimator core and its selftests; the Amendment 1 pilot rule and its code; the synthetic evidence, as evidence about its generator.
- **Not carried over:**
  - the S1a counts, which are redone through the oracle;
  - the gate calibration at K 11, which is redone at R5;
  - the S1a label diagnostics on `predictions`, which are descriptive only, and no number from them enters this amendment.

### Approvals needed (each separate)
- The R0 reference pick and its download, with the size stated.
- The merged-file X for train rows: the 3.46 GB GEO file, read on Actions or stored on a non-system drive.
- Actions compute for R4, R5 and S1b–S1d.
- Commit of the R1 oracle registration and the script fixes.

### Limits
- `ref_label` measures similarity to an external dictionary, not the deposited annotation. Types absent from the reference are absorbed by the nearest centroid.
- Misclassification can be correlated within clones, through shared batch, cell quality, perturbation or state. Such correlated error can add apparent higher-order structure, and residual confounding is not excluded. The covariates, the S1b null and the S1c battery address part of this, not all of it.
- Siblings share expression through shared lineage and environment. That is part of the question, not a leak in the label; separating lineage from shared environment is outside this test.

## Amendment 3 (APPROVED rev 1 2026-12-17; Bence: "1" = draft it, then "1" = approve and run the R0 check; Astra round 24: ready; route from Astra round 22; rev 1 applies Astra round 23)

### Why
- R0 metadata check (EXPERIMENT_LOG 2026-12-17): one candidate, the control donors of the 2026 cortex multiome atlas (CELLxGENE 0df5d172-5888-4cec-9a96-e637636bbfef), passes C1, C2, C4 and C6, and C5 provisionally (raw counts present, whole-number check pending).
- C3 ("a different study with disjoint donors") cannot be verified for any candidate. The query publishes no donor list, tissue bank or collection site: its methods give only an institutional ethics approval and an acknowledgement for sample transfer. Disjointness can therefore be neither shown nor excluded, for this or any other reference.
- What C3 is for: the reference label must not carry clone information and must not be fitted to the query's cells. Donor identity by itself does neither. The reference has no clone or lineage labels, the classifier is built and validated on reference donors only (R3), and query cells never enter the build.

### Change: C3 is replaced by C3′ (all four must hold, each with a cited source; applied the same way to every candidate)
- This explicitly relaxes donor independence: C3′ guards clone-blindness and independence from query cells, not donor disjointness.
- **(a) Different study:** a separate deposit by a different author group, with no shared sample accession (no query GSM, and no sample of the query series, in the reference's deposit records).
- **(b) Documented reference procurement, no identified collection link:** the reference's methods name its tissue source, and nothing found in either paper or deposit links the two collections. Missing query information is not treated as evidence of separate procurement.
- **(c) Different cells and processing:** positive evidence (the reference's methods and deposit records) that its cells come from its own tissue processing and library preparation, not from query samples or libraries. Column names alone do not pass.
- **(d) No lineage information:** the reference deposit has no clonal ancestry identifiers (clone, barcode or lineage-tracing fields) and none is used. Derived annotations other than the two frozen levels (for example lineage-subset or cluster groupings) are excluded from classifier inputs.
- Possible donor overlap is not excluded under C3′. It is recorded as a limit (below).

### Verification for the candidate (done at R0, recorded in the log)
- (a): reference collection and dataset records vs GSE284197 sample list; any shared accession → C3′ fails.
- (b): query methods (approval only, no bank named; sample-transfer acknowledgement) vs reference methods (named national fetal tissue bank, two UK centres, ethics references); quotes and URLs in the log (lookup 20261217-193237).
- (c): reference methods on tissue processing and library preparation, quoted with URL.
- (d): reference obs column list (r0_meta.json): no clonal ancestry fields; the lineage-subset flag and the cluster columns are excluded from inputs.

### Pick-time freezes for this candidate (Astra round 22: no amendment needed; stated here so they are fixed before any expression read)
- **Donor filter:** reference cells with CELLxGENE `disease` == normal only (15 donors). Other donors are dropped on load, before any feature, marker or centroid step.
- **Levels:** fine = `author_cell_type` (15 types); fallback = `cell_class` (9 types); the fine → fallback map is the deterministic one in the deposit (nests exactly), frozen as a table with its SHA256 before download.
- **Odd donor count in R3:** donors sorted by identifier; split seed s uses `numpy.random.default_rng(s).permutation`; the first ceil(n/2) donors (8 of 15) build, the rest (7) test.
- **File:** the dataset's H5AD asset, https://datasets.cellxgene.cziscience.com/f16c25da-15bd-46a4-9a3f-17093f27a2f1.h5ad, 1,569,658,860 bytes as listed. The byte count is checked on download, and the SHA256 is frozen immediately after the approved download, before any analysis.
- **Counts:** `raw/X` is the count source. The R0 count criterion passes only if raw/X values on the retained (normal-donor) rows are finite, non-negative whole numbers (checked once after download, before R3; stop otherwise). This reference check complements R2, which covers the query file.

### Unchanged
- Everything else in Amendment 2 (R1–R5, then S1b–S1d), the look plan (not authorised) and A/B/C sealed and unspent.

### Added limit
- A query donor could also be a reference donor. The reference carries no clone identity, but shared donor effects can interact with cell state and produce correlated classification errors that resemble higher-order structure. Batch × stage covariates and the S1c battery address part of this; adjustment cannot guarantee removal.

## Amendment 4 (rev 5, APPROVED 2026-12-19, Bence: "Approve rev 5"; IN FORCE; Bence: "go 1-3" on Astra round 32 steps 1-3; route from Astra round 32; rev 1 applies Astra round 33, rev 2 round 34, rev 3 round 35, rev 4 round 36, rev 5 round 37 (Astra: otherwise ready))

### Why
- R2 stopped on the deposited query X: GEO describes its counts as processed with a model-based ambient-removal tool, and no export writer for the merged object was found (Astra round 27). The three alternative routes are empty: no uncorrected layer or raw group, no submitted BAM, no sample files (r2c_routes.json). In the public third-batch runs, 0 of the first 100,000 reads per run match any train human barcode (r2d_pilot.json, train-only result). That is strong evidence against usable public human reads; why they are absent is not established (Astra round 31). Human raw data sit only under controlled access, which an unaffiliated individual cannot apply for.
- The macaque cells have public raw reads: 5 GEX runs in PRJNA1197574, paired FASTQ with a barcode+UMI read, 103.8 GB in total (Astra round 29). The first-batch lanes are macaque-dominant with normal depth; the third-batch lanes hold 984 macaque cells.
- Under the registered join (merged `unique_clone` → clones index) no macaque cell has a clone. The merged key spells the macaque donor token as `PCD<n>` where the clones index has `E<n>`. The authors' public code rewrites the `individual` token from `E` to `PCD` (Pollen-lab/perturbTF@618fa1d, preprocessing/refmap2_SCVI_targeted.py line 81, `.str.replace('E', 'PCD', regex=False)`; also refmap3 cell 46 line 4). This supports the inverse rewrite on donor tokens; it does not by itself make the clone-key mapping one-to-one (L1 below).
- **Exposure disclosure:** the oracle's unregistered audit join (PCD→E) has already returned eligible macaque clone counts: train 555, A 277, B 279 (counts only, from obs). No A/B/C label, prediction or outcome statistic has been computed or saved, and no A/B/C expression has been read. Two procedural incidents touched A/B/C rows without outcome exposure, and both rulings keep A/B/C sealed and unspent: (1) 2026-12-17, S1a unit counts and in-memory label decoding outside the oracle; (2) 2026-12-19, the round-31 all-cell id + species match. Neither enters any decision. The counts are used here only for feasibility.
- **A-only failure recorded:** with macaque cells, A = 277 < 501, so the registered A-only confirmation cannot be met. This amendment does not lower the floor.

### Change M1: scope
- The query is restricted to cells whose merged-obs species is macaque. Human cells are dropped on load, before any feature, count or label step.
- The question is unchanged: within-clone fate sharing, M3 against M2 by the registered G statistic. It now refers to macaque cortical progenitor cultures.

### Change M2: registered join, with acceptance checks before any count is used
- **Join:** in the merged clone key, the token `PCD<n>` immediately before `#` is rewritten to `E<n>` (regex `PCD(?=\d+#)` → `E`). The rewritten key is then matched to the clones index, as before.
- **L1, source support + parser:** quote the authors' code lines at the pinned revision that perform the rewrite, with their direction and the donors they apply to (URL + line). The rewrite is done by an anchored donor-token parser (the token between the start of the donor field and `#`, `PCD<digits>` only), never a free substring replace. Stop if the code does not show a token rename, or if any key fails to parse.
- **L2, injective mapping (oracle, counts only):** (a) the clones index has a unique key; (b) distinct original merged keys map to distinct rewritten keys; (c) everything after `#` is unchanged; (d) the inverse rewrite (`E<n>` → `PCD<n>`) round-trips every rewritten key; (e) no clones-index entry receives cells under both spellings; (f) no rewritten key matches an entry whose donor token or species differs from the key's own; (g) every clone keeps its existing A/B/C assignment. Report the unmatched keys per partition (count only). Zero tolerance: any failure or ambiguity stops.
- **L3, species consistency (oracle, counts only):** every cell joined through a rewritten key has merged species macaque. Every cell joined without a rewrite keeps the registered result (human counts unchanged: train 3,575, A 1,789, B 1,787). Stop on any mismatch.
- **L4, recount (oracle, counts only):** eligible macaque clones (≥3 cells) per partition and per batch × stage stratum for A, B and A+B. Stop if A+B < 501.
- The `cortical_clone` partitions are unchanged; clones keep their existing A/B/C assignment.

### Change M3: confirmation partition (H13 union)
- The planned confirmatory look, still not authorised, moves prospectively from A to the union A+B. C stays in reserve and unspent.
- S1b null sets and S1d power use the A+B stratum counts. Power at the A count is reported alongside. Every calibration, convergence pilot and R5 re-validation that was sized at A is re-sized at the A+B count.
- The S1d continue rule becomes: power ≥0.80 at A+B with half the train gain.
- The look itself still needs Bence's separate, named approval; passing S1d does not authorise it.

### Change M4: counts from public reads, train cells only
- **Source:** the 5 public GEX runs. Reads are streamed per run, and no FASTQ is kept beyond the job.
- **Tool and reference, frozen before the benchmark:** a pseudo-aligner + barcode/UMI counter (kallisto|bustools, versions pinned) against the macaque genome annotation (release pinned, SHA256 of the index recorded). Output: raw per-cell UMI counts, with no correction, denoising, integration or imputation (the R2 rule).
- **Cell selection:** the barcode whitelist for each run is the 16-bp barcodes of **train** macaque cells in that run's library, taken from the merged obs ids after the train filter. All 5 runs are processed, third-batch lanes included. A and B cells are not quantified until an authorised look, which uses the same frozen pipeline and failure handling, with no later filtering or rerun. Clone ids are never inputs to quantification.
- **Whitelist-independence:** exact library + barcode matching only. No whitelist-dependent barcode correction, no cell calling, no empty-droplet fit and no ambient estimate. UMI deduplication is per cell. A synthetic test (planted reads, two whitelists of different composition that share a cell set) must give identical counts for the shared cells before the benchmark; stop if it fails.
- **Benchmark first (Actions, Bence's OK):** one run on a standard runner, recording peak memory, disk and runtime. Stop if a run cannot complete within 6 h, 14 GB of disk and 16 GB of memory with streaming, and no per-lane split solves it.
- **Order and clones across libraries:** exact barcode matching is done before any expression processing. A clone whose cells span libraries keeps all its matched cells. Cells within a clone stay exchangeable (the registered joint, conditionals and Gibbs updates are unchanged): library enters only as clone-level covariates in the baseline h_k(x), the fraction of the clone's cells in each library with one reference library dropped. For stratification the clone is assigned to the library holding most of its cells (ties to the lower library index). Frozen before the benchmark.
- **At confirmation:** a linkage failure (fewer than 90% of the confirmation whitelist barcodes with ≥1 UMI in any populated confirmation lane) invalidates the look. No filtering, no rerun, and no reclaiming of partitions.
- **Linkage check on train (feasibility floor):** the fraction of train whitelist barcodes with ≥1 UMI is reported per populated lane, with each lane's zero-UMI rate and UMI-depth distribution. Stop if below 0.90 in any lane that holds train macaque cells.

### Change M5: readout reference valid for macaque
- `ref_label` keeps the Amendment 2 design (frozen nearest-centroid classifier; R3 donor-held-out validation; balanced accuracy ≥0.70 at the fine level, else the single fallback level). It is rebuilt on one of two routes, picked and frozen before any query expression is read:
  - **(i) macaque reference:** an open, annotated macaque developing-cortex atlas with raw counts, per-cell labels at two levels and donor ids (GSE226451 is the candidate, pending metadata qualification and Bence's download OK). Criteria C1, C2 and C4–C6 of R0 and C3′ of Amendment 3 apply unchanged.
  - **(ii) human reference with a frozen one-to-one ortholog map:** the current reference (CELLxGENE 0df5d172 normal donors), with features mapped through a one-to-one ortholog table frozen with its SHA256. It is validated on an independent annotated macaque set at balanced accuracy ≥0.70 against that set's labels, mapped to the reference levels by a table frozen before scoring.
- Route (i) is preferred when it qualifies. The route is picked and frozen before any scoring, with no switch after a validation failure: if the frozen route fails R3, the macaque route stops.
- R0 criteria and C3′ apply to the independent validation set of route (ii) as well.
- **Donor rule (R3, both routes):** donor means an independently identified animal. A biological replicate qualifies only where published metadata explicitly establishes animal identity and links every sampled region and library to that animal. All samples from one animal stay on one side of validation. Unresolved identity fails C5. Route (ii) cannot use a dataset that failed this rule as its validation set; it needs a separately qualifying one.
- Every retained reference count matrix is verified as raw integers in full, not on a sample (the R1 check read 3,000 rows only).
- **Recorded limit:** the reference is in vivo tissue; the query is a culture. A pass on reference donors cannot establish accuracy on cultured cells.

### Stage order after approval (any stop closes the macaque route with no look)
1. L1–L4 (oracle and code reading).
2. M5 reference qualification (metadata), then download on Bence's OK; route frozen; R0 freezes and SHA256.
3. R3 on the reference, before any query quantification.
4. M4 synthetic whitelist test, benchmark, then train quantification (Actions, Bence's OK).
5. R4 on train with carrier sufficiency ≥300 train carriers (eligible clones with ≥2 distinct labels) and the H21 gate; R5 D/M/Q re-validation with the clone count = the A+B oracle count.
6. λ re-tune on the registered 20% train tuning subset, then S1b (FPR ≤0.05 at A+B size), S1c (train rule: p < 0.05, G > 0, G excluding 3-cell clones > 0) and S1d (power ≥0.80 at A+B with half the train gain; also reported at A).

### Kept from earlier amendments, restated for the macaque query
- 20% train tuning subset for λ; rare-label merging fold-local; at least 3 label levels after merging, else stop.
- Every A+B batch × stage stratum must have train support (≥1 eligible train clone); stop otherwise.
- **Donor and library dependence:** before calibration, establish donor × library incidence and whether clones span libraries, using oracle structural counts. Preserve donor and library dependence separately when they are crossed. S1b and S1d simulate both shared offsets (donor and library), preserving the observed membership and the A+B stratum sizes. Variance components use the registered method of moments; a frozen sensitivity run repeats S1b with each component doubled, and its FPR is reported. The variance components are estimated jointly by a crossed-effects moment estimator. Each whole clone belongs to exactly one donor × library cell (its donor and its majority library), for variance estimation and for the simulated shared offsets; its composition covariates stay in h_k(x). M2 is refit on train within each populated cell; the per-cell coefficient estimates are decomposed by Henderson method III (ANOVA-type moment equations for crossed random effects) into donor, library and residual components. The expected moment equations include the estimation-error covariance of the per-cell estimates (from their fitted covariance matrices) before solving, and the solved components are floored at 0. Before calibration: the moment equations must be full rank and every per-cell coefficient and fitted covariance matrix finite; a synthetic recovery test on the observed incidence, with the planted variances, generator and seeds frozen before simulation, must give, for each strictly positive planted component, a median unfloored estimate within 75–125% of truth across 200 independent sets, else stop. Identifiability needs ≥2 units per component, ≥2 populated cells within at least one unit of each component, and a donor × library incidence that is not fully confounded (no component is a relabelling of the other). Stop on confounding, non-identifiability or a required stratum without train support. The gate is overall FPR ≤0.05; FPR by library is descriptive only.

### Unchanged
- The estimator core, the Amendment 1 pilot rule, the Amendment 2 R-stages as written except where named above, Amendment 3 C3′, the look plan (not authorised) and A/B/C sealed and unspent.

### Added limits
- The answer concerns macaque cells only. The human cells, the majority of the deposit, stay out of reach.
- The A+B counts were seen before this amendment (feasibility only, disclosed above).
- Train holds 555 eligible macaque clones, so the 300-carrier safeguard may stop at R4.
- H18: a retro is due before Amendment 5; one runs before this amendment is approved (RETRO_2026-12-19).

## Amendment 5 (APPROVED 2026-12-20, Bence: "Approve both"; IN FORCE; from Astra round 41)

Why: the frozen macaque reference (GSE226451) carries gene names only, with no stable identifiers, and M4 left the annotation release open. Written before the annotation file was opened and before any marker, centroid or score.

- **Query annotation (completes M4):** NCBI RefSeq release 103, GCF_003339765.1, every file pinned by SHA256. The reference paper names this release. Its public files are dated 2022-09-30, and whether they differ from the first release of 103 is not checked.
- **Stable identifier:** the numeric GeneID. Each reference name maps to one GeneID by exact match, else after changing underscore to hyphen. A numeric suffix is never guessed. The map must be one-to-one over all genes.
- **R_allowed** = the reference genes with such a match, minus the exclusions. Every other gene is removed and counted. The removal uses names and the annotation only, no expression.
- **Review trigger:** below 95% of reference genes mapped, stop. At or above, the counts still go to Astra and Bence before the map is frozen.
- **D** = the exact feature list the frozen counter index can emit, less the exclusions. M0 is still ranked on the reference alone and stays the denominator of the overlap check.
- **Reads:** exonic (spliced transcript) only. No equal splitting of multi-mapped reads, so counts stay whole numbers.
- **Recorded limit:** the reference may have counted intronic reads too (not stated by its authors), so its profiles may differ from the query for a technical reason.
- Unchanged: everything else in Amendments 1-4; the look is not authorised; A/B/C sealed and unspent.

## Amendment 6 (APPROVED 2026-12-21, Bence: "Approve"; IN FORCE; from supervisor rounds 62 and 63): the macaque route is reopened for development

Post hoc: written after R3 failed (balanced accuracy 0.638 against 0.70, run 50781624089) and after its confusion table was read. The R3 FAIL stays on record.

- **Supersedes** the registered stop of the macaque route: stage R3, Amendment 4 change M5 ("below: the macaque route stops; no other level, seed, marker count or gene set is tried") and RETRO_2026-12-19.md lines 44-47. It does so for development only. The approval covers this registration, the script and its synthetic tests; commit, push and the run on real data each need Bence's own approval.
- **What the failure showed:** 40,113 test cells were given CR and 1,880 are CR. Precision was 0.997 and 0.992 for excitatory and inhibitory neurons, recall 0.356 and 0.306. No implementation fault was found. Untested hypotheses: prevalence-weighted centring (76% of build cells are neurons); within-type heterogeneity across ages. No rehearsal on the build animals had been made.
- **Ages:** the query cells are E60 to E80. In the reference, all 12 early and all 5 patterning-centre subtypes occur only at E37 to E54. This does not prove that they are absent from the culture.

### Stage A: development on the six build animals (LEAD-1216-M6D)
- Four configurations are compared on held-out build animals; the exact rules are in EXPERIMENT_LOG.md, section LEAD-1216-M6D. The six R3 test animals are excluded from fitting and scoring in Stage A. No query cell, no sealed partition.
- The result is a frozen candidate or no candidate. Its score is a selection score: exploratory, never a validation.

### Stage B: independent validation, not available yet
- Needs one independent, age-matched whole-cell reference with documented animals, compatible labels frozen beforehand, compatible genes and enough cells per class. GSE241429 is unqualified as it stands (nuclei, E80 to E92, animal identity only partly documented).
- Without one: report development only and stop before M4. The six R3 test animals are spent; they may give one frozen, descriptive replication, not a pass.

### Stage C
- Only after Stage B passes: M4 counting on train, then R4 and R5 as registered. H21 and H26 hold there. The look is not authorised; A/B/C stay sealed and unspent.

## Amendment 7 (APPROVED 2026-12-21, Bence: "Approve both"; IN FORCE; from supervisor rounds 68 to 70): rules of Stage B, independent validation

- **Approval covers:** these rules, including the relaxed C3'(a) for Stage B only, and the range read B1 (at most 200,000,000 bytes). Not covered: any full download, the Stage B run, commit, push. C3'(a) was relaxed post hoc, because the first candidate shares its author group with the query study; no candidate file had been opened.
- **Supersedes** for Stage B: the sentence "not available yet" in Amendment 6 stays true until a data set passes B0. A/B/C stay sealed; Stage C is unchanged.

Written before anyone opened a candidate file. What was known: titles, ages, library counts and paper text (EXPERIMENT_LOG.md, "LEAD-1216 Stage B search, first pass").

### B0: which data set
- **Order, fixed:** 1. GSE306257; 2. CRA007718. The next one is taken only if the one before fails a criterion below, never because of a score. After a score exists, no other data set is tried under this amendment.
- **Study:** for Stage B only, C3'(a) is explicitly relaxed, after learning that GSE306257 and the query study share an author group and before any candidate file is opened. Against the reference study (GSE226451), C3'(a) to (c) are required. Against the query study (GSE284197): a separate deposit, no shared sample accession, cells or libraries, no query cells used in deriving the labels, and C3'(b) to (d) unchanged. The same for every candidate. Positive evidence is cited for each point. Unresolved means fail.
- **Animals and cells:** whole cells, independently collected. Every eligible neocortical library at E60 to E80 inclusive is kept. A published animal assignment is required for every kept region and library, per cell for pooled libraries (donor rule of Amendment 4); titles that only agree with the paper's totals do not pass. Mixed ages and unresolved assignments are left out. At least 2 different animals. The table of kept libraries is frozen before type frequencies are seen.
- **Before the look:** the author-group decision against both studies is recorded. Possible overlap of animals is not excluded by C3' and is recorded as a limit.
- **Labels:** the authors' own per-cell labels, both neuron classes present, with positive evidence that they were derived independently. Labels transferred from GSE226451 fail.
- **Counts:** one documented source of uncorrected counts, frozen before any value is read; finite nonnegative integers in all kept rows, verified in full before scoring. Ambient-corrected values fail.
- **Genes:** mapped by the frozen gene table. At least 313 different markers of the 446 must be mapped, else fail.

### B1: look at the file's table of contents (GSE306257, 16,368,935,397 bytes)
- Read by HTTP ranges, at most 200 MB in total, by the data lane. Script written, tested on a made-up file and hashed first.
- **Read, step 1:** names, shapes and types of all layers and tables; names of the cell columns; category names of the columns for label, animal, library, age, region and assay; gene ID format; any processing notes.
- **Read, step 2, only after the label map is frozen:** cells per library, animal, age, region and mapped type.
- **Read, step 3, after the B0 exclusions and the frozen label map:** the first 1,000 kept rows, in stored order, of the designated source only; reported as integer yes/no, finite yes/no, minimum and maximum. This cannot prove that counts are uncorrected.
- **Abort** if the server ignores ranges, the file's identity changes or the transfer passes 200,000,000 bytes. An incomplete look is unresolved: not a failure, and no permission to switch to the next data set.
- **Not done:** no model applied, no expression per gene or type reported, no other field printed.

### B2: label map
- One table, author label to one of the 12 fitted types, "other" or "unclear". Written from label names and the paper's definitions, before cell numbers per label are seen, checked by the supervisor, frozen by SHA256.
- "Other" and "unclear" cells are labelled and reported, never scored. Their share is reported.
- The label column and its resolution are frozen before frequencies are seen. Every unambiguous equivalent is mapped to its fitted type, with all equivalent subtypes. "Other" is only for labels without a counterpart, "unclear" only for ambiguous definitions. Each exclusion is documented. No remapping.

### B3: score, once
- Object: ref_object_dev.npz, SHA256 2627e034...e380, unchanged. No refit, no recentring, no new threshold. The complete object hash is checked. Configuration 4 is applied unchanged, with its fallback and tie rule. Totals are taken over the frozen D genes that are present; missing markers get 0 before the frozen standardisation.
- **Scored types:** at least 20 cells in each of at least 2 animals. Excitatory neurons, inhibitory neurons, dorsal NSC and enIPC must all be scored, else the data set fails before scoring.
- **Score:** recall per type in each animal with at least 20 cells, averaged over animals, then over the scored types; every type that qualifies is scored; exact fractions. The neuron bars apply to the recall averaged over animals.
- **Pass:** score at least 0.70 and recall of each neuron type at least 0.70. The same bars as in Stage A, not lowered.
- **Also reported, no bar:** recall per animal, precision of each neuron type, share given each type, confusion table per animal.
- **One run.** Any sight of predictions spends the attempt. A fail stops the macaque route before M4 with this object. A new model would need a new amendment and a data set not used here.
- **Limits, to be stated with any result:** few animals; tissue, not cultured cells; author labels of two studies may define types differently. Where it applies: the investigators are shared with the query study, so processing and annotation habits may be correlated.

## Amendment 8 (APPROVED 2026-12-21; Bence: "Approve both" = this amendment, and reading up to 195 MB of cell names, labels, animals, ages and regions from the public GSE306257 file; Astra rounds 71 and 72; text = DRAFT_LEAD1216_A8_2026-12-21.md, SHA256 7b30a881264716daed417dfc88d87f743da163fdbe1b03dc9efacd3b2f23250a)

Not approved here: any read download, commit, push or Actions run.

### Count source
- Neither matrix of the deposited file has documented uncorrected provenance. Neither is used or opened.
- GSE306257 stays the candidate. Its only count source is our own count of the public reads. This is a post hoc source specification: made after the metadata were seen, before any value or score. If it fails, the deposited matrices are not a fallback.
- The labels, cell names and library names still come from the deposited file.

### Libraries (frozen here, before cell numbers or type frequencies)
Animal = the `isolate` / `stud_book_number` field of each library's BioSample record.

| Animal | Age | Libraries kept |
|---|---|---|
| 189-0273 | E65 | E65-2019A: Motor_1, Motor_2, PFC, Parietal, Somatosensory, Temporal, V1 |
| 189-0275 | E65 | E65-2019B: Motor_1, Motor_2, PFC, Parietal, Somatosensory, Temporal, V1 |
| 189-0037 | E80 | E80-2019: Motor_1, Motor_2, PFC, Parietal, Somatosensory, Temporal, V1 |
| 178-0075 | E80 | E80: PFC, insula, motor, somato, temporal |

26 libraries, 4 animals, 7,699 million read pairs, about 601 GB of compressed reads.

Left out, with the reason:
- Mac2 (E65): the archive has six cortical libraries, the deposited file has cells from three (motor, parietal, somatosensory). The animal field is a placeholder (000-0000), so identity is unresolved.
- E65-2019A+B Multi-seq 1 to 3: two animals pooled, no published animal per cell.
- E80-2019 Multi-seq: one animal, but the tissue field says "head" and no published region per cell was found.
- E80 V1: the public run holds no reads. This is an explicit exception to "every eligible library is kept". The older deposit PRJNA715715 has runs with that title; not used, to keep one source.
- The 2018 study's libraries inside the merged file: another study, left out.

### Counting
- Program, index P, gene list D and exclusions exactly as frozen for the query (M5N, amendment 5). No correction, no imputation.
- Whitelist per library = the 16-base barcodes of the deposited cells of that library. Exact match only, no barcode correction, no cell calling. UMIs are counted per cell.
- Before any real read: the synthetic two-whitelist test of M4 must pass.
- Chemistry, mate orientation, program versions and index are pinned before the first count. The sample records say 10x V3 for all groups, the paper says V2 and V3 together: unresolved. Confirm each library's chemistry and mate orientation against documented read structure and observed read lengths before counting. Length alone cannot exclude trimming. Stop on ambiguity.
- Reads are streamed, md5 checked against the archive, nothing kept but the count matrix. Matrices stay out of the repository.
- Cells of the whitelist with no UMI stay in the table as zero rows.
- Checks: all values finite nonnegative integers, in full; at least 90% of the deposited cells have one or more UMI in every library, else Stage B stops.
- Benchmark first: one library, E65-2019A_Motor_2 (SRR27942626, 2.4 GB, the smallest). Record time, memory, disk. Limits per job: 6 h, 14 GB disk, 16 GB memory. The largest library is 59.9 GB; if it does not fit, it is split by read blocks, and UMIs are deduplicated across all blocks together.

### Order
1. Freeze the label map (B2) from names and paper definitions, checked by the supervisor.
2. Only then read, by ranges, for the 26 libraries: cell name, library, label, age, individual and region. Cap: the 194,813,979 bytes left of the 200 MB. An incomplete read is unresolved. No other column, no matrix. B1 step 3 is superseded: no deposited expression values are read.
3. Check: barcodes unique within a library, and at least 20 cells in each of at least 2 animals for each of the four required types. If not, stop before any read is downloaded.
4. Synthetic two-whitelist test. 5. Benchmark. 6. All 26 libraries. 7. Score once.

### B0 evidence
- Labels: joint clustering of the authors' own and 13 other listed data sets, named by enriched genes and anatomy. Neither GSE226451 nor GSE284197 is named among them. No transfer of the first labels was found.
- Tissue: own dissection and whole-cell dissociation from one primate centre. The archive shares no run or sample with the query study (10 runs) or the reference study (82 runs).
- Not excluded: the same animal behind two deposits. Recorded as a limit.
- Independent collection passes on documented procurement, processing and accession evidence. Animal overlap remains possible.

### Unchanged
B2 (label map before frequencies), B3 (one run, bars 0.70), the 446 markers and the 313 floor, model hash. A/B/C stay sealed. The query is not counted.

### Limits to state
Cells were chosen by the authors after ambient removal and filtering, so the set is cleaner than an unfiltered one. Reference counts came from another program than ours.

### Label map frozen (order step 1 done, 2026-12-21, before any cell number was read)
- Column `Initial_Class`, 76 labels. File experiments/lead1216_stageb_labelmap.tsv, SHA256 881584a71497dca37cd4d8cec13a42e65939acdabfac91d9ac65b1d8c8141b41. Supervisor round 73; its six changes (all to "unclear") are applied.
- 24 labels are mapped to 10 fitted types, 34 are "other", 18 are "unclear". gIPC and inIPC have no unambiguous counterpart, so they cannot be scored on this data set.
- Clarification of B2 and B3, fixed before counts: cells labelled "other", "unclear" or without a label are left out of the score and of the precision denominators. Their shares are reported separately.
- Reader: experiments/lead1216_stageb_cells.py, SHA256 d0d8357f01bb714618523d9f0ea86e2bd80984319259e5c12a3cfa5a410e6db5. An age or individual that differs from the frozen library table ends the read as unresolved.

### Amendment 8, chemistry clarification (in force 2026-12-21, Bence: "Approve all three"; before any read or list was opened)
- **List check.** Barcode lists: the copies in the open package ngs-tools 1.8.6 (wheel SHA256 38aaa475c455c3a05b4ae497d01699ac27a7c2dc43f4f09f061acac106445165; git blobs fbc975917f9e63a9c0bc3ae74f284aaefc870e81 for V2, 840c3e6a3f4634a6a40a7537d9f2e72756efe398 for V3). They must hold exactly 737,280 and 6,794,880 unique 16-base entries. Equality with the vendor's files is recorded as unverified. A library passes for one layout with at least 90 % of its deposited barcodes in that list and fewer than 50 % in the other. Barcodes are compared as deposited; the reversed form is reported only.
- **Read check.** The first 10,000 mate 1 records of each library, at most 5 MB per library. Minimum length 26 for V2, 28 for V3. If at least 5,000 records reach position 28, then among those the T share at each of positions 27 and 28 is at least 0.80 for V2 or at most 0.40 for V3, and the mean T share over positions 17 to 26 is 0.15 to 0.35. If fewer reach position 28, independent documentation of that library is needed.
- **Decision.** A library gets a layout only if both checks name the same one. Anything else is "stop", and one stop holds Stage B until it is resolved in writing. All 26 libraries stay in. The sample records say V3 for all; where the two checks agree on V2, the checks decide and the record is noted as wrong.
- The T-share limits are proposed safeguards, not empirically validated. They are not changed after the reads are seen.
- Script: experiments/lead1216_stageb_layout.py, SHA256 60966deee1a9011ed9bbe1f36f118437d215cf09c5ffd69a07f69a1430e4fc44.

### Amendment 8, layout resolution (in force 2026-12-21, Bence: "Approve all three, and draft the C9 plan too")
- **Post hoc:** written after the layout check (LEAD-1216-B5) was seen and because it stopped, but before any expression count or score. No limit of the first rule is changed.
- After layout inspection, before expression counting or scoring, permit the 10-base UMI extraction layout where V2 membership is at least 90 %, V3 membership is below 50 %, and all first 10,000 mate 1 records are exactly 26 bases. Retain all libraries. This identifies the usable extraction layout. Kit identity remains inferred. Truncated V3 is unlikely given list membership but cannot be excluded. UMI collisions could alter counts and classification.
- **Repeat read:** E80temporal gave no reads. Its read check is repeated once, at most 5 MB, through experiments/lead1216_stageb_reread.py (SHA256 0c6a844e435a823f6bb0b354e6a6d00bd4e221bb26fb00d95348f402133490f0), which calls the registered script unchanged and records each error type. The first report is kept. If the repeat fails or shows other lengths, Stage B stays on hold.

### Amendment 9: faster reading for the Stage B count (in force 2026-12-21, Bence: "Approve all three")
It changes how the reads are fetched and how many threads map them. It changes no count rule. Approved with it: commit and push of six files, and one run of LEAD-1216-B7 with its downloads. Script: experiments/lead1216_stageb_fast.py, SHA256 68bcbf4704f82bb4bd1bdec79d8ebb6c71b00d663e2d4bf0ffad81809206269c. Reviewed in supervisor rounds 84 to 86.

#### Why
The benchmark (LEAD-1216-B6, run 50851657357) passed its checks at about 11,600 read pairs a second. At that speed 12 of the 26 libraries exceed 6 hours, the largest 17 hours. Splitting by read blocks does not help by itself: a gzip file cannot be entered in the middle, so every block would stream the file from its start. This amendment is written after the benchmark counts were seen (totals only) and before any label was joined to a count, any other library was counted, or any score.

#### What changes
1. **Download.** Each read file is fetched as consecutive byte ranges, several at a time: at most 4 connections for read 1 and 8 for read 2, in parts of at most 16 MiB, with at most five retries per part. Parts are put back in order before the md5 and the unpacking. The md5 of the whole file is checked against the archive as before.
2. **Mapping.** `kallisto bus` runs with 4 threads in place of 1. Every other word of the commands is taken from the frozen script (lead1216_stageb_count.py). Sort and count stay at their frozen settings.

Unchanged: program files, index P, transcript table, gene list D, exclusions, whitelists, exact barcode match, layouts, the 90 % check, and all of B2 and B3.

#### Test before use (LEAD-1216-B7, one run)
- Made-up reads through the real programs with 4 threads: the registered two-whitelist test in both layouts, then the same reads repeated 2,000 times in each layout, so that several threads have work. All must equal the planted truth; counts that differ from it are a final fail of the fast setting. No real read is asked for before this passes.
- Then E65-2019A_Motor_2 once more, with the checks of LEAD-1216-B6.
- **Pass:** the matrix SHA256 equals a493db657e0cba391a214443eff64ca0b81d7d81963d48cecb2d0af2a09c545f exactly.
- **Different hash, with the right files and number of pairs:** the fast setting is final fail and is not used. The counts of LEAD-1216-B6 stand.
- A failure of network, file or program gives "no result" and may be repeated unchanged with Bence's OK.

#### When the full count may be proposed
Only if the fast setting passes and the straight-line estimate for the largest library stays within 80 % of each limit: 4.8 h, 11.2 GB disk, 12.8 GB memory. In that estimate the memory already in use when the reads start is not multiplied; only its growth per read pair is. The growth is a straight line fitted to the last 80 % of the read pairs, from at least 5 readings; a falling line counts as no growth, and the highest memory seen is the starting point. Without 5 readings, or with an estimate over a limit before rounding, the full count is not proposed. If the estimate does not fit, the largest libraries need another plan in writing. The full count needs its own approval in any case.

#### Rules for the full count (fixed here, run later)
- One job per library, at most 3 jobs at the same time, so at most 36 connections to the archive.
- All 26 libraries, same settings, every library counted once. A decided fail of a registered check stops Stage B.
- The matrix of E65-2019A_Motor_2 must again have the hash above.
- **Where the matrices go.** The repository is public, so its artifacts can be read by any signed-in user. Each matrix is encrypted on the runner with Bence's public key before upload; no unencrypted matrix is ever uploaded, and the job stops if the fingerprint of the public key is not the one written down before the run. The private key is made on Bence's PC and stays there. The public result holds totals and hashes only. Artifacts are kept for a short time and fetched to the PC, outside Git.

### Amendment 10: steadier download for the Stage B count (in force 2026-12-21, Bence: "Approve all three")
It changes how the reads are fetched, what is recorded, and how the largest library is estimated. It changes no count rule. Approved with it: commit and push of six files, and one run of LEAD-1216-B8 with its downloads. Script: experiments/lead1216_stageb_fast2.py, SHA256 49883ed2c6c8fb931ba8d2f566ab46b5623d44bde73605fdfae51a4ab58b96fe. Reviewed in supervisor rounds 88 to 90.

#### Why
The fast setting (LEAD-1216-B7, run 50864363574) gave the same matrix, 2.17 times as fast, but the largest library is still estimated at 7.98 h and 22.5 GB against 4.8 h and 12.8 GB. 69 requests had to be repeated for about 145 parts, and their errors were not recorded, so the cause is not known. The memory estimate multiplied memory that was already held when a stage began. This amendment is written after the totals of B6 and B7 were seen, and before any label was joined to a count, any other library was counted, or any score.

#### What changes
1. **Connections.** Still at most 12 to the archive, now shared by both read files in place of a fixed 4 and 8. The part furthest behind, as a share of its file, comes first. A connection stays open for the next range. Parts stay at most 16 MiB; at most 32 parts of both files together (512 MiB) are held or on their way. Order, whole-file md5 and size checks are as before.
2. **Errors.** Replaces "at most five retries per part" of Amendment 9.
   - A part goes on from the bytes it has. The run ends with "no result" when a part fails 9 times in a row without a new byte, or when all failures together exceed the number of parts plus 20. The download of both files then stops at once.
   - A connection without a byte for 20 seconds is a failure. One slower than 0.1 MB a second over 20 seconds is replaced, at most twice per part; these replacements are recorded and are not failures.
   - Answers 429 and 503: all connections ask nothing new for the time the archive names (at most 300 seconds; 30 seconds if it names none), and one connection fewer is used from then on, once per wave, never fewer than 4.
   - Any other refusal (300 to 499, except 408) ends the download of both files at once and is not repeated.
   - A connection that the archive closed while it was at rest is opened again; this is recorded but is no failure.
3. **Records.** Counts of retry and replacement events by kind and step, and single entries for the first 300; an error that ends the run is given as its reason; connections opened and busy, bytes per minute, time lost, and the sum of the delays put on single requests; memory at the start of each stage, and the highest memory of each program as sampled. Programs are named only if they are kallisto, bustools or gzip.
4. **Estimate for the largest library.** Replaces the memory rule of Amendment 9. Each stage starts at the memory measured at its start, and only its growth above that is multiplied by the ratio of read pairs. While reads stream, the growth is the straight line over the last 80 % of the pairs, from at least 5 readings, as before. The growth of the sort is capped at 4 GiB, its default working space, which the program does not enforce. Hours and disk are estimated as before. All are compared with 80 % of each limit before rounding. It is an estimate, not a bound.

Unchanged: `kallisto bus` with 4 threads, every other command, program files, index P, transcript table, gene list D, exclusions, whitelists, layouts, the 90 % check, and all of B2 and B3.

#### Test before use (LEAD-1216-B8, one run)
- The made-up reads of LEAD-1216-B7 through the real programs, then E65-2019A_Motor_2 once more, with the same checks.
- **Pass:** the matrix SHA256 equals a493db657e0cba391a214443eff64ca0b81d7d81963d48cecb2d0af2a09c545f exactly.
- **Different hash, with the right files and number of pairs:** this download is a final fail and is not used. B7 stands.
- A failure of network, file or program gives "no result" and may be repeated unchanged with Bence's OK.

#### What may follow
- This run alone can never lead to the full count. If it passes and the estimate is within 80 % of each limit (4.8 h, 11.2 GB disk, 12.8 GB memory), one long run on a large library may be proposed. That run needs its own written plan and Bence's OK. It is that library's one count among the 26, so its matrix is kept under the encryption rules of Amendment 9.
- The full count may be proposed only after such a long run stayed within 80 % of all three limits and the estimate made from it for the largest library does too.
- If the estimate does not fit, the recorded errors decide the next plan, in writing. No library is left out for being large.
- The rules for the full count in Amendment 9 stay in force: at most 3 jobs at once, every library counted once, encrypted matrices.

### Amendment 12: animal-specific pair terms (in force 2026-12-22, Bence: "Approve both")
Sources: `DRAFT_LEAD1216_AMENDMENT12_2026-12-22.md` rev 2 (SHA256 de8ad6c521e2d5404458d27d04c3cb1c445e9db6928900b91ed4f857d5a90248) and the test plan `DRAFT_LEAD1216_A12_TESTPLAN_2026-12-22.md` rev 2 (SHA256 57b28bd79282988bfbdf8e8920da365e8b97f47dec2a4e60445029ab60947d1f). Supervisor round 101: accept. Amendment 11 stays a draft and is not in force.

**Why.** Amendment 4 needs at least one library that holds two donors, else stop. In train (555 clones with 3+ cells) every library holds one donor, and only the E60 donor (22 clones) has two libraries. The stop applies as written, so the variance step is replaced before any label is read.

**Exposure.** Train clone sizes, donors, libraries and target codes were seen. No label, outcome or sealed count was used.

**Change.**
1. **Models:** M2 and M3 both get animal-specific offsets on the pair terms J: symmetric, sum-to-zero over labels and over the 4 animals. W stays common and is still the only difference between M3 and M2. At 6 labels this adds 45 free offsets.
2. **Penalty:** the offsets have their own ridge penalty, one value for M2 and M3 from 0.1, 1 and 10, chosen on simulated data before any false-positive or power result and before labels are read. Lambda for M2 and for M3 is retuned with the offsets in both.
3. **No variance step:** the donor/library variance estimate, its recovery test and the crossing requirement of Amendment 4 are removed. Calibration under the scenarios of the test plan replaces them.
4. **No column is dropped:** all registered columns stay, with the original penalty and unpenalised intercept.
5. **S1b and S1d:** S1b simulates from the new M2 under every scenario; S1d simulates from the new M3 with W scaled as registered. `g_test()`, the train rules and the look plan stay.
6. **Claim limit:** across clones within these 4 animals. "Animal-specific" means animal plus its culture and library. No claim about animals in general or about library effects.

**Kept:** a level or stratum in A+B with no train clone is a stop. A+B structural counts come through the oracle only, with separate approval.

**What this approval does not cover:** the synthetic run itself, any label, the real calibration, and any count or look on A, B or C. Each needs its own approval.

### Amendment 11: reading Stage B libraries in blocks (in force 2026-12-22, Bence: "Approve")

This supersedes the statement in Amendment 12 that Amendment 11 remains a draft. Approval covers registration only.

#### Why

B8 reproduced the registered matrix, but the largest library was estimated at 5.39 hours against the 4.8-hour limit. The archive has a second public copy of all 26 runs in SRA format. This amendment changes how reads are obtained and divided. The counting and scoring rules stay unchanged.

#### Method

- Use the public SRA cloud copy. Freeze each object's identity, size and MD5 before reading. Verify the complete object before accepting counts. Any range reads and verification must refer to the same immutable version.
- Freeze SRA Toolkit 3.4.1, its Linux package hash, extraction commands and cache settings before execution.
- Freeze the block count before dispatch. Divide consecutive spot IDs into non-overlapping intervals covering every spot exactly once. Check every spot, both mates, their order, registered lengths and total pair count.
- Map each block with the frozen index and settings. Join records by transcript membership, retaining their multiplicities. Sort and deduplicate molecules once across the entire library.
- Objects exceeding available disk require a separately approved written plan for remote ranges and streamed whole-object verification.

#### Synthetic evidence

`results_lead1216/stageb_blocks_synth_2026-12-22.json` records a pass on 452 made-up read pairs, including 42 ambiguous pairs. Both layouts gave identical whole and joined matrices with 1, 3 and 7 blocks. The unambiguous counts matched planted truth. The test included duplicates spanning blocks.

This establishes agreement on those examples. Real archive extraction, real-library equality and resource feasibility remain untested.

#### B9 and decisions

Count SRR27942626 whole and in blocks. Both must pass every existing check, recover 27,280,171 pairs and retain 10,606,424. Both matrix hashes must exactly equal the registered B6 hash in Amendment 9.

A verified integrity, coverage or count disagreement rejects this route. Network or runner failure gives no result. An unchanged retry needs separate approval.

Retain Amendment 10's estimation rules, including verification and joining costs. Require estimates within 4.8 hours, 11.2 GB disk and 12.8 GB memory before proposing one long benchmark. Both that benchmark and its largest-library estimate must meet these limits before proposing full counting.

All 26 libraries, encryption, concurrency limits, frozen classifier, single score and all 0.70 gates remain unchanged. A/B/C stay sealed.

Downloads, commits, pushes, benchmarks, full counting and scoring each require Bence's separate approval. No automatic fallback.

### Amendment 13: empirical calibration of the held-out gain test (in force 2026-12-23, Bence: "Approve")

Text from supervisor round 110, with one later wording change (section 7: the power-map pilots use the longer section 3 settings). Bence's approval also covers writing `lead1216_a13.py` with tests and allowing it in `FOCUS.json`, locally. No commit, push or run is approved.

#### 1. Why

Amendment 12's synthetic test **failed**. The N2 convergence pilot gave maximum split-R̂ 1.010224226 against the limit 1.01. The burn-in check passed (T = 0.049383, cutoff 0.024691). N2 produced no scored sets. The failure stands.

The selected offset penalty was 10. The animal-specific models gave the following results.

| Arm | Rejections | Sets | Rate |
|---|---:|---:|---:|
| N0 | 11 | 2,000 | 0.55% |
| N1 | 8 | 2,000 | 0.40% |
| N2 | — | 0 | — |
| N3 | 6 | 2,000 | 0.30% |
| N4 | 11 | 2,000 | 0.55% |
| N5 | 12 | 2,000 | 0.60% |
| N6 | 11 | 2,000 | 0.55% |
| P1 | 46 | 500 | 9.2% |
| P2 | 277 | 500 | 55.4% |

No scored animal-model set had a failed fit.

Sources — `results_lead1216/a12_summary_2026-12-22.json:112–275`, `results_lead1216/a12/pilot_N2.json:117–131`.

**Exploratory analysis, disclosed before registration.** The orchestrator recovered t from saved one-sided p-values using 554 degrees of freedom. Across the available null arms, median t was about −1.2 and the share with positive G about 0.155. The cutoff was the largest arm-specific null quantile over N0, N1 and N3–N6 using sets 0–999. Evaluation used sets 1000–1999, retaining the positive-G requirement.

| Calibration level | Approximate t cutoff | Largest observed false-positive rate | P1 power | P2 power |
|---|---:|---:|---:|---:|
| 5% | 0.76 | 5.4% | 27.2% | 78.8% |
| 4% | 0.85 | 4.9% | 24.2% | 75.6% |

Source — orchestrator's round 110 exploratory report, 2026-12-22.

All these sets have been seen. N2 is absent. These results motivate the proposed rule and supply no independent validation of it.

#### 2. Scope and unchanged choices

Change the cutoff for the existing gain statistic. Keep the Amendment 12 animal-specific models, generator, covariates, penalties, fitting checks, rare merging, clone weighting and outer folds. Freeze the synthetic offset penalty at 10 and both synthetic model penalties at 1.

Use the same 555-clone layout, SHA256 `70468991cd68485040063bdba2dc4beb96931723402c96981cc825e486a72c8e`.

Leave a sharper statistic out of this amendment. Introducing another statistic would add a selection decision after seeing the exploratory power results. A comparison would require its own prospective plan and fresh simulations.

The synthetic test estimates performance under the registered generators. A calibrated rejection means that the observed positive gain exceeds the simulated null threshold under the stated design and scenarios. It does not establish universal control of the false-positive rate or a positive population mean gain under every possible null.

#### 3. One longer N2 pilot

Before any new scored set, run exactly one replacement N2 pilot.

- 50 independent sets, seeds `28261216 + i`, `i = 0,…,49`.
- Same N2 generator, layout, four starts, statistics, rounding, sparse classification and label mapping as Amendment 12.
- 4,200 sweeps per chain. Retain sweeps 201–4,200 for split-R̂, giving eight half-chains of 2,000 sweeps each.
- Production draw stays at sweep 200. Keep the 80 pseudo-production draws at sweeps 401, 411, …, 1,191. Move the 500-sweep late reference window to 3,701–4,200.
- Use the unchanged Amendment 1 D/M/Q rule and maximum split-R̂ ≤1.01. Both checks must pass. Report both checks at full precision.

The longer pilot increases the information available to assess mixing. It does not lengthen production burn-in or relax either threshold.

If either check fails, stop Amendment 13. No second attempt, removal of N2, substitution of seeds, change of threshold or scored simulation. Return the diagnostics to Bence.

The six other null pilots already passed under unchanged generators and production settings. Their passes carry forward. The original N2 failure remains recorded.

Sources — `PREREG_LEAD1216.md:110–131`, `lead1216_a12.py:287–303`, `lead1216_core.py:455–465,564–587`.

#### 4. Statistic and decision

For each scoring clone \(c\), let \(g_c\) be its mean held-out conditional log-score difference per cell, M3 minus M2. Use the registered five-fold clone cross-fitting with seed 0.

For \(n\) scoring clones,

\[
G=\frac{1}{n}\sum_c g_c,\qquad
s_g^2=\frac{1}{n-1}\sum_c(g_c-G)^2,\qquad
t=\frac{\sqrt n\,G}{s_g}.
\]

Save G and t directly at full precision. Keep the original one-sided Student p-value for descriptive comparison.

The single rejection rule is

\[
G>0\quad\text{and}\quad t>c_*.
\]

Equality does not reject. Zero variance gives t = 0 and no rejection, as in `lead1216_core.py:305–312`. A failed fit or nonfinite result is a failed set.

Use this same decision function for calibration reporting, independent validation, power and any later approved application of the calibrated test. No theoretical Student quantile enters the calibrated decision.

#### 5. Fresh calibration and independent validation

Use all seven Amendment 12 null generators exactly as registered in `DRAFT_LEAD1216_A12_TESTPLAN_2026-12-22.md:17–49`. Draw fresh coefficients and labels for every set. Generate one production draw after 200 sweeps.

Number N0–N6 by \(a=0,\ldots,6\). Set numbers start at zero.

| Phase | Sets per arm | Seed |
|---|---:|---|
| Calibration | 4,000 | `29261216 + 10000*a + i` |
| Independent validation | 6,000 | `30261216 + 10000*a + i` |

These seed ranges are disjoint from each other, Amendment 12 and the replacement pilot.

**Calibration.** Target a 4% upper tail in each null arm, leaving a margin below the 5% validation limit.

For calibration only, assign a failed set score \(+\infty\). Assign a valid set with \(G\leq0\) score \(-\infty\). Otherwise its score is t.

Sort the 4,000 scores in ascending order within each arm. Take the one-based order statistic

\[
k=\lceil(4000+1)(1-0.04)\rceil=3841.
\]

There is no interpolation. Define \(c_a\) as this order statistic and

\[
c_*=\max(0,c_0,c_1,\ldots,c_6).
\]

Require all seven arm cutoffs to be finite and at most 40 failed sets per arm. Otherwise stop.

Save the seven cutoffs, their maximum, empirical rejection rates, failure counts, t quantiles, median t and share with positive G. Freeze and hash the cutoff file, code, layout, seed schedule and configuration before validation begins.

**Independent validation.** Apply the frozen cutoff once to all seven fresh validation arms. A failed set counts as a false positive. For each arm report the count \(x_a\), rate \(x_a/6000\), Monte Carlo standard error and exact one-sided 95% Clopper–Pearson upper confidence bound

\[
U_a=\operatorname{Beta}^{-1}
(0.95;\ x_a+1,\ 6000-x_a),
\]

with \(U_a=1\) when \(x_a=6000\).

Pass only if every arm satisfies both requirements.

- \(U_a\leq0.05\), equivalent to at most **271 false positives in 6,000 sets**.
- At most **60 failed sets in 6,000**.

This is an intersection–union test of the claim that every registered arm has a false-positive rate below 5%. Under the composite failure hypothesis, at least one arm has rate ≥5%. Passing all arms requires passing that arm's one-sided 5% test. No multiplicity correction is needed for this joint pass decision. The individual confidence bounds are marginal.

Stop after the first block of 100 sets that makes passing impossible. An incomplete arm cannot pass. Report the stopping count and denominator. Never change the cutoff after validation, add sets to rescue a result or remove an arm.

#### 6. Transfer to A, B and A+B

The synthetic numerical cutoff belongs to the 555-clone layout alone. The transferable object is the calibration procedure.

The null centre and dispersion can change with the number of scoring clones, their size distribution, the number of clones available to each fit, rare-label merging and the penalty choices. Matching the number of clones alone is insufficient.

Before any real calibration, obtain separately approved, label-free structural information through the oracle for A, B and A+B. Require eligible clone counts and joint counts by exact eligible clone size, animal, stage, library and target code, together with the registered library-composition information where relevant. Preserve the actual joint structure within each design. No clone identifiers or outcomes are returned.

If the oracle cannot supply sufficient structure without violating the hold-out rules, stop and return the proposed alternative for approval. Do not silently substitute the train size distribution.

For each design separately:

1. Construct its simulation layout from the approved structural information. Construct A+B from the union counts, preserving A and B membership.
2. Reproduce the exact intended scoring procedure, including the number of scoring clones, outer fold membership or the identical registered fold-generation rule, resulting training-fold sizes, covariate coding, fold-specific rare merging and frozen penalties. No tuning clone enters a scoring fold where the registered procedure excludes it.
3. Use the Amendment 12 fitted-M2 scenarios C1–C7 (`DRAFT_LEAD1216_A12_TESTPLAN_2026-12-22.md:61–73`). Run the required convergence checks at that design. Freeze fresh disjoint pilot, calibration and validation seeds before any such simulation.
4. Repeat section 5 independently for that design, replacing N0–N6 with C1–C7. Obtain \(c_A,c_B,c_{A+B}\) separately. Require each design to pass its own validation before reporting calibrated performance for it.
5. A training-set application likewise requires its own calibration matching the scoring subset after the registered tuning exclusion. Its cutoff cannot be borrowed from A+B.

If the actual scoring design differs from its calibrated layout or fitting procedure, stop before scoring. No analytic rescaling by clone count, interpolation between cutoffs or choice among cutoffs after observing outcomes.

A+B remains the sole planned confirmation partition under Amendment 4. A and B provide design-specific simulation results only. No separate A or B outcome test is added. C remains sealed and unspent.

The real calibration, its seed manifest and oracle specification require separate approval before execution. The synthetic pass cannot substitute for them.

#### 7. Fresh synthetic power map

Run only after all seven independent null validations pass.

Use the Amendment 12 N1 generator with independent, zero-mean normal W coefficients of standard deviation \(s\) before projection, freshly drawn for every set. Keep all other generator settings fixed.

| Grid index \(j\) | W standard deviation \(s\) |
|---:|---:|
| 0 | 0.50 |
| 1 | 0.75 |
| 2 | 1.00 |
| 3 | 1.125 |
| 4 | 1.25 |
| 5 | 1.50 |
| 6 | 2.00 |

Each grid point has its own 50-set convergence pilot under the longer section 3 pilot settings (4,200 sweeps, same thresholds), seeds `31261216 + 10000*j + i`. Require both pilot checks before scoring that point.

For each passing point generate 1,000 independent sets with seeds `32261216 + 10000*j + i`. Apply the frozen \(c_*\). Count failed sets as misses. More than 10 failed sets invalidates that point.

Report the rejection count, power, Monte Carlo standard error, exact two-sided 95% binomial interval, median G and median t at every completed point. Report the original theoretical-cutoff rejection rate on the same sets descriptively.

Define the observed grid estimate

\[
s_{80}=\min\{s:\widehat{\mathrm{power}}(s)\geq0.80\}.
\]

Also report the smallest grid point whose one-sided 95% exact lower bound reaches 0.80. This second quantity describes uncertainty and is not a selection rule for another run.

Complete the entire fixed grid. Report any nonmonotonicity. Do not interpolate, fit a curve, extend the grid or select favourable W directions. If no point reaches 80%, report “80% not reached on the tested grid.” If a pilot or fit-failure gate prevents a complete map, report the available points and mark the minimum unresolved.

These W scales describe synthetic effect distributions. No real W is assumed or inferred. The real S1d requirement remains power ≥0.80 at A+B with half the train gain. Its simulations must use the validated design-specific cutoff and count actual rejections directly. The corresponding MDE80 remains in G units.

#### 8. Order, stops and compute

| Order | Step | Condition to proceed |
|---|---|---|
| 1 | Registration, implementation and synthetic selftests | Separate approvals and all tests pass |
| 2 | One longer N2 pilot | Both checks pass |
| 3 | Seven null calibration arms | Complete, finite cutoffs and failure limits met |
| 4 | Freeze cutoff and provenance | Hashes and set manifests verified |
| 5 | Seven independent validation arms | Every arm passes section 5 |
| 6 | Power pilots and fixed grid | Report feasibility and uncertainty |
| 7 | Return results to Bence | No automatic next stage |

A failed null gate closes this proposed test as written. A technical interruption permits resumption only from verified completed sets under identical hashes and seeds. No replacement of failed statistical sets. A missing or inconsistent manifest gives no result.

**Estimated GitHub Actions runner hours.** The observed Amendment 12 timing was approximately 25–45 minutes per 2,000-set null job, according to the round 110 report. Linear estimates using those timings are:

| Work | Sets | Runner hours |
|---|---:|---:|
| Null calibration | 28,000 | 5.8–10.5 |
| Independent validation | 42,000 | 8.8–15.8 |
| Power map | 7,000 | 1.5–2.6 |
| Scored sets total | 77,000 | 16.0–28.9 |

Allow separately for the longer N2 pilot, seven power pilots, startup, aggregation and selftests. Budget approximately **18–33 runner hours** for the synthetic programme, subject to measured pilot times. Parallel jobs reduce elapsed time only. Split jobs into fixed set ranges where needed. The real design-specific work is outside this estimate.

#### 9. Approval boundary

Bence's approval of 2026-12-23 covers local registration, writing `lead1216_a13.py` with its tests, and its entry in the allowed scripts. It does not approve any other change to allowed scripts, commit, push, dispatch, downloads, Stage B work, real labels, oracle requests, real calibration, query counting or any look.

Amendment 12's recorded failure remains. The original train and confirmation rules remain in force pending separate approval of their real calibrated implementation. No synthetic result opens a sealed partition or changes the four-animal claim limit.

#### Reporting clarification to section 5 (2026-12-23, orchestrator; before any code or run; no cutoff, gate or decision changes)

1. The calibration report gives, per arm, the t quantiles at 1, 5, 25, 50, 75, 90, 95, 96, 97.5 and 99%, over the n valid (not failed) sets with their raw t. Quantile p is the order statistic min(n, ceil((n + 1) p)), one-based, without interpolation. Median t is the 50% value. The share with positive G also uses the valid sets.
2. The calibration rejection rate at c* is reported in two forms: valid sets that reject divided by 4,000, and the same count plus failed sets divided by 4,000. The second matches the validation convention. The failure count is reported beside them. Both are descriptive.

### Amendment 14: exact two-label block updates for synthetic calibration (in force once committed, 2026-12-25)

#### 1. Why

Amendment 12 failed its N2 convergence pilot (maximum split-R̂ 1.010224226, limit 1.01). Amendment 13 repeated that pilot with fresh sets and longer chains. It also failed (maximum 1.0589618111108066, run 51432546313). Check 2 passed both times. No N2 scoring followed either failure. Both failures stand.

Diagnostic replay (run 51622576085) reproduced the second maximum exactly. All 12 exceedances occurred in one of 50 sets (seed 28261219), in batch 3. The traces suggest slow switching between two label mixtures involving labels 0 and 3. The worst effective sample size was approximately 56. A development rerun with per-clone records (seed 28261219) found two of the batch's clones above 1.01, index 349 (62 cells, split-R̂ 1.195) and index 347 (27 cells, 1.012).

This change follows inspection of that failure. Seed 28261219 is for development only. Its results cannot qualify the replacement sampler.

#### 2. Replacement sampler

Replace the Gibbs sampler in every synthetic generation step, including pilot initialisation, with `gibbs_block`.

One sweep consists of the existing systematic single-cell scan followed by one round over all 15 unordered pairs of distinct labels, in a fresh uniformly random order independent of the current state.

For each pair \(a,b\), update clones independently conditional on their generating parameters.

1. Hold all other labels fixed. Let \(m=n_a+n_b\).
2. Enumerate \(r=0,\ldots,m\), assigning \(n_a=r,\ n_b=m-r\).
3. Draw \(r\) with probabilities proportional to
   \[
   {m\choose r}\exp(E(n)),
   \]
   where \(E(n)\) is the unchanged registered log weight excluding the multinomial coefficient. Include all baseline, pair, size-dependent pair and triple terms. Subtract the maximum log weight before exponentiating and sample in proportion to the resulting weights.
4. Update the counts before the next pair. After all 15 pairs, assign the resulting label counts uniformly at random to the clone's cells. One assignment at the end is valid because cells within a clone are exchangeable and the pair updates use counts only.

Each block draws from its exact conditional distribution. Every component preserves the registered joint distribution, so their composition preserves it. Record statistics after the complete sweep.

#### 3. Unchanged choices

Keep Amendment 12's generating distributions, animal-specific models and 555-clone layout (SHA256 `70468991cd68485040063bdba2dc4beb96931723402c96981cc825e486a72c8e`). Keep offset penalty 10 and both model penalties 1. Do not repeat penalty selection.

Retain Amendment 13 sections 4, 5 and 7 and its reporting clarification for synthetic work, subject to the sampler, seeds, pilots and execution rules here. Section 6 remains subject to separate approval. Earlier numerical results remain historical. No earlier pilot pass carries forward.

#### 4. Correctness before pilots

Require all synthetic selftests to pass before any registered pilot.

- Compare block conditional probabilities with independent enumeration of small clones under both M2 and M3, including repeated labels, unequal baselines, batch offsets and size-dependent interactions.
- Verify detailed balance for each individual block and stationarity of the complete sweep against enumeration.
- Test count conservation, cell reassignment, empty pairs, numerical stability, reproducibility and agreement of sampled frequencies with exact probabilities.
- Freeze test cases and numerical tolerances before running the registered tests.

On the previously failing development set, the old and new samplers gave maximum split-R̂ values of 1.058962 and 1.002474, respectively. Counts above 1.01 were 12 and 0. Minimum effective sample sizes were 56 and 2,374. For clone 349 the maxima were 1.195 and 1.004. Local time per 1,000 sweeps was 7.2 s and 16.3 s.

#### 5. Fresh seeds and convergence

Use `base + 10000*j + i`, with zero-based set number \(i\). Index \(j=0,\ldots,6\) follows N0–N6 or the existing ascending power grid.

| Phase | Base | Sets per arm or point |
|---|---:|---:|
| Null pilot | 33261216 | 50 |
| Calibration | 34261216 | 4,000 |
| Independent validation | 35261216 | 6,000 |
| Power pilot | 36261216 | 50 |
| Power | 37261216 | 1,000 |

These ranges are disjoint from each other and the earlier registered simulation ranges.

Development run 51635794114 reused 50 pilot seeds per arm. All seven passed check 1. N1 alone failed check 2 (Q = 49.65, T = 1/81, cutoff 2/81).

Development warm-up run 51771891861 at bb8625e completed all 14 jobs. The archived `experiments/results_lead1216/a14_warmup/warmup_summary.json` has SHA256 `f29f3b49e3b1f19c981bc691ba2cb720401e69139804f1feb049df3f40413969`. It records the pre-registration script SHA256 `f6be99c3321b2b10a27a7a0653e06c8c2638cb20006cefd0f6bb87478e321d48`. These seeds had already been used. Neither development run can qualify the sampler.

For each of 50 used parameter sets in each of N0–N6, the warm-up used fresh independent streams for two classification, four estimation and 64 production chains. At sweeps 200, 400 and 800, no D, M or Q test flagged at p ≤ 0.05/63 with either 200- or 400-sweep reference blocks and 20,000 centred bootstrap draws per arm and length. The smallest p was 0.010 (N2 Q at 800). N0 Q at 200 gave p = 0.036 with 200-sweep blocks. Maximum estimation split-R̂ was 1.0048 in N2 and ≤1.0021 elsewhere. The lengths agreed and `investigate` was false. The 95% intervals for the largest absolute pooled deviations of individual statistics had half-widths up to about 1.8 SD at sweep 400 and 1.4 SD at sweep 200. This check could exclude only large drift.

The fixed rule selects **B = 200**, the earliest window clear there and at all later windows across all arms. This chooses the length only. Use four pilot starts (the simulated observation after 500 sweeps from a uniform start, one uniform and two marginal). Run 4,200 sweeps per chain with burn 200 and production at sweep 200. Use sweeps 201–4,200 for split-R̂, the 80 pseudo-production sweeps 401, 411, …, 1,191 (step 10), and reference sweeps 3,701–4,200 inclusive. Each scored set uses one draw after 200 sweeps from a uniform start.

Require every split-R̂ ≤1.01 and the unchanged Amendment 1 D/M/Q check. Keep statistics, rounding, sparse classification and zero-variance rules unchanged. For illustration, an independent false-stop chance of 1–3/81 per arm for check 2 gives roughly 8–23% for at least one of seven arms. This is no guaranteed bound. Loosening the check after the N1 failure would let that outcome drive the rule.

For each batch with a split-R̂ above 1.01, report per-clone label-count trajectories and effective sample sizes by label. Count changes between adjacent retained sweeps within chains for the label with the largest count range in that clone. These diagnostics have no eligibility threshold.

#### 6. Order, stops and compute

1. Pass the synthetic selftests and all seven null pilots before scoring.
2. Repeat all seven calibrations. Freeze and hash the common cutoff and provenance.
3. Independently validate all seven arms under Amendment 13's limits. Run validation jobs one at a time across **all** arms. Restore the entire verified tree from the preceding job before starting the next. Stop after the first 100-set block that makes passing impossible. Preserve completed prefixes and write the stop summary, including incomplete and unrun arms.
4. Only after validation passes, repeat all seven power pilots and score qualifying points. Preserve the incomplete-grid reporting rule.

One attempt. Any failed null gate stops this amendment. No replacement seeds, removed arms, relaxed limits or additional sweeps. Return full gate values, failed-set identities, diagnostics, available results, hashes and runner usage to the owner.

Place the pinned warmup_summary.json in OUTDIR. Pin its exact bytes in PLAN along with the chosen window and the SHA256 of the entire UTF-8 PREREG_LEAD1216.md with LF endings. Commit experiments/lead1216_a14_attempt.json before starting. Its fields are attempt_id (nonempty string), registration (text hash), code_sha256 (combined code and test hash), settings (exact PLAN) and stages. Use stage keys selftest, pilot, calibrate, validate, power-pilot and power, in that order. Omit stages until they open.

Before each dispatch commit the current stage with status open and an ordered runs list. Its first entry contains a chosen public token. Pass the latest token with --dispatch-token to every job and summary in that dispatch. Registered jobs require a numeric GITHUB_RUN_ID and explicit GITHUB_RUN_ATTEMPT of 1. Preserve the entire shared run tree including the receipt binding each token to its GitHub run ID. Check restored checkpoint identities against those receipts. For a technical interruption only, commit an appended runs entry with a new token, old_token naming the previous token and a nonempty reason. Start a new dispatch on unchanged code and settings. Keep verified checkpoints and fill only missing parts. No retry after a stop marker.

Jobs sharing one filesystem lock the validation tree before publishing a checkpoint and check for a stop again inside the lock. A failure publishes the stop marker and checkpoint manifest under that same lock. Separate GitHub runners cannot see each other's local locks or stop markers. The dispatcher must enforce global sequencing and transfer the latest tree, including any stop marker, even after a failed job.

Write the summary before closing the record. On validation failure, stop scoring immediately and generate the failure summary in the same dispatch before recording stopped. Require the surviving checkpoint manifest to match the stop marker exactly. Keep the runs list and commit the SHA256 of the exact summary file bytes (distinct from its internal checksum) and status passed or stopped before proceeding. The calibrate entry pins the cutoff through the summary digest. A stopped record forbids further execution. Power ends with status terminal even when complete is false and the estimates remain unresolved. Code cannot prevent someone editing the record or withholding results or receipts. Git history makes committed changes visible.

Maximum workload is 700 pilot sets and 77,000 scored sets. At B = 200 the whole amendment takes about 33 four-core runner-hours at 14.69 seconds per 1,000 sweeps and 0.884 seconds per fitted set. Allow extra time for startup, pilot statistics, diagnostics and contention. Use 14 jobs per pilot phase, two per arm or grid point (sets 0–24 and 25–49), and up to 77 scoring jobs of 1,000 sets.

This amendment is in force once committed under the owner's standing instruction of 2026-12-25 to choose next steps. It covers synthetic stages only. Real-data work, sealed access and any oracle request stay unauthorised.

### Amendment 15: fresh attempt of the Amendment 14 plan (in force once committed, 2026-12-25)

#### 1. Why

Amendment 14 stopped at its selftest stage (run 51796085846, commit c9222df). Of 132 tests, 131 passed. `test_registered_plan` failed because it read a draft file that was never committed and is therefore absent on the runner. No sampler test failed. No pilot, calibration, validation or power set was run, so no Amendment 14 seed was used and no outcome of the sampler was seen. The stop stands. `experiments/lead1216_a14_attempt.json` stays closed as stopped and its result tree stays unchanged.

The owner approved this fresh attempt on 2026-12-25 after being told of the failure, its cause and the one-attempt rule.

#### 2. What changes

- `test_registered_plan` no longer reads the draft. It checks the committed text, its pinned SHA256 and that the Amendment 14 record remains stopped.
- The registration hash, the amendment heading checked by the code, the attempt record (`experiments/lead1216_a15_attempt.json`), the output directory (`experiments/results_lead1216/a15`) and the public tokens are new. The script name, the inner directory name `A14` and the sweep selector are kept.
- Before registration, the complete selftest suite must pass in a clean checkout that contains committed files only.

#### 3. What does not change

Everything else in Amendment 14 applies word for word: the sampler, generating distributions, layout, penalties, warm-up selection B = 200, seeds, set numbers, limits, stage order, stop rules, technical-interruption rule and workload. The Amendment 14 seeds are reused because none was drawn for a registered set.

One attempt. Any failure of a selftest or null gate stops this amendment, whatever its cause. This amendment covers synthetic stages only. Real-data work, sealed access and any oracle request stay unauthorised.
