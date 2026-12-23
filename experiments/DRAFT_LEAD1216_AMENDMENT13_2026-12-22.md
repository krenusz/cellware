### Amendment 13 — Empirical calibration of the held-out gain test (DRAFT, NOT IN FORCE)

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

Approval of this draft covers local registration only. It does not approve implementation, changes to allowed scripts, commit, push, dispatch, downloads, Stage B work, real labels, oracle requests, real calibration, query counting or any look.

Amendment 12's recorded failure remains. The original train and confirmation rules remain in force pending separate approval of their real calibrated implementation. No synthetic result opens a sealed partition or changes the four-animal claim limit.

NOTES

Prefer a new `lead1216_a13.py` importing the frozen Amendment 12 model and generator. Parameterise W, pilot windows, set ranges and seed namespaces. Save t directly (`lead1216_a12.py:245–259`). Reuse `PilotSet` and `pilot_gate` without changing their defaults (`lead1216_core.py:455–465,564–587`). Replace the existing rejection, early-stop and summary logic (`lead1216_a12.py:356–395`). Add immutable calibration manifests, exact binomial bounds, failure accounting, seed-disjointness and boundary tests. Real transfer needs a separate layout adapter because `Layout` hardcodes train counts (`lead1216_a12.py:59–78`). Amendment 11 is appended (`PREREG_LEAD1216.md:603–625`). Round 109's exact pilot length was unavailable, so 4,200 sweeps is proposed here. No files changed.