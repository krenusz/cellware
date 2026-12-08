# C19: can fates plus two kinship levels identify the coupling? (pre-registered 2026-12-06)

Bence: "yes" (route A, after C18 closed as a negative bound: measured exposure separates inheritance from
surroundings only if the coupling kappa is known).

## Question
With sister pairs and cousin pairs (kinship levels 1 and 2), binary fates and measured exposure, is kappa
identifiable from the joint fate-exposure distribution, without fixing the residual exposure correlations?

## Novelty (Codex result12, 2026-12-06)
PARTLY. Extended family designs use several relationships to estimate inheritance-environment covariance
(doi 10.1375/twin.12.1.8; 10.1017/thg.2020.76); kinship-level correlations constrain lineage state dynamics
(doi 10.1073/pnas.1504407112). No identification result for this binary-fate model found.
Exposure moments alone: q_j = kappa^2 r_j + (1-kappa^2) c_j, one new unknown c_j per level, so identification,
if any, must come from the fates.

## Data
None. Theory and exact grid only. No partition read, no download.

## Model (C18 amendment 1 extended)
- State on a tree: sisters share mother (corr r1 = rho^2), cousins share grandmother (r2 = rho^4).
- x_i = kappa*s_i + sqrt(1-kappa^2)*z_i; corr(z) = c1 for sisters, c2 for cousins, both free.
- M: logit P(f_i=1) = a + b*s_i + g*x_i. Calibration as C18 (marginal 0.3).
- Observed unit: one sister pair plus one cousin of each (four cells), fates and x.

## S0 (local, exact)
Fisher information of (a, b, g, rho, kappa, c1, c2) at grid points rho {0.6, 0.75, 0.9}, kappa {0.3, 0.6, 0.9},
c1 {0.2, 0.6}, c2 = c1/2, b and g each in {0, calibrated}. Report the smallest eigenvalue and the expected SE of
kappa and g per 1250 units.
- Clarification before any run (Bence 2026-12-06): the unit is a two-generation tree, two sister pairs (B1, B2 sisters), with all four cross pairs cousins (rho^4, c2). The pass/stop basis is 1250 units vs 1250 C18 sister pairs. The equal-cell basis (1250 units vs 2500 C18 pairs) is reported as an extra figure and does not affect pass or stop.
- Identified: information matrix full rank (smallest eigenvalue > 1e-6 relative) at every point with b > 0.
- Pass: identified, and expected SE(g) at n 1250 within 2x of the C18 known-kappa SE at the same point.
- Stop: rank deficient anywhere with b > 0, or SE(g) > 2x known-kappa everywhere: close C19 as negative
  (two levels do not rescue identification without a restriction); route B (distance-tied c) is the fallback.

## Compute
Local, small; script c19_ident.py by the Sonnet lane, with selftest. S1 (power) only after S0 passes,
pre-registered then.

## Route B, run in parallel (2026-12-06; Bence: "both", "use codex")
Restriction: residual exposure correlation tied to measured distance, c(d) = exp(-d/L), with d observed per pair
and L unknown. Question: are kappa and L identified from exposure moments alone across pairs with varied d
(sisters and cousins pooled), and how precisely at 1250 pairs?
S0-B (Codex, analytic + small exact check): derive identification of (kappa, rho, L) from q(d, j) = kappa^2 r_j +
(1-kappa^2) exp(-d/L); report the condition on the spread of d needed; expected SE(kappa) at 1250 pairs for
rho 0.75, kappa {0.3, 0.6, 0.9}, L 1, d ~ Uniform(0, 3).
Pass: identified, and SE(kappa) <= 0.05 at kappa 0.6 (the C18 misspecification of 0.15 then sits at >= 3 SE).
Stop: not identified, or SE(kappa) > 0.05 everywhere.
- Allocation fixed before the numeric check: 625 sister + 625 cousin pairs, d ~ Uniform(0, 3) within each level; standardized Gaussian pairs, known marginals.

## Amendment 1: 2 x 2 design, route x tree shape (2026-12-06, before any route A result; Bence: "i meant both route and tree shape A B so 4 scenario")
Route B was already run on independent pairs (625 sister + 625 cousin); that result stands as reported. This adds tree shapes to both routes. Pass/stop rules for each route are unchanged.
- Tree a: two sister pairs; the four cross pairs are cousins (rho^4, c2).
- Tree b: one sister pair; B1 and B2 are cousins of each other and of both sisters (one sister pair, five cousin pairs).
- Cells: A-a (running, c19_ident.py, Sonnet lane), A-b (same script, tree b), B-a and B-b (Codex: route B Fisher information per tree, with d ~ Uniform(0, 3) drawn per pair in the tree, 1250 trees).
- Basis: 1250 trees vs 1250 C18 sister pairs (primary); the equal-cell figure is extra only.
- Readout: one 2 x 2 table of verdicts (pass / stop / mixed / in-between) with SE maps. No ranking of shapes is chosen after the fact; tree a stays the primary shape because it is the common two-generation tree.
Fixed before running.

## Amendment 2: planar positions for route B trees (2026-12-06, after a covariance failure, before any verdict; Bence: "go forward with your supervision")
Reason: amendment 1 drew six pair distances independently; these need not fit together, and at kappa 0.6 the four-cell covariance had negative eigenvalues (Codex result15). This is a design change after seeing that failure, logged as such. No verdict was read.
- Cells are placed in a plane; every distance comes from positions. exp(-d/L) is a valid covariance for Euclidean distances, so the joint covariance is valid.
- Tree a: pair 1 centre at origin, pair 2 centre at offset v; each sister pair split by offset u_j around its centre. |u_j|, |v| ~ Uniform(0, 3), angles uniform, all independent.
- Tree b: sisters split by u around the origin; B1 and B2 at independent offsets v1, v2 from the origin, |.| ~ Uniform(0, 3).
- Everything else (rules, kappa grid, 1250 trees, basis) is unchanged. A check that the minimum eigenvalue is > 0 over all draws is reported.
Fixed before rerunning.

## S1B: finite-sample check of route B on trees (pre-registered 2026-12-06 before running; Bence: "1, run it on gh action")
Question: does the maximum-likelihood estimate of kappa reach the information-bound precision of amendment 2 at 1250 trees?
- Generator and likelihood: the route B model on trees exactly as in amendment 2 (planar positions, c(d) = exp(-d/L)), reference code E:/codex_work/cw_astra_10/c19b/s0b_tree2.py, ported into experiments/c19b_sim.py.
- Cells: tree a, tree b x kappa {0.3, 0.6, 0.9}; other parameters at the amendment 2 grid centre. 1250 trees per sim, 200 sims per cell. Fit all free parameters by ML from several starts; record kappa-hat, its Wald SE and fit failures.
- Readout per cell: empirical SD of kappa-hat, bias, 95% Wald coverage (Wilson interval), fit-failure rate.
- Pass: at kappa 0.6, in both shapes: empirical SD <= 0.05, |bias| <= 0.02, coverage within [0.90, 0.98], failures <= 5%.
- Stop: at kappa 0.6 empirical SD > 0.05 in both shapes.
- Otherwise: mixed, reported as such.
- Selftest before the sweep: the likelihood reproduces s0b_tree2.py's information at one point (numeric Hessian within 5%), and a 20-sim local smoke.
Compute: GitHub Actions (sweeps/), synthetic only. Fixed before running.

## Re-scope and S2B: shared sister environment (pre-registered 2026-12-06 before running; Bence: "1, re-scope and pre-register it"; Codex result17)
Re-scope: C19's question becomes "under which spatial assumptions can the coupling kappa be estimated reliably from family trees with positions?" Route A stays provisional pending the overflow recheck. Route B pass (amendment 2) and S1B are the correctly specified baseline.
S2B question: does an extra environment shared only within sister pairs (beyond distance decay) bias kappa-hat when the original model is fitted?
- Generator: the S1B generator, plus a sister-only shared component: residual exposure z gets an added term so that a fraction m of residual variance is shared within each sister pair (not across cousins); total residual variance unchanged. m in {0.1, 0.3}.
- Fit: the original route B model (no sister term), exactly as in S1B.
- Cells: tree a, tree b x kappa {0.3, 0.6, 0.9} x m {0.1, 0.3}; 1250 trees, 200 sims per cell.
- Readout and thresholds as S1B: empirical SD, bias, 95% Wald coverage (Wilson), failures.
- Robust (per m): at kappa 0.6 in both shapes |bias| <= 0.02 and coverage within [0.90, 0.98].
- Fragile (per m): at kappa 0.6 |bias| > 0.05 or coverage < 0.80 in either shape.
- Otherwise: mixed.
- Claim allowed if fragile at m 0.1: route B needs the absence of extra sister environment, the same trap as C18 in another form.
Compute: GitHub Actions, dispatched after S1B finishes, synthetic only. Fixed before running.

## S3B: fit with a free sister-environment term (pre-registered 2026-12-06 after S2B FRAGILE, before running; Bence: "Yes, pre-register")
Question: if the fitted model includes the sister-only shared fraction m as a free parameter, do bias and coverage of kappa-hat recover, and what does it cost in precision? Rationale: cousins do not share the sister-only component, so sister vs cousin pairs at overlapping distances should separate m from kappa.
- Generator: exactly the S2B generator (m in {0, 0.1, 0.3}; m 0 = S1B generator, checks the cost of the extra term when it is absent).
- Fit: the S1B model plus free m in [0, 1) (logit scale), several starts; all other parameters free as in S1B. Record kappa-hat, Wald SE, m-hat, failures.
- Cells: tree a, tree b x kappa {0.3, 0.6, 0.9} x m {0, 0.1, 0.3}; 1250 trees, 200 sims per cell.
- Selftest before the sweep: information-matrix rank check at the grid centre with m free (full rank required in both shapes; if rank-deficient in either shape, STOP without sweeping, verdict "m not identified"), plus a 20-sim local smoke.
- Readout: as S1B, plus SE ratio = mean Wald SE(kappa) with free m / S1B SE at the same kappa (m 0 cells).
- Recover: at kappa 0.6 in both shapes and both m {0.1, 0.3}: |bias| <= 0.02, coverage within [0.90, 0.98], empirical SD <= 0.05, failures <= 5%.
- Fail: at kappa 0.6 |bias| > 0.05 or coverage < 0.80 or SD > 0.05 in either shape at m 0.1.
- Otherwise: mixed.
- Claim if Recover: family trees with positions identify kappa when a sister-environment term is fitted, and cousins make that term estimable; the SE ratio is the stated price. Claim if Fail: route B cannot separate sister environment from coupling at this design; C19 closes on that.
Compute: GitHub Actions (sweeps/), synthetic only. Fixed before running.

## S4B: stress test of S3B under misspecified sister environment (pre-registered 2026-12-06 after S3B RECOVER, before running; Bence: "Yes, log + stress test")
Question: does the S3B fit (constant sister-only m) still recover kappa when the true extra environment has a different form?
- Fit: exactly the S3B model (free constant sister-only m). No changes.
- Generators (all at total residual variance unchanged, kappa 0.6, other parameters at the grid centre):
  - F1 distance-dependent: sister shared component scaled by exp(-d/L_s), L_s = L/2, chosen so that the mean shared fraction across sister pairs is 0.1.
  - F2 heterogeneous: m drawn per tree from Beta with mean 0.1 and SD 0.07.
  - F3 leak to cousins: sister-only fraction 0.1 plus a cousin-level shared fraction 0.05 (shared by all four cells of a tree, beyond distance decay).
- Cells: tree a, tree b x F1, F2, F3; 1250 trees, 200 sims per cell.
- Readout: as S3B (SD, bias, 95% Wald coverage with Wilson CI, failures, mean m-hat).
- Robust (per form): in both shapes |bias| <= 0.02, coverage within [0.90, 0.98], SD <= 0.05, failures <= 5%.
- Breaks (per form): in either shape |bias| > 0.05 or coverage < 0.80.
- Otherwise: mixed.
- Claim: the C19 result is stated with the list of forms under which it holds; any form that breaks is named as a limit. F3 is the key threat, because the identification rests on cousins not sharing the extra environment.
Compute: GitHub Actions (sweeps/), synthetic only. Fixed before running.

## S5B: fit a distance-decaying sister term (pre-registered 2026-12-06 after S4B, before running; Bence: "2, run S5B first")
Question: is kappa still identified when the sister-only share decays with distance and the fit models that form, i.e. is the S4B F1 break a misspecification of the constant-m fit or a loss of identification?
- Fit: S3B model with the sister term m*exp(-d/L_s) instead of constant m; m in [0, 1) (logit), L_s > 0 (log) free; several starts.
- Generators at kappa 0.6, other parameters at the grid centre: G1 = S4B F1 (true decaying share); G2 = S2B constant m 0.1 (checks the decaying fit when L_s is effectively infinite); G0 = no sister share (cost when absent).
- Cells: tree a, tree b x G0, G1, G2; 1250 trees, 200 sims per cell.
- Selftest before the sweep: information rank at the G1 truth with m and L_s free, both shapes. Rank-deficient in either shape -> STOP, verdict "decaying sister term not identified with kappa", no sweep. Then a 20-sim local smoke per generator.
- Readout: as S3B (SD, bias, 95% Wald coverage with Wilson CI, failures, mean m-hat, median L_s-hat), plus SE ratio vs S1B.
- Recover: under G1, in both shapes |bias| <= 0.02, coverage within [0.90, 0.98] (point estimate), SD <= 0.05, failures <= 5%.
- Fail: under G1 in either shape |bias| > 0.05 or coverage < 0.80 or SD > 0.05.
- Otherwise: mixed. G0 and G2 are reported, not gated.
- Claim if Recover: the F1 break is misspecification; a flexible sister term restores kappa, at the stated SE price. Claim if Fail: kappa is not separable from a distance-decaying sister environment at this design; that is a limit of C19.
Compute: GitHub Actions (sweeps/), synthetic only. Fixed before running.

## S6B: combined sister term, constant plus decaying (pre-registered 2026-12-06 after S5B, before running; Bence: "1")
Question: does one fit with sister term m_c + m_d*exp(-d/L_s) recover kappa under all sister-environment forms tested so far, and at what precision cost?
- Fit: S3B model with sister share m_c + m_d*exp(-d/L_s); m_c, m_d >= 0 with m_c + m_d < 1 (softmax-type parametrisation), L_s > 0 (log); at least 6 starts; SE from the full numeric Hessian at m_c, m_d floored at 0.02 (same choice as S5B). m_c, m_d or L_s at a bound is not a failure; kappa, rho or L at a bound, non-PD Hessian or no finite fit are failures.
- Generators at kappa 0.6, grid centre: G0 no sister share; G1 = S4B F1 (decaying); G2 = constant m 0.1; G3 = S4B F2 (per-tree Beta m, mean 0.1).
- Cells: tree a, tree b x G0, G1, G2, G3; 1250 trees, 200 sims per cell.
- Selftest before the sweep: information rank at the G1 truth and at a mixed truth (m_c 0.05, m_d 0.1, L_s 0.5), both shapes. Rank-deficient -> STOP, verdict "combined term not identified with kappa", no sweep. Then a 20-sim smoke per generator.
- Readout: per cell SD, bias, 95% Wald coverage (point estimate; Wilson CI reported), failures, mean m_c-hat, m_d-hat, median L_s-hat, SE ratio vs S1B.
- Recover: under G1, G2 and G3, in both shapes: |bias| <= 0.02, coverage within [0.90, 0.98], SD <= 0.05, failures <= 5%.
- Fail: under any of G1, G2, G3 in either shape |bias| > 0.05 or coverage < 0.80.
- Otherwise: mixed. G0 is reported, not gated (bias and coverage still stated; failures expected at the boundary).
- Claim if Recover: a combined sister term makes kappa estimable without knowing the sister-environment form, at the stated SE price. Claim if not: C19 states which forms each fit tolerates.
Compute: GitHub Actions (sweeps/), synthetic only. Fixed before running.
- S6B amendment 1 (2026-12-06, after the smoke, before any sweep result is read; delegated call under Bence's "go forward with your supervision"): the Wald SE is taken from the numeric Hessian at the fitted values, not at m_c, m_d floored at 0.02. The floored point is not the maximum, and in the smoke it made almost every non-fit a "Hessian not PD" artefact (G0 18/18, G1 9/9). Parameters that sit at a bound (m_c or m_d < 1e-3, or L_s at its limit) are held fixed and dropped from the Hessian. A non-PD Hessian at the fitted point still counts as a failure. The thresholds are unchanged. The first dispatch (run 47680358194) is cancelled unread. S5B used the floored Hessian too, so its G0 failure rate (about 20%) may be partly this artefact; that is noted, and S5B is not re-scored.

## C19 close (2026-12-06)

- 2026-12-06 C19 CLOSED (Bence: "1"). Claim (simulation only): coupling kappa is estimable from four-cell family trees with positions when the sister-environment term matches its true form (S1B/S3B recover; sister term costs SE x1.4-1.5). A distance-decaying sister share breaks the constant fit (S4B F1) and the decaying fit recovers it (S5B G1). The combined fit is MIXED (S6B): it overfits a constant or varying share, +0.03-0.04 kappa bias (diag6). Practical rule: fit the simplest sister term the data support. Novelty PARTLY: precedents Kruuk & Hadfield 2007, Stopher et al. 2012, van Vliet et al. 2018, SOUR 2026 (joint ancestry+space, no sister term or coupling); ours is the kappa design, cousin-based sister term, its SE price and the decay failure. Route A stays provisional. Side note left open: combined optimiser stops below the nested optimum in 8/20 sims.
