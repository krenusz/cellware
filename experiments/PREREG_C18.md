# C18: identifiability bound for inheritance vs shared surroundings (pre-registered 2026-12-05)

Bence: "yes" (direction 3 after the 2026-12-04 high-ground review; Codex result8/9/10 in E:/codex_work/cw_astra_10).

## Question
For sister pairs with binary terminal fates, when do an inheritance model (fate bias carried by descent)
and a shared-surroundings model (fate bias set by local neighbourhood) give the same joint fate
probabilities? Outside that set, how much difference in surroundings between sisters gives power 0.8
to tell them apart at fixed family and specimen counts?

## Novelty (Codex, 2026-12-05, result9.md)
PARTLY PUBLISHED. Separating lineage from shared surroundings in relatives is established
(doi 10.1016/j.cels.2018.03.009; 10.7554/eLife.64779; 10.1038/srep27100; 10.1073/pnas.1504407112;
10.1111/j.1420-9101.2007.01377.x). No derived sister-separation threshold found. Literature coverage
of OpenAlex/Scholar was not fully verified.

## Data
None. Theory and simulation only; no partition is read, no download. H19 power gate applies to the
simulated designs, not to a real look.

## Models (fixed)
- Family: mother m, daughters d1, d2; fates f1, f2 in {0,1}.
- Inheritance (I): latent state s_m ~ N(0,1); s_di = rho*s_m + sqrt(1-rho^2)*e_i; P(f_i=1) = logistic(a + b*s_di).
- Surroundings (E): exposure x_i = c*x_shared + sqrt(1-c^2)*u_i, u_i ~ N(0,1); P(f_i=1) = logistic(a + g*x_i).
- Mixed (M): both terms.
- Design variable: exposure contrast delta = 1 - c (c = correlation of sisters' surroundings), measured
  exposure available (x observed) or not.

## Stages
- S0 (analytic): derive the joint distribution P(f1,f2) under I and E; state the equivalence set
  (expected: delta = 0 or exposure unobserved makes I and E match on any (rho, g) pairing with equal
  sister concordance). Check numerically by exact integration on a grid. Pass = derivation and grid agree
  to 1e-6.
- S1 (simulation): for families n in {500, 1250, 2500} and specimens k in {3, 6}, specimen random
  intercept sd 0.5, grid delta in {0, 0.1, 0.2, 0.4, 0.8}, effect sizes chosen so marginal sister
  concordance is 0.6: fit M by likelihood, test the exposure term given inheritance (LR test, specimen
  clustered by permutation of exposure within specimen, 1000 perms). 500 sims per cell.
- Readout: minimal delta with power >= 0.8 per (n, k); type I error at g = 0 must be <= 0.06.

## Pass / fail
- Chapter PASS: S0 equivalence set derived and verified; S1 type I <= 0.06 in all cells; a power curve
  per (n, k) reported with Monte Carlo SE (Wilson interval).
- Claim allowed: "identifiable iff delta > 0 with measured exposure; delta* for power 0.8 at n, k".
- No claim about real tissue.
- Stop at S0 if the derivation shows no equivalence set beyond delta = 0 (then the bound is trivial; report and close).

## Compute
S1 = 30 cells x 500 sims with 1000 perms is heavy: run on GitHub Actions (sweeps/), not locally.
Script: experiments/c18_ident.py (to be written by the Sonnet lane to this spec, with selftest).

## Follow-on
If delta* at n 1250, k 3 is small, it sets the target for a data hunt (direction 2 pooled worm/ascidian
atlases, parked as C18-POOL).

## Amendment 1 (2026-12-05, after S0; Bence: "write amendment 1")
Reason: S0 (results_c18/c18_s0.log) showed the fixed models are trivial. Inherited state and exposure
were independent, so any measured exposure effect points to E, even at delta = 0. Two prereg numbers
were also wrong: the sister correlation is c^2, not c, and concordance 0.6 cannot be reached by pure E
over the delta grid. This changes the model after seeing S0 and is logged as such. S0 is rerun before any S1.

Models (replace "Models (fixed)"):
- Inherited state: s_m ~ N(0,1); s_di = rho*s_m + sqrt(1-rho^2)*e_i.
- Exposure with coupling kappa in [0,1): x_i = kappa*s_di + sqrt(1-kappa^2)*z_i.
  - z_i = sqrt(c)*z_sh + sqrt(1-c)*u_i, so corr(z1,z2) = c.
  - Sister separation delta = 1 - c.
- I+: P(f_i=1) = logistic(a + b*s_di). Exposure is linked to state but has no effect.
- E: P(f_i=1) = logistic(a + g*x_i).
- M: both terms.
- Calibration: a is set so that marginal P(f=1) = 0.3. b or g is set so that the sister fate phi
  correlation = 0.15, which is reachable in all cells. The effect, not the concordance, is the input.

S0' (analytic + exact grid, local):
(a) For which (rho, kappa, delta) does I+ (b>0, g=0) give the same P(f1,f2 | x1,x2) as some E or
    M setting? Grid: rho {0.3, 0.6, 0.9}, kappa {0, 0.3, 0.6, 0.9}, delta {0, 0.1, 0.2, 0.4, 0.8},
    exposure observed. Report the minimum distance (max abs cell difference after best fit of the
    other model) per cell.
(b) The expected structure, to be checked rather than assumed: the separating information is the part
    of x not carried by s. Equivalence should hold or near-hold as kappa -> 1, and the within-pair
    contrast should matter when rho is high.
Pass: derivation and grid agree to 1e-6 wherever exact equivalence is claimed. The S0 log gives a
distance map per (rho, kappa, delta).
Stop: if the distance at kappa = 0.9 is above 0.02 for every delta, then sister separation never
matters (trivial again); close C18 as trivial.

S1 (unchanged otherwise):
- Same n and k grid, with kappa {0.3, 0.6, 0.9} added.
- Test = LR for g given b in M, with exposure permuted within specimen.
- Readout = minimal delta with power >= 0.8 per (n, k, kappa).
- Type I is checked under I+ with kappa > 0 (the hard null) and must be <= 0.06.
This is the last model change before S1.

## Check R (ridge), pre-registered 2026-12-05 before running (Bence: "Yes, test ridge")
Not a model change. S0' showed one dip (rho 0.9, kappa 0.9, delta 0.2: max distance 0.011). Hypothesis:
the closest approach of E to I+ lies at delta* = 1 - rho^2. At that point, sisters' exposure correlation
equals their inherited-state correlation.
- Grid: rho {0.6, 0.75, 0.9}; kappa {0.6, 0.9}; delta from 0 to 0.95 in steps of 0.025. Same calibration and
  metrics as S0'.
- Confirmed if, at kappa 0.9, the argmin of the max distance over delta lies within +/- 0.05 of 1 - rho^2 for
  all three rho. Report the min distance and L1 at the argmin for each (rho, kappa).
- Not confirmed: the dip is a grid artefact. The S0' map stands as the result.
Fixed before the run; no further tuning.

## Amendment 2 (2026-12-05, before any S1 run; Bence: "Yes, amend and run")
Reason: the S1 null in amendment 1 ("exposure permuted within specimen") is invalid under the hard null,
because shuffling breaks the state-exposure coupling that I+ keeps (Codex result11). Not a model change.
- Likelihood: per pair, P(f1,f2 | x1,x2) with s integrated out exactly (as in S0'). M parameters: a, b, g, rho,
  plus specimen fixed intercepts (k <= 6). kappa and c are estimated from the x pairs alone and plugged in.
- Test: LR for g = 0 (I+ vs M), reference chi-square(1).
- Type I: from the null sims (I+, g = 0, kappa > 0) in every cell; must be <= 0.06 (Wilson upper bound reported).
  If a cell exceeds 0.06, its power is read at the critical value calibrated from that cell's 500 null sims,
  and this is reported as such.
- Real-data null (for later use, checked here once): parametric bootstrap from the fitted I+, keeping each
  pair's measured exposures and the specimen structure, refitting I+ and M each time, B = 199. Check: at
  n 1250, k 3, kappa 0.9, delta 0.2, 100 null sims; bootstrap rejection rate <= 0.06.
- Grid: n {500, 1250, 2500} x k {3, 6} x kappa {0.3, 0.6, 0.9} x delta {0, 0.1, 0.2, 0.4, 0.8}; rho 0.75;
  500 sims per cell under M (g calibrated as in amendment 1, b at its I+ calibration) and 500 under I+.
- Readout: minimal delta with power >= 0.8 per (n, k, kappa), Wilson intervals; whether the dip near
  delta = 1 - rho^2 = 0.4375 shows as a power dip.
Runs on GitHub Actions (sweeps/), not locally. Fixed before running.

## Amendment 3 (2026-12-05, before any S1 run; Bence: "B, commit + push")
Reason: kappa is not estimable from exposure pairs (one moment, r_x = kappa^2 rho^2 + (1-kappa^2) c); with kappa
free, SE(g) is 5 to 85 at the I+ null (Sonnet spec check). That is itself a C18 result: without outside knowledge
of the coupling, I+ and E are not separable even with measured exposure.
- S1 treats kappa as a known design input; reported power is an upper bound and every claim says so.
- Misspecification check: refit with assumed kappa = truth +/- 0.15 (clipped to [0, 0.95]); report type I and power.
- kappa 0.3, delta 0.8: g cannot reach phi 0.15 (limit 0.139); cell marked not evaluable.
- Generator: specimen random intercept sd 0.5; n pairs split equally over k; under M, b = I+ value, g = E
  calibration, a re-set to marginal 0.3. Fit keeps specimen fixed intercepts as in amendment 2.
Fixed before running.
