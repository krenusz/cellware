# C20 S0 amendment 2 (approved 2026-12-07 (Bence: Yes, run it))

Context: amendment 1 gate (look, f 0.3, kappa 0.6, L 50 px; power >= 0.8, |bias| <= 0.05, coverage >= 0.90) FAILED on power,
0.725 both frames (run 47783762972). Rho at a bound is the sole cause of 43/44 (frame1) and 44/45 (frame2) unusable fits;
frame1 all 43 at the 0.05 lower bound, frame2 43 lower + 1 upper (0.995) (c20_s0_amend1_fails.txt, c20_s0_amend1_rho.txt).
Those fits are the best finite optimum over the fit starts (not shown to be global); the Wald/sandwich SE there is invalid: kappa biased low
(-0.20 / -0.15), SE tiny, coverage 0.00 / 0.39 (c20_s0_amend1_rho.txt). Counting them under the Wald rule breaks coverage.

Change (test only; generator, model, bounds, seeds, look size unchanged):
1. Test of kappa = 0: founder-level profile likelihood-ratio statistic, LR = 2 (max ll free - max ll at kappa = 0).
   Every finite fit counts, including rho at a bound (no Hessian needed). A sim with no finite fit counts as non-rejection.
2. Critical value calibrated by simulation, not chi-square (rho is unidentified when kappa = 0): 400 null sims per frame at
   kappa 0, f 0.3, L 50 px, look size, separate seed block; critical value = 95th percentile of null LR. Reported size = share
   of a further 200 null sims above it (must be <= 0.06).
3. Interval for kappa: profile-likelihood 95% interval using the same calibrated cut-off (quantile of the null LR).
4. Gate per frame, unchanged thresholds: power >= 0.8 (share of the 200 amend1 seeds rejecting), coverage of the profile interval
   >= 0.90, |bias| of kappa-hat over all finite fits <= 0.05.
   Known risk: with all fits included, frame2 bias on the amend1 sims is about -0.053 (all 200 finite fits, from rounded summaries), so frame2 may fail the bias rule as written.
   The bias threshold is NOT changed after seeing that number.
5. Outcome: both frames pass -> S1 pre-registration. Either frame fails -> C20 closes failing the amendment-2 gate; A/B/C unspent.

Compute: GitHub Actions sweep (null 600 + alt 200 per frame, profile fits). Simulation only, train geometry, no outcomes.

## Amendment note, 2026-12-07 (before any run)

Null generation and the null refit use kappa = 0.001 (the fit's lower bound) instead of exactly 0. Reason: at kappa = 0 two cells at the same
position have residual correlation exactly 1, so the covariance is singular; the train geometry has such quartets (77/200 in frame1, 16/188 in
frame2 with a zero distance), and the null simulation and the kappa = 0 refit break down (found by the selftest, no run yet). The LR statistic
tests kappa = 0.001 against the free fit; the calibration, size check, power and coverage rules are unchanged. Guard added: a refit that returns
the 1e12 failure penalty counts as no finite fit (a non-rejection, never an LR value); the number of such fits is reported.
Approval (Bence, 2026-12-07, verbatim): "Yes, kappa 0.001"; earlier, on the pre-registration commit fbb7a9a: "approved, keep the commit".
