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
