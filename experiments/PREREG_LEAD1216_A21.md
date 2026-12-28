# LEAD-1216 A21: a better three-way test (synthetic only)

Bence: "Build it" (2026-12-28). No real labels are read. Written before any A21 code or number.

## Question
A20 showed that the A19 worlds hold enough information at 2,859 clones. Can a test that learns the founder types, the pair effects and the shape of the three-way effect use it, without false calls?

## Null model
Each clone has a hidden class c with weight exp(x b_c), x = intercept, covariates, log size, as in A19. Given c, counts y have weight prod_k theta_ck^y_k / y_k! times exp(sum_k J_k y_k (y_k - 1) / 2 / (n - 1)). One normaliser per clone over classes and counts, as in the A19 sampler. Fitted jointly by penalised maximum likelihood (0.5 squared slopes, 0.5 Dirichlet count, 0.5 squared J), sums exact by convolution, 3 starts, best kept.
Number of classes: lowest AIC among 4, 8, 11, 14. AIC and not BIC, because too few classes leave a false three-way signal while too many only cost power.
The pair table is diagonal in the fit. Off-diagonal pairs enter as nuisance scores, so only small ones are covered.

## Statistic
Per clone, the 286 symmetric three-cell counts over (n - 1)(n - 2), minus their exact expectation under the fitted null, minus their regression on the nuisance scores (class weights, emissions, all 66 pair terms). Shape: one pattern v over labels, effect v_a v_b v_c for cells of labels a, b, c. v is zero for labels with under 1% of cells. T = the largest standardised score over v, 20 fixed starts. The score is odd in v, so both signs are covered.

## Cutoff
39 sets drawn exactly from the fitted null, each put through the whole procedure, including the choice of class number and the search for v. Call if p = (1 + number at or above T) / 40 is at most 0.05.

## Stage 1, run now
20 sets from W0a (classes and pairs, no three-way effect) and 20 from W1 (same plus the effect), A19 layout, 2,859 clones, fresh random numbers.
- W0a: 4 or more calls stop this version. A test at exactly 5% would be stopped 1.6% of the time.
- W1: 10 or fewer calls stop this version. A test with power 0.80 would be stopped 0.3% of the time.
- A set with any failed fit counts against the test: a call in W0a, no call in W1.
Passing both only opens a full gate (200 sets per world, including W0b and an effect that is not of the one-pattern shape), registered separately. It does not open the real clones, which stay under the owner stop.

## Limits
The planted effect has exactly the one-pattern shape and the planted pairs are diagonal, so Stage 1 favours the test. The amplitude is optimistic, see A20.

## Amendment 1 (2026-12-28, after adviser review, before any A21 result)
- "Regression on the nuisance scores" means projection through the origin, no intercept, from the summed per-clone score products at the fitted null, with a pseudoinverse for redundant directions. An intercept would force the summed score to zero.
- A fit has failed only if none of its 3 starts gives a valid converged solution. One failed start is not a failed fit.
- That too many classes only cost power is an assumption, not shown. The W0a sets test the procedure as a whole.
