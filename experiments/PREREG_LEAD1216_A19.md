# LEAD-1216 A19 — prediction beyond fitted classes and pairs

Parameters and rules fixed for registration, 2026-12-27. Exploratory, post hoc. Same training clones as A17/A18. A/B/C remain sealed. No training labels before the committed gate passes. Few donors and unresolved label provenance limit interpretation.

## Joint and conditional

Given clone size \(n\ge3\), donor \(d\), A17 indicators \(x\), set \(h=(1,x,\log n)\), \(\pi=\operatorname{softmax}(h^\top\beta)\). Class emissions \(\theta_c\) are categorical. For ordered cell labels \(y\),

\[
P_m(y\mid x,d,n)=\frac{1}{Z_m(x,d,n)}
\left[\sum_{c=1}^{11}\pi_c\prod_{i=1}^n\theta_{c,y_i}\right]
\exp\left\{
\sum_i b_{y_i}^\top h
+\frac{\sum_{i<j}(J_{y_i y_j}+U_{d,y_i y_j}+J'_{y_i y_j}\log n)}{n-1}
+\mathbf{1}_{m=3}\frac{\sum_{i<j<k}W_{y_i y_j y_k}}{(n-1)(n-2)}
\right\}.
\]

\(Z_m\) sums the numerator over all ordered assignments. Pairs are symmetric, the shared tensor fully symmetric. Use A17 centering and donor contrasts for \(U\). For focal cell \(i\),

\[
q_k=\frac{\sum_c\pi_c\theta_{c,k}\prod_{j\ne i}\theta_{c,y_j}}
{\sum_c\pi_c\prod_{j\ne i}\theta_{c,y_j}} .
\]

The conditional is softmax over candidate labels of log q plus the terms in the exponent involving i. Hold log q fixed only during optimization. At every systematic Gibbs update remove the current cell, recompute the entire class predictive vector from the current remaining labels, draw, then restore the updated count.

## Fitting and scoring

Use the A17 seed-0 donor split and 2,859 scoring clones. Keep the same five folds, indicators and log size. Map rare levels on each training fold first. Fit the A18 penalised class likelihood on that training fold with 11 classes and ten starts. No class selection. Compute offsets for training and test cells using the fitted model and each cell's own remaining clone. Fit C2 then warm-start C3 by the A17 penalised pseudo-likelihood with offset. Use unit penalty, donor penalty 10, unpenalised intercepts.

Use joint L-BFGS (SciPy L-BFGS-B without bounds) over class coefficients and emission logits. This solver was chosen before registration for speed on synthetic data, never on A19 results. For training clone counts \(Y\) and \(\theta=\mathrm{softmax}(\text{emission logits})\) by row, maximise

\[
\sum_i \log\sum_c \pi_{ic}\exp\left(\sum_k Y_{ik}\log\theta_{ck}\right)
+\tfrac12\sum_{c,k}\log\theta_{ck}-\tfrac12\|\beta_{1:}\|_F^2 .
\]

The first coefficient row is the unpenalised intercept. Set constant slopes to zero since the intercept absorbs them. Group identical covariate rows only within each training fit and retain all emission columns, including zero counts, in the half-count penalty. Start from zero coefficients and A18's Dirichlet(1) emission draws, applying one half-count emission update under uniform class priors. Use analytic gradients, maxiter 5000, maxfun 10000, ftol 1e−11, gtol 1e−4 and maxcor 20. Drop nonconverged or numerically invalid starts. Take the largest penalised objective, resolving ties by first start. If all ten starts fail, the fit fails. Use the same procedure for observed, generating and simulated fits, including mixing and real analyses.

G averages held-out C3 minus C2 log scores first over cells within clone, then equally over clones. Use A17 clone SE and t. Fit the generating C2 including the class fit on all scoring clones with observed levels and no rare merge. Each fitted null starts uniformly and runs 1,000 sweeps for both the gate and real analysis. In every simulated set repeat all fold fitting, including rare mapping and class fitting. For B nulls use

\[
p=(1+\#\{t_b\ge t\})/(B+1).
\]

A call always requires both \(p<0.05\) and \(G>0\). With B=100 at most four ties or exceedances qualify.

## Synthetic worlds and pilot

Use only the pinned aggregate A17 layout (layout_sha a0302226336bc19d89b5473e5cd72853dda3a8df477bfd10ca9288d0554829ce). Independently permute expanded donor-library groups, sizes and coded targets in that order. Keep donor-stage associations. The actual pairing is unknown. Apply the donor split to the invented order.

Use f proportional to (4136,3433,2463,1993,1987,1914,1535,1137,391,26,18) from experiments/results_lead1216/a17/main.json. Class c emits (1−r)f plus mass r at c. Class logits have intercept log f, independent normal indicator slopes of SD 0.24 and no log-size slope. Use J = j times identity and W = w times the outer cube of v, where v is a seeded permutation of four (1,−1) pairs followed by three zeros. Other generating terms zero. W1 adds only W to W0a. This is an optimistic benchmark attributing the whole target excess to three-way effects.

| World | r | j | w | Pilot mean plain A17 G | Plain M3 mean |
|---|---:|---:|---:|---:|---:|
| W0a | 0.18 | 2.65 | 0 | −0.003864 | −1.21059 |
| W0b | 0.58 | 0 | 0 | 0.001302 | −1.57643 |
| W1 | 0.18 | 2.65 | 0.475 | 0.002973 | −1.14469 |

Generate independent outer sets exactly. W0b uses a direct class draw. For W0a and W1, conditional on class, sum count weights within each direction group by convolution. Each label with count m contributes \(\theta_{c,k}^m\exp(j\binom m2/(n-1))/m!\). For positive and negative group counts a,b use triple sum \(((a-b)^3-3(a-b)(a+b)+2(a-b))/6\). Weight classes by prior times their partition sums, draw group totals including the triple factor, then sample counts backwards. The common n! cancels. Within-clone ordering is immaterial to scoring.

Pilot command **match --workers 2** uses four independent replicates, sharing random numbers across amplitudes within replicate. These streams are separate from mixing and gate draws. Only plain A17 G determined w. Tried 0.900, 0.325, 0.458 and 0.475, stopping within 0.00035 of the target increment 0.0067. Achieved W1 minus W0a 0.006837 nats (paired SE 0.000878). A17 G was 0.003104 and the supplied reference null about −0.0036. The A18 real.json M3 mean was −1.43214. The pilot is small and absolute scores differ. No A19 power tuning.

Use NumPy default_rng with first seed 19261227. Suffix 0 selects layout, 1 slopes, 3 direction, (2,i) pilot. Number worlds k=0,1,2 in table order. Draw with suffix (b,k,i) for b=7 mixing or 4 gate. Phase P = 19261227 + 1000 × ((3b+k) × 200 + i), or 19261227 + 5000000 for real. Use suffix (6,P,s) for Gibbs draw s starting at 1. Use A18 stream(3,P+s,11,fold,start) for class initialisation with s=0 on the observed set, folds 0–4 or 5 for generation, starts 0–9.

## Mixing prerequisite and acceptance

Before any outer analysis run 40 independent fitted-C2 chains per world on separate synthetic sets, two per lane per world (indices lane and lane+20). For runtime, before any gate draw, the registered chain length changed to 1,000 sweeps. Compare fully refitted A19 G at 1,000 and 4,000 sweeps of the same chain, with matched class seeds. In each world require mean paired change exactly zero or absolute mean change strictly below three paired SEs (A16 paired_check). Missing records block progress. Any failed replicate, invalid gain or failed comparison stops the gate. This diagnostic can miss slow mixing.

Use 200 outer sets per world with 100 fitted nulls each. A failed outer fit or inner refit counts as a call in W0a/W0b and a miss in W1. Require at most 15 calls separately in W0a and W0b and at least 160 in W1. These are engineering acceptance thresholds. They do not demonstrate 5% size or 80% power.

### Fixed stopping and resumption rules

For the gate alone, score the observed set first. A valid G ≤ 0 is a no-call with zero nulls. Otherwise fit the C2 generator and process nulls 1 through 100 in batches of four. Each worker runs one complete chain and refit with serial class starts. Observed and generator fits may parallelise starts. Resolve every start tie by first maximum in start order. Save the batch and read results in index order, regardless of completion order. Stop at the fifth null t ≥ observed t, including ties, since even 6/101 exceeds 0.05. Otherwise finish all 100. A failed observed fit, generator or inner refit encountered in the decision prefix gives the adverse outcome. Ignore all later batch results, including failures. Never estimate p from a shortened sequence.

Assign lane L (0–19) indices L, L+20, … below 200. For each index visit W0a, W0b, W1 in order. Each lane has 30 fixed outer sets. Skip completed sets and continue until the deadline, completion or a visible gate failure. Each runner sees the committed snapshot plus its own writes. Replay available outer records in ascending index order within each world, even with gaps. Stop the gate when any W0 reaches 16 calls or W1 reaches 41 misses. Adverse counts cannot decrease, so this failure is final. Concurrent lanes may overshoot. Report each failing world's boundary index and all extra completed indices beyond it separately from its decision prefix. Passage requires all 600 records and all three thresholds.

Each outer.json stores the observed result, ordered null t prefix (including a failed attempt as null), number used, reason, failure flag and decision. Validate every record, including extras, by replay. Summaries count sets completed, sets used, calls, failures and stopping reasons by world. Recompute mixing decisions exactly. Only comparisons of saved and recomputed mixing deltas and SEs allow roundoff (relative tolerance 1e−10, absolute 1e−12). Pins and all decision fields must match exactly.

Dispatch all 20 lines initially for mixing. Collect and commit mix.json records before outer work. After each dispatch collect and commit new JSON checkpoints, then run **status** for missing mixing indices and the required one-based sweep lines. Do not overlap dispatches. Write each checkpoint to a temporary file in the same directory, reject conflicts and publish by atomic replacement. Resume observed.json and indexed null files, regenerating C2 from the same seeds if needed. Once no lines remain run **summary** and commit it. Recheck committed evidence, code, plan and layout pins before real access.

The workflow allows 360 minutes per job. Use four workers per job and at most 20 jobs at once. Stop launching work at 18,000 seconds (five hours) and finish the in-flight fit or batch. A local synthetic **benchmark --workers 4** measured 15.12 s for five-fold scoring, 3.48 s for the generator and 52.21 s for four parallel 1,000-sweep null refits. A batch starting just before cutoff projects to finish at 18,052 s, leaving about 59 minutes before the workflow limit for setup and upload. Runner speeds and mixing batch times are unverified.

For planning, assume the measured W0a timings for every world and no early stopping. Each full outer needs 25 batches, about 1,324 s including scoring and generation. W0a, W0b and W1 each require about 3.68 h per lane (73.55 lane-hours per world across 20 lanes). At 11.03 h per lane overall, project three outer dispatches plus one mixing dispatch. Early stops can reduce this and slower runners or interruptions can increase it. No gate calls were used for timing.

## Real analysis and interpretation

Only **real** can access the A17 training reader, after verification of a matching committed passing summary and its evidence. Recheck layout, split and counts. Require all 999 refitted nulls regardless of observed gain or exceedances. A fitting failure stops the real analysis.

If called, report “a shared three-way term improves prediction beyond this fitted eleven-class-plus-pair model; exploratory evidence only”. Otherwise report “no demonstrated incremental predictive gain”. Neither establishes or excludes a biological three-way rule. Without a call, no further three-way tests on these clones.
