# PREREG HG-3: does disagreement among independent predictors rank which clones are predictable?

Opened 2026-12-14 (Astra design; Bence: "Design the preflight", "Run stage 1", "Yes, all of it").
Novelty: lit/novelty/HG-3.md (not found; 0 same-data precedents). COVERAGE row HG-3.

## Gates

- H16 PASS (registered question). H22 PASS (within-unit clone ranking, no between-condition contrast). H25 PASS.
- Open: endpoint construction (stage 1), H21 counts (stage 2), H26 MDE and H19 power (stage 3).
- Planned look: committed-blood barcoding set, partition C only (A/B spent). Spending C needs Bence's verbatim last-partition OK. No pooling across sets, no fallback.
- Each stage stops the chain on failure.

## Stage 1: endpoint-construction screen (synthetic, no data)

Script experiments/hg3_s1_endpoint.py, sweep sweeps/hg3_s1_2026_12_14.txt (GitHub Actions).

- 5,000 synthetic data sets. Each: 200 evaluation clones plus a separate training pool of 3 x 200 clones from the same generator (one third per predictor; no evaluated clone is trained on); 4 observations per clone.
- Features: 30 Gaussian, AR(1) correlation rho 0.5. Outcome: 7 categories, logits = X W x 0.5, W a fresh 30x7 N(0,1) matrix per data set; the 4 observations per clone are iid draws.
- Predictors (same features): A multinomial ridge (C = 1); B random forest, 500 trees, min leaf 5; C 15-nearest-neighbours.
- D = total variation distance between A and B probability vectors. E = 1 - fraction of the clone's 4 outcomes matching C's top category.
- T = Pearson correlation of global average midranks of D and E, each centered within C-predicted category.
- Null arm: permute complete outcome vectors within C-predicted categories (shared inputs kept). Planted arm: from the unpermuted outcomes, each outcome matching C's top category is replaced, with probability 0.5 x D percentile, by a category drawn uniformly from the other 6.
- Test: 199 within-category permutations per arm per data set, p = (1 + #ge) / 200, upper tail, reject at p <= 0.05. One null and one planted replicate per data set.
- Seeds: default_rng([20261214, data set index]).

PASS iff all of: |mean null T| <= 0.02; null rejection rate (FPR) <= 0.06; planted mean T >= 0.20; planted rejection >= 0.80. Otherwise STOP; HG-3 closes failed_gate.

## Stage 2: H21/H22 counts (Sonnet lane, train only) - not yet authorised to run

Committed-blood set train rows, existing C7-S3 RNA features and 7-group mapping. Eligible clone: >= 1 early cell and >= 4 labelled late cells (deterministic 4-cell subsample). PASS: >= 120 eligible train clones, >= 60 contributing, both rank variances > 0; oracle-only structural count in C >= 60.

## Stage 3: H26/H19 (Sonnet lane, train + synthetic) - not yet authorised to run

Five-fold clone cross-fitting on train to estimate T; 5,000 bootstrap complete refits at C's structural n (eligibility losses, clustering, outcome noise kept); power.py sim_power with within-stratum permutation mixtures. PASS only if T > 0, FPR <= 0.06, 80%-power MDE <= 0.5 T, and power at 0.5 T >= 0.80.

## Stage 1 details fixed before the run (2026-12-14, from the script build)

Each clone observation is one training row (800 rows per predictor); D percentile = midrank(D)/200; forest seed drawn from the per-set rng, other forest and 15-NN settings sklearn defaults; T = 0 if a centered rank vector has zero variance; the null arm is one within-category permutation of complete outcome vectors, then 199 further permutations give p. Report verdict is "incomplete" unless all 5,000 sets are present.
