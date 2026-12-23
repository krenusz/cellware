# LEAD-1216 — Second label route, approval draft

**Recommendation:** Complete independent validation of the improved classifier first. Prepare a genuinely different classifier as a contingency. Keep the 0.70 gate throughout.

## 1. What failed and what remains possible

The original nearest-centroid classifier scored **0.6384** across 14 types and 209,946 test cells. Excitatory and inhibitory recall was only 0.356 and 0.306. Both were frequently misclassified as CR. No implementation fault was found.

The subsequent age-restricted, class-balanced multinomial regression reached **0.866**, with neuron recalls of 0.965 and 0.985, across three held-out development animals. This is promising development evidence. Independent validation remains outstanding.

The immediate obstacle is obtaining admissible validation counts. The latest benchmark reproduced the required matrix but projected 5.39 hours against the 4.8-hour limit.

Evidence: `EXPERIMENT_LOG.md:17023–17032,17075–17093,17262–17273`. The deposited query has no alternative raw layer (`results_lead1216/r2c_routes.json:36–61`).

## 2. Ranked untried routes

**1. Frozen regression with independent validation through the public cloud archive.**

[GSE226451](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE226451) supplies 761,529 reference cells. [GSE306257](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE306257) supplies public annotations and reads. The registered subset contains 147,552 cells, four animals and 26 libraries. The alternative archive totals 369 GB.

The 0.866 development score and age overlap support testing. Cheapest check is the existing synthetic block-counting result, followed by the smallest real library. Kill this counting route on verified matrix disagreement.

`EXPERIMENT_LOG.md:17133–17141,17270–17285`.

**2. Depth-robust regression on GSE226451.**

Use the same public reference, restricting development to the original build animals. Train with independently thinned copies of each training cell at 25%, 50% and 100% retained molecules, equally weighted. This could improve robustness to shallower measurements.

Cheapest check: reproduce configuration 4, then compare held-out-animal performance under fixed thinning. Reject unless the new model retains 0.70 on intact cells and both neuron recalls, and improves mean performance across reduced depths. Requires a new amendment and fresh independent validation. Benefit unverified.

**3. Alternative independent validation using [CRA007718](https://ngdc.cncb.ac.cn/gsa/browse/CRA007718).**

Public reads cover five developmental stages. The [published study](https://elifesciences.org/articles/90325v1) reports 53,259 cells from eight embryos, including E70 and E80. Relevant ages and both neuron classes make transfer plausible.

Cheapest check: establish public per-cell author labels and animal assignments. Neither verified. Reject if unavailable, insufficient animals qualify, or uncorrected counts cannot be established. No switch following a validation score.

## 3. Approval requested for route 1

1. Review the synthetic block test. Require exact agreement with planted counts and whole-file processing.
2. Finalise and register Amendment 11, including toolkit hashes, streaming merge and oversized-file verification. **Bence’s approval required.**
3. Separately approve the smallest-library download and benchmark. Require both counting paths to reproduce the registered SHA256 exactly.
4. Require projected and measured resource limits of 4.8 hours, 11.2 GB disk and 12.8 GB memory before separately approving the long benchmark and full count. Retain all 26 libraries, encrypted outputs and ≥90% linkage per library.
5. Separately approve one frozen Stage B score. Require ≥313/446 markers, registered class support, animal-averaged balanced accuracy ≥0.70 and each neuron recall ≥0.70. Any prediction spends the attempt. Failure rejects this object without retuning.

Only a pass permits proposing train-only query counting. No clone information enters classification. A/B/C remain sealed. Tissue-to-culture transfer remains unverified.

`PREREG_LEAD1216.md:420–449,479–493,547–551,578–585`.

**Scope:** Draft only. No downloads or runs performed.