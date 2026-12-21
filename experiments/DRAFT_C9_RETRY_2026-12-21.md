# C9 retry: draft and recommendation (2026-12-21)

DRAFT. Not in force, nothing run, nothing opened. Bence asked for this plan on 2026-12-21; novelty was checked first, as the register demands.

## Recommendation: do not run the planned retry
The plan was four fixed models (logistic, elastic net, kernel logistic, shallow boosting) on the training clones, to predict the day 5 neutrophil versus monocyte split from day 2.5 chromatin.

1. **Published in kind** (supervisor round 80, high confidence; second search by the lookup lane agrees on the facts). The source paper of this data set, https://doi.org/10.1038/s41587-023-01931-4, predicts a clone's main day 5 cell type from day 2.5 chromatin (72.7 %), expression (75.6 %) and both (86.5 %), and already compares logistic regression, random forest and boosted trees. Neutrophil and monocyte are separate classes there.
2. **Power.** At 97 effective clones the smallest correlation found with 80 % power is about 0.28 by the Fisher formula and 0.29 by the C9-S3 bootstrap error. The old model gives 0.26 on unseen clones. H26 halves the used-data effect first, so a model would need about 0.58.

## What is still open
Does chromatin add information beyond expression, for the continuous neutrophil share, on strictly unseen clones? Not found in print.

Why it is not proposed as a run now:
- It is a new question, not a stronger model for the old one, and needs its own gates.
- It needs clones with both early chromatin and early expression cells, so fewer than the 142 structural (97 effective) clones.
- An added effect is normally smaller than the whole effect (0.26), while the smallest detectable one is about 0.29.

## What would reopen it
A public barcoded blood data set with early chromatin and expression in the same clones and later fates, large enough for the halved effect (about 490 effective clones if the 0.26 is halved to 0.13; more for an added effect). Watch list only.

## Limits of the novelty check
- The exact neutrophil versus monocyte score was not found; the paper does not say whether its validation kept clones apart.
- The two searches disagree on whether one 2026 preprint (https://doi.org/10.64898/2026.09.09.750484) uses this data set. It uses expression only, so the verdict does not depend on it.
- Some hits could not be opened. The lists are not complete.

celltag_lsk partition C stays sealed and is the last one (H13).
