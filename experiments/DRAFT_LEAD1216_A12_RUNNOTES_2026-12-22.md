# LEAD-1216 (macaque), Amendment 12: run notes for the synthetic test (draft 2026-12-22, to be approved with the run)

The approved test plan is unchanged. These are the choices it left open, plus the fixes from supervisor round 102 (verdict: fix first).

**Status:** all eight items are in the script and tested. `lead1216_a12.py` is in the FOCUS.json allowed scripts (2026-12-22, Bence: "Approve both").

1. **Columns:** 5 target, 3 animal, 2 stage, 4 library, plus intercept and log N: 16 columns, expected rank 11. The draft amendment said 14 because the train table joined animal and stage. Stage is a registered covariate of its own, so its 2 redundant columns stay.
2. **Offset penalty:** lam_off/2 times the squared Frobenius norm of the symmetric offset matrices. The registered optimiser is unchanged.
3. **N4:** the two E60 library offsets are projected over labels, not centred over the two libraries.
4. **Pilot:** 50 sets per arm, seeds 27261216 + 10000 x arm + set. 5 groups (filled animal x library cells), all 6 labels unmerged. Starts: observed (one draw after 500 sweeps of the same simulated truth), uniform, two marginal. Registered 2,200 sweeps and limits.
5. **Penalty choice:** stops with no result if more than 1 of the 100 sets has a failed fit. A failed set is left out for all three candidates.
6. **Arms:** each arm needs its own passing pilot, runs in blocks of 100 sets, and stops after the block in which it can no longer pass. An incomplete arm can only be a fail, never a pass. Outer folds use seed 0.
7. **Reported:** labels absent from an animal, per fold and set, also in the penalty step; power difference in P1 and P2; no rate for an arm without sets.
8. **Summary:** refuses results from another layout, configuration or code version.

**Layout file:** `results_lead1216/a12_layout_2026-12-22.tsv`, 555 train clones, 4,463 cells, largest clone 73. Columns: size, animal, library code, target code; no clone id, no label. It reproduces the saved count table. SHA256 `70468991cd68485040063bdba2dc4beb96931723402c96981cc825e486a72c8e`, fixed in the script. Made by `lead1216_traintable.py layout`; that script changed after the saved count table was made, so the hash in the table's json belongs to the earlier version.

**Run:** `sweeps/lead1216_a12_2026_12_22.txt`, nine GitHub Actions jobs, one per arm. Each job does the penalty step (same seeds in every job, about 90 s), the arm's pilot, then the arm. The nine penalty files must choose the same penalty; the summary stops otherwise. The summary runs once on the downloaded files. Expected: about 40 minutes per N job, 20 per P job. Outputs go to `results_lead1216/a12/`.
