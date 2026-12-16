# Spec: preacquisition_check.py (advisory, 2026-12-15)

Purpose: before any download, seal or reopen, check a candidate's metadata card against FAILURE_LESSONS.md section 2. Advisory: prints a verdict, exit 0 always unless `--strict` (then exit 1 on FAIL or UNKNOWN). Stdlib only; power from `experiments/power.py` (`rho_power`, `mean_power`). Reads only the card JSON; never opens data/ or partition maps.

## Input: one JSON card (or a list of cards)
Fields (any may be missing or null = unknown):
- `id`, `claim` (str), `unit` (str), `unit_independent` (bool)
- `eligible_units` (int, total independent eligible units before split)
- `look` ("A", "A+B", "A+B+C"; default "A+B")
- `split` (dict of fractions, default {"train":0.4,"A":0.2,"B":0.2,"C":0.2})
- `endpoint_from_tree` (bool), `invariant_lineage` (bool), `variation_beyond_lineage_shown` (bool)
- `comparison_arms` (bool: claim compares treatments/conditions), `units_per_arm_min` (int)
- `novelty` (unchecked|novel|not_found|partly|published)
- `public_files_verified` (bool), `sample_map` (bool)
- `effect_kind` ("rho" or "mean"), `r_min` (float, default 0.25), `effect`, `sd` (for mean), `shrink` (default 0.5)
- `binary_split_min_side` (int, optional)
- `train_effect`, `mde80` (optional, for H26)

## Checks (each returns PASS / FAIL / UNKNOWN with a one-line reason)
1. scope: claim and unit present, else UNKNOWN.
2. novelty: published -> FAIL; unchecked/missing -> UNKNOWN; else PASS.
3. availability: public_files_verified and sample_map true -> PASS; any false -> FAIL; missing -> UNKNOWN.
4. endpoint: endpoint_from_tree true -> FAIL; invariant_lineage true and variation_beyond_lineage_shown not true -> FAIL; missing -> UNKNOWN.
5. replication (H22): if comparison_arms true: units_per_arm_min < 3 -> FAIL, missing -> UNKNOWN; if false -> PASS.
6. look arithmetic (H13): split fractions must sum to 1 (tol 1e-9) else FAIL; look "A+B+C" -> FAIL (one partition must stay sealed); look_units = floor(eligible_units * sum of look fractions); eligible_units < 75 -> FAIL (S0 minimum); print look_units.
7. power (decision 18): rho: power = rho_power(r_min*shrink, look_units) (r_min 0.25 is pre-shrink, decision 18; fixed after Astra review) must be >= 0.8 AND look_units >= n_required (smallest n with power >= 0.8; no hardcoded 500) -> PASS; otherwise FAIL. mean: mean_power(effect*shrink, sd, [look_units/2, look_units/2]) >= 0.8. Missing inputs -> UNKNOWN.
8. information: if binary_split_min_side given, < 30 -> FAIL.
9. H26: if train_effect and mde80 given: mde80 <= 0.5*train_effect -> PASS else FAIL; missing -> UNKNOWN (not FAIL; pre-acquisition this is usually unknown).

Overall verdict: FAIL if any FAIL; else UNKNOWN if any UNKNOWN; else PASS. UNKNOWN never becomes PASS.

## CLI
`uv run --project .. python -I preacquisition_check.py card.json [--strict] [--json]`

## Regression cases: `preacq_cases.json` + test `tests/test_preacq.py` (repo tests dir, pytest) or a `--selftest` flag
Expected verdicts (6/6, zero false passes):
1. 4539d field: eligible_units 1107, look A+B, rho r_min 0.25, unit field, endpoint_from_tree false, comparison_arms false, novelty unchecked -> FAIL (look 442 < 500).
2. Digital Development: eligible 1368, invariant_lineage true, variation not shown, comparison_arms true, units_per_arm_min null -> FAIL.
3. OMIX709: eligible 2000, invariant_lineage true, variation not shown -> FAIL.
4. A+B+C pool of 4539d (look A+B+C) -> FAIL.
5. arm replication: comparison_arms true, units_per_arm_min 2, otherwise passing -> FAIL.
6. synthetic positive: eligible 3000, all fields good, novelty novel, files+map true, rho r_min 0.25 -> PASS (look 1200, power check printed).
Plus 7 (extra): same as 6 with novelty missing -> UNKNOWN (proves unknown != pass).
Also test: split arithmetic exact for 1107 -> A+B = 442.

## As built (2026-12-16, after four Astra review rounds)
Code supersedes the text above where they differ: strict booleans and numeric validation before arithmetic; look parsed as a set (any order, no duplicates, A+B+C FAIL); split needs train/A/B/C > 0 with every partition >= 1 unit; binary_split applicability field; decision 18 pinned (shrink 0.5, r_min <= 0.25, power = rho_power(r_min*shrink, n), n_required printed, no hardcoded 500); mean power from actual arm_units; power errors FAIL. 34 regression cases in preacq_cases.json.
