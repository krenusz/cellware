# Method amendment draft: clustered power (CP-1)

Status: CLOSED 2026-12-16 (Bence: "Drop CP-1"). Structural flaw: under decision 18 r_min is the observed unit-level correlation, so reliability <= 1 can only lower power; no look under 501 units can qualify. Kept as a record. Not binding. The current rules (H13, H22, H26, decision 18) stay in force until Bence approves. Dataset-independent: written before any candidate is scored, and it never reopens a closed set automatically (FAILURE_LESSONS.md section 2).

## Problem
Some candidates have few independent units but several repeated continuous measurements per unit. The current screen powers on unit count alone, which ignores the extra precision those measurements give the unit mean. Counting measurements as units would be pseudoreplication. CP-1 credits the repeats only through the reliability of the unit mean.

## Frozen design (fixed before simulation)
1. **Unit:** the independent unit (clone, embryo, donor), as under H15. It is the only n in any power figure. Repeats never enter n.
2. **Estimator:** average each unit's m_i measurements, then take a Spearman correlation across units, computed only on the looked partition. No mixed model, so there is no fitting choice to tune.
3. **Reliability of a unit mean:** R_i = m_i*ICC / (1 + (m_i-1)*ICC), using the Spearman-Brown formula. Rbar is the harmonic mean of R_i over units, which is conservative when cluster sizes are unequal.
4. **ICC source:** estimated on train only, by one-way ANOVA. Power uses the lower bound of its 80% bootstrap interval over units (2,000 resamples), never the point estimate.
5. **Power:** power = rho_power(r_min*shrink*sqrt(Rbar_x*Rbar_y), n_look), with r_min 0.25 and shrink 0.5 as in decision 18. A side measured once per unit has R = 1. Requires ≥0.80.
6. **Floors kept:** H22 (≥3 units per arm), H13 (never pool A+B+C) and H26 (MDE80 ≤ 0.5× the used-data effect) all still apply.
7. **Stopping rules:** if the ICC lower bound is ≤ 0, CP-1 gives no credit and the plain unit power applies. If any unit has m_i < 2, that unit's R_i = ICC. CP-1 can only lower the required effect through reliability; with Rbar ≤ 1 it never raises power above the unit-count ceiling.

## Validation (Sonnet lane, on GitHub Actions, synthetic data only)
- **Grid:** n_units {30, 60, 120, 250, 500}; m_i fixed {1, 3, 10} or drawn from a skewed distribution (geometric, mean 5); ICC {0.05, 0.2, 0.5, 0.8}; true r {0, 0.125, 0.25}; non-normal noise (t with 4 degrees of freedom) in half of the cells.
- **Runs:** ≥5,000 simulations per cell.
- **Pass, all of:**
  - false-positive rate ≤ 0.06 in every r = 0 cell;
  - the observed power at true r = 0.125 is never more than 0.05 below the CP-1 prediction (CP-1 must not over-promise);
  - CP-1 is never above the plain-unit power in any cell where Rbar is 1.
- **Fail on any single breach.** A failure means a fix to CP-1 plus a new frozen draft, never a loosened threshold.

## After validation
Opus reviews the calibration, then brings the amendment to Bence. Adoption would add a `clustered` block to the preacquisition_check card, with fields m_i summary and the ICC train lower bound. A synthetic pass validates the method only.
