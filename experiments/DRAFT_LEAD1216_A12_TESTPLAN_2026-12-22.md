# LEAD-1216 (macaque), Amendment 12 test plan, rev 2 (draft 2026-12-22, not in force, nothing run)

Companion to `DRAFT_LEAD1216_AMENDMENT12_2026-12-22.md` rev 2. No label, outcome or sealed count was used.

## 1. What can run now
- **Now, after approval:** the synthetic test (section 3). It uses only train clone sizes, donors, libraries and target codes.
- **Not yet:** the real calibration (section 4). It needs a valid cell-type label. The first label model reached 0.638 against the required 0.70, so there is none.
- Passing section 3 does not open section 4.

## 2. Fixed before any label is read
- **Coding:** animals in the order E60, E75, E80#12, E80#19; offsets sum to zero over animals by an orthonormal basis, so no animal is the reference.
- **Offset penalty:** one value for M2 and M3, from 0.1, 1 and 10. Maximise the mean clone-weighted held-out M2 log score across 100 independent sets (N1 generator, separate seeds) with five-fold clone CV; ties favour the larger penalty. This is done before any false-positive or power result is computed.
- **Lambda:** in the real data, retuned for both models by the registered tuning rule.
- **Checks in every fold:** all coefficients finite, optimiser converged, at least 3 occupied merged labels in every training fold with no unobserved fitted class, and which merged labels are present in each animal. A missing label in an animal is reported; its offsets are held by the penalty.
- **Order check:** the penalised fit does not depend on column order if no column is dropped. A test confirms it.

## 2b. Synthetic generator (fixed)
All draws are independent normals with the SD given. SD always means the SD per coefficient **before** projection; the vector is then projected with `Design.project` (sum-to-zero over labels) and, for animal offsets, centred over the 4 animals.

| Term | Value |
|---|---|
| Baselines h | 0 for the 4 common labels, -3.0 and -3.5 for the 2 rare ones, plus SD 0.3 |
| Target-code effects | SD 0.2 |
| log clone size effect | 0 |
| Common J | 1.0 for same-label pairs, SD 0.3 for the others |
| Common J' | SD 0.1 |
| W (P arms only) | every label triple SD s, fresh for each set; s = 0.5 in P1, 1.0 in P2; otherwise 0 |
| Baseline offsets per animal (all arms) | SD 0.3; 0.6 in N5 |
| J offsets per animal | by arm, table in section 3 |

Labels are drawn with the registered Gibbs sampler: one draw after 200 sweeps from a random start. The registered pilot rule for convergence is run once per arm; a fail stops that arm. W has no fixed direction because none is registered: the prereg uses the fitted W, which does not exist yet.

## 3. Synthetic test: does the change work, and what does it cost?
**Layout:** the 555 train clones as they are (A+B has 556). 6 labels: 4 common, 2 rare. Lambda = 1 for both models.
**Compared on the same sets:** the registered models (common J) and the new ones (animal-specific J).

| Arm | W | Differences built into the data | Sets |
|---|---|---|---|
| N0 | 0 | no J offsets | 2,000 |
| N1 | 0 | J offsets, SD 0.3 | 2,000 |
| N2 | 0 | J offsets, SD 0.6 | 2,000 |
| N3 | 0 | N1 plus offsets on the size-dependent coupling J', SD 0.1 | 2,000 |
| N4 | 0 | N1 plus separate J offsets for the two E60 libraries, SD 0.3 | 2,000 |
| N5 | 0 | N1 with baseline offsets SD 0.6 instead of 0.3 | 2,000 |
| N6 | 0 | J offsets from a heavy-tailed distribution (t, 3 df), scaled to SD 0.3 | 2,000 |
| P1, P2 | planted | N1 plus W from section 2b, s = 0.5 and 1.0 | 500 each |

- Base coefficients are drawn fresh for every set. Seeds: 25261216 + 10000 x arm + set number; penalty choice uses 26261216 + set number (100 sets).
- N3 to N6 break the model's own assumptions on purpose.

**Pass, all required, for the new models:**
- N0 to N6: false-positive rate at most 0.05 in each arm;
- sets containing any failed fit at most 1% in each arm; such a set counts as a false positive in N arms and a miss in P arms.

**Reported, not gates:** the same rates for the registered models; power in P1 and P2 for both, and the difference. W at these scales is a chosen size, so this shows the relative cost and not the power for the real effect.

**Early stop:** an arm is cancelled once it has more than 100 false positives, since it can no longer pass.

**How strict this is:** if the true rate were exactly 0.05, an arm would pass only about half the time, and all seven almost never. At 0.04 one arm passes about 99% of the time and all seven about 92%. This matches the registered S1b rule, which also stops above 0.05.

## 4. Real calibration (later, needs labels and oracle counts)
2,000 sets each at A+B counts, simulated from the new M2 fitted on train.

| Scenario | Change to the fitted model |
|---|---|
| C1 main | J offsets as fitted |
| C2, C3 | J offsets x 1.5 and x 2 |
| C4 | C1 plus fresh J offsets, SD 0.3 (covers offsets that were shrunk to near zero) |
| C5 | C1 plus J' offsets, SD 0.1 |
| C6 | C1 plus separate offsets for the two E60 libraries, SD 0.3 |
| C7 | C1 with baseline deviations doubled |

**Rule:** FPR at most 0.05 in every scenario. Sets containing any failed fit are at most 1% per scenario and count as false positives. The cutoff is never adjusted afterwards.

## 5. What each result means
| Result | Meaning | Action |
|---|---|---|
| Section 3: N0 fails | the test itself is off, even without animal differences | find the cause before anything else |
| Section 3: N1 or N2 fails | the offsets do not absorb animal differences | route does not work as written; back to Bence with the numbers |
| Section 3: only N3 to N6 fail | works only under its own assumptions | back to Bence: extend the model or narrow the claim |
| Section 3 passes, large power cost | valid but weaker | report; the real power step decides |
| Section 4: any scenario fails | too many false positives | no look; back to Bence |
| Section 4 passes | calibrated for these 4 animals under the listed scenarios | train effect and power steps, each with its own approval |

## 6. Before the synthetic test runs
1. Clone-id origin: done, see Amendment 12.
2. Code and tests: offsets sum to zero both ways; the new model equals the registered one when the offset penalty is very large; column order does not matter; the simulator with zero offsets matches the present one.
3. Time one set locally on synthetic data. Then Bence's approval of the amendment, the script and the run, each separately.
