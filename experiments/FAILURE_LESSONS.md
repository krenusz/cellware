# Failure lessons — 2026-12-15

## 1. Failure modes

Reviewed all 145 coverage rows, 38 retros and H1–H26. The table classifies 127 rows once each by primary blocker or disposition. These include 76 failed gates, 19 parked, 6 underpowered, 13 published closures, 11 do-not-repropose and 2 withdrawn. Counts describe registry rows, including overlapping searches and hypotheses.

| Failure mode | Count | Example IDs | Earliest check and prevention |
|---|---:|---|---|
| Published or pre-empted | 23 | C12, CAND-L, QS2-R2, LL-1 | Literature. Check the exact finding and same-data claims before designing. |
| Internal near-repeat | 7 | CAND-D, CAND-E, QS4-D2 | Registry. Compare estimand, controls and previous verdict. |
| Outside chapter scope | 3 | QE2, LL-2 | Question. State how either result changes the chapter answer. |
| Data unavailable or incomplete | 13 | CAND-H, CAND-X, DS-LOX | Deposit listing. Verify actual public files and release status. |
| Missing linkage or sampling map | 8 | CAND-F, W6-C3, RG1201, EMB1204-G | Schema. Require persistent IDs, parent links and matched observations across time. |
| Required measurement absent | 8 | QE3, W6-C1, QS5-X2 | Methods. Verify independently measured state and subsequent outcome. |
| Circular or inferred endpoint | 4 | C13, QS3-CO1, DCR-1, PK0P2-1 | Definitions. Trace predictor and endpoint construction back to raw observations. |
| Too few usable units | 14 | C5, CAND-I, C14-R, 4539D-1 | Metadata. Count eligible independent units at the planned look. |
| Insufficient assignment replication | 2 | CAND-V, QS1-D1 | Design. Require ≥3 independent assignment units per arm. |
| Cross-system claim infeasible | 5 | C17-JOIN, C17-LAW, C17-TLSX | Design. Check shared parameters, common scales and attainable minimum p. |
| Insufficient detectable effect | 10 | QS6-C1, QS6-C2, DRYAD-S1, LL-3 | Power. Calculate the effect ceiling and MDE before building. |
| Eligibility or invariant-lineage concerns unresolved | 4 | MS1204-2, C18-POOL, FT1-CMAP | Metadata. Establish family counts and marker variation beyond canonical identity. |
| Sparse or unreliable readout | 4 | C17-TSPLIT, QS1-C1, POOL1, HG-3 | Design. Count outcomes per unit and estimate reliability. |
| Non-identifiability or invalid null | 5 | DNR-W5, DNR-TSS, QS2-N3, C18 | Analysis. Derive competing predictions and test null calibration synthetically. |
| Searches, inventories or pending decisions | 17 | QS1, DS-WIDE, QS2-R1, FT2 | Resume. Reopen only with changed evidence or an explicit decision. |

## 2. Pre-acquisition checklist

1. **Scope.** Write one falsifiable headline claim, its unit, stopping rule and ≤3-step path to confirmation.
2. **Coverage.** Check prior IDs, related contrasts, spent conclusions and duplicate deposits.
3. **Novelty.** Check source claims, five leading references and the H25 classic search. Screen 25 titles, 10 relevant abstracts and 20 source references.
4. **Availability.** Verify public files, sample maps, identifiers, measurement definitions and provenance.
5. **Endpoint.** Require a separately measured outcome. For invariant trees, establish variation conditional on lineage identity.
6. **Replication.** Identify assignment units. Require ≥3 per arm for treatment comparisons. Account for shared specimens and batches.
7. **Look arithmetic.** Train 40%, A/B/C 20% each. A+B ≈40% of eligible units. Never pool all three. S0 minimum 75 eligible total.
8. **Power first.** Apply decision 18 before acquisition. Require r_min ≤0.25 under 0.5 shrink, approximately 500 eligible units per look under S1c.
9. **Information.** Count outcomes per unit × usable units. Require ≥30 per side for binary splits. Check noise, reliability and attainable separation.
10. **Confirmation feasibility.** Require H26 MDE₈₀ ≤0.5× used-data effect and simulated power ≥0.80. Verify actual subset counts through the oracle before spending.

## 3. Repeated orchestrator misses

- Acquisition and sealing preceded feasibility checks. QS6-C1/C2 and 4539D-1 illustrate the cost.
- Dataset-wide ratios replaced subset counts. The December search used incorrect 25%/50% look fractions.
- Literature checks followed implementation. Previous novelty reversals were inconsistently propagated.
- Assumed effects, transferred noise estimates and generous planted signals overstated power.
- Amendment churn delayed closure. H18 requires a retro after four amendments.
- Coverage checks and closure retros ran late. December 14 decisions 2–3 remain pending.

## 4. Astra corrections

- Treat ~500 as the adopted correlation screen. Exact contrast power depends on variance, clustering and measurement precision.
- Check split arithmetic independently. The two December candidates project approximately 547 and >800 A+B embryos.
- Distinguish unknown effective replication from demonstrated insufficiency.
- Invariant lineage does not automatically invalidate measured fluorescence.
- Separate structural feasibility, novelty, identifiability and power verdicts.

**Sources:** `COVERAGE.tsv:2–146`, `program.md:85–317,357–424`, `RETRO_*.md`, `EXPERIMENT_LOG.md:14185,16297–16299,16491–16502`, `lit/datasearch_2026-12-15.md:9–10`. No data or partitions read.

LESSONS-VERSION: 2026-12-15.
## Lesson added 2026-12-16 (CP-1 closed)
Before drafting a power-rule amendment, check that it can raise power under the existing effect definition. Repeated measurements improve the reliability of a unit mean, but when the minimum effect is defined on the observed scale (decision 18), that can only attenuate power. The fix would be to redefine the effect, which is a rule change that invites over-promising. Check the direction of the effect first, in one line, before writing any simulation spec.
