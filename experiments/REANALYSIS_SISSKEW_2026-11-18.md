# A Bcor fate effect is not identifiable from SIS-skew, and the control wells are not null: a reanalysis

*Draft reanalysis note, 2026-11-18 (from the internal note NOTE_SISSKEW_REANALYSIS.md, 2026-11-12). Bence: "Yes, write them up". Not submitted anywhere. Outside use needs Bence's decision and a check of his employment contract (side work and IP clauses). No contact with the original authors (standing rule). Analysis and text: Opus 5.5.*

## Summary
Tian et al. (2021, Immunity) introduced SIS-skew: sister cells of each progenitor clone are split, one arm edited with a Bcor guide and its sister left unedited, and the dendritic-cell (DC) output of the arms is compared. They conclude that Bcor restricts clonal expansion, especially of cDC2, and suppresses clonal **fate potential**, especially of pDC. Using the authors' public counts, a generative clone model of the design, and simulation-based recovery tests, we find:

1. **A fate-level Bcor effect is not identifiable from SIS-skew at this size.** Once the reported 40% editing efficiency, fate-specific expansion of edited lines and sampling are modelled, no fate parameter is recoverable (R^2 0.16-0.49 over 300 simulated data sets; R3). The reported "gain of pDC fate potential" is reproduced by expansion plus sampling to within 0.007 of the no-fate limit (B42), and that margin disappears under a ±0.5 shift in the control-label effect (S1).
2. **Bcor loss acts on persistence and expansion.** Clones with only one surviving arm are 2-4x commoner in edited wells at every clone size (B39), and a uniform expansion of edited arms fits without a fate term (E52, fit adequacy 89.5%).
3. **The control ("null") wells are not null.** In wells where one arm carries only a control vector, that arm still shifts fate within clones: cDC1 -0.12, cDC2 +0.08, pDC +0.04, all 95% CIs excluding 0, 454 clones (205 with both arms). Its size ratio also tracks fate (rho -0.18 / +0.23 / -0.18) (B39).

## Background
- **Source:** Tian, Tomei, ... Naik (senior author), Immunity 2021, doi 10.1016/j.immuni.2021.03.012; counts and analysis scripts public (Mendeley Data 10.17632/vj9tskkvks.1; GEO GSE153675/6).
- **Design:** single progenitors are briefly expanded, and sisters are split into wells. In "C" wells (Cas9 cells), the transduced arm (Cherry+) carries the Bcor guide and the untransduced arm is the sister control. In "W" wells (wild-type cells), the Cherry+ arm carries a control vector. The authors' SkewID call uses W wells only as a symmetric false-positive baseline.
- **The claim at issue:** Bcor loss gains pDC fate potential within clones.

## Data and model
- **Data:** the authors' SIS-skew count tables; KO wells 831 fit clones (399 with both arms), null wells 454 (205).
- **Model:** a shared generative clone core (also used for the LARRY note) with a per-clone fate state, an edited fraction e (prior around the reported 40%), fate-level Bcor effects (selection gamma, instruction tau, fate-specific expansion sfate), a uniform expansion of edited lines, sampling, and a label (arm) effect estimated from W wells.
- **Identifiability test (R3):** 23 parameters, 20,000-simulation bank, 300 recovery tests with known truth.
- **Sensitivity (S1):** refits with the control-label effect shifted by ±0.5.
- **Held-out clones:** one earlier pattern was checked on held-out clones and failed (E51, below).

## Results
### 1. Fate parameters are not recoverable (R3)
| parameter | RMSE | coverage | R^2 |
|---|---|---|---|
| gamma cDC2 / pDC | 0.44 / 0.44 | 0.94 / 0.91 | 0.49 / 0.41 |
| tau cDC2 / pDC | 0.94 / 1.06 | 0.94 / 0.92 | 0.29 / 0.16 |
| sfate cDC2 / pDC | 0.71 / 0.78 | 0.94 / 0.90 | 0.33 / 0.25 |
| e (editing) | 0.11 | 0.90 | 0.06 (not learned from the data) |

Intervals stay calibrated but wide. An earlier recovery that called gamma recoverable assumed every edited-arm cell was edited.

### 2. The pDC gain is expansion plus sampling (B42, S1)
| statistic | observed | full model 95% | no-fate model 95% |
|---|---|---|---|
| KO net pDC gain | 0.156 | [-0.020, 0.173] | [-0.047, 0.149] |
| null-well net gain | 0.000 | [-0.120, 0.040] | [-0.109, 0.038] |

- The observed gain exceeds the no-fate limit by 0.007.
- Under a ±0.5 shift of the control-label effect, the no-fate upper limit moves to 0.182 / 0.165, so the observed gain falls inside it (S1). The marginal "needs a fate effect" reading is within the noise of model choices.

### 3. The null wells are not null (B39)
| | KO wells | null wells |
|---|---|---|
| within-clone shift cDC1 / cDC2 / pDC | +0.02 / +0.01 / -0.02 (all CIs include 0) | **-0.12 / +0.08 / +0.04** (all exclude 0) |
| size ratio vs fate (rho) | -0.09 / +0.06 / +0.03 | **-0.18 / +0.23 / -0.18** |
| one-arm share, clone size 2-5 / 6-20 / 21-100 / >100 | 0.97 / 0.64 / 0.32 / 0.08 | 0.79 / 0.27 / 0.09 / 0.02 |

The control vector arm, or the W population itself, shifts fate. Any directional KO-vs-control comparison therefore needs this label effect as a baseline. The source analysis does not use one (its baseline is symmetric).

## What we cannot claim
- **That Bcor has no fate effect.** Only that this design, at this size and with bulk editing efficiency, cannot detect one. Per-clone genotyping, which only the authors hold, could settle it.
- **The cause of the null-well shift.** Candidates: the vector, transduction or sorting, or the W (wild-type) vs C (Cas9) population difference. The public data cannot separate them.
- **Other assays in Tian 2021** that may support the Bcor claim independently; we did not reanalyse them.
- **Held-out status:** claim 1 is a design-level (recovery) result and does not need held-out data, but it rests on our simulator. Claims 2 and 3 are fit-set results with strong intervals, never tested on held-out clones. A related "non-cDC1 persistence" pattern did not replicate on held-out clones (E51) and is excluded.

## Relation to prior work
- **Searched:** novelty map 2026-11-12 (all 12 citers of the source paper, full text where open); targeted web searches 2026-11-18 (lit/novelty_audit_2026-11-18.md). No follow-up or reanalysis of the SIS-skew Bcor result was found, and no report that the control-vector wells shift fate.
- **Closest work:** the source paper itself (fate-potential claim); general CRISPR-screen work on editing efficiency and mosaicism (known in kind, not applied to this design).
- **Verdict:** claims 1 and 3 not found (H25 verdict: not found); claim 2 (Bcor loss acts on expansion) agrees with the source paper's expansion result and adds nothing beyond it.
- **Expanded citer screen (2026-11-18, OpenAlex, Actions run 44308169884):** all 40 citers of the source paper (29 with abstracts; the 2026-11-12 map had 12). None reanalyses SIS-skew, none mentions editing efficiency, identifiability or the control wells, and none re-tests the Bcor fate claim. Closest: a 2021 preview of the source paper (Immunity, "SISter assays") and a 2022 clonal study of shared cDC/pDC origin (Immunity, doi 10.1016/j.immuni.2022.01.016), both about the biology, not the design. Nothing dated after 2026-11-12.
  - **Verdict after the screen: unchanged, not found.**

## Figures (planned)
1. Recovery R^2 per parameter, with the reported editing efficiency marked.
2. KO net pDC gain against the full and no-fate model bands, with the ±0.5 sensitivity.
3. Within-clone fate shift in KO vs null wells.

## Sources in this repository
EXPERIMENT_LOG.md entries B39, B40, R2/E51, R3/E52, B42, S1, E53; DISCOVERIES #14, #15, #16, #18; lit/novelty_map_2026-11-12.md; lit/novelty_audit_2026-11-18.md.
