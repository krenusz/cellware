# Cytokines mostly select, and only modestly instruct, myeloid fate in the LARRY cytokine experiment: a reanalysis

*Draft reanalysis note, 2026-11-18 (from the internal note NOTE_LARRY_REANALYSIS.md, 2026-11-12). Bence: "Yes, write them up". Not submitted anywhere. Outside use needs Bence's decision and a check of his employment contract (side work and IP clauses). No contact with the original authors (standing rule). Analysis and text: Opus 5.5.*

## Summary
Weinreb et al. (2020, Science) split barcoded haematopoietic progenitor clones across culture wells with different cytokines and showed that fate bias is readable at day 2. They left open whether cytokines *instruct* fate or *select* among clones that are already biased ("cannot be ruled out"). We fitted a stochastic clone model that carries both mechanisms to the cytokine arm of their data, scored it on a fit set and tested it on held-out clones. Three results:

1. **Pure instruction cannot reproduce the data.** With no G-CSF survival or expansion advantage for neutrophil-biased cells, no fit passes the adequacy gate, even with instruction of 6-7.5 logits (E40).
2. **Instruction is modest when selection is held to a physiologically plausible strength:** about 0.5 logit each way (G-CSF 0.50, M-CSF 0.56; gated range 0.38-0.92). It is stable across selection caps and a re-implementation (E38, E47, E48, E53). Fit set, within the model family; not a held-out result.
3. **Small M-CSF clones are private to the M-CSF well.** Only 21% of 2-cell M-CSF clones are seen in any other well, against 51% under the best plausible model (B32). The cells of these clones spread over sequencing libraries like any other clone's, so a capture artefact is unlikely. **A statistic that carries the same small-clone effect replicated on held-out clones in one pre-registered look** (B37: G-M co-presence lift at >= 2 cells, 0.29 on held-out clones vs 0.31 on the fit set; outside the plausible-selection model band [0.34, 0.59]). The 0.21 M-CSF figure itself is fit-set only.

## Background
- **Source:** Weinreb, Rodriguez-Fraticelli, Camargo, Klein, Science 2020 (doi 10.1126/science.aaw3381). Day-2 sister cells of each clone are split into wells with different cytokines (G-CSF, M-CSF, Epo, SCF, full cocktail) and read out at days 4 and 6.
- **The open question.** The paper shows clones are fate-biased before the split and that conditions shift output. It does not separate instruction (a cytokine changes a cell's fate choice) from selection (a cytokine changes how many cells of an already-biased clone survive or divide).
- **The prior debate.** Live imaging of sorted progenitors shows that instruction exists (Rieger et al. 2009, Science; Mossadegh-Keller et al. 2013, Nature; Endele et al. 2017); a 2020 review argues cytokines instruct (Brown et al., IJMS 2020). Neither quantifies both mechanisms in one clonal experiment.

## Data and model
- **Data:** the LARRY in vitro cytokine arm (GEO GSE140802); clones linked across wells by barcode.
- **Model:** each clone carries a latent fate state at day 2. Each well applies (a) an instruction shift on the fate logit and (b) a lineage-matched selection term (gamma: extra growth per SD of fate bias), then sampling into the readout. The model was later re-implemented in a shared core used for a second data set (E53; it reproduced the fit).
- **Selection bound from biology.** gamma <= 0.6, i.e. at most about one extra doubling per SD of bias over 48 h, from the death and doubling rates in Rieger 2009 (E47 strict at 0.35, E48 generous at 0.6).
- **Inference and scoring:** simulation-based fits with an adequacy gate on five summary components; 18 seeds per variant on GitHub Actions; a fit set, plus held-out clone shards read only through a pre-registered, logged oracle (one look per shard).

## Results
### 1. Pure instruction is excluded (E40)
A profile along the G-CSF selection strength s_G:
| s_G (neutrophil advantage) | gated seeds | instruction needed | reading |
|---|---|---|---|
| 1 (none) | 0/3 | 6.1-7.5 logits | fails: G-M agreement collapses (0.21-0.29 vs 0.51 observed) |
| 1.5 | 0/3 | 5.4-6.9 | fails |
| 2.5 | 2/3 | 3.7 | poor fits |
| 4-6.5 | 5/6 | about 0.5 | best fits (loss 37-55) |
| 10 | 0/3 | 0.4-0.6 | too many neutrophils (0.72 vs 0.64) |

Instruction and selection trade off along a ridge (Spearman -1.0 across the compatible points), but the ridge has ends: some selection is necessary, and the best fits need little instruction.

### 2. Instruction is about 0.5 logit at plausible selection
| selection cap (gamma) | run | instruction G / M (logit, gated median) |
|---|---|---|
| no lineage-matched term | E38 | 0.49 / 0.47 |
| <= 0.35 (strict) | E47 | 0.47 / 0.62 |
| <= 0.6 (generous) | E48 | 0.50 / 0.56 (range 0.38-0.92) |
| <= 0.6, re-implemented core | E53 | 0.52 / 0.70 |
| unbounded (fit 1.3, about 4x plausible) | E46 | 0.86 / not identified (0.6-7.5) |

The data push gamma to the cap in every capped run (E48 median 0.558 at a 0.6 cap).

### 3. Small M-CSF clones are well-private (B32, B37)
| clones | n (data / model) | seen in any other well, data vs model |
|---|---|---|
| M-CSF, 2 cells | 172 / 117 | **0.21 vs 0.51** |
| M-CSF, 3-5 cells | 160 / 206 | 0.38 vs 0.49 |
| G-CSF, 2 cells | 112 / 110 | 0.38 vs 0.59 (short only in M-CSF) |

- The 2-cell M-CSF clones are short in every other condition, are less often seen at day 2 (22% vs 36% for 3-5-cell M clones), and are more numerous than the model predicts. This is the source of the model's persistent M-presence misfit.
- Same-library share of the two cells is 0.49 (expected 0.46): not library-local.
- **Held-out replication (B37, one look, Epo/SCF clone shard 1, ledger commit 77b8276):** the low G-M lift at >= 2 cells is 0.29 on held-out clones (fit set 0.31), below every plausible-selection model band. At >= 3 cells (0.18) all plausible models fit. The registered model comparison (strong vs plausible selection) was **not decisive**.
- **Confirmation level:** the small-clone effect is held-out confirmed through the lift statistic; the 2-cell M-CSF numbers in the table are fit-set only.

## What we cannot claim
- **Claim 2 depends on the selection bound.** With selection unbounded the M-CSF instruction is not identified (0.6-7.5), and along the E40 ridge instruction runs 0.5-3.7. The statement is: about 0.5 logit *if selection is physiologically bounded*.
- **Survival vs proliferation** cannot be separated with endpoint data.
- **Mechanism of claim 3:** restricted downstream progenitors making small clones (Lin/Naik 2024) is a candidate, not tested.
- **The held-out data cannot choose between strong and plausible selection** (B37); the case for the plausible bound rests on biology.
- In vitro progenitor cultures only.

## Relation to prior work
- **Searched:** novelty map 2026-11-12 (abstract search plus a full-text read of 283 open-access citers of the source paper); targeted web searches 2026-11-18 (lit/novelty_audit_2026-11-18.md). No reanalysis that separates instruction from selection in this experiment was found, and no report of well-private small clones.
- **Closest work:** live imaging shows single cytokines can instruct (Rieger 2009; Mossadegh-Keller 2013); restricted downstream progenitors making small clones (Lin/Naik line of work) is a candidate mechanism for claim 3, not the same claim.
- **Verdict:** claims 1-3 not found in the literature (H25 verdict: not found). Claim 2's numbers are new; the existence of some instruction is known.
- **Expanded citer screen (2026-11-18, OpenAlex, Actions run 44308169884):** all 809 citers of the source paper (623 with abstracts), screened for instruction-vs-selection wording, identifiability, reanalysis and well-split terms, plus co-citation with the instruction papers (Rieger 2009: 17; Mossadegh-Keller 2013: 16; Naik 2013: 59). No citer reanalyses the cytokine arm or separates instruction from selection in it; the 11 identifiability hits are general methods papers. The 26 works co-citing the instruction papers are reviews or other systems. Closest:
  - **cHSPCTrack (Blood 2026, doi 10.1182/blood.2026033834)**, human circulating progenitor clones under several cytokine mixes: stimuli "modulate differentiation probabilities by introducing biases toward preferred fates", alongside stochastic multilineage output. This supports *some* instruction in human cells; it does not size instruction against selection, and it is not a reanalysis of this experiment. Claims level only: it is the source paper of a sealed set here (chspctrack B/C); abstract read, no numbers or figures, recorded as accepted exposure. An editorial on it (Blood 2026, "balancing chance and cues") frames the same debate.
  - Epo remodels the clonal make-up of multipotent progenitors (eLife 2022): a selection-plus-direct-action reading for another cytokine, in vivo.
  - **Verdict after the screen: unchanged, not found.** Claim 2 now sits next to a human result pointing the same way (instruction exists, modest), which helps rather than pre-empts it.
  - Nothing new since the 2026-11-12 map touches these claims (3 citers dated 2026-11-12 to 2026-11-18, all unrelated).

## Figures (planned)
1. The instruction-selection ridge (E40) with the plausible band shaded.
2. Instruction estimates across selection caps (table 2 as a dot plot).
3. Well presence of small clones, data vs model bands, fit set and held-out.

## Sources in this repository
EXPERIMENT_LOG.md entries E38, E40, E46-E49, E53, B31, B32, B37; DISCOVERIES #2, #3, #9; lit/novelty_map_2026-11-12.md; lit/novelty_audit_2026-11-18.md.
