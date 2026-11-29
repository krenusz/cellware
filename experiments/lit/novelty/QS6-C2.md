# QS6-C2 novelty check (H25, 2026-11-29)

- Searched: OpenAlex, PubMed, OpenCitations, Crossref (Haiku lookup lane, 2026-11-29). Same three claim queries as QS6-C1 (top 25 each, top 5 abstracts). Citing works of the source (OpenCitations, 11). Source reference list: 67 references (Crossref), 5 matched; none tests state beyond a growth control. Closest in kind: doi 10.1016/j.cell.2010.04.020 (a slow-cycling subpopulation needed for continued growth) and a cycle-phase escape paper (doi 10.1016/j.jid.2016.02.805).
- Source paper: doi 10.1016/j.cels.2024.01.011 (series GSE253739). Read: abstract, and sentences matched for growth, clone-size or proliferation controls. Exposure already incurred before this check, recorded in EXPERIMENT_LOG "QS6 scope decision": result-level sentences from the QS6 lookups, including clone losses between the two later samples. Not a power input. No partition is sealed yet. Already shown by the source (not planned, not tested): gene expression states predict clone survival, and clones have distinct fates (growth, survival or loss) (abstract).

## Planned findings
- Finding: clone state predicts later clone presence beyond early growth (clone size at the first sampling plus a cycling score as the growth-only model).
  - Verdict: partly published (not found on this set; in kind on other data)
  - Papers: the source names differences in growth rate between clones as a possible reason for different representation over time, and checks that reads scale with cell number; no statistical growth control for the prediction is stated in the matched sentences. In kind, other data: doi 10.1093/bioinformatics/btae483; doi 10.21203/rs.3.rs-11337829/v1 (C10 set, growth fitness); doi 10.21203/rs.3.rs-10046174/v1; doi 10.1038/s41586-021-03796-6. Citing works: none reanalyses the set for growth.
  - Classic search: the three claim queries plus citing works; reference list screened (above).

## What is left that is ours
On this set: whether state predicts later presence once size at the first sampling and a cycling score are in the null model. Readout cautions: the source itself raises growth rate as an alternative, so this is the closest to in kind of the two; the later fate is presence, which is growth or survival, and the units are clones seen at two sampling points, so units and their per-sample split are the first S0 count.
