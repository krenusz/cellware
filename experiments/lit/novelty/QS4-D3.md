# QS4-D3 novelty check (H25, 2026-11-28)

- Searched: OpenAlex and PubMed / PMC (Haiku lookup lane, 2026-11-28). Claim query "early clonal state predicts reprogramming outcome independent of proliferation clone size" (top 25, 5 abstracts); classic queries in field words, no date filter, sorted by citations, top 25 each ("reprogramming efficiency proliferation cell division rate"; "clonal predisposition reprogramming elite cells stochastic"; "lineage tracing reprogramming clone size outcome"); source references ranked by citations (63 referenced works, top 20 screened).
- Source paper: doi 10.1038/s41586-018-0744-4 (abstract; PMC methods sentences on counting only) and doi 10.1038/s41587-023-01931-4 (abstract; PMC methods sentences on day-3 sampling only). celltag_reprog C is sealed: claims level plus those methods sentences, logged in partitions.celltag_reprog prior_exposure.

## Planned findings
- Finding: early clone state predicts reprogramming success beyond early clone growth (a growth or fitness control) in the CellTag reprogramming set.
  - Verdict: partly published
  - Papers: neither source states a proliferation or clone-size control (abstracts; methods sentences on counting do not describe one). In other systems, proliferation is a known determinant of reprogramming: doi 10.1016/j.cell.2014.01.020 (an ultrafast-cycling subpopulation accounts for nearly all reprogramming activity, pluripotency reprogramming); doi 10.1098/rsob.160311 (reprogramming success heritable at lineage level, barcoding); doi 10.1016/j.celrep.2016.11.080 (growth and death modelled with heterogeneous reprogramming rates). The fitness-control method on lineage designs: doi 10.21203/rs.3.rs-11337829/v1 (C10 same-data preprint, another system). Same-data: not found.
  - Classic search: three field-word queries plus source references (top 20 screened); the relevant classics above were found; the 2014 paper bounds the novelty (growth matters for reprogramming in kind, other data).

## What is left that is ours
On this data set: whether the C8 T3 early-state signal (train rho 0.66, confirmed on B) survives an early clone-size control. Readout cautions: units need at least two late fate cells, which already conditions on growth; the day-3 count is a sample (two-thirds of day-3 cells were sequenced), so it is a noisy size proxy.
