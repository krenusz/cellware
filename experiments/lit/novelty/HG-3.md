# HG-3 novelty check (H25, 2026-12-14)

- Finding: Greater disagreement among independent predictors using early single-cell state ranks clones by greater observed fate prediction error.
- Decision rule: STOP for one or more reports of this association on any target dataset. PASS for zero. A comparison of average model accuracy or an estimate of fate diversity alone does not test this relationship.
- Source paper: [CellTag-multi](https://doi.org/10.1038/s41587-023-01931-4) covers the progenitor and reprogramming cultures. [cHSPCTrack](https://doi.org/10.1182/blood.2026033834) covers serially tracked clones. Accepted claims-level exposure includes both abstracts and indexed CellTag-multi heading and prediction snippets. The [earlier reprogramming study](https://doi.org/10.1038/s41586-018-0744-4) was checked by abstract. No project data or partition results were accessed.

## Search and screening

- Searched: 2026-12-14. The initial query was `ensemble disagreement uncertainty clonal fate prediction lineage tracing` on OpenAlex, Google Scholar and bioRxiv. OpenAlex initially rate-limited requests and later returned the searches below. [Google Scholar](https://scholar.google.com/scholar?q=ensemble+disagreement+uncertainty+clonal+fate+prediction+lineage+tracing) required verification. A Scholar domain search yielded no usable records. The direct bioRxiv search returned HTTP 403. Indexed bioRxiv pages and OpenAlex preprint records supplied coverage.
- Claim searches included `site:biorxiv.org ensemble uncertainty cell fate prediction lineage barcoding prediction error`, `"clonal fate" "predictability" lineage tracing prediction transcriptome error uncertainty clones`, `"cell fate prediction" "ensemble disagreement" lineage fate uncertainty cells clones tracked` and `"clonal fate" "disagreement" fate prediction ensemble single cell lineage tracing barcode`.
- Follow-ups included `"CellTag-multi" "uncertainty" "fate prediction" SCOPE ensemble classifier predicted probabilities disagreement`, `"CellTag" "fate prediction" ensemble accuracy "clones" reprogramming confidence calibration prediction errors`, `"cHSPCTrack" prediction fate uncertainty classification ensemble` and `"Predictive Multiplicity in Cell-Fate Assignment" disagreement accuracy celltag clone lineage`. Abstracts came from OpenAlex, Europe PMC, PubMed, bioRxiv and arXiv.
- Classic search: Used the OpenAlex title and abstract filters and descending citation order from `experiments/novelty_search.py` directly, with no date restriction or auxiliary files. Screened all 26 titles for [`"cell fate prediction" single`](https://api.openalex.org/works?filter=title_and_abstract.search:%22cell%20fate%20prediction%22%20single&sort=cited_by_count:desc&per_page=30), all 8 for [`"fate prediction" "lineage tracing"`](https://api.openalex.org/works?filter=title_and_abstract.search:%22fate%20prediction%22%20%22lineage%20tracing%22&sort=cited_by_count:desc&per_page=30) and 25 for `clonal fate prediction`. The broad query returned many unrelated titles. The multi-omic velocity paper at rank 1 of the first search lacked an OpenAlex abstract and is excluded from the abstract count.
- Counts screened: At least 26 distinct titles from the first search alone and 25 distinct abstracts listed below, including 12 from that search. Query totals overlap.
- Cited references: Screened 44 bibliography entries from the two closest papers, [FateMultiplicity references 1–24](https://arxiv.org/html/2610.11185v1#bib) and [Huang's first 20, Ahlmann-Eltze through Qiu on vector fields](https://arxiv.org/pdf/2611.36326). Also screened the 20 most cited references from each source via OpenAlex ([90 linked works](https://api.openalex.org/works/doi:10.1038/s41587-023-01931-4?select=id,referenced_works) and [51 linked works](https://api.openalex.org/works/doi:10.1182/blood.2026033834?select=id,referenced_works)). Counts are per bibliography. Followed up the early barcoding, CellRank and LineageFlow papers below.

## Abstracts and hits

- [10.48550/arXiv.2610.11185](https://doi.org/10.48550/arXiv.2610.11185) — Bhupatiraju & Bhupatiraju, FateMultiplicity. Uncertified early cells more often disagree with observed clonal outcomes in the Weinreb dataset. The reprogramming arm lacks linked clone calls.
- [10.48550/arXiv.2611.36326](https://doi.org/10.48550/arXiv.2611.36326) — Huang benchmarks multiple predictors on both target CellTag-multi datasets by each method's gain over a random walk across clones.
- [10.64898/2026.06.22.733672](https://doi.org/10.64898/2026.06.22.733672) — FateLimit uses entropy and mutual information to locate when fate becomes predictable, including in CellTag reprogramming.
- [10.64898/2026.04.07.717037](https://doi.org/10.64898/2026.04.07.717037) — SCOPE uses ensembles and conformal prediction sets to localize commitment and compare when different modalities resolve fate.
- [10.1038/s41587-023-01931-4](https://doi.org/10.1038/s41587-023-01931-4) — Jindal et al. link early molecular profiles with lineage priming and alternative reprogramming outcomes in the two tagged cultures.
- [10.1182/blood.2026033834](https://doi.org/10.1182/blood.2026033834) — The cHSPCTrack authors describe variation in lineage choice and differentiation rates within and across tracked clones.
- [10.1038/s41586-018-0744-4](https://doi.org/10.1038/s41586-018-0744-4) — Biddy et al. use earlier CellTag data to trace two paths that diverge early in reprogramming.
- [10.1126/science.aaw3381](https://doi.org/10.1126/science.aaw3381) — Weinreb et al. link early state to later clonal fate and identify biases missed by early expression measurements.
- [10.64898/2026.11.30.770131](https://doi.org/10.64898/2026.11.30.770131) — scTNT evaluates whether earlier clonemates improve held-out fate forecasts from single cells.
- [10.1016/j.cels.2026.101759](https://doi.org/10.1016/j.cels.2026.101759) — Deep Lineage predicts early fate biases and tests robustness to simulated barcode errors.
- [10.1016/j.patter.2025.101471](https://doi.org/10.1016/j.patter.2025.101471) — DestinyNet benchmarks early fate prediction alongside clustering and trajectory estimation across lineage studies.
- [10.64898/2026.10.17.759846](https://doi.org/10.64898/2026.10.17.759846) — LineageFlow accounts for expansion when predicting descendant distributions in held-out clones.
- [10.1038/s41592-021-01346-6](https://doi.org/10.1038/s41592-021-01346-6) — CellRank incorporates velocity uncertainty and validates fate probabilities in lineage-traced reprogramming.
- [10.21203/rs.3.rs-2059147/v1](https://doi.org/10.21203/rs.3.rs-2059147/v1) — Pyro-Velocity estimates uncertainty about future states from a Bayesian velocity model.
- [10.1038/s41467-021-23518-w](https://doi.org/10.1038/s41467-021-23518-w) — PRESCIENT models growth and dynamics to predict progenitor fate biases in a lineage benchmark.
- [10.1093/bioinformatics/btae525](https://doi.org/10.1093/bioinformatics/btae525) — FateNet estimates when a fate decision occurs from patterns near a branch point.
- [10.1101/2025.05.12.653464](https://doi.org/10.1101/2025.05.12.653464) — AI4CellFate predicts early outcomes from time-lapse images in another system.
- [10.64898/2026.02.08.704635](https://doi.org/10.64898/2026.02.08.704635) — LineageSim generates synthetic lineages with early signals of later fate and benchmarks their recovery.
- [10.1016/j.ailsci.2023.100068](https://doi.org/10.1016/j.ailsci.2023.100068) — CellST reconstructs individual trajectories and predicts fates from time courses without matched cells.
- [10.64898/2026.10.24.761531](https://doi.org/10.64898/2026.10.24.761531) — JuloVelo evaluates how kinetic assumptions affect velocity stability and fate prediction.
- [10.1038/s41598-018-22031-3](https://doi.org/10.1038/s41598-018-22031-3) — ATLANTIS predicts outcomes from simulated regulatory network states.
- [10.20944/preprints202607.1414.v1](https://doi.org/10.20944/preprints202607.1414.v1) — A microscopy review examines the timing and validation of fate forecasts from live images.
- [10.64898/2026.03.04.709512](https://doi.org/10.64898/2026.03.04.709512) — A latent dynamics model relates local entropy to plasticity and evaluates fate commitment forecasts.
- [10.1101/2025.02.04.636565](https://doi.org/10.1101/2025.02.04.636565) — Cafe compares inference methods across trajectory benchmarks and lineage-resolved datasets.
- [10.2142/biophysico.bppb-v22.0022](https://doi.org/10.2142/biophysico.bppb-v22.0022) — An imaging study compares molecular profiles of cells grouped by predicted survival.

## Closest precedent and decision

[Bhupatiraju & Bhupatiraju, data description and §II-I](https://arxiv.org/html/2610.11185v1) compare cell-level errors across certification groups defined by multiple model configurations. They resample clones for inference. The observed-outcome test uses Weinreb data. They explicitly exclude the earlier reprogramming series from that test because they could not link clone calls. This establishes a related idea on other data.

[Huang, §2 and §3](https://arxiv.org/pdf/2611.36326) is closest on the same data. The analysis ranks methods by performance across clones. HG-3 asks whether the spread of predictions for each clone ranks that clone's error. No same-data report of that test was found in the screened literature.

- Gate: PASS (0 qualifying precedents). Novelty is limited to the stated test on these datasets.
- Verdict: not found
