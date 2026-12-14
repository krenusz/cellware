# DCR-1 novelty check (H25, 2026-12-13)
- Verdict: partly published

- Searched: Web, [Europe PMC](https://europepmc.org/), [PubMed](https://pubmed.ncbi.nlm.nih.gov/) and [OpenAlex](https://api.openalex.org/works/doi:10.1371/journal.pbio.2001109) on 2026-12-13. Started with “time since last division death hazard single cell time lapse lineage cell size”, “cell age death rate time since division” and “time since division probability of death”. Followed with the archive DOI, “fission yeast mortality cell cycle phase”, “time since mitosis apoptosis sisters”, “cell cycle phase dependent apoptosis timing”, “age structured death rate” and “death timer reset division cyton”. Screened claims in abstracts and checked relevant timing statements in accessible articles.
- Source paper: [Nakaoka and Wakamoto (2017)](https://doi.org/10.1371/journal.pbio.2001109) links [Dryad 10.5061/dryad.s2t5t](https://doi.org/10.5061/dryad.s2t5t). Accepted exposure under H25 was limited to abstract claims, the archive citation and bibliography metadata. No data, partitions, figures, tables or supplements inspected.

## Planned findings
- Finding: In these single-lineage time-lapse records, time since the last division improves prediction of near-term death beyond absolute elapsed time, division count, cell size and run.
  - Verdict: partly published
  - Papers: Forrester et al. measure the post-division interval in pedigrees, Costa del Amo et al. compare age-dependent and age-independent risks, and Nakaoka and Wakamoto study mortality across generations in the source system. None of their reviewed claims reports the full adjusted comparison.
  - Classic search: Reproduced the citation-ranked searches in memory using the Europe PMC fallback after an OpenAlex query timed out. Screened all 3 titles for “fission yeast mortality aging”, the top 25 of 36 for “time since division apoptosis” and the top 20 of 75 source references by OpenAlex citations. Read more than 10 relevant abstracts across searches. The classic search identified the pedigree timing study and related work on replicative age. No separate JSON was written under the one-file instruction.

## Relevant hits

### Source system and related lineage studies

- [10.1371/journal.pbio.2001109](<https://doi.org/10.1371/journal.pbio.2001109>) — Nakaoka and Wakamoto (2017) report stable division and mortality rates across generations and higher mortality per generation with faster division across conditions.
- [10.15698/mic2017.09.591](<https://doi.org/10.15698/mic2017.09.591>) — The authors revisit the growth–mortality association and absence of replicative aging under steady conditions.
- [10.7554/eLife.72299](<https://doi.org/10.7554/eLife.72299>) — Yamauchi et al. reuse the archive to study variation in lineage fitness and population growth. Their abstract describes no within-cycle death prediction.
- [10.7554/eLife.20340](<https://doi.org/10.7554/eLife.20340>) — Spivey et al. model survival by division count and find no progressive changes in size, doubling time or sibling health before death.
- [10.1016/j.cub.2013.07.084](<https://doi.org/10.1016/j.cub.2013.07.084>) — Coelho et al. follow complete pedigrees and distinguish sudden deaths under favorable conditions from sister differences after stress.
- [10.1371/journal.pbio.0030045](<https://doi.org/10.1371/journal.pbio.0030045>) — Stewart et al. find that inheritance of the older pole predicts greater mortality in a different single-celled system.
- [10.1016/j.cub.2010.04.045](<https://doi.org/10.1016/j.cub.2010.04.045>) — Wang et al. link death to cumulative damage despite steady growth over successive divisions.
- [10.1038/s41467-023-37930-x](<https://doi.org/10.1038/s41467-023-37930-x>) — Yang et al. examine last-division timing, division count and size in relation to lifespan under starvation. These initial features explain little variation.

### Time since division and cycle phase

- [10.1667/0033-7587(2000)154\[0625:CVTLAO\]2.0.CO;2](<https://doi.org/10.1667/0033-7587(2000)154%5B0625:CVTLAO%5D2.0.CO;2>) — Forrester et al. (2000) track pedigrees after irradiation and report widely dispersed times from last division to death. Exposure phase predicts survival time and intervening divisions.
- [10.1038/cddis.2012.52](<https://doi.org/10.1038/cddis.2012.52>) — Hashimoto et al. observe deaths concentrated early in the cycle, including immediately after division, with timing dependent on stimulus.
- [10.1371/journal.pcbi.1007812](<https://doi.org/10.1371/journal.pcbi.1007812>) — Imig et al. combine live imaging and modeling to show that phase at stimulation affects subsequent time to death.
- [10.1091/mbc.E19-09-0515](<https://doi.org/10.1091/mbc.E19-09-0515>) — Granada et al. find that prior proliferation predicts arrest versus death in their setting, while phase at exposure does not.
- [10.4161/cc.8.18.9539](<https://doi.org/10.4161/cc.8.18.9539>) — Varmark et al. report higher death risk after mitotic exit than among cells remaining in interphase following damage.
- [10.3892/or.17.6.1437](<https://doi.org/10.3892/or.17.6.1437>) — Feng et al. report phase-specific onset of death that varies with the initiating stimulus.
- [10.1111/j.1582-4934.2001.tb00158.x](<https://doi.org/10.1111/j.1582-4934.2001.tb00158.x>) — Shinomiya reviews rapid death before mitosis and delayed death after division.

### Sister correlations and inherited timing

- [10.1006/excr.1997.3845](<https://doi.org/10.1006/excr.1997.3845>) — Messam and Pittman observe synchronous early changes in daughters followed by divergent death times.
- [10.1038/cdd.2008.187](<https://doi.org/10.1038/cdd.2008.187>) — Rehm et al. find synchrony of death in siblings that weakens with elapsed time since mitosis.
- [10.1038/nature08012](<https://doi.org/10.1038/nature08012>) — Spencer et al. find transient similarity in sisters’ death timing and probability that fades after division.
- [10.1242/jcs.055590](<https://doi.org/10.1242/jcs.055590>) — Bhola and Simon find synchrony specific to relatives that weakens within and across generations independently of cycle phase.
- [10.1098/rsif.2009.0488](<https://doi.org/10.1098/rsif.2009.0488>) — Markham et al. model correlated division and death times in imaged pedigrees using two inherited factors.
- [10.3389/fbinf.2021.723337](<https://doi.org/10.3389/fbinf.2021.723337>) — Cheon et al. use live family imaging to model inheritance of timed fate changes across divisions.

### Age-dependent hazards and competing events

- [10.3389/fimmu.2020.00573](<https://doi.org/10.3389/fimmu.2020.00573>) — Costa del Amo et al. (2020) compare fate rates by time since division. They describe lower risk soon after division in culture but find stronger support for age-independent rates in vivo.
- [10.1016/j.jtbi.2012.07.001](<https://doi.org/10.1016/j.jtbi.2012.07.001>) — Gabriel et al. use time since division as cell age in a population response model fitted from live microscopy lifespans.
- [10.1073/pnas.0700026104](<https://doi.org/10.1073/pnas.0700026104>) — Hawkins et al. model competing times to division and death using division tracking data.
- [10.3389/fimmu.2019.00436](<https://doi.org/10.3389/fimmu.2019.00436>) — A family model allows daughters to inherit stochastic division and death times from their mother.
- [10.1098/rsif.2013.0325](<https://doi.org/10.1098/rsif.2013.0325>) — Stukalin et al. use an age-structured birth and death model to explain population fluctuations through variability in division time.
- [10.1007/s00285-013-0741-z](<https://doi.org/10.1007/s00285-013-0741-z>) — Luzyanina et al. estimate cycle duration and death rate from generation distributions allowing unequal partition at division.

## What is left that is ours

I found no report testing whether adding time since the last division improves near-term death prediction for cells still alive in this archive when the baseline already includes absolute elapsed time, division count, cell size and run. Stable mortality across generations can coexist with variation within each cycle. A distribution of intervals among cells that died omits the cells still at risk, and sister synchrony measures resemblance between relatives. Even an improvement in prediction would leave open whether division itself resets a causal clock.
