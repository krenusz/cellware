# Public genealogy search · 2026-12-15

## Look size

**Two new metadata passes in 12 screened records.** Count one independently imaged embryo once across all its divisions. The projections use all reported conditions within each study. They do not establish a common marker, a within-condition sample size, or independent experimental runs. Do not add cohorts together. One partition gets 0.25 × eligible units and A+B gets 0.50 ×. Only the first two rows clear 1,000 units on the reported scope.

| Accession and evidence | Size | Independent unit and stated count | Divisions counted | Per-cell readout | Runs | Public | Seen | Projected A+B units | Gate |
|---|---|---|---|---|---|---|---|---|---|
| [Digital Development](https://digital-development.org/index.html) · [10.1093/nar/gkv1119](https://academic.oup.com/nar/article/44/D1/D781/2502623) · [file description](https://digital-development.org/download.html) | ~593,000 cells | 1,368 embryos | y, first 9 rounds | Measured tissue-marker intensity over time and binary calls | ? across 204 perturbations | y | new | **684** | **pass** · A = 342 |
| [OMIX709](https://ngdc.cncb.ac.cn/omix/release/OMIX709) · [deposit description](https://zenodo.org/records/6629838) · [study count](https://pubmed.ncbi.nlm.nih.gov/35882226/) | >750 perturbation targets | >2,000 embryos | y, tracked nuclei through divisions | Fluorescence per tracked nucleus and time point. Tissue-marker analysis documented | ? | y | new | **>1,000** | **pass** · A >500 for measured state, specific fate-marker coverage unresolved |
| [10.5281/zenodo.7912264](https://zenodo.org/records/7912264) · [annotation methods](https://pmc.ncbi.nlm.nih.gov/articles/PMC9120221/) | 62.8 GB | 704 embryo videos | n, stage transitions only | Embryo grades, no linked cell states described | ? | y | new | ≤352 | fail · too few even before linkage |
| [S-BIAD2515](https://www.omicsdi.org/dataset/bioimages/S-BIAD2515) | 6 h, 10 levels | 4 fields per well, total ? | n | Endpoint death stain linked to tracking | ? | y | new | ? | fail · no documented division genealogy |
| [idr0064](https://idr.openmicroscopy.org/study/idr0064/) | >80,000 cells, 5 h | Independent fields ? | n | Live activity reporter | ? | y | new | ? | fail · no documented division genealogy |
| [idr0061](https://idr.openmicroscopy.org/study/idr0061/) | 1,200 targets | 96-well format, eligible wells ? | n | Mitotic orientation | ? | y | new | ? | fail · mitotic images alone give no pedigree |
| [10.5281/zenodo.18711581](https://zenodo.org/records/18711581) | 3D plant stacks | Separate apices ? | n | Geometry and tissue position | ? | y | new | ? | fail · recent division detection without counted histories |
| [10.5281/zenodo.7197573](https://zenodo.org/records/7197573) · [methods](https://elifesciences.org/articles/80682) | 14.1 GB | Separate organoids ? | y | Daughter proliferation depends on division events | ? | y | new | ? | unknown · need independent label and specimen count |
| [PMC12955095](https://pmc.ncbi.nlm.nih.gov/articles/PMC12955095/) | Thousands of mother cells | Separate founder fields ? | ? | Fluorescent aging reporters | ? | n | new | ? | unknown · visualization described, linked public division records and independent count unverified |
| [10.1101/2025.06.10.658525](https://pubmed.ncbi.nlm.nih.gov/40666961/) | Capacity >1 million lineages per run | Independent founder fields ? | ? | Endpoint barcode identifies a variant, state linkage unverified | ? | n | new | ? | unknown · need public joined histories, state and achieved field count |
| [10.1002/advs.202521993](https://doi.org/10.1002/advs.202521993) | Capacity 115,200 parallel lineages | Independent founder fields ? | ? | Survival, scoring independence unclear | ? | n | new | ? | unknown · need achieved count and public links between divisions and state |
| [10.5281/zenodo.11029361](https://zenodo.org/records/11029361) · [previous screen](datasearch_2026-12-14.md) | 42 kB | No cohort in script record | n | Measurements in linked study | ? | y | [FT2](../COVERAGE.tsv#L135) companion | 0 additional | fail · repeat, no separate observations |

## Evidence limits

- Digital Development explicitly pairs 1,368 traced embryos with marker measurements. Its public catalogue describes one file per embryo and one row per cell. Use the measured signal, independent of the cell name. The file description does not promise explicit parent IDs or absolute split timestamps.
- OMIX709 uses the published lower bound and the authors’ [description of the tracing summaries](https://zenodo.org/records/6629838) for all analyzed embryos. The measured intensity is the state readout for this screen. The code deposit contains examples. The full collection is attributed to OMIX709. Neither the number passing later quality filters nor the count with a particular binary fate is established.
- Public y means a public data listing or an explicit public release statement. Public n means no public linked deposit established here. Division n means no qualifying history in the documented material. A question mark means unresolved. Upper bounds assume every specimen qualifies. Device capacity, target counts and cell totals were excluded from projections.
- Deduplicated by accession and study against [the previous search](datasearch_2026-12-14.md), [watch list](watch_2026-12-14.md), [coverage](../COVERAGE.tsv) and [log headings](../EXPERIMENT_LOG.md). The broad atlas references in [DS-EMB](../COVERAGE.tsv#L79) and [C18-POOL](../COVERAGE.tsv#L132) do not identify either passing record. New means no specific match in those sources.
- Public metadata, indexed descriptions, landing pages and methods only. Direct Digital Development pages and the journal page were unavailable to the browser. Their indexed descriptions supplied the evidence. Three PMC pages presented CAPTCHA and were left there. Two search batches were blocked by the local guard and yielded no usable results. No experimental files downloaded or tested.

## Queries run

```text
"mother machine" "thousands of lineages" fluorescent reporters data high throughput lineage tracking dataset trenches
"mother machine" "lineages" 10000 single-cell gene expression dataset high throughput thousands microfluidic database TrenchRipper
microfluidic aging yeast "thousands" single cells longitudinal fluorescence lifespan divisions dataset single cell traps repository
"thousands of embryos" lineage tracking cell divisions atlas imaging expression C elegans specimens time lapse dataset
site:ebi.ac.uk/biostudies/bioimages "lineage" "embryos" cell tracking time lapse many specimens divisions
site:idr.openmicroscopy.org high throughput live imaging single cell tracking mitotic fate screen thousands of movies
"embryos" "lineaged" C elegans "embryos" 1000 4D expression embryo dataset lineage EPIC single cell reporter thousands
"embryos" "lineage" C elegans "embryos" 1,000 lineage tracing RNAi imaging cell fate embryos hundreds embryo database Bao
"time-lapse" open dataset embryos blastomere cell annotations morphology cleavage division times 1000 embryos public dataset
"Essentialome-wide" mother machine data availability zenodo lineage imaging trench dataset morphology
"single-cell aging trajectories" data availability repository yeast cells thousands morphology dataset zenodo
"cell lineages" plant time-lapse microscopy division lineage atlas segmented specimens hundreds roots imaging archive
"BioImage Archive" cell lineages time-lapse single cell tracking thousands fate annotations S-BIAD divisions
site:digital-development.org download cell lineage individual embryos marker expression data division timing
"1368" "embryos" lineage markers expression cell divisions data available cell tracking elegans database raw lineage files
"lineage" "embryos" "expression" C. elegans 1000 embryos lineage tracing Du 4D expression atlas hundreds embryo number tracking downloadable cell lineages
"S-BIAD2515" single-cell tracking annotations cells field counts wells death
"MARLIN" Thiermann mother machine data availability huggingface github zenodo repository
site:zenodo.org yeast aging "mother cells" single cell fluorescent reporter thousands traps high throughput aging trajectories
"Defect-Buffering Cellular Plasticity" "embryos" number of embryos lineage summary figshare data knockdown hundreds
"Digital development" NAR "1368" doi data lineage 593000 cell differentiation download marker
"mother cells control daughter cell" "organoids" tracked how many crypts movies divisions e80682
"high-content live-cell time-lapse imaging predicts" cells fields 384 wells annotations tracking sites
"embryos" "lineage tracing" "tissue marker" hundreds embryos figshare cell phenotypes embryogenesis Du 4D imaging 1000 embryos
site:zenodo.org microscopy plant Arabidopsis time series individual plants tracked cell divisions lineages number of meristems datasets
```
