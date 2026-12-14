# Three lineage references | 14 December 2026

**No question clears all gates.** The most promising unresolved contrast asks whether the timing of an early signal predicts a later observed division in `dryad_family`. The existing analysis already included a slope. The new part is testing order at fixed signal distribution against a different endpoint.

This is a literature and project-record screen. No dataset or partition was opened and no power was calculated. Paths below are relative to `experiments/`. “Unseen” means no exact match in targeted searches of COVERAGE.tsv and EXPERIMENT_LOG.md. It does not establish novelty.

## 1. Lin et al. (2018) | Clonal trajectories

- Serial barcode measurements distinguish trajectories with different lineage biases and expansion kinetics.
- The authors attribute much of this variation to intrinsic programming and report early separation of two major output branches.

**Evidence and access.** [Paper](https://doi.org/10.1016/j.celrep.2018.02.046) · [PubMed abstract](https://pubmed.ncbi.nlm.nih.gov/29514085/) · [Mendeley Data v1](https://data.mendeley.com/datasets/9mkz5n9jtf/1). The abstract describes thousands of transient clones, sampled repeatedly in culture and visualized by interpolation. The unit is a barcode-defined clone with output by lineage and time. No directly counted divisions, resolved pedigrees or per-cell fate table are documented in the accessible records. Expansion is an abundance measure. The publisher article and PDF were inaccessible, so the full methods, exact clone and cell counts, and article availability statement remain unverified. The author's public deposit **10.17632/9mkz5n9jtf.1** independently confirms processed barcode data and analysis code in SF1 under CC BY 4.0. Raw-read access is unverified.

**Open question for `chspctrack`.** Within experiment and condition, does early sampled clone size improve prediction of the day-10 fate fraction after accounting for early expression? This tests whether abundance adds information, without calling sampled abundance a division count.

**Prior work.** Exact direction unseen in searches for size or growth beyond state or RNA. Very close overlap with QS5-H1 and POOL1, which tested the reverse increment (COVERAGE.tsv:116,137 and EXPERIMENT_LOG.md:15714–15721,16444–16460). Early sampling day differs by experiment (EXPERIMENT_LOG.md:9963–9967). The later log records a stop despite the older coverage status.

- **H15 fail** for an expansion interpretation. The day-10 readout exists, but early size reliability had a lower bound of 0.366 against 0.60 in 265 train clones (EXPERIMENT_LOG.md:16460). **H19 unknown** for this direction. The reverse test stopped before power.
- **H22 pass** within strata only. **H25 unknown** given related same-data claims and the near-repeat risk. **Endpoint construction pass** at design level if only early counts enter the predictor and only day-10 cells define the fraction. Selection on later recovery still limits the claim to recovered clones.

## 2. Chen et al. (2024) | Recording activity and order

- DNA symbols preserve quantitative information about several regulatory activities in the same population.
- Sequential recording distinguishes the order of two inputs. An accumulated signal alone can confound duration with intensity.

**Evidence and access.** [Paper](https://doi.org/10.1038/s41586-024-07706-4) · [Full text](https://www.nature.com/articles/s41586-024-07706-4.pdf) (abstract, Figs. 2, 4 and 5, sequencing analysis and Data availability). Pooled sequencing measures symbol frequencies and ordered pairs. The study tested 300 regulatory elements, detected 291 at an input of 12,000 cells in one sensitivity experiment, and used 98 synthetic reporters for developmental recording. The order experiment comprised 15 programmes in triplicate, **45 populations**. These are populations and reporter counts, with no clone-resolved tree cohort, counted divisions or per-cell fate labels for this analysis. Public raw reads under [SRA BioProject PRJNA780310](https://www.ncbi.nlm.nih.gov/bioproject/PRJNA780310) and [processed data and notebooks](https://github.com/shendurelab/ENGRAM).

**Open question for `dryad_family`.** Within run, does a rising versus falling second-channel signal over slices 1–100 predict an observed division in slices 101–200 beyond the unordered early signal values, size trend and prior division count? Compare ordered and time-shuffled histories of the same family. Use the recorded division indicator and censor incomplete follow-up. The proposed horizon is illustrative. This tests temporal information in the tracks, without assuming that the channel measures either paper input.

**Prior work.** Exact contrast unseen in searches for temporal order, early slopes and later division. DRYAD-S1 included signal mean and slope together to predict death. DCR-1 used time since division to predict an event partly defined by division absence (COVERAGE.tsv:129,144, EXPERIMENT_LOG.md:16304–16322,16470–16477 and PREREG_DRYAD.md:42–49,58,129–133).

- **H15 unknown.** One family per unit. Early features and a division flag are documented, but follow-up coverage and eligible events in the new window are unverified. **H19 unknown.** The 1,614 train families and 807 per planned single look do not establish power. The prior 0.790 was for a different endpoint (EXPERIMENT_LOG.md:16320–16321,16476).
- **H22 pass** within each of four runs, with no treatment comparison. **H25 unknown** for the incremental order claim. **Endpoint construction unknown.** Disjoint windows avoid direct reuse. Verify that later division calls and track censoring are independent of the early signal before any power work. The old death label partly uses fluorescence decline and prolonged nondivision.

## 3. Seidel et al. (2026) | Uncertainty in reconstructed trees

- SciPhy uses ordered edits to jointly estimate dated trees, their uncertainty and population growth rates.
- The authors report improved benchmark reconstruction and show how to estimate changes in growth over development.

**Evidence and access.** [Paper](https://doi.org/10.1038/s41467-026-73377-6) · [Open publisher manuscript](https://www.nature.com/articles/s41467-026-73377-6_reference.pdf) (abstract, empirical analyses, Methods and Data availability). Alongside simulations, two single-founder systems were analysed. One culture yielded **3,257 cells** with 13 shared tapes, analysed as three random 1,000-cell subsets of the same expansion. One aggregate yielded **780 cells** with eight shared tapes. These are two empirical lineage histories with inferred trees. Subsets and posterior trees do not add independent founders. Divisions were inferred, with no direct per-cell division counts. The aggregate has single-cell RNA measurements, but per-cell fate labels were not established by the tree analysis.

Public aggregate raw and processed data under [GEO GSE315827](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE315827) (indexed public 12 January 2026). The paper identifies the [processed culture table](https://github.com/shendurelab/DNATickerTape) as `Supplementary_File_2_DataTableMOI19.csv` and links [analysis source data](https://github.com/seidels/sciphy-materials/releases/tag/release-source-data).

**Open question for `petracer_embryo`.** How much error in assigning relatives would erase the gain from using a cell's state beyond its type to predict its relatives' fates? This asks about sensitivity of the downstream claim, without assuming the recorder supports the same inference model.

**Prior work.** Already seen. C14-R asked this question and stopped at preflight (COVERAGE.tsv:15,138 and EXPERIMENT_LOG.md:16461, search terms “tree reconstruction error” and “tree-error”).

- **H15 pass** for the existing embryo unit and C14 readout only. **H19 fail** under the logged decision. Six informative train embryos supported a descriptive curve only. No numeric power estimate was computed.
- **H22 pass** for paired perturbations within embryo. **H25 unknown** externally. The reported leaf-label precedent was unverified and the internal repeat is explicit. **Endpoint construction pass** for sensitivity if perturbations are blind to fate and the observed leaf labels stay fixed. Changing relatives changes the target, so this would not estimate true reconstruction accuracy.

## Gate interpretation

See program.md:138–144,178–195,223–245,265–289,294. H15 here covers unit and readout only. H19 requires power of at least 0.8 at the actual unit and eligible subset, with an effect grounded in used data. H22 requires at least three independent assignments per arm for between-condition claims. All three questions are within-unit comparisons. None has a new H25 literature audit or an H26 minimum detectable effect calculation. Endpoint construction follows the logged rule in EXPERIMENT_LOG.md:16477,16491–16496. An unknown gate is not clearance.
