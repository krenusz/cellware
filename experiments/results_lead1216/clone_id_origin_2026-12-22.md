# How clone ids were assigned in GSE284197 (2026-12-22, public text and code only)

## Answer

1. **Barcode-to-cell calling is per 10x library.**
2. **The clone key is barcode sequence + donor token. It has no library, lane, well or batch term.** A barcode seen in both libraries of one donor would get the same id.
   So the id's scope is the donor, across all of that donor's libraries. It is neither per library nor global.
3. **The zero "clones spanning two libraries" is therefore:**
   - fixed by design for the three macaque donors that have one library each;
   - **not** fixed by the key for the PCD60 donor (E60, two libraries). There it is an observed zero.
4. **Do the two E60 libraries share a culture? Not stated** in the text or code read.

Confidence: high on the key form (code plus the parse of all merged keys recorded in EXPERIMENT_LOG); medium on the exact calling pipeline (chain gaps below); no confidence either way from documents on the shared culture.

### Inference on E60 (mine, not stated anywhere)

Existing train counts: 22 eligible E60 clones, 96 cells, 73 in one library and 23 in the other; none spans. If both lanes had sampled one mixed suspension, a clone of 3 or more cells would stay in one lane with probability at most 0.76^3 + 0.24^3 = 0.45, so all 22 unsplit has probability about 3e-8 at most (cells assumed to be drawn independently). So the lanes very likely did not sample one mixed set of clones. Possible reasons, not distinguished here: separate wells or infections per lane, or separately prepared suspensions; or a calling effect. One candidate is that the searched barcode list is built per library (barcodes with count >= 10), so a barcode could be searched in one lane and not the other; how often that would happen is unknown, and the calling code for these lanes is not published.

## Evidence

Code: github.com/Pollen-lab/perturbTF at 618fa1d.

### Grouping of cells at calling
- `preprocessing/STICRassign_CloneDetective.R` l.11-48: loop over library names; reads each library's matrix and `outs/nextclone/clone_barcodes.csv`, writes each library's `assignments.csv`. The active loop (l.12) lists only the two second-batch lanes; first batch is commented out (l.11); third batch (the E60 lanes) is not listed.
- `preprocessing/qc-annot_scanpy_2D.ipynb` cell 26: third-batch lanes `HM2D_3rd_L1`, `HM2D_3rd_L2`, each loading its own `nextclone/assignments.csv`. All macaque cells in both get `individual` = `E60#16-F` (cell 26 lines 26 and 57). Macaque donor is set by species call, not by genotype.

### Key string
- `analysis/lineage_cospar.ipynb` cell 8 line 2; `analysis/lineage_scLiTr.ipynb` cell 5 line 2; `analysis/lineage_slice.ipynb` cell 8 line 2; `plot/plot_misc3.Rmd` l.220: `unique_clone` = `clone_barcode` + `individual`.
- `preprocessing/refmap2_SCVI_targeted.py` l.81 rewrites the donor token E to PCD (recorded in PREREG_LEAD1216 Amendment 4).
- `lead1216_s1.py` l.751-753 and EXPERIMENT_LOG (Amendment 4 stage 1): all 67,265 merged keys parse as barcode (ACGT only) + donor token + `#rest`.

### Tool, whitelist, thresholds
- Paper (PMC12999477), Methods, STICR assignment: "a modified NextClone workflow that allows for whitelisting" (github.com/cnk113/NextClone); "at least three reads supporting a single unique molecular identifier and at least two unique molecular identifiers"; clone calling with CloneDetective. GEO sample records say the same.
- cnk113/NextClone, read at HEAD 7ac11aa (2024-08-08); authors pin no version:
  - `modules/extract_sc_clone_barcodes.nf`: unmapped reads; flexiplex discovery, barcodes with count >= 10 intersected with a fixed reference list (l.96), per input file; reads then matched to that list (l.113-123).
  - `nextflow.config`: reference list file `bc_58.txt`, 58 bp, barcode edit distance 3, adapter edit distance 2, quality 30.
  - So the barcode string is a reference-list sequence, not a per-run number; the list actually searched is a per-library subset.
- phipsonlab/CloneDetective, read at HEAD 6380847 (2023-11-14); installed version unknown:
  - UMI consensus 0.7; `n_reads` in the cell-by-barcode table counts UMIs (`sc_generate_cell_by_clone_matrix.R`, after de-duplication by cell and UMI).
  - A cell with several barcodes gets one: majority above 0.5, else lowest mean edit distance; ties are random.
- Authors' R script thresholds: l.33 keeps cell-barcode pairs with more than 2 UMIs, and l.41-43 pass only those to assignment. l.16 is written so that it filters nothing (`names(table(...) > 1)` returns every name). This does not match the paper's wording (reads per UMI and UMI count). Not reconciled.

### Cultures, libraries, shared units (paper Methods; GEO text)
- Cultures: cryopreserved tissue, dissociated, plated in a 24-well dish; both lentiviruses added on day 5 for 6 h; differentiation from day 7 after infection; dissociated 7 days later; sorted; captured. No replating after infection is described.
- Capture: "Samples from several individuals were pooled (Supplementary Table 3) and each 10x lane was loaded with ~100,000 cells"; the same individual from different lanes was merged by genotype (Methods, demultiplexing).
- Libraries per macaque donor (code cells 12 and 26, plus existing train incidence):

| donor | libraries | names |
|---|---|---|
| PCD60 (E60) | 2 | HM2D_3rd_L1, HM2D_3rd_L2 |
| PCD75 | 1 | HM2D_L2 |
| PCD80 #12 | 1 | HM2D_L1 |
| PCD80 #19 | 1 | HM2D_L3 |

- The two third-batch lanes list different human donors (qc-annot_2D cell 25: each has one donor the other lacks), so they are not two halves of one identical pool. This says nothing direct about the macaque cells.
- Human donors in the lineage-tracing lanes (qc-annot_2D cells 12, 21, 26):

| human donor | libraries |
|---|---|
| GW16#161 | HM2D_3rd_L1, HM2D_3rd_L2 (both third-batch lanes) |
| GW19#139 | HM2D_3rd_L1, HM2D_3rd_L2 (both third-batch lanes) |
| GW21#143 | HM2D_3rd_L1 |
| GW21#154 | HM2D_3rd_L2 |
| GW17#136 | HM2D_2nd_L1, HM2D_2nd_L2 |
| GW22#147 | HM2D_2nd_L1, HM2D_2nd_L2 |
| GW18#183 | HM2D_2nd_L1, HM2D_2nd_L2, HM2D_L3 |
| GW19#153 | HM2D_2nd_L1, HM2D_2nd_L2, HM2D_L2 |
| GW16#172 | HM2D_L1, HM2D_L3 |
| GW18#140 | HM2D_L1, HM2D_L3 |
| GW17#187 | HM2D_L1 |

### What the existing "zero" covers
`results_lead1216/traintable_2026-12-22.json`, `c_spanning`: train macaque clones in the clone index with 3 or more cells; 555 of 555 in one library.

## Suggested check (not run; needs the orchestrator)

EXPERIMENT_LOG records that no clone spans the second and third batches; no count of clones crossing lanes within a batch was found there. Positive control with no labels: do train **human** clones of GW16#161 and GW19#139 span the two third-batch lanes? If yes, the pipeline can link a barcode across these lanes, and the macaque E60 zero points to separate cultures. If no, the zero is a feature of lane or pipeline and says nothing specific about E60. Structural counts only, train only, through the existing reader.

## Not found / not read

Not found:
- number of wells or dishes per donor, and whether wells were pooled before loading;
- whether the two E60 libraries come from the same wells, the same infection or separate ones;
- any perturbation-pool or time-point difference between the two third-batch lanes (GEO titles give both the same design and day);
- any mention of barcode collision or barcode-library complexity in the paper's text (searched);
- code that runs clone calling on the first and third batches;
- code that writes the deposited `merged.h5ad` or `clones.h5ad`, or builds their `unique_clone`;
- the authors' NextClone and CloneDetective versions, and their actual reference list.

Not read:
- Supplementary Table 3 (pooling information) and other supplement files: the step allowed text and code only, no downloads. It is the most likely public source for wells and pooling.
- the preprint full text;
- the authors' barcode reference list (external file share).

## Exposure note

No expression matrix, label column, partition file or row-level data was opened, and no data file was downloaded. Read: repository code, NextClone and CloneDetective source, GEO series text records, and the paper's open full text. Keyword searches of the paper and the GEO summary printed some of the authors' prose statements of results (perturbation effects on clone composition, and an overall clone count), partly truncated. No authors' result table was opened.
