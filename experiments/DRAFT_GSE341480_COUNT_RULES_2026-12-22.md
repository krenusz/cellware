# GSE341480 (newborn mouse forebrain clones), structure count rules, rev 2 (draft 2026-12-22, nothing downloaded)

**Purpose.** Decide from structure alone whether this set has enough usable clones. No cell-type value may be shown or saved.

## Order
1. **Simulation first (decision 18, QS7-P1).** Built from public descriptions only: stated clone number (59,761 with 2+ cells), mean size (3.13) and labelling ages. No exception is requested. If the public text cannot support the simulation, say what is missing and return to Bence.
2. Settle 29 or 27 brains from the public text.
3. Ask Bence for the 14 MB metadata file. Download to a new folder; record size and SHA256.
4. List the object's class, column names, types and row count. No factor levels, previews or summaries.
5. Freeze the column map (cell, brain, clone, labelling age, region, cell type, quality flag) before any value is read.
6. Count structure without touching the cell-type column.
7. **Seal whole clones** (0.4 train, 0.2 each A/B/C), stratified by labelling age and brain where counts allow. Needs approval for the seal entry.
8. Only then read whether a cell type is missing: directly for train, through the oracle for A/B/C. For sealed partitions only authorised aggregate counts leave the oracle, never row-level missingness.

## Counting rules (fixed order)
1. **Cell identity** is brain + cell id. The same cell id in two brains is two cells.
2. **Missing keys:** rows without a cell, brain or clone id are excluded and counted.
3. **Conflicts before duplicates:** a cell with two different clone ids is excluded and counted. Repeated brain + cell keys are then merged only when all permitted structure fields agree; otherwise stop.
4. **Quality flag:** the authors' own flag is applied as published, and the number removed is reported. First verify from the public text that the filter does not depend on cell type; if it does, or this is unclear, stop.
5. **Clone** is brain + clone id. If the authors link clones across brains or samples, stop and settle that first.
6. **Eligible:** at least 3 cells. At step 8 this becomes at least 3 cells with a cell type.
7. **Multi-region clones** count once, as a whole clone.

**Report:** eligible clones in total, per labelling age, per brain and per size (3, 4, 5, 6-9, 10+); clones spanning regions; largest brain's share.
**Small numbers:** entries below 5 are hidden, plus one more entry in the same row and column so the hidden one cannot be worked out by subtraction.

## Reader rules
- Only mapped columns; any other name raises an error. Error messages carry column names only, never values.
- The cell-type column is refused until the seal exists. After that only missing / not missing leaves the loader, without its categories.
- Tests on a made-up table for each rule above. Written after step 4, when the layout is known.

## Verdict
- **Stop:** fewer eligible clones than the decision-18 threshold, computed by the script at the time (about 1,275 in the whole set), or no clone or brain id per cell.
- **Narrow:** enough in total but not at any single labelling age. The question then needs age in the model.
- **Continue:** exact power for the real test comes next. This count says nothing about power for a three-way effect.
