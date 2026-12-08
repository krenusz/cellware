# Screen FT1: real family-tree data with positions for a C19-style gate (2026-12-07; Bence: "1")

Serves: C19 follow-on question, can the coupling kappa be estimated on a real public set of family trees with positions.

## What a candidate needs (fixed before any search)
1. Public, open access, no login or request form; no download in this step (metadata, README, paper methods only).
2. Tracked genealogies: mother -> two daughters links, at least two generations (four-cell families: two sisters plus two cousins), so sister vs cousin levels exist.
3. Per-cell position at a stated time (2D or 3D), so distance d between relatives can be computed.
4. A per-cell quantitative trait or fate readout measured after the last tracked division, independent of the tracking itself.
5. Size: at least 300 four-cell families after any QC stated in the source (C19 sims used 625 + 625 pairs), and at least 3 independent units (movies, embryos, wells) to seal by.
6. Spread of d between relatives that spans an interval, not one fixed value (C19 route B identifiability condition).

## Simulation gate that any pick must later pass (before reading outcomes)
Same four cutoffs as C19 S1B, but simulated on this candidate's own train geometry (C19 S1B instead required both synthetic tree shapes to pass separately). At kappa 0.6: empirical SD <= 0.05, |bias| <= 0.02, 95% coverage in [0.90, 0.98], fit failures <= 5%. Pre-registered per candidate before running.

## Exclude (already screened or used)
- C20 planar time-lapse deposit (closed 2026-12-07).
- doi 10.5061/dryad.s2t5t (dryad_family, sealed 2026-12-04).
- Whole-embryo reporter atlas of 2026-12-06 screen (no endpoint, no positions).
- Sets listed as published_closed or failed_gate in COVERAGE.tsv.

## Output
Table per candidate: accession/DOI, licence/access, criteria 2-6 each yes/no/unclear with the quote location, estimated family count, units. Then a ranked shortlist (max 3) with reasons. Report all hits, including fails. No downloads, no outreach.
