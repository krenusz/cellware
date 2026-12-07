# PREREG_DRYAD: early-window state and later death in single tracked families (frozen 2026-12-04)

Authority: Bence, relayed by the Cellware session 2026-12-04: "Yes, check and seal". Not yet a FOCUS.json step
(a FOCUS change needs a commit quoting Bence and an H25 novelty file). No outcome statistic has been requested.

Data: doi 10.5061/dryad.s2t5t, local data/dryad_s2t5t (sha256 in its SHA256SUMS). Source paper: doi
10.1371/journal.pbio.2001109. Tables are the four loose tracking tables, labelled T1-T4 in sorted file order.

## Runs check (done before this freeze): PASS, by inference

- Source: the paper's methods section (open text, PMC5478097) plus the file names in the record.
- The methods never state a number of experiments, replicates, dates or device loadings.
- What they and the file names do show: each file is one named environment or strain; three files are three
  different strains, so separate cultures; each device has one inlet and one outlet and is loaded from one
  concentrated culture; one file's condition is a timed medium change, applied through that single flow; the
  death-rate error section speaks of parameters "specific to each experiment ... for each environment".
- Inference: at least 3 independent loadings (4 files, one each).
- Limit: one run per condition. Run and condition are fully confounded and there is no within-condition replicate.

## Frozen choices

- Family key: (table, Position, LineageID). Families with a repeated slice (key_problem) and families dead at the
  first slice (dead_at_start) are excluded.
- Early window: N = 100 slices, complete from slice 1, alive throughout. Features: Area and the second-channel
  mean (Mean2); at this stage only their presence is used.
- Endpoint: death (LastIndex 2) in (100, 1000].
- Horizon: H = 1000.
- Analysis: time-to-event. LastIndex 4 and 1, and unterminated records, are censored.
- Run unit: file. Primary data: T1-T4 only; archived tables excluded.
- Deferred until after the seal, train only: H21 per-side counts and the power check.

## Not yet frozen (must be fixed before any train read of the endpoint)

- The summaries of Area and Mean2 over the window, the baseline model and the test statistic.
- LastIndex 3 first appearing after slice 100 (not covered by the choices above).

## Amendment 1 (2026-12-04, before any train count; S1 on train only)

Authority: Bence, relayed by the Cellware session: "Yes, train S1". A, B and C are not read.

Fixed by Opus:
- Summaries over slices 1-100: Area mean and Area slope; Mean2 mean and Mean2 slope; number of divisions in the
  window (NewBornCell).
- Baseline model: Cox, stratified by table, with Area mean, Area slope and division count.
- Full model: baseline plus Mean2 mean and Mean2 slope.
- Statistic: dC = C-index(full) - C-index(baseline), 5-fold cross-validation on train, folds grouped by Position
  within table.
- Null: Mean2 features permuted within table, 1,000 times.
- LastIndex 3 first appearing after slice 100 counts as death: codes 2 and 3 are both events.
- Pass rule on train: dC >= 0.02; permutation p < 0.05; same sign of the effect in at least 3 of the 4 tables
  (signs reported, not per-table values).
- Stages, stop at the first fail. S1a: train events and non-events in (100, 1000], overall and per table; at least
  30 on each side overall. S1b: simulation power for a planted Mean2 effect giving dC 0.02 in data shaped like train
  (resampled train features, synthetic outcomes); power >= 0.8 at train n and at 807 families. S1c, only if S1a and
  S1b pass: real dC on train, p, signs.

Implementation, fixed by the worker lane before any count:
- Slopes: least-squares slope on slice number. Divisions: slices 2-100 with NewBornCell = 1.
- End of a family: the first slice after 100 with a nonzero LastIndex. Event: code 2 or 3 at a slice <= 1000.
  Otherwise censored: at that slice (codes 1, 4) or the last recorded slice, capped at 1000. Non-event (S1a) = every
  family without an event.
- Cox: Breslow ties, shared coefficients, features scaled within table by training-fold mean and sd, ridge 1e-6.
- Folds: within each table, Positions ordered by sha256 of a fixed salt and dealt to folds 1-5 in turn.
- C-index: Harrell; pairs only within the same table and the same test fold, pooled over all of them.
- p = (1 + count of permuted dC >= observed dC) / 1001; the two Mean2 features of a family move together.

Open, for Opus to fix before S1b or S1c runs (the script holds the defaults named here):
- S1b power definition. A planted true dC of 0.02 with a pass floor of dC >= 0.02 passes the full rule about half
  the time at any n, so the full rule cannot reach 0.8. Default: power = share of simulations with permutation
  p < 0.05; the full-rule share is printed beside it.
- Sign of the effect. Default: sign of the Mean2 mean coefficient of the full model fitted per table; it must agree
  in at least 3 tables.
- S1b generator. Default: baseline coefficients and per-table baseline hazard from the baseline model fitted on real
  train (not printed), effect planted on Mean2 mean, censoring at 1000, 200 simulations with 199 permutations each.
- Compute. S1b is longer than the local limit (Actions rule); Actions needs the code pushed and the input on the
  runner.

S1a result (2026-12-04, local, 17 s, structure count on public data, Sonnet lane): PASS. Train 1614 families:
575 events, 1039 non-events. T1 142 / 216, T2 174 / 335, T3 125 / 247, T4 134 / 241. S1b and S1c not run: the
open points above need a decision first.

## Amendment 2 (2026-12-04, before S1b; after the S1a count, before any Mean2 statistic on real train)

Decided by Opus, relayed by the Cellware session:
- S1b: plant dC 0.03. Power = share of simulations that pass the full rule (dC >= 0.02 and permutation p < 0.05).
  Required: >= 0.8 at train n (1614) and at 807. S1c runs only if S1b passes.
- Confirmed defaults: sign = per-table Mean2-mean coefficient of the full model (S1c, at least 3 of 4 tables);
  generator = resampled train features with synthetic Cox outcomes, baseline coefficients and per-table baseline
  hazard from the baseline model on real train (not printed), effect on Mean2 mean, censoring at 1000, 200
  simulations with 199 permutations each. The planted size is calibrated on 20,000 resampled families.
- The share that also meets the sign condition is printed beside the power and does not enter the gate.
- Compute: local, as a one-off exception to the Actions rule for Dryad S1b and S1c (Bence: "Local, logged",
  relayed by the Cellware session). Run in the background, log kept in results_dryad/.

S1b result (2026-12-04, local one-off exception, 20:10-20:16, 200 simulations x 199 permutations, planted dC 0.0300
calibrated on 20,000; log results_dryad/dryad_s1b.log; Sonnet lane): FAIL. Power (full rule) 0.725 at 1614 and 0.635
at 807, both below 0.8. Share with permutation p < 0.05: 0.985 and 0.830. Share also meeting the sign condition:
0.725 and 0.635. Mean simulated dC: 0.0267 and 0.0272. S1c not run (stop at the first fail): no Mean2 statistic on
real train has been computed. A, B and C not read.

## Amendment 3 (2026-12-04, after the S1b FAIL, before the S1b rerun; no real-outcome statistic seen)

Authority: Bence: "go" (on the Cellware session's pick: amend and rerun S1b), relayed by that session.
- Reason (as decided): the S1b power failure was driven by cross-validation shrinkage against the dC floor.
- State at this change: no real-outcome statistic has been seen. Seen: the S1a counts and the S1b simulation results
  above (power 0.725 / 0.635, share p < 0.05 0.985 / 0.830, mean simulated dC 0.0267 / 0.0272).
- New pass rule: dC >= 0.01, permutation p < 0.05, same sign in at least 3 of the 4 tables.
- Power: planted dC 0.03, unchanged; >= 0.8 required at 1614 and at 807. Definition as in amendment 2 (share passing
  the dC floor and p < 0.05; the share that also meets the sign condition is printed beside it).
- This is the last rule change for this chapter. If power still fails, Dryad closes as underpowered.
- Run: S1b again, local and logged under the same one-off exception, same simulation seeds; S1c only if S1b passes.

S1b rerun under amendment 3 (2026-12-04, 20:59-21:04, same seeds; log results_dryad/dryad_s1b_a3.log; Sonnet lane):
FAIL. Power 0.950 at 1614 and 0.790 (158 of 200) at 807, required 0.8 at both. Share p < 0.05: 0.985 / 0.830. S1c not
run. By amendment 3 Dryad CLOSES as underpowered: no real-outcome Mean2 statistic was computed; A, B and C were not
read and stay unspent.

## Pre-flight (H15)

- Unit: one tracked family (a single chain). Run unit: file (4).
- Readout: death in (100, 1000]; H21 gate (>= 30 per side) pending, train only.
- Used data first: this record is new to the project.
- Exposure: listed below.
- Power: pending, train only.
- Literature access: source paper open. A published-in-kind check before this freeze found no match.
- Treatment-assignment unit (H22): the file (one device loading). One per condition, under 3 per arm: no
  between-condition contrast is allowed; any test is within file.

## Caveats from the source methods

- Death is defined by the authors partly from the absence of division in a long window (the death point is the
  window start) and partly from a fall in fluorescence; one figure set was marked by eye. Early-window features may
  therefore carry the start of the death process, and Mean2 may be linked to the death definition.
- The imaging interval differs between experiments in the methods and is not mapped to files in the README, so
  100 slices may not be the same real time in every file.
- The timing of the medium change relative to slice 100 in its file is not established here.

## Prior exposure (before the seal)

- README; column names; row counts and distinct-value counts per column; file names.
- On all data: (Position, LineageID) pair counts; family, key_problem and dead_at_start counts; eligibility counts
  for N = 50, 100, 200 and H = 500, 1000, 2000 (dryad_eligible.py). At N = 100 and H = 500 / 1000 every eligible
  family was resolved (deaths and survivors merged). The H = 2000 resolved / unresolved lines, computed on all data,
  amount to a died / alive-at-record-end split for the shorter files; they were seen in the Sonnet worker session,
  not relayed and not used for any choice above. This was a design flaw in the count script.
- Source paper: abstract and the methods section. The methods section contains pooled outcome numbers (a count of
  extinct lineages, the share with a detected onset, a per-generation death probability); they were read.
- Other papers: abstract level, for the published-in-kind check.
- No per-family value, feature value or feature-outcome association has been read or computed.

## Seal

- Partitions: partitions.dryad_family; eligible families, stratified by table, balanced_split with equal sizes
  (H24), made by dryad_seal.py from family keys. Eligibility reads only slices 1-100 (presence of Area and Mean2,
  and LastIndex within the window) plus the Slice column for repeated slices; no endpoint field after slice 100.
- Map: partition_maps/partition_dryad_family.tsv, sha256
  9b94db9e3f4e1130d6269ba84a9131a28119dc43cd3fed8e6279df7f22fedc91
- Counts (eligible families; train / A / B / C):
  T1 893: 358 / 179 / 178 / 178. T2 1276: 509 / 255 / 256 / 256. T3 930: 372 / 186 / 186 / 186.
  T4 937: 375 / 187 / 187 / 188. All 4036: 1614 / 807 / 807 / 808.
- After this seal, dryad_eligible.py, dryad_pairs.py and dryad_struct.py are not rerun (they read all families).
  The tables are read only through partitions.train_only("dryad_family", ...) or the oracle.
