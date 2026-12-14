# Research program (autoresearch rules for this repo)

How experiments are run and logged here. An agent or a person follows these rules for every run.

## Goal (set by Bence, 2026-11-05)
- **Long term:** model stem-cell fate behaviour in general, and eventually answer embryo
  morphogenesis questions (how cells sharing local rules build a patterned tissue).
- **Current step:** always `experiments/FOCUS.json` (chapter, step, question). This file holds no
  current step since 2026-11-16: the bullet written here on 2026-11-05 (chapters 1-2, fitting
  conditional data) was never updated when FOCUS.json took over the current step on 2026-11-07, and
  stayed stale through chapters 3-14. **Chapter close rule (H23):** closing a chapter runs a retro in the same session (all standing retro steps, RETRO_2026-11-16) before the next chapter is proposed, adds one line to
  "Arc so far" below and checks that the chapter served the long-term goal.
- **Arc so far:** chapters 1-3 fitted the mechanistic model to conditional data (LARRY cytokine,
  SIS-seq, gastruloids); chapter 6 fitted spatial models (closed exploratory). Chapters 7, 8, 10 and 14 tested whether cell state beyond type carries
  clone or clade fate, with classifiers, in culture (7, 8, 10) and in held-out embryos (14,
  confirmed on A). Morphogenesis (claim H-a) is blocked by data: no public whole-embryo lineage
  with measured position. Gap noted 2026-11-16: since chapter 6 the mechanistic models have not
  been fitted to new data. Chapter 15 (closed 2026-11-17, underpowered) tried to carry the C14 test
  to an in vivo growth model with 32 hosts: the train effect was about zero and the between-host
  noise too large for 5 hosts per sealed partition; no model was fitted; that set stays sealed.
  Chapter 16 (closed exploratory 2026-11-17, WRITEUP_C16.md) closed the model-fit gap: a hidden
  inherited-state tree model for paraxial vs lateral plate on the embryo train trees survived time,
  axial-identity and position controls (6/6 embryos) and looked like shared streak-exit history in
  expression; no claim (B has one usable embryo), and the biology is largely published (Colgan 2026).
  Chapter 17 (closed 2026-11-22, no claim, RETRO_2026-11-22.md) built a cross-system parameter table (blood 3, pluripotent 3, neural 1, with a scale column); the stage-aware memory model was not supported in three powered fits (commitment carries sister agreement), and the cross-class law test is blocked by data (too few systems per class on one scale).
  Chapter 12 (reopened and closed 2026-11-22, no claim, RETRO_2026-11-22b.md): day-20 clone state predicts in vivo presence beyond size on train (delta AUC 0.17), but the question is published in kind by its source, so no sealed look was spent; lsc_larry stays sealed.
- **Short-term question (chapter 1, answered):** do G-CSF and M-CSF instruct or select neutrophil
  vs monocyte fate, and in what proportion (instruction shifts tau, selection s and gamma)?
  Answer: mostly clone-level selection on a strong fate state, modest instruction.
- **Along the way:** every discovery goes into `DISCOVERIES.md` with its evidence and a
  literature cross-check (consistent / in tension / not yet checked).

### Stopping rule for model iterations (from 2026-11-05)
A misfit gets a new model only if a quick check shows that fixing it could move the short-term
answer (instruction shifts or selection strength) by more than their current spread across
standing models. Otherwise it is recorded in DISCOVERIES.md as a property of the data or a known
limitation, and the project moves on (write-up, held-out check, next data set).

## History
Closed chapter plans and the 2023-24 setup moved to `PROGRAM_HISTORY.md` on 2026-11-13, so this file holds rules only. A short digest of the rules is in `RULES_DIGEST.md`; the scope-guard hook injects it into every Cellware turn.

## Loop
1. Write the hypothesis and the prediction in EXPERIMENT_LOG.md **before** running.
2. Change one thing (a flag or one mechanism). Commit the code first, so every run maps to a commit.
3. Run all conditions x seeds sequentially; write per-run JSON to a new `results_<study>/`.
4. Register the study in `build_log.py` and run it: every run goes into `results.tsv`
   (status `ok` / `collapsed`). No run is deleted, failed ones included.
5. Analyse (`analyze_tissue.py` / `analyze.py`), then fill in outcome and decision
   (keep / discard / fix) in EXPERIMENT_LOG.md. Report failures as plainly as successes.
6. A health check (no collapse: min size over the last 100 iterations > 1.5) must pass
   before knockouts are interpreted.

## Retro (standing steps, from 2026-11-04)
1. Write `RETRO_<date>.md`: what went well, what went badly, decisions.
2. **Literature gap map:** run `uv run python experiments/lit_gap.py`. (Decision 15, Bence 2026-11-27: "Adopt both (Rec.)": rerun it only when its SEEDS or `lit/read.txt` changed since the last map; otherwise cite that map.) Also run the question-weighted map for the current chapter question: `uv run python experiments/lit_gap.py --focus NAME` (decision 21, adopted 2026-12-02, Bence: "Yes, add it"; NAME is a key of FOCUS in the script, add one if the question is new; same rerun rule). The retro's gap-map section lists its on-question titles separately. It maps the citation
   neighbourhood of the core papers (SEEDS in the script) through the free OpenAlex API, ranks
   unread papers by how many open questions they touch, and marks each open access or paywalled
   (by publisher). Read the top open-access ones, add DOIs read to `experiments/lit/read.txt`,
   and record in the retro which paywalled papers matter and behind which publisher. Add new
   core papers to SEEDS when the project adopts them.
3. Sweeps run with `--guard N`; status updates show `./sweep_status.sh`.
4. **Every lesson lands somewhere** (RETRO_SWEEP_2026-11-13: 19 lessons lived only in retros). Each lesson in
   a retro ends with one of: `-> H<n>` (rule added or amended), `-> practice` (line added to the practice
   checklist below), `-> memory` (tooling pitfall, saved to the assistant's memory), or `-> not adopted`
   with the reason. "Standing practice" without one of these is not allowed.
5. Re-check the private accessions on the FOCUS.json watch list.
6. **Coverage check** (Bence 2026-11-22: "make a deterministic check for all the retros to check already tryed exps and candidate ones to stay aligned with coverage"): register every new step, candidate and ruled-out option in `experiments/COVERAGE.tsv`, run `uv run python -I experiments/coverage_check.py`, fix every error, and paste its `Coverage check: <hash> OK` line into the retro. The commit hook refuses a new RETRO file without the current line. The check tests alignment with recorded coverage (log steps, oracle looks, novelty files, near-repeats, don't-repropose rows); it is not a novelty gate.

## Out of bounds
- Changing the metric or the target after seeing results of the same study.
- Interpreting a knockout comparison where conditions collapse at different rates.
- Copying copyleft code (VertAX, foambryo, deltaMic): reimplement from papers.

## Test oracle (from 2026-11-01)

Held-out statistics are computed only by `experiments/test_oracle.py look <test> --exp <id>`. It refuses without a pre-registration heading, with uncommitted experiment code, or for a (test, shard) already seen, and logs every look in `experiments/test_ledger.tsv`. Parallel tracks use disjoint clone shards (`--shard i --shards K`) or one joint look. Agents working a track get the oracle, never the raw test statistic code paths.

`test_oracle.py count --partition <P> --test <t> --exp <id>` returns only the unit counts that test's power gate uses (`PARTITION_COUNTS[t]`), behind a pre-registration check; no outcome is read (decision 13, Bence 2026-11-27: "Keep + guard test (Rec.)"). Guard tests cover its refusal without a pre-registered `--exp` and that it reads counts only (no look, no ledger row). Decision 14 (Bence 2026-11-27: "Adopt both (Rec.)"): from 2026-11-27 a pre-registration that leads to a look has a `Power sd: <source>` line, and the selection file's `power.sources.sd` must equal it; the oracle refuses otherwise, and also when the section holds two different `Power sd:` lines (`power.SD_SOURCE_FROM`, guard tests). Limit: this matches the source label only; it does not check that `power.sd` is that source's number, and it does not cover the effect source.


## Hold-out rules (Bence, 2026-11-06: "be really careful with the holdout data")

Enforced by `experiments/check_sealed.py` (registry `experiments/sealed.py`); the oracle runs it
before every look and refuses on any failure.
- **H1 Seal first.** Before the first statistic on any data set, register it in `sealed.py` with
  its hold-out (hash shard or untouched files). A data set without a sealed part supports only
  "exploratory / unconfirmed" results.
- **H2 Oracle only.** Held-out data is read only inside test_oracle test functions and the
  approved loaders in `HELDOUT_READERS`; every loader excludes sealed data by default.
- **H3 Named readers.** A sealed file's name may appear only in its listed reader module.
- **H4 Integrity.** Record the sha256 when sealing a file; a changed file cannot be looked at.
- **H5 Provenance.** Before calling a file untouched, check whether any processed table already
  used (the authors' or ours) was built from it.
- **H6 One look.** Predictions, readings and code are committed before the look; one look per
  test; the result is reported as it comes, with no re-analysis of the sealed data afterwards.
- **H7 Spent is spent.** A looked-at set never serves as confirmation again; reusing it for fitting
  is disclosed in the log.
- **H8 Labels.** "moderate" or "strong" in DISCOVERIES only for oracle-confirmed results; open-data
  results are "unconfirmed".
- **H9 Blind format checks.** Inspecting a new file shows columns, tags and counts only, never
  rates, means or other outcome summaries (G2 lesson).
- **H10 When unsure, ask.** If it is not clear whether data is held out, stop and ask Bence.
- **H11 Several sealed partitions, never one hold-out.** Bence (2026-11-07): "you cannot use up
  the holdout set ... we need several sealed partition". Every new data set is split before any
  statistic by a salted hash of its biological unit (`partitions.py`): train 40% (the only data
  analysis code reads, via `train_only`) + sealed partitions A, B, C (20% each). One look spends
  one partition, or two as a pre-registered union look (H13); a spent partition is never redrawn or reused.
- **H12 The train fit decides what earns a look.** Candidate models are compared by cross-validation
  on the train partition only; the winner is recorded in `selection/<exp>.json` (test, >= 2
  candidates with scores, chosen = best), committed before the look. The oracle refuses otherwise.
  A model must also be consistent with every open and spent result first (G7 lesson: a memory
  rule already undermined by G6 was spent on the last Raj files).
- **H13 Keep a reserve.** A look spends one partition, or two as one pre-registered union look (e.g.
  `--partition AB`); a union is allowed only if at least one partition stays sealed after it. The last partition is
  never part of a union; this is how the oracle has worked since 2026-11-07 (C4-S4 spent `raj_morph_0831:AB` on Bence's "1").
  (Amended 2026-11-26, RETRO_2026-11-26 decision 2, Bence: "Drop all four"; the earlier text said "At most one
  partition per look". Pretests report single-partition and union power; spending two is put to Bence.)
  The last unspent partition of a source
  (or the last sealed file of an unpartitioned source, e.g. the Raj reserve) needs Bence's verbatim
  OK (`--last-ok`), logged in the ledger.
- **H14 Power before a look.** (G11 lesson: compound partition A was spent with 3 controls, about 15%
  power.) A sealed look needs a power block in `selection/<exp>.json` (effect size and SD from
  train / open / spent data, one- or two-sided alpha, minimum power 0.8). The oracle first reads
  **counts only** from the partition (units per group, H9), computes power, and refuses the look
  below 0.8 without computing any statistic or spending the partition. `test_oracle.py count`
  shows a partition's tag counts (structure only, never outcomes).
  - **Look asks quote the novelty verdict** (decision 16, Bence 2026-11-27: "1"; reading: next step 1, adopt
    decisions 16 and 17; RETRO_2026-11-27 lesson 1). Every ask for a sealed look quotes the step's novelty-file
    `Verdict:` line(s) verbatim (one per finding), next to the power and the partitions it spends. Hook proxy: a
    pre-registration from 2026-11-27 with a `Power sd:` line (other than `not applicable`; train stages that plan
    a look count too) has a line
    `Novelty verdict: experiments/lit/novelty/<file>.md "Verdict: ..." "Verdict: ..."` quoting every distinct
    `Verdict:` line of that file whole. The commit-msg hook refuses a missing line, a missing file, a missing or
    partial verdict, or a quote that is not one of the file's lines (`scope_guard.novelty_verdict_error`, guard
    test). Limits: the chat ask itself is practice only; the hook checks new log sections only (a `Power sd:` line
    added later by amendment escapes it); it reads the working-tree novelty file, not the staged one; verdict
    lines with embedded double quotes cannot be quoted.
- **H15 Pre-flight before pre-registering.** (Retro 2026-11-07b: wrong unit, mislabelled file,
  unpowered look, sealed data proposed where used data sufficed.) Every pre-registration has a
  `Pre-flight:` block covering (1) unit verified from the source, quoted; (2) readout verified by a
  structure check; (3) used data first: open / train / spent data tried before any sealed look;
  (4) power (H14); (5) exposure: any count or summary already seen that is an outcome for this
  question; (6) literature access checked; (7) readout gate (H21, from 2026-11-13). The oracle refuses a
  look whose section lacks the block.
- **H16 Scope guard.** (Bence 2026-11-07: "now you are drifting! ... biology is really wide topic".)
  Every pre-registration has a `Serves:` line: the goal element and the current chapter question it
  serves, and how its result could change that chapter's answer (stopping rule). Work outside the
  current chapter question needs Bence's OK in chat, quoted in the entry. The oracle refuses a look
  without `Serves:`. Current chapter and step: `experiments/FOCUS.json` (GOAL_CHECK_2026-11-07.md section 5 is history).
  **Enforced by hooks** (Bence 2026-11-07: "create hooks to defense us from drifting like this again!"):
  `experiments/FOCUS.json` holds the current step; `experiments/hooks/scope_guard.py` runs as a Claude
  Code PreToolUse hook (blocks running or creating an experiment script not named in a pre-registration
  whose `Serves:` names the current step), as a UserPromptSubmit hook (injects the focus into every
  Cellware turn), and as the git commit-msg hook (`.githooks/`, `core.hooksPath`): FOCUS.json changes
  need a quoted `Bence:` OK; new pre-registrations need `Pre-flight:` and `Serves: <step>`.
- **H17 Power from the model's own prediction, at chapter opening.** (Retro 2026-11-09; Bence: "1 ok!".
  C6-S1 tabulated S1 power at assumed shares 0.66-0.76; the core model itself predicts 0.51-0.59, power <= 0.20,
  so chapter 6's clone-placement claim had no possible test from day 1.) At a chapter's opening pre-flight, every
  candidate sealed test gets its power from the **current model's predicted effect** (simulate the exact test
  statistic at the sealed n), not from assumed or hoped-for effect sizes. If the chapter's central claim has no
  test reaching 0.8 under its own model, the chapter is reframed, or its work is labelled exploratory in every
  pre-registration and summary until a powered test exists (new data or a sharper prediction). Re-run the power
  block whenever the model changes.
- **H18 Mandatory retro after 4 amendments within one step.** (Retro 2026-11-10; Bence: "ok add h18".
  C6-S7 reached 12 model versions, S7 to S7l, each pre-registered, but together a forking path toward a pass.)
  - Before a 5th amendment (model version) within one step is pre-registered, write a retro
    (`RETRO_<date>.md`, with the literature gap map).
  - The retro answers in writing:
    1. What is a pass worth after N versions? (Record it in the step's credit ledger.)
    2. Should the step close instead of being amended again?
  - Every later amendment of the same step cites that retro. Another retro is due after 4 more.
  - C6-S7 is covered by RETRO_2026-11-10.
- **H19 Chapter selection gate: achievable goals only.** (2026-11-11; Bence: "how about selecting a chapter goal
  with achievable goals???? 3rd fcking chapter we went with your suggestion and ending up as data limitation",
  then "3" = adopt this gate, close chapter 7 with powered looks, choose chapter 8 under it.)
  - Chapters 4, 5 and 7 were chosen for interest, and power was checked after building. All three ended
    data-limited. Chapter 6 had no possible unseen test.
  - **A chapter goal may be proposed only if, before any work starts, all three hold:**
    1. **Data in hand:** the data is on disk or public, and it has passed the structural pre-flight (unit,
       readout, counts).
    2. **Powered primary test:** the primary sealed test has power >= 0.8, from structural counts of a sealed
       partition. The effect size comes from data already used (a spent result or train), never from hope.
       **Amendment 2026-11-11b (RETRO_2026-11-11b):** when the test uses a subset (an experiment, condition or
       stratum), the count must be that subset's own structural count in the sealed partition. That count
       reads no fate labels and uses the oracle count-function code. Dataset-wide clone ratios are not
       allowed for subsets (C8 T2: estimate 0.86, real 0.78).
    3. **Short path:** that test can be run within about 3 steps of the chapter start.
  - **Amendment 2026-11-19 (RETRO_2026-11-19b; Bence: "go with this ... H19 amendment"): the gate applies to
    the chapter's headline claim.** The proposal names the headline claim's unit and counts it. For a
    cross-system or cross-class claim the unit is the system (a law across classes needs >= 3 systems per
    class, H22), not the clone or cell inside one system. Power in check 2 is computed with that unit. (C17
    pre-registered a joint fit across 3 systems without this count; the re-scope C17-S1R came after
    six amendments.) Enforced: a FOCUS.json change that opens a chapter needs a non-empty `headline_unit`
    field ("<unit>: <count>"), checked by the commit hook (scope_guard.chapter_gate_errors).
  - The proposal shows the three checks with numbers. If no candidate passes, say so; don't pitch an
    ungated idea.
  - **Exploratory side questions** may follow inside a chapter only after its primary test has been run.
- **H20 Value and literature gate, at chapter opening.** (RETRO_2026-11-11c, RETRO_SWEEP_2026-11-13; Bence
  2026-11-13: "alright go 1 2 3". Five retros found the literature read after building. Chapters 7-9 confirmed
  results the source papers already had: H19 checks feasibility, not value.)
  - A chapter proposal shows, next to the three H19 checks and **before any code**:
    1. **Source methods read:** the methods of the source paper, with the definition of every readout the
       chapter would use, quoted.
    2. **Top 5 read:** the five highest-ranked unread papers of the gap map for the chapter question, DOIs
       added to `lit/read.txt`.
    3. **Minimal published mechanism:** the simplest published model that already explains the data, and
       whether its code is public.
    4. **Value:** whether the source paper or a 2024+ paper already reports the answer, and what our result
       would add. If it adds only a disciplined replication, say so up front; Bence decides.
  - **Hold-out limit:** reading stops at any section, figure or table that reports the outcome of a sealed
    test (H9). The proposal lists what was skipped for that reason.
  - **Power first (decision 18, RETRO_2026-12-01; adopted 2026-12-02, Bence: "1"):** before any download,
    structure step, seal or pre-registration for a new candidate, compute r_min from the source-stated N
    under the S1c look rule (power.py, 0.5 shrink). Go on only if r_min <= 0.25 (about N >= 1,275 eligible
    units). A total count is an upper bound; if it passes, the next step is the QS7-P1 simulation
    (N_eff from stated cells per time point), still before any data step.
  - **One retry (decision 19, RETRO_2026-12-01; adopted 2026-12-02, Bence: "Yes, adopt 19"):** a source
    whose full text or record failed to load gets one retry, at least 6 h later. If it fails again, the
    record stays unresolved (never passed) and the screen stops for it; it reopens only on a new
    route to the source (watch list).
  - **Enforced by the commit-msg hook:** a FOCUS.json change that opens a new chapter is refused unless
    FOCUS.json holds non-empty `value` and `literature` fields.
- **H21 Readout gate.** (RETRO_2026-11-11b/c; C9-S1 passed the scan with a degenerate outcome; 11-04, B26,
  C4-S2b and chapter 6 leaned on a handful of units.) Pre-flight item 7. Before a statistic is pre-registered
  as a test or used as a gate:
  1. the outcome distribution is shown at the scan, from train / open / spent data only;
  2. a binary split has >= 30 units on each side, by structural count of the partition to be looked at;
  3. the statistic varies with the model: simulate it under at least two candidate models and show that it
     differs. A statistic that does not is left out of any summed score;
  4. the number of units that carry the statistic is stated. A statistic carried by a handful of units is
     reported as exploratory and cannot be a gate.
- **H22 Treatment-assignment unit.** (RETRO_2026-11-13; Bence 2026-11-14: "go 3 adopt h22". C10 counted
  hundreds of lineages per library, but the compound was assigned per library, 2 per arm. Power was read at the
  lineage level and 4 amendments narrowed the test to one library pair before a placebo stopped it; the 2 per
  arm was visible at S0. Chapters 4 and 5 ended data-limited for design reasons visible at S0 too.)
  - Before any C*-S0 goes past structure, the pre-flight names the **treatment-assignment unit** of the primary
    contrast: the level at which the condition varies (library, well, plate, animal, donor, batch).
  - If it has **< 3 independent units per arm** and the question needs a between-condition contrast, **stop at
    S0**. Cell, lineage or clone counts inside those units add precision, not replication, and cannot
    substitute.
  - A question answered by a contrast **inside** one unit (e.g. lineages within a library, with the library as a
    fixed effect) is allowed; say so in the pre-flight.
  - Every amendment that drops arms, pairs or conditions re-checks this, and so does a step called a "scan".
  - H19.2 power is computed at this unit when the contrast is between conditions.
  - Text only, not enforced in code.
- **H23 Chapter-close retro.** (RETRO_2026-11-16; Bence 2026-11-16: "add rule for chapter colsure retro". C14 was
  closed, written up and followed by S4 with no retro; Bence caught it.)
  - Closing a chapter, or pausing Cellware from inside one, runs a retro in the same session, before the next
    chapter is proposed. The retro is `RETRO_<date>.md`, its title line says `<chapter> close` (e.g. "C14
    close"), and it covers all five standing retro steps, including the gap map and the watch list.
  - The retro also says how the chapter served the long-term goal, and adds the chapter's line to "Arc so far".
  - **Enforced by the commit-msg hook:** a FOCUS.json change that leaves a chapter (to another chapter or to
    PAUSED) is refused unless a RETRO_*.md title line names `<old chapter> close`. Tests in test_guards.py.
- **H24 Balanced sealed partitions.** (Bence 2026-11-17: "add the rule for sealed sets to balance them as much as
  it is possible". A plain salted hash gave C15's 15 sealed hosts as A 3 / B 7 / C 5, and A was unpowered.)
  - When a data set is sealed, A, B and C get as equal a number of units as possible (differing by at most one),
    and matched structure: unit size, and the strata named at sealing (arm, stage, batch).
  - Use `partitions.balanced_split(sizes, strata, salt)`: within each stratum, units are sorted by size (ties by
    salted hash) and dealt in the order T T A B C C B A T T ... (train 40%, A/B/C 20% each). The result is
    committed as a fixed map before any statistic.
  - Balance only on structure known before any outcome (unit IDs, cell/leaf counts, design labels). Never on an
    outcome, a state label's composition or a result.
  - Existing sealed sets are not redrawn under this rule (H7, H11). The one exception, growth12_host_v2, had
    Bence's OK and no statistic before it.
- **H25 Novelty gate at every new chapter and every new hypothesis.** (RETRO_2026-11-17c; Bence 2026-11-18:
  "this check needs to happen every time we select new chapter and hypothesis to see what we want to work on is
  something that already published". C16 ran eight steps on biology already published on the same data,
  Colgan 2026; found only at the close.)
  - Before FOCUS.json moves to any new step (a new chapter or a new hypothesis inside one), write
    `experiments/lit/novelty/<step>.md` from `TEMPLATE.md`: each planned finding (`Finding:`) with its expected
    result, a `Verdict:` (published / partly published / not found) with the papers, a `Searched:` line (sources,
    queries, date) and a `Source paper:` line (what of the data set's source paper was checked, or why not).
  - A finding marked `published` is not pursued unless Bence quotes his OK on a line
    `Published but proceeding: Bence: "..."` (e.g. a replication or method test is the point).
  - The search covers each finding, not the chapter topic, and runs before any script for that step.
  - **Source paper with sealed partitions** (Bence 2026-11-18: "Yes, claims only"): the novelty check reads the
    data set's source paper at claims level only: abstract, section headings, figure titles and the authors'
    stated conclusions. No numbers, figure panels, tables, supplements or per-sample results. The `Source paper:`
    line lists what was read and records it as accepted exposure; every later look on that set states it.
    This is the one exception to "authors' result tables for sealed sets stay unread" (H20).
  - **Classic search** (amendment 2026-11-19, RETRO_2026-11-19b; Bence: "can we add something to the novelty
    check to catch these misses? if #3 catches than good"): every finding not marked published carries a
    `Classic search:` line from `experiments/novelty_search.py`: (1) a no-date, citation-sorted title+abstract
    search with at least one phrasing in the field's own words (from the source paper or classic reviews, not
    our jargon), top 25 titles screened and the top 10 relevant abstracts read; (2) the source paper's
    references ranked by citations, top 20 titles screened. Backtest on the C17 split-test miss: our wording
    found none of the three classics; the field's wording found all three in the top 25; the references found
    one (rank 18). `novelty_search.py backtest` re-checks this.
  - Bookkeeping steps (PAUSED, CLOSED, close, retro) are exempt.
  - **Enforced by the commit-msg hook** (scope_guard.novelty_gate_errors); tests in test_guards.py.
  - **Novelty reversals propagate** (decision 17, Bence 2026-11-27: "1"; reading: next step 1, adopt decisions
    16 and 17; RETRO_2026-11-27 lesson 2). A novelty audit that changes a verdict edits every write-up and registry
    note that carries the old verdict, in the same commit. Limit: practice only, not hook-enforced.
- **H26 MDE first.** (Astra 2026-12-13, adopted on Bence: "rely fully on astra 6.3 decision".) Before a candidate is selected, compute the 80%-power minimum detectable effect for its exact headline contrast after eligibility losses, measurement reliability and clustering, at the planned look. It must be no larger than the conservatively shrunk (0.5x) used-data effect; otherwise stop at S0. Reason: 11 of the last 20 candidates failed gates because nominal n overstated usable information (POOL1, LL-3).
- **Power: one rule at three gates** (H14, H17 and H19.2 read together; numbers kept because code and log
  cite them).

  | gate | when | power comes from | rule |
  |---|---|---|---|
  | scan | chapter proposal | structural counts of a sealed partition; effect from used data | H19.2 |
  | selection | chapter opening, and after every model change | the current model's simulated test statistic at the sealed n | H17 |
  | oracle | before the look | counts only, read by the oracle; refuses below 0.8 | H14 |

  "A sealed partition" in this table includes a pre-registered union of two (H13, amended 2026-11-26): its power uses the
  union's structural counts.

  The arithmetic comes only from `experiments/power.py` (`mean_power`, `rho_power`, `sim_power`); new scripts
  do not write their own power formula (`tests/test_guards.py` refuses one). The oracle floors the
  minimum power at 0.8 and alpha at 0.05, whatever the selection file says.

  At every gate:
  - effect size and sd come from named used results (train, open or spent), never from assumed values;
  - the power block lists which spent results constrain each input, and uses all of them (C6-S8a: one
    memory rate was used where a spent result gave two);
  - the sd is estimated at the test's own unit (C5-S4);
  - a subset uses its own structural count (H19.2 amendment);
  - the outcome passes the readout gate (H21) first.

## Practice checklist (from 2026-11-13; RETRO_SWEEP_2026-11-13)

Lessons that retros called standing practice. They are checks, not H-rules: each is one line in a
pre-registration. Every pre-registration from 2026-11-13 has a `Practice:` line that names the list it
ticked and any item that does not apply, with the reason. The oracle and the commit-msg hook refuse a
pre-registration dated 2026-11-13 or later without it.

**Before a model run**
- Every pre-registration has a `Compute:` line; any run over about 2 minutes goes through `run_sweep.sh` on GitHub Actions; only the oracle look and private-file jobs stay local (11-15).
- A pre-registration with a `Power sd:` line also has a `Novelty verdict:` line quoting every `Verdict:` line of its novelty file (decision 16, 11-27; H14 sub-bullet).
- Decision 11 (Bence 2026-11-27: "local if under 1 minute and the pc resources are checked against"; reading: checked against the job's needs): a structure count on public data expected to finish in under 1 minute may run locally on the Sonnet lane, after the PC's free RAM and disk are checked against the job's file sizes. Synthetic runs, fits and anything longer stay on Actions.
- Run the whole fit or test path on a tiny synthetic input before dispatching it to Actions or to the oracle (11-15).
- Smoke tests use synthetic outcomes and write to the scratchpad, never to real results (11-04b).
- Cold start after any structural model change (11-04).
- Check a known model's analytic regime before choosing parameters (11-09).
- Simulated readouts copy the measurement physics (11-09).
- Probe whether the fit can stay at the favourable point before registering (11-05b).
- Step 0 hygiene: at least 10 repeats, a settling check, a float tolerance (11-10).
- Before committing an output that stores external titles (citation maps, data sweeps), probe the saved titles with the full neutral-wording filter; the filter's selftest carries a keep-list of core terms (11-19b; condition-domain titles passed a 30-stem blocklist into 34 committed maps).

**Before a statistic**
- Before an oracle look, estimate the sealed reader's peak RAM from the sealed file sizes, or run it once on the largest train unit locally (11-15; C14-S2 OOM).
- Adequacy gate before any cross reading (11-03).
- On a new featurisation, pass a fate-free validity check before any fate statistic (11-11).
- Tick the pre-registration against the script, line by line, before the run (11-11).
- Pre-registration carries a `Pre-flight:` line and `Serves: <step> (script <name>)` (11-14b).
- State-beyond-baseline tests: run a train confound battery (batch or library, well or tag, multi-unit
  cells, detection level) before any power claim (11-14b).
- Report deltas net of the label-shuffle null mean (11-14b).
- Any regression on learned features (PCs, components, embeddings) caps k at n_units / 5; featuriser choice is
  limited to k values that meet the cap (11-13; C10 placebo P1 had 31 regressors on 36-75 families; adopted
  2026-11-18, Bence: "Adopt all seven").
- Placebos that compare libraries (or any units of unequal size) are matched for unit count by subsampling to the
  smallest (11-13; C10 placebo P2; adopted 2026-11-18).

**Before a power claim**
- Every power simulation gets a synthetic smoke test with a known answer (11-15; C14-S1a index bug).
- Smoke pass rules are fixed only after the structural regime they cover (detection floor, unit sizes, arm counts) is measured on train (11-19; C17 amendment 4 tested a floor the data never occupy).
- Every threshold (validation gate, purity, adequacy bar) gets a baseline or ceiling estimate before it is fixed (11-19b; C17 label purity bar 0.8 set without a ceiling, result 0.52 uninterpretable).
- Primary-test power at pre-registration comes from simulating the actual estimator at the measured regime, not from an analytic formula (11-19b; C17 cortical analytic 0.80 vs simulated 0.14-0.67).
- The S0 inventory lists, per unit, the file that carries its outcome and its coverage; and it names and counts the unit of the chapter's headline claim (a cross-system claim counts systems) (11-19b; labels existed for 2 of 5 transplant sample sets; 3 systems cannot carry a law).
- Every 'not found' novelty verdict includes a no-date concept search (OpenAlex or PubMed, sorted by citations) with the top 10 abstracts read; recent work and the source papers alone are not enough (11-19b; C17 split test was published in kind in 2002, 2007 and 2016).
- Decision 10 (Bence 2026-11-27: "Adopt all five (Rec.)"):
  - a lead's verdict is final only once every file and archive member is listed, or named as unlisted with a reason;
  - amendments the advisor asks for are committed before the dispatch;
  - every watch-list item carries an identifier (accession, DOI or URL);
  - novelty queries are claim-shaped, and lookup returns come back unfiltered (Opus filters);
  - before any count step, the log is grepped for an existing count by unit definition and partition.
- Scans of a sealed set's source paper print headings and design sentences only; any sentence with statistics words (r =, P =, correlation of, n =) is dropped (11-19; C17 novelty scan slip).
- Result writers get a 1-rep local run before dispatch (11-19; C17-S1 numpy-bool crash twice).
- A planted smoke signal goes on a direction orthogonal to the base features (residualised, or a synthetic
  column), never on a raw top PC: real PC1 often tracks depth, and the base absorbs it (11-17b; C15-S1b).
- Decision 10 addition (Bence 2026-11-28: "decision 10 yes"; RETRO_2026-11-27 lesson 9): a planted smoke arm
  states its expected T before the run, and counts as a detection check only if it clears 3x the null penalty;
  an arm below that bar is reported as a leakage check only. *Reading (Opus):* T is the test's own statistic;
  the null penalty is that statistic with uninformative planted columns in the same smoke run (as the CAND-A-P1
  smoke, about 0.003 AUC for five columns). Applies to pre-registrations from 2026-11-28; earlier results are not
  re-judged. Limit: practice only, not hook-enforced.
- Presence-type outcomes: count expected positives per sealed partition, not units (11-14b).
- Selection power only by `sim_power` on the refit pipeline at the sealed n (H17); never `z_power` on a
  fixed out-of-fold SE (11-14b; C12-S1 power is provisional until redone).
- Before any power for a sealed look, count the partition's usable units (units that can carry the
  statistic) against the oracle's rule (at least 2 per group, H14); stop there if it fails (11-17c; C16-S4a
  powered a B look on one usable embryo).
- Where spent partitions of the same data set exist, power for a new sealed look uses the out-of-sample effect
  on them; train CV with a guessed shrink only when none exist (11-14; C9-S2 train 0.30 vs spent 0.26, power
  0.84 -> 0.71; adopted 2026-11-18).

**Before proposing next steps**
- An experiment offered in a next-steps list is first checked against EXPERIMENT_LOG for the same question and data, and carries a one-line feasibility note (units, rough power) or is marked "unchecked" (11-20; a C5-S2 duplicate and a power-0.29 test were both offered and chosen).
- Every parameter-table row names its scale (memory per division, memory per event, commitment-dominated, position-dominated); a cross-system comparison uses rows of one scale only (11-20; C17-S1T: embryo-tree H is mostly commitment).
- Pretest every candidate before it is listed (identifiability/collinearity, readout gate, simulated power at the real fitted noise, data exists, robustness of derived covariates); list only passes and say what failed and why (11-21; an impossible time-since-split re-run was offered on an ultrametric tree).
- Power is simulated at the noise the real fit will meet, and the result entry compares the fitted noise with the highest pretested level; above it, the verdict is provisional until a power check at the fitted level (11-21; C17-S1PL-T4 fitted eps 0.69 against a pretest at 0.57, closed by P3).
- A count gate is necessary, not sufficient: before calling a cross-system test open, compute the smallest attainable p with systems as units and check that a parameter is shared by the compared systems (11-21; C17-S1R-P: 3 vs 3 systems cannot reach p < 0.05).
- A new term defined by the same covariate as an existing curve (e.g. early vs late splits by date, while commitment rises with date) is powered against a same-size control that bends that curve, planted as its closest fit to the alternative; power against the nested null alone is not specificity (11-22; C17-S1R-P5: a commitment step passed the W5 rule 95%, attribution power 0.33-0.43).
- When every pretested option of the current chapter is spent, list the owed items from other chapters (e.g. a power redo) among the next steps (RETRO_2026-11-22).

**When searching for data**
- Score candidates by the shape of past successes: lineage or clone unit; >= ~100 units per sealed partition
  after a 40/20/20/20 split; state measured before the fate readout; public now; and the source paper has not
  answered the question at claims level (H25). Replicated-condition contrasts need >= 3 per arm (H22) and rank
  second (11-14; adopted 2026-11-18).

**When searching for questions on sealed sets** (RETRO_2026-11-26 decisions 4-6; Bence 2026-11-26: "Drop all four")
- Questions may come from any source: ideas written but never run, design contrasts, transfers of confirmed
  readouts, open questions in the literature gap map, field reviews. Only the source list widens (it replaces the
  QS1 three-source limit). The list is still frozen in a commit before any gate, and each question is checked
  against the `Serves:` line. Every question still passes the near-repeat, power, H22 and novelty gates. No
  question may be prompted by train outcomes seen in other chapters (H16). Reading for question generation keeps
  H25's claims-only limit for a sealed set's source paper, and what is read goes into that set's `prior_exposure`.
  This line leaves the novelty gate unchanged.
- **"Published in kind"** (RETRO_2026-11-26 decision 1; Bence 2026-11-27: "Only if source differs"): an in-kind
  question may go ahead only when no paper reports it on the same data. That includes the data set's own source,
  read at claims level. If any paper reports it on the same data, it is closed as published: note it and move on.
  An in-kind report on other data or another system does not block. The verdict line names the same-data check
  and what was read for it.
- **Data access and screens (Bence 2026-11-27):**
  - *Decision 7 ("Ask Bence to download (Rec.)"):* a blocked download (401, 403, a challenge page) stops the
    step. The standard route is to ask Bence to download it into the named folder. There are no workarounds and
    no outreach.
  - *Decision 8 ("Keep, write it down (Rec.)"):* a new data set needs >= 75 eligible units in total at S0 before
    it is sealed (origin: C17-S1C, 2026-11-20). This is an early screen only; the power gate decides every look.
- A replication look of our own confirmed result on a second partition is allowed when that partition holds
  independent assignment units (H22). Decision 12 (Bence 2026-11-27: "Contrast-level"): for a clone-level
  prediction with library as a covariate, clones split by hash from the same libraries count as
  independent units. A last partition still needs Bence's verbatim OK. Whether a confirmed
  result with a "partly published" novelty verdict may be replicated goes to Bence.
- A set with only its last partition left is put to Bence by name, with a written question and its power; it is
  not set aside silently. With no qualifying question, nothing is asked.

**At chapter opening**
- Run the novelty search per planned finding (each step's expected result), not per chapter topic. While a
  data set's partitions are sealed, exclude its source paper's results pages from searches, and record any
  snippet exposure in the novelty file and in every later use of that partition (11-17c; C16 biology was
  largely published on the same data, found only at close).
- Prefer questions the data set's source paper cannot answer by design: held-out prediction across independent
  units, a fitted model against alternatives, transfer across data sets. Describing the same data is the
  authors' ground (11-18 full retro: C10, C12, C14 and C16 were all partly pre-empted by their source paper).

**At chapter close**
- Add the chapter's results to DISCOVERIES.md with their novelty verdict, in the close commit (11-18 full retro:
  the register lagged C7, C8, C12 and C14).

**At every retro**
- Lessons pending Bence for more than 3 days go to him as one decision list, not left in retro text (11-18 full
  retro: seven items had waited 2-5 days).

**Before calling a candidate best**
- Rank the candidates against stated criteria first (11-08).

**When withdrawing a test**
- Remove its sealed-reader functions in the same commit as its `HELDOUT_READERS` entry, then run
  `check_sealed.py` (C9-S1: the entry went, the functions stayed, and the oracle refused every look for
  two days without anyone noticing; found 2026-11-13).

## Result reports: self-challenge block (from 2026-11-13)

In 9 of 16 retros the key failure was found by Bence's question, not by the analysis. Every result report,
in chat and in the outcome entry of EXPERIMENT_LOG.md (`Challenge:` line), answers these before the
conclusion, one line each:
1. Is anything suspicious (too clean, too large, too convenient)?
2. What else could explain it?
3. How many units carry it?
4. Could data already used have answered it?
5. Is it already in the literature?

"Nothing" is an allowed answer only with the check that was done.

## Guard tests (from 2026-11-13)

`tests/test_guards.py` proves that the rules enforced in code still fire. Each test builds a throwaway git
repo with the real oracle, sealed-file check, power rule and scope-guard hook, and synthetic stubs for the
data side; no real data is read. It covers the oracle refusals (H2-H4, H6, H11-H15, H21, `Practice:`), the
commit hook (H16, H20, FOCUS.json quote), the Claude Code hooks, the power arithmetic, and that every rule
H1-H22 is present in this file and in `RULES_DIGEST.md`. CI runs it on every push. A change to a guard
that makes a test fail is a rule change and needs Bence's OK.

## Model routing (Bence, 2026-11-15: "anytime we are blocked the work is switched to sonnet, but most of the control goes through opus")
- Opus is the orchestrator: plans, rules, pre-registrations, review, FOCUS.json, commits and pushes.
- **Smart delegation (amended 2026-11-20, RETRO_2026-11-20 #6; Bence: "we want smart delegation for tasks that needs lesser intelligent").** A step goes to the cheapest model that can do it without judgment:
  - **Opus keeps** anything that chooses or interprets: experiment design, pre-registrations and amendments, rules, novelty and H20 verdicts, estimator and statistics code, sealing decisions, oracle looks (Opus only), result reading and self-challenge, FOCUS.json, commits and pushes.
  - **Sonnet (`cellware-data`, Sonnet 5.5)** runs fully specified data steps: structure counts, downloads with SHA256SUMS, running pre-registered stages locally or dispatching their sweeps, collecting Actions outputs, loaders and parsers written to a stated spec with a selftest, and any step the classifier stopped on Opus or Fable.
  - **Haiku (`cellware-lookup`, Haiku 5.5)** does lookups with no data analysis: accession and data-availability checks (watch list), run and CI status, log and file greps (the duplicate check before proposing a step), DOI metadata and abstracts fetched for Opus to read, and scripted filter scans of saved files.
  - A step is delegable when its inputs, procedure and pass rule are written down and its output is checkable (numbers, paths, pass/fail). If it needs a choice the brief does not settle, the agent stops and asks; it does not decide.
  - Do not delegate a step of a few tool calls whose brief would be longer than the work, since a subagent starts cold. Batch small lookups into one brief instead.
  - Opus reviews every delegated result (numbers against files, diff before commit) before it enters EXPERIMENT_LOG. The agents never edit FOCUS.json, commit or push.
  - At a step's first data or lookup action, the report says which lane ran it. If an agent type is not offered in the session (agent types load only in new sessions), use general-purpose with `model` sonnet or haiku and the agent file as the brief.
- If the platform safety classifier stops an Opus or Fable turn, the `flag_router.py` UserPromptSubmit hook (`~/.claude/hooks/`) tells the next turn to hand that step, unchanged, to `cellware-data`. No retry on the stopped model and no rewording. If Sonnet is stopped too, the step is blocked: stop and tell Bence.
- Each stop is logged with its request id in `~/.claude/hooks/flag_log.tsv`, for reports to Anthropic.
- Do not read source-paper wet-lab methods (vector construction, dosing) into a session beyond what the analysis needs (data layout, barcode and clone calling). H20 reading stays at the level of the analysis.
- **Model provenance (Bence, 2026-11-15: "flag me anytime what was done by sonnet and opus, and memorize it so for later retro we can see risky partition").** Every report says which model did each step: Opus (orchestrator), or Sonnet (data lane, main session or subagent). `~/.claude/hooks/model_ledger.py` runs as an async Stop hook and appends every Cellware action to `experiments/MODEL_LEDGER.tsv`: file writes, commits, script runs, guard calls and oracle looks, each with its model, main session or subagent, the partition datasets it names, and a risk flag. RISK-ORACLE means a non-Opus model ran an oracle look, or wrote or ran something naming a sealed partition. CHECK means a non-Opus model ran a script or touched a partition dataset. Commit trailers before 2026-11-15 always said Opus; the ledger is the true record. Every retro reviews the non-Opus CHECK and RISK rows since the last retro, and any non-Opus oracle look is an incident.
