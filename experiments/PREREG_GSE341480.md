# GSE341480 · conditional three-type composition at P4 (2026-12-25)

Status: in force for sealing and synthetic simulation only. Owner approval 1, 2026-12-25, “Approve”, covers registration, seal, script allowance and implementation, commit and push to modernize and synthetic simulation on Actions. No real type read, including train, no oracle look and no chapter opening.

Serves: GSE341480 (script gse341480_test.py). Do observed clones contain three types together more or less often than all their pairs predict? Stop if this cannot be tested reliably.
Pre-flight: the structural count identified 416,390 cells, 288,826 whole (mouse, clone_index) units, 27 brains and no cross-brain clone IDs. One age per brain. No between-condition comparison. Only structure, column names, prior source claims and indexed method descriptions exposed. No type value or level count. Public record and access gaps in lit/novelty/GSE341480.md. The owner ordered download before simulation. The size floor passes, actual power and H21 support remain unknown. Use invented calls first. The H20 review found no conditional triple test in the five highest-ranked relevant unread papers (lit/novelty/GSE341480.md). No quality flag.
Practice: program.md H11–H26. Check tiny enumerable cases, blind selection, seals, runtime, calibration, power and sensitivity. No fitted train model, prediction claim, treatment contrast or sealed test at this stage.
Compute: seal locally once. Synthetic benchmark then independent simulation ranges via run_sweep.sh on GitHub Actions. Summarize complete ranges only.
Novelty verdict: experiments/lit/novelty/GSE341480.md "Verdict: partly published"

## Released units and readout frozen 2026-12-25

The orchestrator checked [GSE341480 sample titles and processing text](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE341480) on 2026-12-25. The 186 libraries comprise 93 transcriptome and 93 barcode libraries. Their prefixes match the 27 metadata mouse keys one for one (ST5–ST18, ST20, ST21, ST23–ST31, ST38, ST39). Two of the 29 brains reported in the [paper](https://doi.org/10.1038/s41586-026-11064-8) are absent from the deposit. Scope is the 27 released brains.

Within a brain, cells belong to one clone when their detected barcode sets are identical (Jaccard similarity 1). Barcode–cell pairs need ≥3 distinct UMIs. Regions were dissected separately before library preparation (rostral and caudal cortex, striatum, thalamus, hippocampus and olfactory bulb, with coarser pieces in early brains). Expression-based shared nearest neighbour clustering, iterative subclustering within glutamatergic neurons, GABAergic neurons and glia, manual marker checks and DoubletFinder removal of doublets use no documented clone input. Calls are independent of clone labels as documented.

Only column names have been seen. Freeze `celltype_broad` as the coarsest major-type level, winning the name tie with `region_celltype_broad`. This mapping is inferred from the name. No data dictionary was found. Leave the latter and `celltype_cluster`, `celltype_sub`, `region_celltype_cluster`, `region_celltype_sub` unread. Stop if a later authorised train read yields fewer than three types.

## Binding design

Incorporate DRAFT_GSE341480_TEST_2026-12-25.md sections 1–2 as approved. Section 3 is prospective only. The source paper reports pair sharing. The target here is residual joint membership in recovered clones within these brains. The inference assumes independent clones given age, brain, region and size. Residual dependence threatens the p-value.

Verify the pre-existing SHA256 before parsing. Decode only row names, mouse, clone_index, injection_date and region. Seal by partitions.balanced_split, salt GSE341480:20261225, strata age × brain × single region or mixed, recovered size, 40/20/20/20. Store a fixed digest map and anonymous joint counts only. Simulations replay train and A counts for single-region clones. Synthetic labels are generated in exchangeable order then sorted by salted synthetic clone ID. Never use real labels or actual member identities.

Select three distinct labels on each simulated train set by maximum sum of structural count times the three marginal shares within each stratum, lexical ties. Drop whole clones outside that triple. Within exact size and stratum split evenly up to the cap. Condition on six unordered pair counts per block. Table weights are products of ordering multiplicities raised to composition counts divided by their factorials. Enumerate size three and use coefficient dynamic programming for sizes four through six. T counts clones containing all three. G averages brain sums of centered T divided by pre-filter structural counts, including fixed blocks. Use 9,999 independent conditional draws, two-sided inclusive absolute tails with one added to numerator and denominator, reject below 0.05. Zero conditional variance stops that set without rejection. Report influence with fixed selection, flag sign reversals or ≥50% magnitude loss on deleting a brain.

## Locked implementation choices

Use independent seed streams keyed by 20261225, arm and zero-based replicate. For each design time the same 100 fresh paired sets per profile at both caps including generation and scoring. Choose 120 if both 95th percentiles ≤5 s, otherwise 60 under the same test. If neither cap meets this benchmark, discard that design. No extension without a measurable size-three comparator.

Baseline weights are multinomial shares (equal or 60/30/10) times two per like pair, except independent controls. Alternate age profiles, vary pair preferences by region and brain and test four equal types. Require ≤6% rejections in every observed null. Multiply all-three compositions by 1.5, 2, 3 and reciprocals in both profiles. Require ≥80% power for both twofold directions in both profiles using power.sim_power on upper-tail normal scores. Include sizes 4–6 jointly only if qualifying and strictly improving minimum twofold power. Otherwise size three must qualify or stop.

Sensitivity only. Scale the parent like factor to 2^(2/(n−1)) at parent size n. Sample without replacement conditional on recovered count with uniform or doubled first-type odds at 5/10/20% capture. Separately at 1/5% of clones replace one call by an unrelated member, merge two calls retaining a randomly chosen constituent, or substitute a different call. Model shared hidden batches with common shifts within brain. Report rejection, G, intervals, informative counts and runtime. Do not call an effect more than a possible recovery artefact unless its absolute G exceeds every absolute sensitivity mean. No sensitivity veto.

Any feasibility pass permits only requesting approval 2 for train and later registration, including H21, cross-validation, half-effect MDE and oracle structural power. Approval 3 would be needed for one A look. B and C stay sealed.

## Changes from the approved draft, made before sealing and before any simulation

decided by the orchestrator, reported to the owner 2026-12-25

With 2,000 sets per arm and true size 0.0499, the chance of exceeding the 6% limit is about 0.019 per arm and 0.125 across seven independent null arms. To reduce the risk of stopping a valid design through simulation noise, use 10,000 sets for each of the seven observed nulls and 2,000 for every planted and sensitivity arm. Keep the 6% calibration and 80% power limits unchanged.

The benchmark allows a slow tail of about 5% above five seconds. Voiding sizes 3–6 for one 10-second overrun in tens of thousands of sets would make the decision sensitive to shared runner load. Allow 60 seconds per extended score after common generation, checking during dynamic programming and after scoring. Never replace an overrun. Count it as a rejection in a null arm and as a non-rejection in a planted arm. In sensitivity arms report the overrun count and use only completed sets for the rate. Report counts per arm and design. Exclude overruns from G and other measured summaries. If none finish, report unavailable measures as null.

## Execution order and bounds

1. Seal once under the exact released raw directory with an independently recorded SHA256. Scan gzip XDR twice, first for names and then for the permitted fields, skipping other payloads by length. Use exact rational marginal scores and lexical ties. The seal requires source SHA256 `4590b81794b9f2f178bef89c153560b547349d0ce13ea974a95fc8153be1996d`. Verify that digest, the map bytes, the salt and structural counts on reuse. Keep earlier settings and file hashes for provenance. Bind current simulation inputs to the map hash and salt independently of edits to partitions.py and sealed.py.
2. After committing and pushing the registered inputs, map and receipt, run `./run_sweep.sh sweeps/gse341480_bench.txt`. Use the higher order statistic for the 95th percentile. The benchmark output path enables skipping. Require a valid size-three cap.
3. Commit and push the returned `experiments/results_gse341480/bench.json`. Its hash and selected caps bind the simulations. Run `./run_sweep.sh sweeps/gse341480_sim.txt --lines 1-20`, then `./run_sweep.sh sweeps/gse341480_sim.txt --lines 21-40`. The first 20 lines each cover 100 sets per arm for all 32 arms (640 pieces). The next 20 lines each cover 400 additional sets per null arm (140 pieces). The 40 lines have no skip markers. Do not rerun completed lines.
4. After collecting all 780 pieces (120,000 sets) run `uv run --extra fit python -X utf8 experiments/gse341480_test.py summarize`. Reject missing, duplicate or mismatched pieces before applying the locked rules.

## Amendment 1 (2026-12-25)

This amendment is post hoc. It was written after the first synthetic result and before any real type was read. It takes effect once committed under the owner's standing instruction of 2026-12-25 to choose next steps.

The first decision in `results_gse341480/summary.json` remains **stop**. Only size three at cap 120 survived the benchmark. All seven null rates passed (0.047–0.053). Twofold power was 1.000 up and 0.988 down for equal shares and 0.894 up and 0.615 down for skewed shares. The last missed the 0.80 floor. Equal weighting in G gives noisy rates from brains with few informative clones as much weight as those from brains with many.

We chose S from a local exploratory pilot with invented calls, separate seeds, 500 sets per comparison and 3,999 draws. On the same sets the rejection rates were

| Skewed shares | Pooled S | Equal-brain G |
| --- | ---: | ---: |
| Twofold down | 0.862 | 0.566 |
| Twofold up | 0.998 | 0.908 |
| Null | 0.050 | 0.054 |

The same pilot also tried clones of size four to six, alone and added to size three (100 sets for skewed twofold down, 16 for equal twofold down). Adding them gave 0.89 against 0.84 for size three alone on those 100 sets. They are not used because the benchmark excluded them for speed. While writing the code, 20 sets of the new skewed twofold-down stream were run to time it. Only the time was printed and no rejection was seen.

The sole primary statistic is now `S = Σ_blocks [T − E₀(T | six pair totals)]` over informative size-three blocks. This is the conditional score at the null for the log of one common three-way multiplier. Fixed blocks contribute zero. Larger brains with more recovered clones receive more weight. The question concerns the effect **over recovered clones**, not in the average brain. Independence conditional on the registered strata remains an assumption.

Use the same exact enumeration and 9,999 independent conditional draws. Reject only when the two-sided inclusive `p_S = (1 + count(|S*| ≥ |S|)) / 10000 < 0.05`. Zero conditional variance stops the set without rejection. Report S, its p, S divided by all structurally eligible size-three clones before call filtering, and G with its p from the same draws. G is descriptive only. With the triple fixed, omit each brain from both S and the eligible count. Flag a sign reversal or a loss of at least 50% in absolute S per clone. Any later real result must report both statistics and the influence check.

For sensitivity use the largest absolute arm mean of S per clone across all sensitivity arms. A later absolute S per clone no larger than this may be described at most as a possible recovery artefact. Sensitivity remains descriptive.

Keep the seal, both salts, strata, blind triple selection and block splitting unchanged. Use size three alone at cap 120. No new benchmark is needed because enumeration is unchanged and this cap took at most 0.11 s per set. Key every generation and draw stream by fresh seed 20261226, arm and replicate. Reuse no sets from the first simulation or pilot.

Keep all 32 arms, 10,000 sets per null and 2,000 per other arm. Apply the same `power.sim_power` rule to p_S. Every null rate must be ≤6% and both twofold directions in both profiles must reach ≥80%. No limit changes and no choice of statistic after this run. Failure closes S too. A pass permits only requesting approval 2 as above. No train read or oracle look is authorised. Approval 3 remains necessary for one A look. B and C stay sealed.

Run `sweeps/gse341480_simpool.txt` lines 1–20 then 21–40 with the same ranges and no reruns of completed lines. Collect all 780 pieces under `results_gse341480_pool/` and run `uv run --extra fit python -X utf8 experiments/gse341480_test.py sumpool`. Reject missing, duplicate or mismatched pieces. Bind the run to current input hashes, map, structure, settings, cap and first summary SHA256 `53e418a41df0d335ece23c537b42041e76c8b81417f9f0825f03b8a7f80ed906`.

## Amendment 2 (2026-12-25) — training-group stage

Owner's standing instruction of 2026-12-25 to choose next steps, under the scope reported to the owner the same day: it covers reading TRAIN types after a pass of the registered simulation. It does not cover any look at A, B or C, new downloads or deletion. Approval 3 remains the owner's, asked separately.

Amendment 1 passed (runs 51793166526 and 51794121278). Nulls were 0.0395–0.0455, minimum twofold power 0.874, skewed 1.5-fold power 0.714 up and 0.488 down. Freeze this plan before reading train.

Verify registration, archived pooled summary, raw bytes, map and structural seal by SHA256. Apply `partitions.train_only` to structural keys before projecting `celltype_broad`. Skip every other row's string bytes or integer code, and decode only factor levels referenced by train. Refuse unsupported shared tables. Save aggregates only. Report missing cells and affected clones, type counts and shares among complete train clones, and the eligible subset separately. Drop the entire clone for any missing call. Keep all structurally eligible single-region size-three clones in denominators.

Stop below three complete eligible types. Select by the registered marginal rule among complete clones with structural weights. Order retained clones by sealed key digest, cap 120. Report the retained composition histogram, informative blocks, clones and brains. Require ≥400 informative clones and ≥10 informative brains, roughly half the four-type synthetic mean of 852 clones and two thirds of the skewed mean of 14.55 brains. These floors guard against sparse support. This conditional count has no binary group split.

Report Amendment 1 S, S per eligible clone, G, both p-values and fixed-triple deletion influence. Train p-values are exploratory after same-row selection. Fit one common log multiplier β by conditional maximum likelihood on [−4,4]. Leave each eligible brain out, reselect and refit on the remainder. Score that fold's triple on the omitted brain. Sum log probability gains over null across blocks and folds even when triples differ. Empty test support contributes zero. Require strictly positive total, estimable interior fits and adequate full support. Freeze the full-train triple.

Hidden heterogeneity inflated batch rejection to 0.100 and shifted S upward. Compare S with a mixture of three pair-only classes, each doubling one type's like-pair weight. Weight classes by their normalizers. Summed factors for pure, two-type and all-three clones are 10, 4 and 3. Fixing six pair totals makes this exactly a multiplier 3√10/8 per T. If positive S disappears after this recentering, call it compatible with this mixture. Even persistence cannot exclude other mixtures. Retain the 0.0030359 recovery caveat.

Use oracle structural counts for A and separately A+B. Fit stratum pair weights at β by matching train pair means with one pooled pseudo-clone (pool adds one uniform clone). Replay empirical retention, zero without support. Simulate independent normal brain shifts with variance from excess brain score dispersion over conditional information. Observed calls include measurement noise. Reliability beyond these data is unknown.

Use seed 20261227, 2,000 sets per target at 0, ⅛, ¼, ⅜, ½, ¾, 1 and 2 times β. Half log effect shrinks the fitted parameter directly. Repeat the exact S test and Amendment 1 power.sim_power conversion. Report first nonzero grid magnitude reaching 80% as grid MDE80 or unresolved. Require A null ≤6%, directional half-effect mean S shift exceeding two independent standard errors, half-effect power ≥80%, MDE80 ≤ half |β| and H14 power ≥80% at two-sided 0.05.

Power sd: train brain S contributions scaled by brains/eligible clones, sample SD, effect half absolute train S per clone.
Novelty verdict: experiments/lit/novelty/GSE341480.md "Verdict: partly published"

On pass register the selection and pre-flight, require oracle count recheck and ask for one A look quoting verdict, power and cost. A+B is descriptive only. On any miss leave the chapter open, report detectable and unresolved ranges without claiming exclusion from train, and try no replacement primary on train.
