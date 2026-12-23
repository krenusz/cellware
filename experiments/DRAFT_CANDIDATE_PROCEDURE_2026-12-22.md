# How we find and choose candidates (draft 2026-12-22, not adopted)

Built from why 88 past candidates stopped. Tool: `candidate_screen.py`. Record: `candidate_deaths.tsv`.

## What stopped them

One main reason each, coded by Opus with the outcome known. Astra cross-checked over 35 rows and I corrected seven. "Late" means found only after a train or simulation run. CAND-B has no recorded reason and is not counted.

| Gate | Question | Stopped | Late |
|---|---|---|---|
| NOVEL | Already published, or the source paper's own claim? | 22 | 2 |
| READOUT | Is the outcome measured well for each unit, separately from the predictor? | 20 | 5 |
| UNITS | Enough independent units, and per arm? | 14 | 3 |
| POWER | Could we see half the likely gain? | 11 | 9 |
| FILES | Public per-unit table with a sample map? | 9 | 0 |
| OWN | Repeat of our own work, or outside our question? | 8 | 0 |
| RIVAL | Can the dull explanation be told apart? | 4 | 1 |
| Total | | 88 | 20 |

Left out: search rounds and gate batches (C17-GATES, QS1 to QS4, QS6, QS-E5, DS-WIDE-G, DS-WIDE-G2, FT2, FT3), whose individual leads are therefore undercounted; the method change CP-1; and the negative results C4 and C17-STAGE, which are answers, not failures.

- 68 of 88 were stopped without any train or simulation run. The search brings in too many that were never usable.
- Of the 20 late ones, 9 were effect too small for the data. That is the expensive failure.
- LEAD-1216 is not in the count (open), but it shows the same pattern: the cheap questions that could end it came after the pipeline.

## Step 1. Search from what worked

Our confirmed results mostly share one shape: a state measured in a cell or its relatives, a fate measured separately later or in other relatives, a persistent link, many units, public per-unit files. So:

1. Write the question first: one sentence, unit, predictor, outcome, dull explanation. No dataset hunting without it.
2. Search data deposits for that shape, not papers for interesting topics.
3. Keep up to 2 of every 10 places for questions of a different shape, so we do not only repeat ourselves.
4. Log every hit, including rejected ones, with the query and date.
5. Sort on the full description, never a cut one, and mix known good sets in unmarked. Descriptions alone are not enough: the first round missed GSE284197, our own lead, because its public entry never mentions clone tracking and only the paper does. So also search paper full text for the link method (clone barcode, lineage library) and follow each paper to its data.

## Step 2. Gates, cheapest first

Order: OWN, FILES, READOUT, NOVEL, UNITS, RIVAL, POWER, ENDER. No download before POWER, except a small structure file Bence has approved.

- Each answer needs its source (page, file list, quoted method). No source means unknown, for a fail as well as a pass.
- A clear fail at any gate stops the card. Unknown never counts as a pass; the script prints the cheapest check that would settle it.
- **ENDER:** before any pipeline, list the facts that could still end the candidate and test them, cheapest first.
- **One simple train-only estimate before a pipeline** when no effect is known from the same readout. It must measure the gain over the dull explanation, not the raw effect. It sets the power gate.

**A weak model is not a stop.** Poor accuracy from one model stops nothing. Before accuracy can end a candidate we need: a second, stronger model; the label noise ceiling; and the accuracy the question actually needs.

## Step 3. Choose

There are three separate decisions, and passing one never counts for the next.

1. **May we fetch it?** The size rule (decision 18) and then the QS7-P1 simulation from public counts, both before any download. The size rule is a generic floor: enough clones for a simple correlation may be far too few for a three-way effect.
2. **May we select it?** The exact test, refitted, must be able to detect an effect no larger than half the used-data effect at 80% power (H26). This needs an effect from data we may use, so it comes after a fetch.
3. **May we look?** Simulated power on oracle counts, and Bence's approval.

The script prints decision 1 on its own line as `fetch` (OK, NO or UNKNOWN). SHORTLIST covers decision 2's inputs and means worth simulating, not approval.

Rank those that pass by value, then fewest unknowns, then power. Value, written before the gates are run:

- 3: answers the open chapter question, and either result would change what we do next
- 2: second system for a confirmed result, or only a positive result would be informative
- 1: useful method or side fact

At most 3 candidates in checking and 1 in a pipeline at a time.

## Step 4. Parked, not dead

Each stop records what would reopen it: files released, more units, a new readout. NOVEL and OWN stops stay closed. FILES and UNITS stops are rechecked at each retro.

## Step 5. Is the search getting better?

At each retro: `candidate_screen.py --tally`, with the round name for new rows only. Three numbers: share stopped late (now 20 of 88, 23%), candidates reaching a look (counted by hand from the test ledger), and recall: plant 5 data sets we already know are good and count how many the search finds. A search that misses 2 or more is repaired before its results are used. If one gate causes most stops in a round, change the search wording before searching again.

## Size rule: no change

I tested replacing the fixed size rule (about 1,275 eligible clones in the whole set, not in A+B, for new data; the script does this sum, never do it by hand) with "power at half the train effect". Rejected: QS4-D3 had a train correlation of 0.637 and would have passed, but its simulated power was 0.505, because the dull explanation alone already gave 0.41.

The fixed rule does have a cost. Two confirmed results would have had power 0.32 and 0.23 under it, so it can turn away strong effects. It stays for new downloads. For data already in hand, the script uses half the gain over the dull explanation.

## Limits

- The gates were made from these same failures, so the counts are not evidence that they will work on new ones. First search round (2026-12-22): search found 5 of 5 known sets, sorting kept 4 of 5; 1,089 entries read, 99 kept, 7 checked in their papers, 3 stopped before any download (2 on size, 1 on readout). The pass mark set beforehand covered the search only, not the sorting. Five planted sets are too few to give a general recall rate, and the next round needs new ones.
- Not shown: that the gates keep our confirmed results. Only two had comparable numbers. At half their raw train effect, one has power 0.92 and the other 0.795, just under the 0.8 bar. Their gain over a dull explanation was not computed.
- For new data the script calls `preacquisition_check.py`, so its split and size checks still apply.
