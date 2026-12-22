# LEAD-1216 (macaque), draft Amendment 12, rev 2: animal-specific pair terms (draft 2026-12-22, not in force)

**Why.** Amendment 4 estimates donor and library variance separately and needs at least one library that holds two donors, else stop. The train count table (555 clones with 3+ cells) shows 5 filled donor x library cells: every library holds one donor, and only the E60 donor (22 clones) has two libraries. The stop applies as written.

**Rev 1, replaced.** Rev 1 used one shared variance, estimated from 4 animals. Two problems: 3 independent contrasts between animals of very unequal size (22, 132, 196, 205 clones) give an imprecise variance, and the claim is limited to these 4 animals anyway, with A+B from the same 4. A variance across animals is then not needed. Supervisor round 100 chose this route too.

**Exposure.** Seen so far: train clone sizes, donors, libraries, target codes. No label, outcome or sealed count was used for this change.

**Change.**
1. **Models:** M2 and M3 both get animal-specific offsets on the pair terms J: symmetric, sum-to-zero over labels and over the 4 animals. W stays common and is still the only difference between M3 and M2. At 6 labels this adds 45 free offsets (15 x 3).
2. **Penalty:** the offsets have their own ridge penalty, fixed before labels are read (test plan, section 2). Lambda for M2 and for M3 is retuned with the offsets in both.
3. **No variance step:** the donor/library variance estimate, its recovery test and the crossing requirement of Amendment 4 are removed. They are replaced by calibration under the listed scenarios.
4. **No column is dropped.** All registered columns stay, with the original penalty and unpenalised intercept. The penalty makes the fit unique although the train design has rank 11 of 14 columns.
5. **S1b and S1d change:** S1b simulates from the new M2 under every scenario; S1d simulates from the new M3 with W scaled as registered. `g_test()`, the train rules and the look plan stay.
6. **Claim limit:** across clones within these 4 animals. No claim about animals in general or about library effects.

**Kept:** a level or stratum in A+B with no train clone is a stop. A+B structural counts come through the oracle only, with separate approval.

**Clone ids (checked 2026-12-22, public text and code; `results_lead1216/clone_id_origin_2026-12-22.md`).**
- A clone is barcode sequence + animal. Barcodes are called per library, but the library is not part of the id, so an E60 clone could have spanned its two libraries. None of the 22 does.
- If both libraries had sampled one mixed set of cells, that would be very unlikely (about 3 in 100 million at most, assuming cells are drawn independently). So the two E60 libraries probably hold separate cultures, or something in the calling hides shared barcodes. The public text does not say which.
- **Effect here:** animal and culture cannot be separated for any animal, so "animal-specific" means animal plus its culture and library. The test plan includes a scenario with separate offsets for the two E60 libraries.
- **Open:** a control on train human clones across the same two libraries (structure counts only) would show whether the pipeline can link a barcode across them. Not run.
