"""Registry of held-out (sealed) data. Hold-out rules H1-H8 are in program.md.

Every data set under data/ must have an entry in DATASETS before its first statistic, saying how
it is sealed (or that it is exploratory only and may support no confirmed claim). Sealed files are
listed in SEALED_FILES with their sha256 and the only modules allowed to name them.
`check_sealed.py` enforces this; test_oracle runs it before every look.
"""

# data dir -> how its hold-out is defined
DATASETS = {
    "ext_gse341480": (
        "Whole clones, partitions.gse341480, salt GSE341480:20261225, age/brain/region, "
        "size balanced, train 40%, A/B/C 20% each. Structure counts seen. Types sealed. "
        "Source and map SHA256 in partition_maps/gse341480_structure.json on sealing."),
    "larry_cytokine": "hash shards via test_oracle.shard_of (epo_scf_pooled; B37 shard 1 of 2) - spent",
    "larry": "hash shard e55:<clone> 0 of 3 (larry_fm_heldout) - spent",
    "larry_invivo": "exploratory only (no confirmation claims without a new sealed shard)",
    "sis_seq": "hash shard H2 0 of 3 (skew_heldout, sisseq_rna_heldout) - spent",
    "gastruloid_raj": "atac_peaks/: passages 0-1 train, 2-3 sealed (SEALED_FILES, raj_atac); G1a hash shard g1:<gastruloid> 0 of 3 (spent); G6 sealed files (spent); "
                      "all other files: OPEN data, results 'unconfirmed' (M13)",
    "gastruloid_gse291244": "first partition (RT well / 10x lane) VOID 2026-11-07: wrong unit (gastruloids pooled "
                            "before RT); never read. Founder experiment re-partitioned as gse291244_founders "
                            "(unit = founder clone cluster); sci-RNA-seq3 and two-epoch sets: partition by "
                            "gastruloid / first-epoch clade once the authors' cell-to-gastruloid tables are rebuilt",
    "ext_celltag_multi": "partitioned by clone (partitions.celltag_lsk / celltag_reprog, sealed 2026-11-11): train 40%, A/B/C 20% each; fate columns readable only via train_only / test_oracle; files sha256 in data/ext_celltag_multi/SHA256SUMS",
    "ext_chspctrack": "partitioned by clone (partitions.chspctrack, sealed 2026-11-11): train 40%, A/B/C 20%; cell_type / pseudotime / score columns readable only via train_only / test_oracle; files sha256 in data/ext_chspctrack/SHA256SUMS; pickles NOT downloaded. QS2-R1-P1 (2026-11-26, Bence: \"Yes, count R1\"): cells_with_clone_info.h5ad also fetched on GitHub Actions from the public S3 bucket (run 45864462299, sha256 OK vs sweeps/chspctrack_data.sha256), read there only by test_oracle count --test hspc_c7s7 (unit counts for A and B), never uploaded",
    "ext_methyltree": "downloaded 2026-11-11 (figshare 27288630 zip, sha256 locked); structure check only until partitioned by clone",
    "ext_resistrace": "GSE223003 processed cell_info tables (16 files), locked 2026-11-13 (data/ext_resistrace/SHA256SUMS_processed); "
                      "partitioned by pre-treatment lineage (partitions.resistrace, sealed 2026-11-13): train 40%, A/B/C 20%; "
                      "drugSens / prer_r_group readable only via train_only / test_oracle. Exposure (2026-11-12): column names, "
                      "cells per sample, and (via a column-shift bug) per-sample counts of cells with a sisters ID AND of distinct "
                      "distinct prer_r_group IDs (pre-resistant families; whether singletons were included is unverified), cells carrying prer_r_group (perfect-match pre-resistant cells), family size spread, and post cells carrying prer_r_group (matched post cells); all pooled across partitions (outcome aggregates); "
                      "two example rows printed (one pre-sensitive, one pre-resistant). No per-lineage outcome tabulated. Bence 2026-11-13: \"exposure is acceptable if we keep in mind always we use this\" -> every C10 report and power input must state that per-sample pre-resistant family/cell counts were seen. "
                      "An unlocked copy of the same 16 files remains in an old session temp folder (C: scratchpad dl_resistrace), never read since. "
                      "Lineage labels are not in any GEO table: only in the 10x reads (gene pBA439_UMI_20). GEO RAW tar downloaded 2026-11-13 (Bence: \"go 1 and 2\"): data/ext_resistrace/raw_tar, 32 files + tar sha256 in SHA256SUMS_raw; its 16 cell_info files are byte-identical to the locked processed copies; UMIcounts matrices unopened. Post-cell columns of sealed families: oracle only.",
    "ext_lsc_larry": "Zenodo 10.5281/zenodo.18444428 (CC-BY; Rodriguez-Fraticelli lab LSC expansion + LARRY), downloaded 2026-11-14 "
                     "(Bence: \"Yes, download LSC\"): 15 files (D20/D40 ex vivo, D20 in vivo, D40 in vivo control/treated; "
                     "barcodes/features/matrix), md5 checked vs Zenodo, sha256 in data/ext_lsc_larry/SHA256SUMS. CROP-seq, "
                     "PLSTCvsStemspan and the authors' notebooks NOT downloaded. Format check only (feature types, cell counts, "
                     "number of LARRY features per sample) until partitioned by clone (LARRY barcode); clone sizes and "
                     "cross-sample presence are outcomes: train only after sealing.",
    "ext_petracer": "Zenodo 10.5281/zenodo.19892784 (MIT; Mouse Embryonic Lineage Atlas, PEtracer, Cell 2026), downloaded "
                    "2026-11-15 (Bence: \"Yes, download\"): 4 combined files (E7.5-E10_trees.h5td, _cells.csv, "
                    "_characters.csv, _spatial_scores.csv), md5 checked vs Zenodo, sha256 in data/ext_petracer/SHA256SUMS. "
                    "Per-embryo h5td, scVI, umap NOT downloaded; GEO matrices of the 7 TRAIN embryos only downloaded 2026-11-15 (Bence: \"download the 9gb go ahead\") to data/ext_petracer/train_matrices, sizes checked vs GEO, sha256 in SHA256SUMS there. Partition A matrices (5 embryos, 15 files, 11.5 GB) downloaded 2026-11-15 (Bence: \"1\") to data/ext_petracer/sealed_A_matrices, sizes checked vs GEO, sha256 in SHA256SUMS there, UNREAD: only c14s2_confirm.test_A via test_oracle. B and C matrices never downloaded. Format check only (columns, dtypes, "
                    "cells per embryo, tree counts) until partitioned by embryo (petracer_embryo); cell-type composition, "
                    "spatial scores and tree structure are outcomes: train only after sealing.",
    "ext_crest": "GEO GSE210139 (CRISPR barcoding of ventral midbrain), two single-cell barcode QC tables (rds.gz, 2.7 MB "
                 "each) downloaded 2026-11-19 (Bence: \"go\"), sha256 in data/ext_crest/raw/SHA256SUMS. Partitioned by split "
                 "clone (partitions.crest_split_clone, sealed 2026-11-19): train 40%, A/B/C 20%. Cell type column readable "
                 "only via train_only / test_oracle; snapshot samples (E11, E15) carry no split and are not used.",
    "ext_zf_dev": "GEO GSE105010 RAW.tar (per-fish lineage barcode files, 5.8 MB) and GSE158142 F8-F15 GestMaster lineage "
                  "tables, downloaded 2026-11-20 (Bence: \"gate all 5 actually\"), sha256 in raw/SHA256SUMS. Structure "
                  "gate only (C17-S1G) until partitioned by clade; no expression or cell type file downloaded.",
    "ext_zf_scartrace": "GEO GSE102990 seven *_scarclones.txt.gz per-sample scar clone tables (P1, P2, R1-R5, 0.4 MB), "
                        "downloaded 2026-11-25 (Bence: \"2\"), sha256 in raw/SHA256SUMS. Structure gate only (DS-EMB-G) until "
                        "partitioned; no expression or cell type file downloaded.",
    "ext_zf_linnaeus": "GEO GSE106121 A5-A7 scars_compared tables plus GSM-level Scar_probs, Z2/Z4/Z5 scars_compared and "
                       "F1_1/F1_2 used_scars tables (3.0 MB), downloaded 2026-11-25 (Bence: \"2\"), sha256 in raw/SHA256SUMS. "
                       "Structure gate only (DS-EMB-G) until partitioned; no expression or cell type file downloaded.",
    "ext_zebrahub_tracks": "public.czbiohub.org royerlab zebrahub imaging single-objective ZSNS001/003/004/005 _tracks.csv "
                           "(per-track time points and parent track, 1.8 GB), downloaded 2026-11-25 (coordinator step, "
                           "DS-EMB-G amendment 1), sha256 in raw/SHA256SUMS. Structure gate only (DS-EMB-G) until "
                           "partitioned; no image data downloaded.",
    "ext_mouse_gast_tracks": "BioStudies S-BIAD1682 Movie1-5 MaMuT tracking XML (spots and edges, 0.4 GB), downloaded "
                             "2026-11-25 (coordinator step, DS-EMB-G amendment 1), sha256 in raw/SHA256SUMS. "
                             "Partitioned by track tree (partitions.mouse_gast_tree, sealed 2026-11-25, Bence: \"Yes, "
                             "seal E5\"): train 40%, A/B/C 20%, strata movie; Movie5 (same tracking as Movie3) outside "
                             "the map and never read. Intensity features not read before S1; no image data downloaded.",
    "ext_wide_g_tracks": "Zenodo 15181497 (six Mastodon members fetched by range from two zips) and Zenodo 7296222 "
                         "(one Mastodon project), 60 MB, downloaded only on GitHub Actions (run 45809145521, "
                         "2026-11-26, Bence: \"Gate W2, W3, W1\"), sha256 per file in results_c17/ds_wide_gate_counts.json. "
                         "Structure only (DS-WIDE-G); both leads failed the gate (no lineage links / no divisions), so "
                         "no partition; tags and features never decoded; no image data downloaded. Amendment 4 "
                         "(Bence: \"Yes, count 4E\"): two more Zenodo 15181497 members (one ground-truth Mastodon "
                         "project, its CTC lineage table; 2.0 MB) on Actions only (run 45812685504), sha256 in "
                         "results_c17/ds_wide_gate_4e_counts.json; failed (1 eligible pair); no local copy of any track file.",
    "ext_qs6c2": "QS6-C2: GEO GSE253739_RAW.tar (642.9 MB) and figshare 10.6084/m9.figshare.25024466 "
                 "starcode_outputs.zip (1.71 GB), downloaded 2026-11-29 (Bence: \"Yes, download C2\"), and the same "
                 "item's FeatureReference_filtered.csv (35.9 MB; Bence: \"Yes, download it\"), sha256 in "
                 "data/ext_qs6c2/raw/SHA256SUMS. Partitioned by clone 2026-11-29 (partitions.qs6c2_clone, H24, "
                 "amendment 3); every read beyond the structure below goes through train_only. Only the three "
                 "week-4 single-cell samples and the first-sample and first-round count files are extracted; "
                 "second-round (week-8) members and the combined file stay unextracted and unread before the seal. "
                 "Allowed before the seal: cells, clone features, per-cell clone-feature count distributions, cells-per-clone bins, rows, non-zero barcodes and "
                 "read totals per file, the feature reference's columns, rows, sequence length, distinct IDs and "
                 "sequences, field value counts and alphabet, the offset scan of reference sequences within count-file "
                 "sequences (sequence column only), the row-order check, the member-name pairing check, rows with N, the "
                 "ID-to-sequence join rate, and the gate (e) count (distinct clone IDs with at least 5 assigned "
                 "week-4 cells and non-zero reads in the same arm's unnumbered week-4 genomic file), the same count "
                 "at m = 3 with its zero-read count, the near-duplicate pair count among seal units, and the "
                 "balanced seal map with its partition counts (amendment 3); no per-clone "
                 "value, ratio, correlation or outcome.",
    "ext_qs6c1": "QS6-C1: GEO GSE221495_1_GBC.txt.gz, _4_GBC.txt.gz, _5_GBC.txt.gz (58.4 MB), downloaded "
                 "2026-11-30 (Bence: \"1\" = approve the C1 S0b download), sha256 in data/ext_qs6c1/raw/SHA256SUMS; "
                 "the Zenodo 10912157 start object P0_EXP1B.Rds is read only on GitHub Actions (md5 checked), no "
                 "local copy. NOT partitioned yet: structure only (QS6-C1 S0b go). Allowed before the seal: "
                 "delimiter, header or field names, rows and columns per file, the object's class, slot names, "
                 "cell count and metadata column names with their storage types; no cell value, level, count "
                 "or outcome. Timecourse objects not downloaded. A balanced seal by clone (H24) comes before any "
                 "statistic. S0c (pre-registered 2026-11-30, Bence: \"Yes, S0c\") also allows: per bulk file, "
                 "lines, distinct field-1 values, field-1 length and alphabet, field-2 labels with lines per label; "
                 "in the start object, cells by barcode number, clone count, cells-per-clone bins, clones with >= 5 "
                 "cells, sample.id count and cells per sample.id, barcode length and alphabet, and the join share of "
                 "those clones in the day-0 bulk sample(s) only; no later-day bulk sample joined. Amendment 1 R0 "
                 "(2026-11-30, Bence: \"Run R0\"): the same start-object counts without any bulk join, plus a "
                 "clone-to-size map (barcode, start cell count, majority sample.id) used only for the seal. "
                 "timecourse_EXP1B.Rds not downloaded before the seal is committed. SEALED 2026-11-30 (Bence: "
                 "\"Yes, seal\") by clone: partitions.py qs6c1_clone, map partition_maps/partition_qs6c1_clone.tsv; "
                 "any later object is read only through train_only / the oracle for A/B/C.",
    "dryad_4539d": "Dryad doi:10.5061/dryad.4539d ExperimentalData.zip (CC0), extracted to data/dryad_4539d/raw. "
                   "SEALED 2026-12-14 (Bence: \"Seal, then Astra\") by tracked field: partitions.py d4539_field, "
                   "map partition_maps/partition_d4539_field.tsv, strata = run, size = start cells; any statistic "
                   "is read only through train_only / the oracle for A/B/C.",
    "ext_wide_g2_w6": "Dryad 10.5061/dryad.f1vhhmh26 (CC0) W6: the record's dataset zip (celltracks.xlsx plus README, "
                      "106 MB), downloaded by Bence 2026-11-28 (Bence: \"I'll download W6\"; DS-WIDE-G2 amendment 1), "
                      "sha256 in data/ext_wide_g2_w6/raw/SHA256SUMS. Structure only until partitioned: member list, "
                      "sheet names and column-name rows (at most 10 rows per sheet); state, fate, cluster and "
                      "intensity columns as names only, never values. Amendment 2 (Bence: \"check wehether this "
                      "data can give us anything\"): Time and TrackID values only, as per-sheet aggregates (rows, "
                      "tracks, frame span; division counts for the wild-type sheets only); Position values unread "
                      "until sealing. Result 2026-11-28: failed gate (0 held splits on the 7 control sheets, "
                      "results_c17/ds_wide_g2_w6_counts.json); no partition; Position and ID never read by code.",
    "ext_zf_adult": "GEO GSE246714 lineage replicates 1-2, 10 filtered_scars tables, downloaded 2026-11-20 (Bence: \"gate "
                    "all 5 actually\"), sha256 in raw/SHA256SUMS. Structure gate only (C17-S1G) until partitioned.",
    "ext_itracer": "ArrayExpress E-MTAB-10971/10973/10974 per-cell meta tables (4.6 MB), downloaded 2026-11-20 (Bence: "
                   "\"gate all 5 actually\"), sha256 in raw/SHA256SUMS. Hold cell type columns: names and types only "
                   "until partitioned by clone (C17-S1G).",
    "ext_dtt_mouse": "GitHub shendurelab/dtt-mouse release v1.1.0 (DNA Typewriter mouse, one E13.5 embryo): dated "
                     "lineage-constrained Newick tree and cell metadata table, downloaded 2026-11-20 (Bence: \"1\"), "
                     "sha256 in raw/SHA256SUMS and pinned in c17s1pl_tree.py. Structure only (topology, branch lengths, "
                     "leaf IDs, metadata ID join; column names and dtypes) until partitioned by founder clade "
                     "(C17-S1PL); cell-type columns are outcomes, not read before sealing.",
    "ext_c15": "Zenodo 10.5281/zenodo.5847461 (CC-BY; C15 candidate #12, in vivo growth model with lineage trees), downloaded "
               "only on GitHub Actions runners (never locally), md5 checked vs the record each time. Partitioned by host "
               "(partitions.growth12_host_v2, sealed 2026-11-17; v1 A/B/C void after the 5/5/5 rebalance, Bence: \"yes rebalance\") before any statistic: train 40%, A/B/C 20%. Structure only "
               "(units, hosts, cells per unit, tree leaves, number of state clusters) until a pre-registered train-only "
               "step; state labels, expression and trees of sealed hosts readable only via test_oracle.",
    "ext_triandafillou":"locked 2026-11-10 (data/ext_triandafillou SHA256SUMS); schema only, values unread; no test pre-registered",
    "ext_guan": "not data: two failed PDF downloads (HTML / 17 bytes), left for Bence to delete",
    "ext_plos_gastruloid": "not data: de Jong 2024 model code, read as text only (C6-S6/S7c)",
    "camellia": "exploratory only (no confirmation claims without a new sealed shard)",
    "darlin": "exploratory only (no confirmation claims without a new sealed shard)",
    "epiclone": "exploratory only (no confirmation claims without a new sealed shard)",
    "imaging": "exploratory only (no confirmation claims without a new sealed shard)",
    "fm_weights": "model weights, not data",
    "orthologs": "reference table, not data",
    "ensembl_ref_human": "reference table, not data (Ensembl GRCh38 gene id -> chromosome, start; BioMart 2026-11-13; for C10-S1 CNV proxy)",
    "ensembl_ref": "reference table, not data (Ensembl 112 GRCm39 cDNA headers -> tx2gene.tsv, for C5-S5)",
    # G9 mechanism set (sealed 2026-11-07 before any statistic; structure check only). Compound series
    # partitioned by experiment series (dates from scan IDs): train = Dec 2024 + Feb/Mar 2025 files;
    # A = May 3 2025, B = July 28 2025, C = May 24 2025 (iou metrics only). Locked = not analysed yet.
    "data/gastruloid_raj/raw_ls2/1+3_ctrl_ra_sb_05032025.csv":
        ("470b61595fbee65c56241fdb511a2a5cf508d2fba6075cc8c06cd9ecbeddfb2b", ["g9_confirm.py"], "sealed drug partition A"),
    "data/gastruloid_raj/linescans/Ctrl_clone1_clone3_050325.csv":
        ("a656940ec9e01923d355cbb5589da3826b7b59e4619ff7fde8abd003a536d2b8", ["g9_confirm.py"], "sealed drug partition A"),
    "data/gastruloid_raj/linescans/RA_clone1_clone3_050325.csv":
        ("63c232806320e90982446459087172aef2d6abe2f6eff8d97fd565c0adcabf68", ["g9_confirm.py"], "sealed drug partition A"),
    "data/gastruloid_raj/linescans/SB_clone1_clone3_050325.csv":
        ("0db3dd9caccda6b2087cf0cf5b4a406b360126f97f432f0497c72de841d56f74", ["g9_confirm.py"], "sealed drug partition A"),
    "data/gastruloid_raj/iou/gastruloid_analysis_results_1+3_05032025.csv":
        ("ea05a57d37bc8f5e07078262c19c11bae6e1e16bdab677ee3f9aaf3ac6f75d20", ["g9_confirm.py"], "sealed drug partition A"),
    "data/gastruloid_raj/raw_linescans/07282025/linescan_drug_07282025.csv":
        ("9bcb7b94c8a51c97212114bb45a3d806391a194b28819f62b8874ef8448ba305", ["g9_confirm.py"], "sealed drug partition B"),
    "data/gastruloid_raj/iou/gastruloid_analysis_results_1+3_07282025.csv":
        ("df090b9fb63ab4ef9670440fe4da99e784e66fe7aa6ca3e988b6a809626a3485", ["g9_confirm.py"], "sealed drug partition B"),
    "data/gastruloid_raj/iou/gastruloid_analysis_results_1+3_05242025.csv":
        ("33021182b4e2f1f3e0ec44572b838573c84263f8cd04a37c8665bc7662fb2c4d", ["g9_confirm.py"], "sealed drug partition C"),
    "data/gastruloid_raj/iou/gastruloid_analysis_results_1+6_05242025.csv":
        ("e155320d42fdd32a2e2d0aa23220da8f3d409559e546a4a996b65861c0c13dde", ["g9_confirm.py"], "sealed drug partition C"),
    "data/gastruloid_raj/iou/AP_CloneFraction_Drug - Sheet1.csv":
        ("ff0da43e8815901506a9dcc6f673b45471dec97d07182a229afc36fc4501517e", [], "locked (series unknown; could overlap a sealed series)"),
    # DiffAssay_Oct212024.csv: moved to partitions.raj_diffassay (replicate 1 train, 2 sealed A), 2026-11-07
    "data/gastruloid_raj/raw_linescans/07162025/line_scan_GFPspike.csv":
        ("22e11f6a1519c290659ba854453d81ede6d5a19c92202f13f99b0a8b7ae0126e", [], "locked (design unknown)"),
    "data/gastruloid_raj/raw_linescans/07162025/line_scan_GFP%spike_1.csv":
        ("6f09bfd7c68c30d70644c1e2834c6ba52a6368e038ab9b7ca5d7f755a172f8ba", [], "locked (design unknown)"),
    "data/gastruloid_raj/raw_linescans/08052025/line_scan_sgbc2_50%.csv":
        ("696361308f340a2e7558a77d1ea43addfb207cff31344a8220b64fbdb519d3ea", [], "locked (design unknown)"),
    # C4-S1 Dropbox re-crawl (2026-11-07): revision-era sets, locked before any statistic. Exposure: file names,
    # column headers, condition labels/counts; the authors' README for clone+bulk elongation (its results were
    # read: elongation falls with % pure clone) and the T/Igfbp5 script header (methods). No values read.
    "data/gastruloid_raj/morph_08312026/bulk_5s2_6a.json":
        ("1cb311fcbf764e400f7668d6ef186656a77ddaad8669abc59a2b95ea6cbf8a5a", ["c4s2a_morph_confirm.py"], "train (C4-S2a, open from 2026-11-07)"),
    "data/gastruloid_raj/morph_08312026/bulk+5s2_bulk+6a_5s2+6a.json":
        ("3a64a6c9a02885f0ea3e5637f79bd5b6fff93766e35bc4c45c5ce661de308fd6", ["c4s2a_morph_confirm.py"], "partitioned raj_morph_0831: A+B spent (C4-S4, 2026-11-07); C sealed reserve, last partition (H13: Bence's OK)"),
    "data/gastruloid_raj/T_Igfbp5_09022026/gastruloid_T_Igfbp5.csv":
        ("2359f56ecf021477efc5b32e166c1b6a49aafb5f693fce45c59eb96656267899", ["c4s2b_ap_separation.py"], "spent exploratory (C4-S2b, 2026-11-07): T/Igfbp5 line scans, 20 gastruloids"),
    "data/gastruloid_raj/rev_T_Igfbp5_sep/separation_metrics.csv":
        ("dd375aa3091e1dfaf28364d3532daf2c245568e98f8be55322669d068dae32f6", ["c4s2b_ap_separation.py"], "spent with the T/Igfbp5 data (C4-S2b-R implementation check)"),
    "data/gastruloid_raj/rev_T_Igfbp5_sep/shape_features.csv":
        ("f9ad79435751e6351aa7a6681f28ac5d78a9e742889f904dca85f294ce7f65b0", [], "locked (authors' summary)"),
    "data/gastruloid_raj/rev_T_Igfbp5_sep/structure_vs_level.csv":
        ("e0cc1bf865a5f408de4db4ea6929b0a199fb1758a9a60b42b62861bec4c34eaf", [], "locked (authors' summary)"),
    "data/gastruloid_raj/rev_T_Igfbp5_sep/correlation_ci.csv":
        ("7b42950ea00663b5b9686ef6f3c4c9dd29b13119265ce329caac430a6721d1bf", [], "locked (authors' summary)"),
    "data/gastruloid_raj/rev_T_Igfbp5_sep/profile_correlation.csv":
        ("660479963b8a03dcbd3ed97ce24fa0077a7654d51f00eb1d40d9d66bba01ac9b", [], "locked (authors' summary)"),
    "data/gastruloid_raj/rev_chimera_elong/data/geo_metrics.csv":
        ("c369d926e8797e6aa1249d8bc067082503ef19981eb779ed51b577e59e9172db", [], "locked (clone+bulk 20/50/80% geodesic elongation, 218 gastruloids; authors' result read)"),
    "data/gastruloid_raj/clone_bulk_chimera_08232026/5+bulk.csv":
        ("5f8e69d5429eef4522bb56319612cb20988cb8f4807d96ec482beb3fec6dce43", [], "locked (source of geo_metrics)"),
    "data/gastruloid_raj/clone_bulk_chimera_08232026/5+bulk.json":
        ("e6509a94fb04d146727d83bce2aebdda7422b488d052bf218426ebc9d2c240a2", [], "locked (source of geo_metrics)"),
    "data/gastruloid_raj/clone_bulk_chimera_08232026/6a+bulk.csv":
        ("d8f35cb4dddf23a8d21b05aafd4bcc7a79c52d5f9003643a6f91e976660146aa", [], "locked (source of geo_metrics)"),
    "data/gastruloid_raj/clone_bulk_chimera_08232026/6a+bulk.json":
        ("04ec09408ac39913f4d015542a47021282314a77da3b8a67141ff3c2e5620643", [], "locked (source of geo_metrics)"),
    "data/gastruloid_raj/clone_bulk_chimera_08232026/1s2+bulk.csv":
        ("8955b9f5491517b38fedfce571c706e8666629491d5408c03019b9d286cc6f6b", [], "locked (source of geo_metrics)"),
    "data/gastruloid_raj/clone_bulk_chimera_08232026/1s2+bulk.json":
        ("9a1e13f904cc1012f27ff43a818c2283a046b112136d6e7f9c0538e7e7c67164", [], "locked (source of geo_metrics)"),
}
DATASETS["dryad_s2t5t"] = (
    "Dryad 10.5061/dryad.s2t5t tracking tables, local copy with sha256 in data/dryad_s2t5t/SHA256SUMS. SEALED "
    "2026-12-04 (Bence, relayed by the Cellware session: \"Yes, check and seal\") by tracked family: partitions.py "
    "dryad_family, map partition_maps/partition_dryad_family.tsv, PREREG_DRYAD.md; train 40%, A/B/C 20%. The four "
    "loose tables are read only through train_only / the oracle; archived tables are unused. Pre-seal exposure "
    "(counts on all data, including an H = 2000 outcome split) is listed in the prereg.")

# sealed files: path relative to repo root -> (sha256 or None, allowed reader modules, status)
SEALED_FILES = {
    "data/gastruloid_raj/raw_ls2/clone1+bulk_3+bulk_5+bulk_pass4_12042024.xlsx":
        (None, ["g6_confirm.py"], "spent G6a 2026-11-06"),
    "data/gastruloid_raj/raw_ls2/clone1+bulk_3+bulk_5+bulk_6+bulk_pass4_01272025.xlsx":
        (None, ["g6_confirm.py"], "spent G6a 2026-11-06"),
    "data/gastruloid_raj/raw_ls2/clone1+3_pass1_01172024.xlsx":
        (None, ["g6_confirm.py"], "spent G6b 2026-11-06"),
    "data/gastruloid_raj/raw_ls2/clone1+3_clone1+6_pass4_01272024.xlsx":
        (None, ["g6_confirm.py"], "spent G6b 2026-11-06 (tag 1+3); tag 1+6 unread"),
    # G7 (sealed 2026-11-06 before any statistic; never read before: names listed only; structure check H9)
    "data/gastruloid_raj/raw_ls2/3+7_6+7_linescan_5032025.csv":
        ("c8d6b96bb0fa1379ff149ec40ba6f3fb3e97e90750658ab6e747a5d153d48ab2", ["g7_confirm.py"], "sealed G7a"),
    "data/gastruloid_raj/raw_ls2/clone1%_pass2_07092024.xlsx":
        ("a4e5ef2cda603f374808b3c8c0a6b4d2395a61cda07cb1c8c29248c603055758", ["g7_confirm.py"], "sealed G7b"),
    "data/gastruloid_raj/raw_ls2/clone1%_pass3_07112024.xlsx":
        ("9348f950373e5b971a15d9a5510dc58cf9973e8fdd89f4df15ee3f6d110c6f04", ["g7_confirm.py"], "sealed G7b"),
    "data/gastruloid_raj/raw_ls2/clone3%_pass2_07092024.xlsx":
        ("85c078982b3891b08bc739f1b7de10e3007dc5a766a5dd721b7c5d977a14054d", ["g7_confirm.py"], "sealed G7b"),
    "data/gastruloid_raj/raw_ls2/clone3%_pass3_07112024.xlsx":
        ("a9f6a9f5b0a6d8b4f255aa3ede837b51e0d7b61b37c7860e3a7319040e3fd979", ["g7_confirm.py"], "sealed G7b"),
    "data/gastruloid_raj/raw_ls2/clone3%_pass4_7132024.xlsx":
        ("58b439d2d61b8561b6710dbd57c38e6cdf1cf6a4f1f94a026d2966f41db14baa", ["g7_confirm.py"], "sealed G7b"),
    "data/gastruloid_raj/raw_ls2/clone3_pass3_07112024.xlsx":
        ("011939d615af3d5ddab28427655b2e455847946f387489822cae38573d1865b2", [], "sealed reserve (untested); LAST Raj sealed data: Bence OK needed (H13)"),
    # C5-S4 ATAC (raj_atac, by passage; locked 2026-11-07 on arrival, before any value was read)
    "data/gastruloid_raj/atac_peaks/Sorted_V33_rg_nodup_Small_Paired_peaks.narrowPeak_peaks.narrowPeak":
        ("1be31bd765e9f06b2675ba0c702d0432cc9e6b81e7bd8fdeaf34984bd6cde5ae", ["c5s4_atac_memory.py"], "sealed raj_atac A, passage 2"),
    "data/gastruloid_raj/atac_peaks/Sorted_V34_rg_nodup_Small_Paired_peaks.narrowPeak_peaks.narrowPeak":
        ("5d92aa6bf2724002e2290e09fe77b18584f53198c548939f9cae3b813614bce4", ["c5s4_atac_memory.py"], "sealed raj_atac A, passage 2"),
    "data/gastruloid_raj/atac_peaks/Sorted_V35_rg_nodup_Small_Paired_peaks.narrowPeak_peaks.narrowPeak":
        ("ee32d1cddd0840f44bb6bf272b54d08983fdfeab60ac00cda0e73a9ed7eb1370", ["c5s4_atac_memory.py"], "sealed raj_atac A, passage 2"),
    "data/gastruloid_raj/atac_peaks/Sorted_V36_rg_nodup_Small_Paired_peaks.narrowPeak_peaks.narrowPeak":
        ("361e0aa1c0e16bfd0d9520dd7b2158d71a66f327eedca6139a0ff3f0ac85f636", ["c5s4_atac_memory.py"], "sealed raj_atac A, passage 2"),
    "data/gastruloid_raj/atac_peaks/Sorted_V38_rg_nodup_Small_Paired_peaks.narrowPeak_peaks.narrowPeak":
        ("8839293387ebbebe0f56678173d28c0db30f3e2bcd6bdcbcc35040430c1f815e", ["c5s4_atac_memory.py"], "sealed raj_atac A, passage 2"),
    "data/gastruloid_raj/atac_peaks/Sorted_V39_rg_nodup_Small_Paired_peaks.narrowPeak_peaks.narrowPeak":
        ("f2ffaa856e9db93b73ffee282cdf22899b054350d3040eae4ed1e24510c4cc88", ["c5s4_atac_memory.py"], "sealed raj_atac A, passage 2"),
    "data/gastruloid_raj/atac_peaks/Sorted_V40_rg_nodup_Small_Paired_peaks.narrowPeak_peaks.narrowPeak":
        ("0bf5a0da28a50ad746ac4a8b5338ab51c346969559e52c3f62a188bacf10c6fd", ["c5s4_atac_memory.py"], "sealed raj_atac A, passage 2"),
    "data/gastruloid_raj/atac_peaks/Sorted_V41_rg_nodup_Small_Paired_peaks.narrowPeak_peaks.narrowPeak":
        ("d766d6add44c699962f9af47dd81646b550e518adfa06bb5a0e60970900b4d29", ["c5s4_atac_memory.py"], "sealed raj_atac A, passage 2"),
    "data/gastruloid_raj/atac_peaks/Sorted_V42_rg_nodup_Small_Paired_peaks.narrowPeak_peaks.narrowPeak":
        ("db82389f74feb5f024092128a55e2803d1652fe70d4a01337ce6c7fd6e19ce9b", ["c5s4_atac_memory.py"], "sealed raj_atac A, passage 2"),
    "data/gastruloid_raj/atac_peaks/Sorted_V43_rg_nodup_Small_Paired_peaks.narrowPeak_peaks.narrowPeak":
        ("85c011a2a744db8376b1d5ba33568edfc5691f31ab1fa4e137542194e16208fa", ["c5s4_atac_memory.py"], "sealed raj_atac A, passage 2"),
    "data/gastruloid_raj/atac_peaks/Sorted_V44_rg_nodup_Small_Paired_peaks.narrowPeak_peaks.narrowPeak":
        ("481587f1dd01d89d3fac648bba79007d9a2b8f6735739e202b273355c7188fcb", ["c5s4_atac_memory.py"], "sealed raj_atac A, passage 2"),
    "data/gastruloid_raj/atac_peaks/Sorted_V45_rg_nodup_Small_Paired_peaks.narrowPeak_peaks.narrowPeak":
        ("ea7512b8df1fc3f7c36c92cd6630af584bb7ae46698d73a3d31c78a41c531525", ["c5s4_atac_memory.py"], "sealed raj_atac A, passage 2"),
    "data/gastruloid_raj/atac_peaks/Sorted_V46_rg_nodup_Small_Paired_peaks.narrowPeak_peaks.narrowPeak":
        ("81c81d71a7deef8a358cb2914a3fe6491168b9ef62900f265ac652276323c0a6", ["c5s4_atac_memory.py"], "sealed raj_atac A, passage 2"),
    "data/gastruloid_raj/atac_peaks/Sorted_V49_rg_nodup_Small_Paired_peaks.narrowPeak_peaks.narrowPeak":
        ("ddb454bc9d1a317ffb9ae491bffdfdbddfa20327d221b9faa38e61e0eae52e02", ["c5s4_atac_memory.py"], "sealed raj_atac B (LAST, H13: Bence's OK), passage 3"),
    "data/gastruloid_raj/atac_peaks/Sorted_V50_rg_nodup_Small_Paired_peaks.narrowPeak_peaks.narrowPeak":
        ("ff52980e079cbec41902a77c782415f07b32416109d27af8c8fe57850d3cfbaf", ["c5s4_atac_memory.py"], "sealed raj_atac B (LAST, H13: Bence's OK), passage 3"),
    "data/gastruloid_raj/atac_peaks/Sorted_V51_rg_nodup_Small_Paired_peaks.narrowPeak_peaks.narrowPeak":
        ("b946838d73972ba3eb9bb588d01e2f41775e1e4dc1e5cff663d75b7d31dbb63a", ["c5s4_atac_memory.py"], "sealed raj_atac B (LAST, H13: Bence's OK), passage 3"),
    "data/gastruloid_raj/atac_peaks/Sorted_V52_rg_nodup_Small_Paired_peaks.narrowPeak_peaks.narrowPeak":
        ("1e7ddfe82a103370a76286a297353d5c5ab8123d20f876e6b24b1977962118d1", ["c5s4_atac_memory.py"], "sealed raj_atac B (LAST, H13: Bence's OK), passage 3"),
    "data/gastruloid_raj/atac_peaks/Sorted_V53_rg_nodup_Small_Paired_peaks.narrowPeak_peaks.narrowPeak":
        ("cbd1cd7cbc1b5ffb91f12f13d59a65510311cbcf6fa0444783ec96c952d91a33", ["c5s4_atac_memory.py"], "sealed raj_atac B (LAST, H13: Bence's OK), passage 3"),
    "data/gastruloid_raj/atac_peaks/Sorted_V54_rg_nodup_Small_Paired_peaks.narrowPeak_peaks.narrowPeak":
        ("10334ea2a6500c9122750dbb53b610e5a2d787388f6574dab91227675b59fd18", ["c5s4_atac_memory.py"], "sealed raj_atac B (LAST, H13: Bence's OK), passage 3"),
    "data/gastruloid_raj/atac_peaks/Sorted_V55_rg_nodup_Small_Paired_peaks.narrowPeak_peaks.narrowPeak":
        ("d687c8d20d26b90fa413012a77087f1855ad6b3d733369d454eddc3859516d58", ["c5s4_atac_memory.py"], "sealed raj_atac B (LAST, H13: Bence's OK), passage 3"),
    "data/gastruloid_raj/atac_peaks/Sorted_V56_rg_nodup_Small_Paired_peaks.narrowPeak_peaks.narrowPeak":
        ("83b59647222abe580f2192c99441d6a1c8d1d6f0b4a3bd87e08c097424c79c32", ["c5s4_atac_memory.py"], "sealed raj_atac B (LAST, H13: Bence's OK), passage 3"),
    "data/gastruloid_raj/atac_peaks/Sorted_V57_rg_nodup_Small_Paired_peaks.narrowPeak_peaks.narrowPeak":
        ("667f45bbe46aa84c7e98909c5f13ae646bcf5af98a16ca9c4a69a937d7ea2838", ["c5s4_atac_memory.py"], "sealed raj_atac B (LAST, H13: Bence's OK), passage 3"),
    "data/gastruloid_raj/atac_peaks/Sorted_V58_rg_nodup_Small_Paired_peaks.narrowPeak_peaks.narrowPeak":
        ("a795a12530bda3aaa3042c8658bd97a74b464f4adba15c8927955b06543cd7e5", ["c5s4_atac_memory.py"], "sealed raj_atac B (LAST, H13: Bence's OK), passage 3"),
    "data/gastruloid_raj/atac_peaks/Sorted_V59_rg_nodup_Small_Paired_peaks.narrowPeak_peaks.narrowPeak":
        ("4c8ab1a6fca5183e29c8c11292c5c126fdef11e3d38ba2054a45485ee18217a0", ["c5s4_atac_memory.py"], "sealed raj_atac B (LAST, H13: Bence's OK), passage 3"),
    "data/gastruloid_raj/atac_peaks/Sorted_V60_rg_nodup_Small_Paired_peaks.narrowPeak_peaks.narrowPeak":
        ("c7d02e294316bd65620cd335f1984616d3e94c3159a62c1b9f1a998e8e209fae", ["c5s4_atac_memory.py"], "sealed raj_atac B (LAST, H13: Bence's OK), passage 3"),
    "data/gastruloid_raj/atac_peaks/Sorted_V62_rg_nodup_Small_Paired_peaks.narrowPeak_peaks.narrowPeak":
        ("2f27d09cef805dd54ec072ff010fd92571ecda93ad21403f84995cc33db486bd", ["c5s4_atac_memory.py"], "sealed raj_atac B (LAST, H13: Bence's OK), passage 3"),
    "data/gastruloid_raj/atac_peaks/Sorted_V63_rg_nodup_Small_Paired_peaks.narrowPeak_peaks.narrowPeak":
        ("877ede99f1a1f9ed9afaba91889706c3a2d27e8bdca11e5119f7a4bab2289274", ["c5s4_atac_memory.py"], "sealed raj_atac B (LAST, H13: Bence's OK), passage 3"),
    "data/gastruloid_raj/atac_peaks/Sorted_V64_rg_nodup_Small_Paired_peaks.narrowPeak_peaks.narrowPeak":
        ("9c6653d9977a4437a78b0e8208377e2e8760fd13339e43ec7b628bc081b19d30", ["c5s4_atac_memory.py"], "sealed raj_atac B (LAST, H13: Bence's OK), passage 3"),
    # C5 candidate carriers (2026-11-08): subclone RNA (Mar 2026, 48 h; bulk, 1s2, 5s2, 6a x 2), locked on arrival
    # before any value read. Exposure: file names, methods text, mapping stats. PCA / heatmap = authors' result, unopened.
    "data/gastruloid_raj/rna_subclone/F8MWB5-expression-matrix.tsv":
        ("3b06b138e1060adb66e7955be358b7f9b6b9f92fea117e46f02029682af7ae44", ["c5s5_subclone_expr.py"], "locked C5-S5 single-look test set; train power gate FAILED 2026-11-08 (0.19), unread; read only via oracle after Bence verbatim OK"),
    "data/gastruloid_raj/rna_subclone/F8MWB5-pca-scatter.html":
        ("c651e5518d88a070cb553f5ad6466349e95d25892f3eb2c85efdb309182ddc5b", [], "locked: authors' PCA of the test set; never open"),
    "data/gastruloid_raj/rna_subclone/F8MWB5-correlation-heatmap.png":
        ("2fea022dc3cbd56db3d4f18ab5d6e4292bb91c6eee7ae735a512268396efeb37", [], "locked: authors' correlation heatmap of the test set; never open"),
}

# modules allowed to contain held-out access patterns (each reviewed; reason stated)
HELDOUT_READERS = {
    "gse341480_test.py": "One-time seal from row names, mouse, clone_index, injection_date and region only. "
                         "Synthetic simulation from anonymous structure only. Amendment 2: celltype_broad decoded for "
                         "train_only rows only, other rows skipped as bytes. No oracle look at A, B or C.",
    "test_oracle.py": "the oracle",
    "c14s2_confirm.py": "C14-S2: petracer_embryo sealed partition read only in test_A (sealed_rows, sealed_A_matrices) via test_oracle; counts_A uses public embryo names only; fit() via train_only",
    "canda3_look.py": "CAND-A-L1: dtt_founder sealed founders read only in test_AB (sealed_rows per letter) via test_oracle; counts_AB counts founder units in the committed partition map (structure only); fit() via load_train (train_only)",
    "c15s0_struct.py": "C15-S0: growth12_host structure only (H9 format check): partition_of on host numbers to count hosts, units, cells (obs unit-ID column) and tree leaves (comma count) per partition; no state, expression, topology or outcome read",
    "c15s0_rebal.py": "C15-S0a1: growth12_host v1 -> v2 rebalance on host leaf counts only (structure); writes the host -> partition map",
    "c15s1a_format.py": "C15-S1a: H9 format check; partition_of(growth12_host_v2) skips sealed units' trees before reading; obs index and column layout read for all rows (names, dtypes, category counts only; no values saved)",
    "c15s1b_fit.py": "C15-S1b: train-only fit; sealed units' tree files skipped by name (partition_of growth12_host_v2); h5ad obs index read whole and cut to train leaves before cluster codes or counts are used; sealed rows never used",
    "core_sisseq.py": "scores('heldout') only inside heldout_stat (E54)",
    "sis_data.py": "_keep(part='heldout') loader, called only by oracle tests",
    "e55_fm.py": "split() marks held-out clones; heldout_stat (E55)",
    "g1_gastruloid.py": "polarity(include_heldout=True) only in fit (counts) and heldout_stat (G1a)",
    "g6_confirm.py": "G6 sealed-file readers",
    "c5s4_atac_memory.py": "C5-S4: sealed passages 2-3 read only in test(part)/counts(part) via test_oracle",
    "c4s2a_morph_confirm.py": "C4-S2a: mixture plate read only in test(part) via test_oracle; counts(part) counts only",
    "c7s3_carrier.py": "C7-S3: celltag_lsk sealed partitions read only in test(part) / counts(part) via test_oracle; train via train_only",
    "c9s2_confirm.py": "C9-S2: celltag_lsk sealed partition read only in test_lsk / counts_lsk (no fate column) via test_oracle",
    "c10s0_partition.py": "C10-S0: main() = partition_of on pre-side lineage keys, structural counts only; train_links()/train_post() read prer_r_group on TRAIN lineages only via train_only",
    "c9s3_power.py": "C9-S3: celltag_lsk partitions A and B are SPENT (C7-S7a, C8-S1a) and read via sealed_rows for fitting / out-of-sample power only; C rows dropped before any step",
    "c10s2_confirm.py":"C10-S2: resistrace sealed partition read only in test_A / counts_A (counts use the unit column only) via test_oracle; fit() via train_only",
    "c9s0_scan.py":"C9-S0: sealed_rows used ONLY for structural counts (clone/day/exp/assay columns, no fate column loaded) for H19 power",
    "c8s1_confirm.py": "C8-S1: celltag_lsk / chspctrack / celltag_reprog sealed partitions read only in test_* / counts_* via test_oracle; select_* via train_only",
    "c7s7_confirm.py": "C7-S7: celltag_lsk / celltag_reprog / chspctrack sealed partitions read only in test_* / counts_* via test_oracle; select_* via train_only",
    "c7s2_sister.py":"C7-S2: celltag_lsk sealed partitions read only in test(part) / counts(part) via test_oracle; train via train_only",
    "g7_confirm.py": "G7 sealed-file readers (oracle only)",
    "g9_confirm.py": "G9 sealed drug partitions A/B/C (oracle only)",
    "clone_state_model.py": "split() excludes shard 1 for fitting",
    "b32_small_clones.py": "excludes held-out shard",
    "b36_celltypes.py": "excludes held-out shard",
    "s2_action_predictor.py": "excludes held-out shard",
    "r2_skew_sbi.py": "heldout_index (statistic indices only, no data)",
    "lead1216_s1.py": "LEAD-1216 R1: cortical_clone sealed partitions read only in oracle_counts(part) via test_oracle (count --test lead1216_r1); it reads obs ids and covariates (clone key, library, species, donor batch, stage), no label column, and returns unit counts only; oracle_join_counts(part), via test_oracle (count --test lead1216_a4s1), reads obs ids and covariates the same way and returns counts only; every label column is decoded for train rows only (TrainMask, read_col_rows; read_col refuses non-open columns)",
}
