# QS6-C1 amendment 1, step R1 (Bence: "Yes, run R1"): later-object structure + train-only library check.
# Reads metadata only (no expression value). Raw output stays on the runner artifact / git-ignored .sweep_runs; redacted locally before saving.
# Console: counts and gate numbers only, never barcode IDs or label values.
url <- "https://zenodo.org/records/10912157/files/timecourse_EXP1B.Rds"
want <- "bb4fe3134a4f0dd85654bfda3ee3d539"
dest <- tempfile(fileext = ".Rds")
rc <- system2("curl", c("-sfL", "--retry", "3", "-o", dest, shQuote(url)))
if (rc != 0) stop("download failed")
if (!identical(unname(tools::md5sum(dest)), want)) stop("md5 mismatch")
cat("md5 ok\n")
x <- readRDS(dest)
unlink(dest)
cls <- paste(class(x), collapse = "/")
at <- attributes(x)
md <- if (!is.null(at[["meta.data"]])) at[["meta.data"]] else if (is.data.frame(x)) x else stop("no metadata")
rm(x, at)
n <- nrow(md)
cn <- names(md)
types <- vapply(cn, function(k) paste0(typeof(md[[k]]), "/", paste(class(md[[k]]), collapse = ",")), "")
out <- c(paste0("class\t", cls), paste0("n_cells\t", n), paste0("n_columns\t", length(cn)))
for (k in seq_along(cn)) out <- c(out, paste0("column\t", cn[k], "\t", types[k]))
pat <- "sample|time|day|arm|cond|group|ident|orig"
nlab <- 0L
for (k in cn[grepl(pat, cn, ignore.case = TRUE)]) {
  v <- md[[k]]
  if (length(unique(v)) <= 60) {
    tb <- table(as.character(v), useNA = "ifany")
    nlab <- nlab + 1L
    for (j in seq_along(tb)) out <- c(out, paste0("label\t", k, "\t", names(tb)[j], "\t", as.integer(tb)[j]))
  }
}
bcol <- if ("expr.GBC.list" %in% cn) "expr.GBC.list" else {
  m <- cn[grepl("gbc|barcode|clone", cn, ignore.case = TRUE)]
  if (length(m)) m[1] else NA_character_
}
out <- c(out, paste0("barcode_column\t", bcol))
cat("class", cls, "cells", n, "columns", length(cn), "label_cols", nlab, "barcode_col_found", !is.na(bcol), "\n")
if (!is.na(bcol)) {
  lst <- as.character(md[[bcol]])
  if ("expr.GBC.num" %in% cn) {
    num <- md[["expr.GBC.num"]]
    one <- which(!is.na(num) & num == 1 & !is.na(lst) & nzchar(lst))
  } else {
    one <- which(!is.na(lst) & nzchar(lst) & vapply(strsplit(lst, "[^A-Za-z0-9_.-]+"), function(s) length(s[nzchar(s)]) == 1L, TRUE))
  }
  ids <- readLines("experiments/results_qs6c1/r1_train_ge5_ids.txt")
  ids <- ids[nzchar(ids)]
  stopifnot(length(ids) == 139L)
  n_found <- sum(ids %in% lst[one])
  share <- n_found / length(ids)
  out <- c(out, paste0("gate_c\tn_train_ids\t", length(ids)), paste0("gate_c\tn_found\t", n_found), paste0("gate_c\tshare\t", signif(share, 4)))
  cat("gate_c n_train", length(ids), "n_found", n_found, "share", signif(share, 4), "pass", share >= 0.5, "\n")
}
dir.create("experiments/results_qs6c1", showWarnings = FALSE, recursive = TRUE)
writeLines(out, "experiments/results_qs6c1/r1_raw.txt")
