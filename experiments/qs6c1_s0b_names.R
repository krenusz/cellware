# QS6-C1 S0b (Bence: "1"): structure-only read of the Zenodo 10912157 start-sampling object.
# Writes ONLY: md5 ok, top-level class, slot/attribute names, number of cells, meta.data column names and their storage class.
# No value, level or summary of any column is read or written. Base R only; no Seurat needed.
url <- "https://zenodo.org/records/10912157/files/P0_EXP1B.Rds"
want <- "8294762875b4634531bc198cf0503cd6"
dest <- tempfile(fileext = ".Rds")
rc <- system2("curl", c("-sfL", "--retry", "3", "-o", dest, shQuote(url)))
if (rc != 0) stop("download failed")
got <- unname(tools::md5sum(dest))
if (!identical(got, want)) stop("md5 mismatch")
x <- readRDS(dest)
unlink(dest)
cls <- class(x)
at <- attributes(x)
slot_names <- setdiff(names(at), "class")
md <- if (!is.null(at[["meta.data"]])) at[["meta.data"]] else if (is.data.frame(x)) x else NULL
cols <- if (is.null(md)) character(0) else names(md)
types <- if (is.null(md)) list() else lapply(cols, function(n) paste(class(md[[n]]), collapse = "/"))
if (!is.null(md)) names(types) <- cols
esc <- function(s) paste0("\"", gsub("\"", "\\\\\"", s), "\"")
arr <- function(v) paste0("[", paste(vapply(v, esc, ""), collapse = ", "), "]")
tj <- paste(vapply(cols, function(n) paste0(esc(n), ": ", esc(types[[n]])), ""), collapse = ", ")
out <- paste0("{\n \"md5_ok\": true,\n \"top_level_class\": ", arr(as.character(cls)),
  ",\n \"class_package\": ", esc(paste(attr(cls, "package"), collapse = "")),
  ",\n \"slot_attribute_names\": ", arr(slot_names),
  ",\n \"n_cells\": ", if (is.null(md)) "null" else nrow(md),
  ",\n \"meta_data_columns\": ", arr(cols),
  ",\n \"meta_data_column_class\": {", tj, "}\n}\n")
dir.create("experiments/results_qs6c1", showWarnings = FALSE, recursive = TRUE)
writeLines(out, "experiments/results_qs6c1/s0b_object_names.json")
cat("done\n")
