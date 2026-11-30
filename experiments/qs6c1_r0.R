# QS6-C1 amendment 1, step R0 (Bence: "Run R0"): start-object clone counts.
# Reads ONLY expr.GBC.num, expr.GBC.list, sample.id from the metadata. No expression value, no other column.
# Writes counts JSON (no barcode string) and a clone map TSV (barcode, start_cells, majority_sample) as a runner artifact.
url <- "https://zenodo.org/records/10912157/files/P0_EXP1B.Rds"
want <- "8294762875b4634531bc198cf0503cd6"
dest <- tempfile(fileext = ".Rds")
rc <- system2("curl", c("-sfL", "--retry", "3", "-o", dest, shQuote(url)))
if (rc != 0) stop("download failed")
if (!identical(unname(tools::md5sum(dest)), want)) stop("md5 mismatch")
x <- readRDS(dest)
unlink(dest)
at <- attributes(x)
md <- if (!is.null(at[["meta.data"]])) at[["meta.data"]] else if (is.data.frame(x)) x else stop("no metadata")
num <- md[["expr.GBC.num"]]
lst <- as.character(md[["expr.GBC.list"]])
sid <- as.character(md[["sample.id"]])
rm(x, md, at)
n <- length(num)
stopifnot(length(lst) == n, length(sid) == n)
# sample labels: as given only if they match the safe pattern, else sample_<n>
u <- sort(unique(sid[!is.na(sid)]))
lab <- ifelse(grepl("^[A-Za-z0-9_.-]{1,40}$", u), u, paste0("sample_", seq_along(u)))
names(lab) <- u
slab <- unname(lab[sid])
one <- which(!is.na(num) & num == 1 & !is.na(lst) & nzchar(lst))
bc <- lst[one]
tb <- table(bc)
size <- as.integer(tb)
bcs <- names(tb)
maj <- vapply(bcs, function(b) {
  s <- slab[one][bc == b]; s <- s[!is.na(s)]
  if (!length(s)) return("NA")
  t <- table(s); names(t)[order(-as.integer(t), names(t))[1]]
}, "")
bins <- c("1" = sum(size == 1), "2-4" = sum(size >= 2 & size <= 4), "5-9" = sum(size >= 5 & size <= 9),
          "10-19" = sum(size >= 10 & size <= 19), "20+" = sum(size >= 20))
ge5 <- size >= 5
per_sample_cells <- table(slab, useNA = "ifany")
per_sample_ge5 <- table(maj[ge5])
chars <- sort(unique(unlist(strsplit(bcs, ""))))
nc <- nchar(bcs)
esc <- function(s) paste0("\"", gsub("\"", "\\\\\"", s), "\"")
obj <- function(v) paste0("{", paste(vapply(names(v), function(k) paste0(esc(k), ": ", as.integer(v[[k]])), ""), collapse = ", "), "}")
out <- paste0("{\n \"n_cells\": ", n,
  ",\n \"cells_by_barcode_num\": {\"0\": ", sum(!is.na(num) & num == 0), ", \"1\": ", sum(!is.na(num) & num == 1),
  ", \"2plus\": ", sum(!is.na(num) & num >= 2), ", \"NA\": ", sum(is.na(num)), "}",
  ",\n \"n_clones\": ", length(bcs),
  ",\n \"clone_size_bins\": ", obj(bins),
  ",\n \"clones_ge5_cells\": ", sum(ge5),
  ",\n \"floor_75_clones_ge5_met\": ", if (sum(ge5) >= 75) "true" else "false",
  ",\n \"n_sample_id\": ", length(u),
  ",\n \"cells_per_sample_id\": ", obj(per_sample_cells),
  ",\n \"clones_ge5_per_majority_sample\": ", obj(per_sample_ge5),
  ",\n \"barcode_length_min\": ", min(nc), ",\n \"barcode_length_max\": ", max(nc),
  ",\n \"barcode_alphabet\": ", esc(paste(chars, collapse = "")), "\n}\n")
dir.create("experiments/results_qs6c1", showWarnings = FALSE, recursive = TRUE)
writeLines(out, "experiments/results_qs6c1/r0_counts.json")
write.table(data.frame(barcode = bcs, start_cells = size, majority_sample = unname(maj)),
  "experiments/results_qs6c1/r0_clone_map.tsv", sep = "\t", quote = FALSE, row.names = FALSE)
cat("cells", n, "clones", length(bcs), "clones_ge5", sum(ge5), "\n")
