# QS6-C1-S1 (EXPERIMENT_LOG, pre-registration of 2026-11-30, commit ba597a3): does a start clone's transcriptional
# state predict its later abundance beyond a growth-only model? Train clones only; GitHub Actions only.
#   Rscript experiments/qs6c1_s1.R selftest   synthetic data, no download
#   Rscript experiments/qs6c1_s1.R s1a        outcome marginals and their gate
#   Rscript experiments/qs6c1_s1.R s1b        H19: synthetic outcomes only (needs a passed s1a.json)
#   Rscript experiments/qs6c1_s1.R s1c        real fit (needs a passed s1b.json)
# Outputs are train aggregates only: no clone ID, no gene name, no per-clone row.
# Real stages refuse to run while any entry of CHOICES is NA (points the pre-registration leaves open).

CHOICES <- list(
  # set by Opus before any real stage (EXPERIMENT_LOG "QS6-C1-S1 amendment 1, open choices fixed")
  qc_log = "mean_of_log",            # "mean_of_log" | "log_of_mean": clone value of log nCount_RNA and log nFeature_RNA
  gene_match = "ignore_case",        # "exact" | "ignore_case": matching the built-in cycling lists to feature names
  test_ref = "t",                    # "t" (residual df) | "normal": reference distribution of the HC3 PC1 test
  bad_sim = "not_rejected",          # "not_rejected" | "stop": a simulation with no usable HC3 standard error
  s1c_power_n = "n_minus_covariates" # "n" | "n_minus_covariates": the n handed to power.py rho_power at S1c
)
ALLOWED <- list(
  qc_log = c("mean_of_log", "log_of_mean"),
  gene_match = c("exact", "ignore_case"),
  test_ref = c("t", "normal"),
  bad_sim = c("not_rejected", "stop"),
  s1c_power_n = c("n", "n_minus_covariates")
)
FIXED <- list(
  n_train = 139L, min_start_cells = 5L, scale_factor = 10000, n_hvg = 2000L, seed = 6301L, nsim = 1000L,
  rho = 0.25, n_ab = 138L, n_a = 69L, alpha_two = 0.05, alpha_one = 0.025, fpr_max = 0.06, power_min = 0.8,
  y_pos_min = 30L, y_zero_min = 20L, nfold = 5L, nrep = 20L, effect_share = 0.5, leverage_tol = 1e-8,
  later_times = c("T3", "T9", "T13", "T17"), quantiles = c(0.1, 0.25, 0.5, 0.75, 0.9)
)
COVARIATES <- c("stratum", "log_size", "s_score", "g2m_score", "log_ncount", "log_nfeature")
OBJECTS <- list(
  start = list(url = "https://zenodo.org/records/10912157/files/P0_EXP1B.Rds",
               md5 = "8294762875b4634531bc198cf0503cd6"),
  later = list(url = "https://zenodo.org/records/10912157/files/timecourse_EXP1B.Rds",
               md5 = "bb4fe3134a4f0dd85654bfda3ee3d539")
)
IDS_FILE <- "experiments/results_qs6c1/r1_train_ge5_ids.txt"
OUT_DIR <- "experiments/results_qs6c1/s1"

STATE <- new.env()
STATE$selftest <- FALSE

refuse <- function(msg) stop(paste0("refused: ", msg), call. = FALSE)

check_choices <- function(choices) {
  for (k in names(ALLOWED)) {
    v <- choices[[k]]
    if (is.null(v) || length(v) != 1L || is.na(v)) refuse(paste0("open choice not set: ", k))
    if (!v %in% ALLOWED[[k]]) refuse(paste0("unknown value for choice ", k))
  }
  if (!setequal(names(choices), names(ALLOWED))) refuse("unknown choice name")
  invisible(TRUE)
}

load_packages <- function() {
  for (p in c("Matrix", "SeuratObject", "Seurat", "sandwich", "jsonlite")) {
    suppressWarnings(suppressPackageStartupMessages(library(p, character.only = TRUE)))
  }
}

script_path <- function() {
  a <- grep("^--file=", commandArgs(FALSE), value = TRUE)
  if (length(a)) sub("^--file=", "", a[1]) else "experiments/qs6c1_s1.R"
}

run_info <- function(choices) {
  ver <- function(p) as.character(utils::packageVersion(p))
  sha <- tryCatch(strsplit(system2("sha256sum", shQuote(script_path()), stdout = TRUE), " ")[[1]][1],
                  error = function(e) NA_character_)
  list(
    script_sha256 = sha,
    versions = list(R = R.version.string, Seurat = ver("Seurat"), SeuratObject = ver("SeuratObject"),
                    sandwich = ver("sandwich"), Matrix = ver("Matrix"), jsonlite = ver("jsonlite"),
                    package_snapshot = Sys.getenv("QS6C1_R_SNAPSHOT", unset = "not set"),
                    rng = paste(RNGkind(), collapse = ", ")),
    choices = choices,
    settings = FIXED
  )
}

write_stage <- function(res, dir, name) {
  dir.create(dir, showWarnings = FALSE, recursive = TRUE)
  jsonlite::write_json(res, file.path(dir, paste0(name, ".json")), auto_unbox = TRUE, pretty = TRUE,
                       digits = NA, null = "null", na = "null")
}

read_stage <- function(dir, name) {
  p <- file.path(dir, paste0(name, ".json"))
  if (!file.exists(p)) refuse(paste0(name, ".json does not exist"))
  jsonlite::fromJSON(p, simplifyVector = TRUE)
}

same_choices <- function(prev, choices) {
  all(vapply(names(ALLOWED), function(k) identical(as.character(prev$choices[[k]]), as.character(choices[[k]])), TRUE))
}

is_num <- function(v) is.numeric(v) && length(v) == 1L && is.finite(v)

require_s1a <- function(dir, choices) {
  a <- read_stage(dir, "s1a")
  ok <- isTRUE(a$gate$pass) && is_num(a$n_y_positive) && is_num(a$n_y_zero) &&
    a$n_y_positive >= FIXED$y_pos_min && a$n_y_zero >= FIXED$y_zero_min
  if (!ok) refuse("the s1a gate did not pass")
  if (!same_choices(a, choices)) refuse("s1a.json was written under other choices")
  a
}

require_s1b <- function(dir, choices) {
  b <- read_stage(dir, "s1b")
  ok <- isTRUE(b$gate$pass) && is_num(b$power_n138) && is_num(b$false_positive_rate) &&
    b$power_n138 >= FIXED$power_min && b$false_positive_rate <= FIXED$fpr_max
  if (!ok) refuse("the s1b power gate did not pass")
  if (!same_choices(b, choices)) refuse("s1b.json was written under other choices")
  b
}

# ---- data -----------------------------------------------------------------------------------------------------

fetch_object <- function(which) {
  if (STATE$selftest) stop("no download in the selftest", call. = FALSE)
  o <- OBJECTS[[which]]
  dest <- tempfile(fileext = ".Rds")
  rc <- system2("curl", c("-sfL", "--retry", "3", "-o", dest, shQuote(o$url)))
  if (rc != 0) stop("download failed", call. = FALSE)
  if (!identical(unname(tools::md5sum(dest)), o$md5)) stop("md5 mismatch", call. = FALSE)
  x <- readRDS(dest)
  unlink(dest)
  x
}

read_ids <- function(path = IDS_FILE, n = FIXED$n_train) {
  ids <- readLines(path)
  ids <- ids[nzchar(ids)]
  if (length(ids) != n || anyDuplicated(ids)) stop("the train ID list does not have the expected size", call. = FALSE)
  sort(ids, method = "radix")
}

metadata_of <- function(x) {
  md <- attributes(x)[["meta.data"]]
  if (is.null(md)) stop("no metadata", call. = FALSE)
  md
}

column <- function(md, name) {
  if (!name %in% names(md)) stop(paste0("metadata column missing: ", name), call. = FALSE)
  md[[name]]
}

# The train filter: single-barcode cells whose ID is in the committed train list. Applied before anything else.
train_rows <- function(md, ids) {
  num <- column(md, "expr.GBC.num")
  bc <- as.character(column(md, "expr.GBC.list"))
  which(!is.na(num) & num == 1 & !is.na(bc) & bc %in% ids)
}

load_start <- function(x, ids, with_counts) {
  md <- metadata_of(x)
  keep <- train_rows(md, ids)
  bc <- as.character(column(md, "expr.GBC.list"))[keep]
  if (!setequal(unique(bc), ids) || length(unique(bc)) != length(ids)) {
    stop("the train clones in the start object are not exactly the listed clones", call. = FALSE)
  }
  if (min(table(bc)) < FIXED$min_start_cells) stop("a train clone has fewer start cells than the floor", call. = FALSE)
  out <- list(cells = data.frame(clone = bc, stringsAsFactors = FALSE), counts = NULL)
  if (!with_counts) return(out)
  for (n in c("sample.id", "nCount_RNA", "nFeature_RNA", "S.Score", "G2M.Score")) {
    out$cells[[n]] <- column(md, n)[keep]
  }
  cell_names <- rownames(md)[keep]
  layers <- grep("^counts", SeuratObject::Layers(x[["RNA"]]), value = TRUE)
  if (!identical(layers, "counts")) stop("the RNA assay does not have exactly one count layer", call. = FALSE)
  m <- SeuratObject::LayerData(x, assay = "RNA", layer = "counts")
  at <- match(cell_names, colnames(m))
  if (anyNA(at)) stop("a train cell has no count column", call. = FALSE)
  m <- m[, at, drop = FALSE]
  rownames(out$cells) <- cell_names
  out$counts <- m
  out
}

# y: log1p of the later single-barcode cells carrying each train ID, summed over the four time points.
load_later <- function(x, ids) {
  md <- metadata_of(x)
  keep <- train_rows(md, ids)
  bc <- as.character(column(md, "expr.GBC.list"))[keep]
  time <- as.character(column(md, "sample.name"))[keep]
  if (anyNA(time) || !all(time %in% FIXED$later_times)) stop("a later cell has an unexpected time label", call. = FALSE)
  as.numeric(log1p(as.vector(table(factor(bc, levels = ids)))))
}

# ---- features ---------------------------------------------------------------------------------------------------

clone_covariates <- function(cells, ids, choices) {
  f <- factor(cells$clone, levels = ids)
  mean_by <- function(v) as.vector(tapply(as.numeric(v), f, mean))
  size <- as.vector(table(f))
  lib <- as.character(cells[["sample.id"]])
  if (anyNA(lib) || length(unique(lib)) != 2L) stop("the train start cells do not have two libraries", call. = FALSE)
  tab <- table(f, lib)
  maj <- vapply(seq_len(nrow(tab)), function(i) {
    r <- as.vector(tab[i, ])
    colnames(tab)[order(-r, colnames(tab), method = "radix")][1]  # ties: first library label, as at R0
  }, "")
  log_of <- function(v) {
    if (choices$qc_log == "mean_of_log") mean_by(log(as.numeric(v))) else log(mean_by(v))
  }
  out <- data.frame(
    stratum = as.numeric(maj == sort(unique(lib), method = "radix")[2]),
    log_size = log(size),
    s_score = mean_by(cells[["S.Score"]]),
    g2m_score = mean_by(cells[["G2M.Score"]]),
    log_ncount = log_of(cells[["nCount_RNA"]]),
    log_nfeature = log_of(cells[["nFeature_RNA"]])
  )
  if (!all(is.finite(as.matrix(out)))) stop("a covariate is missing or not finite", call. = FALSE)
  out
}

cycling_genes <- function() {
  e <- new.env()
  utils::data("cc.genes.updated.2019", package = "Seurat", envir = e)
  l <- e$cc.genes.updated.2019
  unique(c(l$s.genes, l$g2m.genes))
}

# PC1 per clone. Normalisation uses every gene; both cycling lists are removed before the vst selection.
state_pc1 <- function(counts, cells, ids, choices) {
  cc <- cycling_genes()
  names_all <- rownames(counts)
  drop <- if (choices$gene_match == "exact") names_all %in% cc else toupper(names_all) %in% toupper(cc)
  if (!any(drop)) stop("no listed cycling gene is among the features", call. = FALSE)
  quiet <- function(e) suppressWarnings(suppressMessages(e))
  full <- quiet(Seurat::CreateSeuratObject(counts = counts))
  full <- quiet(Seurat::NormalizeData(full, normalization.method = "LogNormalize", scale.factor = FIXED$scale_factor,
                                      verbose = FALSE))
  rest <- quiet(Seurat::CreateSeuratObject(counts = counts[!drop, , drop = FALSE]))
  rest <- quiet(Seurat::FindVariableFeatures(rest, selection.method = "vst", nfeatures = FIXED$n_hvg, verbose = FALSE))
  hvg <- Seurat::VariableFeatures(rest)
  if (length(hvg) != FIXED$n_hvg) stop("the variable-gene selection did not return the requested number", call. = FALSE)
  d <- SeuratObject::LayerData(full, assay = "RNA", layer = "data")
  X <- t(as.matrix(d[hvg, , drop = FALSE]))
  mu <- colMeans(X)
  sdv <- apply(X, 2, stats::sd)
  if (!all(is.finite(sdv)) || any(sdv <= 0)) stop("a variable gene has no variance", call. = FALSE)
  Z <- sweep(sweep(X, 2, mu, "-"), 2, sdv, "/")
  p <- stats::prcomp(Z, center = FALSE, scale. = FALSE, rank. = 1)
  load <- p$rotation[, 1]
  flip <- sign(load[which.max(abs(load))])
  score <- p$x[, 1] * flip
  names(score) <- NULL
  pc1 <- as.vector(tapply(score, factor(cells$clone, levels = ids), mean))
  listed_in_original <- sum(drop)
  list(pc1 = pc1,
       info = list(n_cells = ncol(counts), n_genes = nrow(counts), n_listed_cycling = length(cc),
                   n_cycling_removed = listed_in_original, n_variable_genes = length(hvg),
                   pc1_variance_share = unname(p$sdev[1]^2 / ncol(Z))),
       check = list(hvg_has_listed = any(toupper(hvg) %in% toupper(cc)),
                    top_loading_positive = unname((load * flip)[which.max(abs(load))] > 0)))
}

# ---- models -----------------------------------------------------------------------------------------------------

varying <- function(df) COVARIATES[vapply(df[COVARIATES], function(v) length(unique(v)) > 1L, TRUE)]

partial_cor <- function(df, cols) {
  X <- cbind(1, as.matrix(df[cols]))
  r <- stats::lm.fit(X, cbind(df$y, df$pc1))$residuals
  stats::cor(r[, 1], r[, 2])
}

# M1 = M0 + PC1 by OLS, HC3 standard error (sandwich).
fit_m1 <- function(df, choices) {
  cols <- varying(df)
  fit <- stats::lm(stats::reformulate(c(cols, "pc1"), "y"), data = df)
  b <- unname(stats::coef(fit)["pc1"])
  h <- stats::hatvalues(fit)
  se <- NA_real_
  if (is.finite(b) && all(h < 1 - FIXED$leverage_tol)) {
    se <- sqrt(sandwich::vcovHC(fit, type = "HC3")["pc1", "pc1"])
  }
  usable <- is.finite(se) && se > 0
  t <- if (usable) b / se else NA_real_
  df_res <- fit$df.residual
  upper <- function(q) if (choices$test_ref == "t") stats::pt(q, df_res, lower.tail = FALSE) else
    stats::pnorm(q, lower.tail = FALSE)
  list(usable = usable, coef = b, se = se, t = t, df = df_res,
       p_two = if (usable) 2 * upper(abs(t)) else NA_real_,
       p_greater = if (usable) upper(t) else NA_real_,
       fit = fit, cols = cols)
}

world_parts <- function(y, covs, pc1) {
  df <- cbind(covs, y = y, pc1 = pc1)
  cols <- varying(df)
  m0 <- stats::lm(stats::reformulate(cols, "y"), data = df)
  z <- (pc1 - mean(pc1)) / stats::sd(pc1)
  rz <- stats::lm.fit(cbind(1, as.matrix(covs[cols])), z)$residuals
  e <- unname(stats::residuals(m0))
  # beta: the planted partial correlation is rho in the population of the train rows with resampled residuals
  beta <- FIXED$rho / sqrt(1 - FIXED$rho^2) * sqrt(mean(e^2) / mean(rz^2))
  list(fitted = unname(stats::fitted(m0)), resid = e, z = z, beta = beta, covs = covs, pc1 = pc1)
}

# One world. planted = FALSE: the train rows as they are, y = M0 fitted + resampled residuals.
# planted = TRUE: n clones drawn with replacement, beta x standardised PC1 added; residuals drawn independently.
simulate_world <- function(w, planted, n, nsim, choices) {
  m <- length(w$resid)
  reject <- logical(nsim)
  r <- rep(NA_real_, nsim)
  bad <- 0L
  for (i in seq_len(nsim)) {
    rows <- if (planted) sample.int(m, n, replace = TRUE) else seq_len(m)
    y <- w$fitted[rows] + w$resid[sample.int(m, length(rows), replace = TRUE)]
    if (planted) y <- y + w$beta * w$z[rows]
    df <- cbind(w$covs[rows, , drop = FALSE], y = y, pc1 = w$pc1[rows])
    f <- fit_m1(df, choices)
    r[i] <- partial_cor(df, f$cols)
    if (!f$usable) {
      if (choices$bad_sim == "stop") stop("a simulation has no usable standard error", call. = FALSE)
      bad <- bad + 1L
      next
    }
    reject[i] <- if (planted) f$p_greater < FIXED$alpha_one else f$p_two < FIXED$alpha_two
  }
  list(rate = mean(reject), mean_partial_r = mean(r, na.rm = TRUE), n_unusable = bad)
}

oof_delta_r2 <- function(df, seed = FIXED$seed) {
  set.seed(seed)
  cols <- varying(df)
  n <- nrow(df)
  sst <- sum((df$y - mean(df$y))^2)
  X0 <- cbind(1, as.matrix(df[cols]))
  X1 <- cbind(X0, df$pc1)
  r2 <- matrix(NA_real_, FIXED$nrep, 2)
  for (k in seq_len(FIXED$nrep)) {
    fold <- sample(rep_len(seq_len(FIXED$nfold), n))
    sse <- c(0, 0)
    for (v in seq_len(FIXED$nfold)) {
      tr <- fold != v
      for (j in 1:2) {
        X <- if (j == 1) X0 else X1
        b <- stats::lm.fit(X[tr, , drop = FALSE], df$y[tr])$coefficients
        b[is.na(b)] <- 0
        sse[j] <- sse[j] + sum((df$y[!tr] - X[!tr, , drop = FALSE] %*% b)^2)
      }
    }
    r2[k, ] <- 1 - sse / sst
  }
  list(m0 = mean(r2[, 1]), m1 = mean(r2[, 2]), delta = mean(r2[, 2] - r2[, 1]))
}

# S1c power comes from experiments/power.py (one power rule for all gates).
look_power <- function(effect, n) {
  code <- sprintf(paste0("import sys; sys.path.insert(0, 'experiments'); from power import rho_power; ",
                         "print(repr(rho_power(%.17g, %d, alpha=0.025, one_sided=True)))"), effect, as.integer(n))
  out <- system2("python3", c("-I", "-c", shQuote(code)), stdout = TRUE)
  v <- suppressWarnings(as.numeric(out[length(out)]))
  if (!is_num(v)) stop("power.py returned no number", call. = FALSE)
  v
}

# ---- stages -----------------------------------------------------------------------------------------------------

# `get` returns the start or later object by name; real stages download it, the selftest builds it.
train_data <- function(get, ids, choices, with_counts) {
  x <- get("later")
  y <- load_later(x, ids)
  rm(x)
  invisible(gc())
  x <- get("start")
  start <- load_start(x, ids, with_counts)
  rm(x)
  invisible(gc())
  out <- list(y = y, n_start_clones = length(unique(start$cells$clone)), n_start_cells = nrow(start$cells))
  if (with_counts) {
    out$covs <- clone_covariates(start$cells, ids, choices)
    s <- state_pc1(start$counts, start$cells, ids, choices)
    out$pc1 <- s$pc1
    out$state_info <- s$info
    out$state_check <- s$check
  }
  out
}

stage_s1a <- function(get, ids, choices, dir, info) {
  d <- train_data(get, ids, choices, with_counts = FALSE)
  npos <- sum(d$y > 0)
  nzero <- sum(d$y == 0)
  q <- stats::quantile(d$y, FIXED$quantiles, type = 7, names = FALSE)
  res <- c(list(stage = "s1a"), info, list(
    n_clones = length(d$y), n_start_cells = d$n_start_cells, n_y_positive = npos, n_y_zero = nzero,
    y_zero_share = nzero / length(d$y), y_quantile_levels = FIXED$quantiles, y_quantiles = q,
    gate = list(pass = npos >= FIXED$y_pos_min && nzero >= FIXED$y_zero_min,
                y_positive_min = FIXED$y_pos_min, y_zero_min = FIXED$y_zero_min)))
  write_stage(res, dir, "s1a")
  cat("s1a n", res$n_clones, "y_positive", npos, "y_zero", nzero, "pass", res$gate$pass, "\n")
  res
}

stage_s1b <- function(get, ids, choices, dir, info) {
  require_s1a(dir, choices)
  d <- train_data(get, ids, choices, with_counts = TRUE)
  w <- world_parts(d$y, d$covs, d$pc1)
  set.seed(FIXED$seed)  # one stream: growth-only, then n = 138, then n = 69
  null <- simulate_world(w, FALSE, length(d$y), FIXED$nsim, choices)
  p138 <- simulate_world(w, TRUE, FIXED$n_ab, FIXED$nsim, choices)
  p69 <- simulate_world(w, TRUE, FIXED$n_a, FIXED$nsim, choices)
  fpr_ok <- null$rate <= FIXED$fpr_max
  power_ok <- p138$rate >= FIXED$power_min
  # S1-amendment-1 review rule: more than 1% unusable simulations in any world makes S1b not interpretable
  unusable_ok <- max(null$n_unusable, p138$n_unusable, p69$n_unusable) <= FIXED$nsim %/% 100L
  res <- c(list(stage = "s1b"), info, list(
    n_clones = length(d$y), state = d$state_info, planted_partial_r = FIXED$rho, beta = w$beta,
    false_positive_rate = null$rate, power_n138 = p138$rate, power_n69 = p69$rate,
    mean_partial_r = list(growth_only = null$mean_partial_r, planted_n138 = p138$mean_partial_r,
                          planted_n69 = p69$mean_partial_r),
    n_unusable_sims = list(growth_only = null$n_unusable, planted_n138 = p138$n_unusable,
                           planted_n69 = p69$n_unusable),
    gate = list(pass = fpr_ok && power_ok && unusable_ok, false_positive_ok = fpr_ok, power_ok = power_ok,
                unusable_ok = unusable_ok, unusable_max = FIXED$nsim %/% 100L,
                false_positive_max = FIXED$fpr_max, power_min = FIXED$power_min)))
  write_stage(res, dir, "s1b")
  cat("s1b fpr", null$rate, "power138", p138$rate, "power69", p69$rate, "pass", res$gate$pass, "\n")
  res
}

coef_table <- function(fit) {
  b <- stats::coef(fit)
  se <- sqrt(diag(sandwich::vcovHC(fit, type = "HC3")))
  lapply(stats::setNames(names(b), names(b)), function(k) list(coef = unname(b[k]), se_hc3 = unname(se[k])))
}

stage_s1c <- function(get, ids, choices, dir, info) {
  require_s1b(dir, choices)
  d <- train_data(get, ids, choices, with_counts = TRUE)
  df <- cbind(d$covs, y = d$y, pc1 = d$pc1)
  f <- fit_m1(df, choices)
  if (!f$usable) stop("the real fit has no usable standard error", call. = FALSE)
  m0 <- stats::lm(stats::reformulate(f$cols, "y"), data = df)
  r <- partial_cor(df, f$cols)
  n_power <- if (choices$s1c_power_n == "n") FIXED$n_ab else FIXED$n_ab - length(f$cols)
  effect <- FIXED$effect_share * abs(r)
  power <- look_power(effect, n_power)
  res <- c(list(stage = "s1c"), info, list(
    n_clones = nrow(df), state = d$state_info, covariates_used = f$cols,
    pc1 = list(coef = f$coef, se_hc3 = f$se, t = f$t, df = f$df, p_two_sided = f$p_two, partial_r = r,
               direction = if (f$coef >= 0) "positive" else "negative"),
    m0 = list(r2 = summary(m0)$r.squared, coefficients = coef_table(m0)),
    m1 = list(r2 = summary(f$fit)$r.squared, coefficients = coef_table(f$fit)),
    out_of_fold_reported_only = oof_delta_r2(df),
    look = list(n_look = FIXED$n_ab, n_given_to_power = n_power, effect = effect, power = power,
                power_min = FIXED$power_min),
    gate = list(pass = power >= FIXED$power_min)))
  write_stage(res, dir, "s1c")
  cat("s1c partial_r", signif(r, 4), "power_look", signif(power, 4), "pass", res$gate$pass, "\n")
  res
}

# ---- selftest ---------------------------------------------------------------------------------------------------

synthetic_world <- function() {
  set.seed(11)
  train <- sprintf("SYN%04d", 1:139)
  other <- sprintf("SYN%04d", 140:160)
  clones <- c(train, other)
  size <- sample(5:12, length(clones), replace = TRUE)
  state <- stats::rnorm(length(clones))
  lib <- ifelse(stats::runif(length(clones)) < 0.35, 2L, 1L)
  of <- rep(seq_along(clones), size)
  # single-barcode cells, then cells with two barcodes (one of them written as a bare train ID) and with none
  extra_num <- c(rep(2L, 20), rep(0L, 10))
  extra_bc <- c(paste(train[1:19], other[1:19], sep = "_"), train[20], rep("", 10))
  num <- c(rep(1L, length(of)), extra_num)
  bc <- c(clones[of], extra_bc)
  owner <- c(of, sample(seq_along(clones), length(extra_num), replace = TRUE))
  n <- length(num)
  cc <- cycling_genes()
  genes <- c(sprintf("SYNGENE%04d", 1:2500), cc[1:40])
  base <- stats::rgamma(length(genes), shape = 0.6, rate = 0.5)
  loading <- numeric(length(genes))
  loading[1:300] <- sample(c(-0.6, 0.6), 300, replace = TRUE)
  loading[2501:2540] <- 1.5
  lam <- outer(base, rep(1, n)) * exp(outer(loading, state[owner]))
  m <- matrix(stats::rpois(length(lam), lam), nrow = length(genes),
              dimnames = list(genes, sprintf("cell%05d", seq_len(n))))
  m <- methods::as(methods::as(methods::as(m, "dMatrix"), "generalMatrix"), "CsparseMatrix")
  meta <- data.frame(expr.GBC.num = num, expr.GBC.list = bc, sample.id = lib[owner],
                     S.Score = stats::rnorm(n), G2M.Score = stats::rnorm(n),
                     Phase = sample(c("a", "b"), n, TRUE), old.ident = sample(c("c", "d"), n, TRUE),
                     row.names = colnames(m), stringsAsFactors = FALSE)
  k <- stats::rpois(length(clones), exp(-0.6 + 0.5 * log(size) + 0.5 * state + stats::rnorm(length(clones), 0, 0.8)))
  k[seq(3, length(clones), by = 4)] <- 0L
  k[140] <- max(k[140], 1L)  # the planted non-train ID also occurs among the later cells
  later_bc <- c(rep(clones, k), paste(train[1:10], train[11:20], sep = "_"), train[3])
  later_num <- c(rep(1L, sum(k)), rep(2L, 11))
  later <- data.frame(expr.GBC.num = later_num, expr.GBC.list = later_bc,
                      sample.name = sample(FIXED$later_times, length(later_bc), TRUE),
                      row.names = sprintf("later%05d", seq_along(later_bc)), stringsAsFactors = FALSE)
  list(train = sort(train, method = "radix"), other = other, counts = m, meta = meta, later = later, k = k[1:139],
       genes = genes)
}

synthetic_objects <- function(w, counts = w$counts, meta = w$meta, later = w$later) {
  quiet <- function(e) suppressWarnings(suppressMessages(e))
  start <- quiet(Seurat::CreateSeuratObject(counts = counts, meta.data = meta))
  tiny <- matrix(1, 2, nrow(later), dimnames = list(c("q1", "q2"), rownames(later)))
  tiny <- methods::as(methods::as(methods::as(tiny, "dMatrix"), "generalMatrix"), "CsparseMatrix")
  lat <- quiet(Seurat::CreateSeuratObject(counts = tiny, meta.data = later))
  function(which) if (which == "start") start else lat
}

must_refuse <- function(expr) {
  msg <- tryCatch({
    force(expr)
    ""
  }, error = function(e) conditionMessage(e))
  startsWith(msg, "refused:")
}

selftest <- function(dir_out) {
  STATE$selftest <- TRUE
  load_packages()
  test_choices <- list(qc_log = "mean_of_log", gene_match = "exact", test_ref = "t", bad_sim = "not_rejected",
                       s1c_power_n = "n")
  checks <- list()
  values <- list()
  check <- function(name, expr) {
    ok <- tryCatch(isTRUE(expr), error = function(e) {
      cat("check", name, "error:", conditionMessage(e), "\n")
      FALSE
    })
    checks[[name]] <<- ok
    cat(if (ok) "PASS" else "FAIL", name, "\n")
  }
  w <- synthetic_world()
  ids <- w$train
  get <- synthetic_objects(w)
  tmp <- file.path(tempdir(), "qs6c1_s1_selftest")
  unlink(tmp, recursive = TRUE)
  info <- run_info(test_choices)

  start <- load_start(get("start"), ids, TRUE)
  y <- load_later(get("later"), ids)
  planted <- w$other[1]
  check("train_filter_drops_planted_non_train_id",
        planted %in% w$meta$expr.GBC.list && planted %in% w$later$expr.GBC.list &&
          !planted %in% start$cells$clone && !any(w$other %in% start$cells$clone) &&
          length(unique(start$cells$clone)) == 139L && ncol(start$counts) == nrow(start$cells) &&
          nrow(start$cells) == sum(w$meta$expr.GBC.num == 1 & w$meta$expr.GBC.list %in% ids) &&
          length(y) == 139L && identical(y, as.numeric(log1p(c(w$k[1:2], w$k[3], w$k[4:139])))))

  data0 <- train_data(get, ids, test_choices, TRUE)
  check("non_train_rows_and_unread_columns_do_not_change_features", {
    out_rows <- !(w$meta$expr.GBC.num == 1 & w$meta$expr.GBC.list %in% ids)
    counts2 <- w$counts
    counts2[1:200, which(out_rows)] <- counts2[1:200, which(out_rows)] * 7
    meta2 <- w$meta
    meta2$S.Score[out_rows] <- 99
    meta2$G2M.Score[out_rows] <- -99
    meta2$sample.id[out_rows] <- 3L
    meta2$Phase <- "z"
    meta2$old.ident <- "z"
    later2 <- rbind(w$later, data.frame(expr.GBC.num = 1L, expr.GBC.list = rep(w$other, 3),
                                        sample.name = "T3", row.names = sprintf("more%04d", 1:63),
                                        stringsAsFactors = FALSE))
    data2 <- train_data(synthetic_objects(w, counts2, meta2, later2), ids, test_choices, TRUE)
    identical(data0$y, data2$y) && identical(data0$covs, data2$covs) && isTRUE(all.equal(data0$pc1, data2$pc1))
  })
  check("a_train_row_change_changes_features", {
    meta3 <- w$meta
    meta3$S.Score[1] <- 50
    d3 <- train_data(synthetic_objects(w, meta = meta3), ids, test_choices, TRUE)
    !identical(d3$covs, data0$covs)
  })
  check("a_missing_train_clone_stops", {
    meta4 <- w$meta
    meta4$expr.GBC.num[meta4$expr.GBC.list == ids[1]] <- 2L
    inherits(try(load_start(synthetic_objects(w, meta = meta4)("start"), ids, FALSE), silent = TRUE), "try-error")
  })
  check("older_assay_class_reads_the_same", {
    old <- options(Seurat.object.assay.version = "v3")
    x3 <- synthetic_objects(w)("start")
    options(old)
    s3 <- load_start(x3, ids, TRUE)
    class(x3[["RNA"]])[1] == "Assay" && identical(s3$cells, start$cells) &&
      identical(dimnames(s3$counts), dimnames(start$counts)) && all(s3$counts == start$counts)
  })
  check("cycling_lists_removed_and_sign_rule",
        data0$state_info$n_cycling_removed == 40L && !data0$state_check$hvg_has_listed &&
          data0$state_check$top_loading_positive && data0$state_info$n_variable_genes == 2000L &&
          length(data0$pc1) == 139L && all(is.finite(data0$pc1)))

  check("open_choices_refuse_a_real_stage",
        must_refuse(check_choices(replace(test_choices, "qc_log", NA))) &&
          must_refuse(check_choices(replace(test_choices, "test_ref", "other"))) &&
          isTRUE(check_choices(test_choices)))
  check("s1b_refuses_without_s1a", must_refuse(stage_s1b(get, ids, test_choices, tmp, info)))
  a <- stage_s1a(get, ids, test_choices, tmp, info)
  check("s1a_counts_and_gate",
        a$n_y_positive == sum(w$k > 0) && a$n_y_zero == sum(w$k == 0) &&
          a$gate$pass == (a$n_y_positive >= 30 && a$n_y_zero >= 20) && a$gate$pass)
  check("s1b_refuses_after_a_failed_s1a", {
    bad <- file.path(tmp, "bad_a")
    z <- a
    z$gate$pass <- FALSE
    write_stage(z, bad, "s1a")
    must_refuse(stage_s1b(get, ids, test_choices, bad, info))
  })
  check("s1c_refuses_without_s1b", must_refuse(stage_s1c(get, ids, test_choices, tmp, info)))

  b <- stage_s1b(get, ids, test_choices, tmp, info)
  values$growth_only_false_positive_rate <- b$false_positive_rate
  values$growth_only_band <- c(0.03, 0.07)
  values$synthetic_power_n138 <- b$power_n138
  values$synthetic_power_n69 <- b$power_n69
  check("growth_only_false_positive_rate_near_0.05",
        b$false_positive_rate >= 0.03 && b$false_positive_rate <= 0.07)
  wp <- world_parts(data0$y, data0$covs, data0$pc1)
  set.seed(FIXED$seed + 1L)
  rec <- simulate_world(wp, TRUE, FIXED$n_ab, 200L, test_choices)
  values$planted_mean_partial_r_200 <- rec$mean_partial_r
  check("planted_partial_correlation_recovered", abs(rec$mean_partial_r - 0.25) <= 0.03)

  passed_b <- b
  passed_b$gate$pass <- TRUE
  passed_b$power_n138 <- 0.9
  passed_b$false_positive_rate <- 0.05
  check("s1c_refuses_each_failed_s1b", {
    bad <- file.path(tmp, "bad_b")
    one <- function(field, value) {
      z <- passed_b
      z[[field]] <- value
      write_stage(z, bad, "s1b")
      must_refuse(stage_s1c(get, ids, test_choices, bad, info))
    }
    one("gate", list(pass = FALSE)) && one("power_n138", 0.79) && one("false_positive_rate", 0.061) &&
      one("choices", replace(test_choices, "test_ref", "normal"))
  })
  write_stage(passed_b, tmp, "s1b")
  s <- stage_s1c(get, ids, test_choices, tmp, info)
  check("s1c_end_to_end",
        is_num(s$pc1$coef) && is_num(s$pc1$se_hc3) && is_num(s$pc1$partial_r) &&
          is_num(s$out_of_fold_reported_only$delta) && is_num(s$look$power) &&
          s$gate$pass == (s$look$power >= 0.8) && s$look$n_given_to_power == 138L)
  check("power_py_value",
        abs(look_power(0.25, 138) - stats::pnorm(atanh(0.25) * sqrt(135) - stats::qnorm(0.975))) < 1e-9)
  check("every_alternative_choice_runs", {
    alt <- list(qc_log = "log_of_mean", gene_match = "ignore_case", test_ref = "normal", bad_sim = "stop",
                s1c_power_n = "n_minus_covariates")
    d4 <- train_data(get, ids, alt, TRUE)
    w4 <- world_parts(d4$y, d4$covs, d4$pc1)
    set.seed(1)
    r4 <- simulate_world(w4, TRUE, FIXED$n_a, 20L, alt)
    z <- passed_b
    z$choices <- alt
    write_stage(z, file.path(tmp, "alt"), "s1b")
    s4 <- stage_s1c(get, ids, alt, file.path(tmp, "alt"), run_info(alt))
    is_num(r4$rate) && s4$look$n_given_to_power == 138L - length(s4$covariates_used) && is_num(s4$look$power)
  })
  check("a_constant_covariate_and_a_full_leverage_row_are_handled", {
    df <- cbind(data0$covs, y = data0$y, pc1 = data0$pc1)
    df$stratum <- 0
    one <- df
    one$stratum[1] <- 1
    !"stratum" %in% fit_m1(df, test_choices)$cols && !fit_m1(one, test_choices)$usable
  })
  check("outputs_hold_no_clone_id_and_no_gene_name", {
    files <- list.files(tmp, pattern = "[.]json$", recursive = TRUE, full.names = TRUE)
    text <- paste(unlist(lapply(files, readLines)), collapse = "\n")
    cc <- cycling_genes()[1:40]
    length(files) >= 3L && !grepl("SYN[0-9]{4}|SYNGENE|cell[0-9]{5}", text) &&
      !any(vapply(cc, function(g) grepl(paste0("\"", g, "\""), text, fixed = TRUE), TRUE))
  })
  check("download_is_blocked_in_the_selftest",
        inherits(try(fetch_object("start"), silent = TRUE), "try-error"))

  all_ok <- all(unlist(checks))
  res <- c(list(stage = "selftest", synthetic_only = TRUE), info,
           list(checks = checks, values = values, n_checks = length(checks), pass = all_ok))
  write_stage(res, dir_out, "selftest_actions")
  cat("selftest", if (all_ok) "passed" else "FAILED", "checks", length(checks), "\n")
  all_ok
}

# ---- main ---------------------------------------------------------------------------------------------------------

main <- function(args) {
  if (length(args) != 1L || !args[1] %in% c("selftest", "s1a", "s1b", "s1c")) {
    stop("usage: Rscript experiments/qs6c1_s1.R selftest|s1a|s1b|s1c", call. = FALSE)
  }
  stage <- args[1]
  if (stage == "selftest") {
    if (!selftest(OUT_DIR)) quit(status = 1)
    return(invisible(NULL))
  }
  # refusals come before any package load or download
  check_choices(CHOICES)
  load_packages()
  if (stage == "s1b") require_s1a(OUT_DIR, CHOICES)
  if (stage == "s1c") require_s1b(OUT_DIR, CHOICES)
  ids <- read_ids()
  run <- switch(stage, s1a = stage_s1a, s1b = stage_s1b, s1c = stage_s1c)
  info <- c(run_info(CHOICES), list(md5_checked = TRUE))
  invisible(run(fetch_object, ids, CHOICES, OUT_DIR, info))
}

main(commandArgs(TRUE))
