#!/usr/bin/env Rscript
# Optional Section 3.2 adapter. Supply the separately obtained estimator via
# --r-author. This script reads its source and never writes to that file.
# The supplied estimator generates 2,000 draws. Leave --dorqf-draws at 2000.

fit_with_draws <- function(estimator, degree, data, grid) {
  # Instrument only a local copy. Preserve the estimator's environment, RNG,
  # computation and return value. The exit hook observes the existing matrix.
  saved <- new.env(parent = emptyenv())
  local_fit <- estimator
  body(local_fit) <- substitute({
    on.exit({
      if (exists("betagenmat", inherits = FALSE)) {
        assign("draws", betagenmat, envir = cache)
      }
    }, add = TRUE)
    original_body
  }, list(cache = saved, original_body = body(estimator)))

  result <- local_fit(N1 = degree, df = data, P = grid)
  if (!is.list(result)) stop("DOR.est did not return a list.")
  if (is.null(result[["betagenmat"]])) {
    if (is.null(saved$draws)) {
      stop("No projected draws found. Check the DOR.est version and local matrix name.")
    }
    result[["betagenmat"]] <- saved$draws
    message("Using the projected draws captured inside DOR.est.")
  } else {
    message("Using the projected draws returned by DOR.est.")
  }
  result
}

run_bridge <- function(args) {
  if (length(args) != 8L) {
    stop("Expected train CSV, grid CSV, output directory, R source, draw count, degrees, seed and fixed degree.")
  }
  dest <- args[3L]
  requested <- as.integer(args[5L])
  choices <- as.integer(strsplit(args[6L], ",", fixed = TRUE)[[1L]])
  degree <- as.integer(args[8L])
  if (is.na(requested) || requested < 20L) stop("Invalid draw count.")
  if (!file.exists(args[4L])) stop("Missing external estimator file.")
  set.seed(as.integer(args[7L]))
  external <- new.env(parent = globalenv())
  sys.source(args[4L], envir = external)
  if (!is.function(external$DOR.est)) stop("Expected DOR.est in the external R file.")

  grid <- read.csv(args[2L])[["p"]]
  input <- read.csv(args[1L], check.names = FALSE)
  if (!length(grid) || any(!is.finite(grid)) || any(diff(grid) <= 0)) stop("Invalid grid.")
  read_curves <- function(prefix) {
    q <- as.matrix(input[, startsWith(names(input), prefix), drop = FALSE])
    if (ncol(q) != length(grid) || any(!is.finite(q)) ||
        any(q[, -1L, drop = FALSE] <= q[, -ncol(q), drop = FALSE])) {
      stop("Invalid quantile matrix for ", prefix)
    }
    q
  }
  if (!nrow(input) || is.null(input[["z"]]) || any(!is.finite(input[["z"]]))) stop("Invalid z.")
  data <- data.frame(id = seq_len(nrow(input)))
  data$ztr <- matrix(input[["z"]], ncol = 1L)
  data$QYOtr <- read_curves("QY_")
  data$QxOtr <- read_curves("QX_")

  score <- NA_real_
  start <- proc.time()[["elapsed"]]
  if (degree == -1L) {
    if (!is.function(external$cv.DOD.con)) stop("Missing cv.DOD.con for degree selection.")
    errors <- vapply(choices, function(d) {
      external$cv.DOD.con(N1 = d, QYOtr = data$QYOtr, QxOtr = data$QxOtr,
                          ztr = data$ztr, P = grid)
    }, numeric(1))
    if (any(!is.finite(errors))) stop("Nonfinite cross-validation score.")
    degree <- choices[which.min(errors)]
    score <- min(errors)
  }
  cv_time <- proc.time()[["elapsed"]] - start
  start <- proc.time()[["elapsed"]]
  fit <- fit_with_draws(external$DOR.est, degree, data, grid)
  fit_time <- proc.time()[["elapsed"]] - start

  draws <- fit[["betagenmat"]]
  beta <- fit[["betares"]]
  if (!is.matrix(draws) || !is.numeric(draws) || !is.numeric(beta) ||
      length(beta) != 3L * degree + 2L || ncol(draws) != length(beta) ||
      any(!is.finite(beta)) || any(!is.finite(draws))) {
    stop("Unexpected coefficient dimensions or nonfinite estimates.")
  }
  if (nrow(draws) != requested) {
    stop("DOR.est produced ", nrow(draws), " draws. Set --dorqf-draws to that count.")
  }
  limits <- c(fit[["m1"]], fit[["m2"]])
  if (length(limits) != 2L || any(!is.finite(limits)) || diff(limits) <= 0) {
    stop("Invalid DORQF prediction support.")
  }
  dir.create(dest, recursive = TRUE, showWarnings = FALSE)
  save_matrix <- function(x, file) {
    write.table(x, file.path(dest, file), sep = ",", row.names = FALSE, col.names = FALSE)
  }
  save_matrix(matrix(beta, nrow = 1L), "beta_point.csv")
  save_matrix(draws, "beta_draws.csv")
  info <- data.frame(N1 = degree, cv_mse = score, m1 = limits[1L], m2 = limits[2L],
                     cv_seconds = cv_time, fit_seconds = fit_time,
                     projection_draws = nrow(draws), n_train = nrow(data))
  write.csv(info, file.path(dest, "fit_info.csv"), row.names = FALSE)
}

if (sys.nframe() == 0L) run_bridge(commandArgs(trailingOnly = TRUE))
