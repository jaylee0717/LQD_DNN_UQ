#!/usr/bin/env Rscript
# Section 3.2, Simulation 1. Thin bridge to the AUTHOR'S DOR.est and cv.DOD.con.
# Usage: Rscript run_dorqf_native_sim1.R train.csv grid.csv out_dir author.R draws degrees seed fixed_degree
# The author R file itself is never overwritten. For pilot runs with draws != 2000,
# only the literal projection-draw count in a temporary sourced copy is changed.
args <- commandArgs(trailingOnly=TRUE)
if (length(args) != 8L) stop("Expected 8 arguments: train_csv grid_csv output_dir author_source draws degrees seed fixed_degree")
train_csv <- args[1]; grid_csv <- args[2]; outdir <- args[3]; author <- args[4]
num_draws <- as.integer(args[5]); degrees <- as.integer(strsplit(args[6], ",", fixed=TRUE)[[1]])
seed <- as.integer(args[7]); fixed_degree <- as.integer(args[8]) # -1 = CV
if (!file.exists(author)) stop("Author source not found: ", author)
if (num_draws < 20L) stop("Use at least 20 coefficient draws")
dir.create(outdir, recursive=TRUE, showWarnings=FALSE)
set.seed(seed)

# Keep authors' constrained estimator, FPCA sandwich covariance, and projection sampler.
# On a smoke test ONLY, change the number of *original* projected coefficient draws.
if (num_draws == 2000L) {
  source(author, local=FALSE)
} else {
  lines <- readLines(author, warn=FALSE)
  found <- grepl("sapply(1:2000,zgen)", lines, fixed=TRUE)
  if (sum(found) < 1L) stop("Author source changed; draw-count patch cannot be applied safely")
  lines[found] <- gsub("sapply(1:2000,zgen)", paste0("sapply(1:", num_draws, ",zgen)"), lines[found], fixed=TRUE)
  patched <- tempfile(fileext=".R")
  writeLines(lines, patched)
  source(patched, local=FALSE)
  unlink(patched)
}

P <- read.csv(grid_csv, check.names=FALSE)$p
D <- read.csv(train_csv, check.names=FALSE)
xc <- grep("^QX_", names(D), value=TRUE)
yc <- grep("^QY_", names(D), value=TRUE)
if (length(P) != length(xc) || length(P) != length(yc)) stop("Quantile grid / matrix width mismatch")
Qx <- as.matrix(D[,xc,drop=FALSE]); Qy <- as.matrix(D[,yc,drop=FALSE])
z <- matrix(D$z, ncol=1L)
if (any(!is.finite(Qx)) || any(!is.finite(Qy))) stop("Nonfinite training quantiles")
if (any(diff(P) <= 0)) stop("Invalid probability grid")
if (any(apply(Qx, 1, function(x) any(diff(x) <= 0)))) stop("Non-monotone X quantiles")
if (any(apply(Qy, 1, function(x) any(diff(x) <= 0)))) stop("Non-monotone Y quantiles")

start_cv <- proc.time()[[3]]
if (fixed_degree >= 0L) {
  nbest <- fixed_degree; cv_error <- NA_real_
} else {
  cv <- vapply(degrees, function(n1) {
    cat(sprintf("CV DORQF Bernstein degree %d\n",n1)); flush.console()
    cv.DOD.con(N1=n1, QYOtr=Qy, QxOtr=Qx, ztr=z, P=P)
  }, numeric(1))
  nbest <- degrees[which.min(cv)]; cv_error <- min(cv)
}
cv_seconds <- proc.time()[[3]] - start_cv
cat(sprintf("DORQF selected N1=%d, CV MSE=%.6g\n",nbest, cv_error))

df <- data.frame(id=seq_len(nrow(Qy)))
df$ztr <- z
df$QYOtr <- Qy
df$QxOtr <- Qx
start_fit <- proc.time()[[3]]
fit <- DOR.est(N1=nbest, df=df, P=P)
fit_seconds <- proc.time()[[3]] - start_fit
if (is.null(fit$betagenmat)) stop("DOR.est did not return betagenmat (required for native UQ)")
if (ncol(fit$betagenmat) != length(fit$betares)) stop("Projected coefficient widths do not match point estimate")
if (length(fit$betares) != 2*(nbest+1) + nbest) stop("Unexpected one-scalar DORQF coefficient ordering")

write.table(matrix(fit$betares,nrow=1), file=file.path(outdir,"beta_point.csv"),
            sep=",", row.names=FALSE, col.names=FALSE)
write.table(fit$betagenmat, file=file.path(outdir,"beta_draws.csv"),
            sep=",", row.names=FALSE, col.names=FALSE)
write.csv(data.frame(N1=nbest, cv_mse=cv_error, m1=fit$m1, m2=fit$m2,
                     cv_seconds=cv_seconds, fit_seconds=fit_seconds,
                     projection_draws=nrow(fit$betagenmat), n_train=nrow(Qy)),
          file=file.path(outdir,"fit_info.csv"), row.names=FALSE)
cat(sprintf("DORQF complete: %d projection draws, fit %.1f sec\n", nrow(fit$betagenmat),fit_seconds))
