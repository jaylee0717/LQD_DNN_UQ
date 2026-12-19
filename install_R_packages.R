# Run with Rscript install_R_packages.R from the project root.
# Use a writable R library. Existing packages are kept when they load successfully.
packages <- c("Matrix", "MASS", "quadprog", "caret", "restriktor", "refund")
missing_packages <- function() {
  packages[!vapply(packages, requireNamespace, logical(1), quietly = TRUE)]
}
needed <- missing_packages()
if (length(needed)) {
  install.packages(needed, repos = "https://cloud.r-project.org")
}
needed <- missing_packages()
if (length(needed)) {
  stop("Could not load ", paste(needed, collapse = ", "),
       ". Check installation output, your R version and the library path.")
}
cat(R.version.string, "\n")
for (pkg in packages) {
  cat(pkg, as.character(packageVersion(pkg)), "\n")
}
