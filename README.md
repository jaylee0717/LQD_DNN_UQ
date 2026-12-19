# LQD-DNN-UQ

Simulation code for distribution-on-distribution regression using deep neural networks and the log quantile density (LQD) transformation. For a quantile function $Q$, the LQD is $\psi(p)=\log Q'(p)$. The model uses Monte Carlo dropout to quantify uncertainty in the estimated response and coefficient functions.

**Both simulation studies run in Python by default.** All data are generated locally. Only the optional [DORQF comparison](#optional-dorqf-comparison) in Section 3.2 requires R and the original authors’ estimator.

## Quick start

Run all commands from the repository root, the directory containing `requirements.txt`, `Simulations/`, and `LQD_DNN/`. The Python examples use a fresh Python 3.12 environment.

```sh
conda create -n lqd-dnn python=3.12 -y
conda activate lqd-dnn
python -m pip install -r requirements.txt
python smoke_test.py
```

The smoke test fits small models, checks the timing code, and runs all three Section 3.2 scenarios. It uses a temporary directory and removes the outputs when it finishes. A `SKIP` message for paired estimation is expected when running without R.

For a short run that **keeps the results**, use the following command. It skips tuning and fits for one epoch, so the output is useful for checking the workflow only.

```sh
python Simulations/run_section_3_2_simulations.py --scenarios common --n-values 200 --replications 1 --no-tune --epochs 1 --mc-passes 20 --output-dir checks/first_run
```

Open `checks/first_run/results_by_run.csv` for the metrics and `checks/first_run/common/N_200/mean_estimation_intervals.png` for an example fit.

For a data check without fitting, run either simulation script with `--data-only` and a separate `--output-dir`. Append `--help` to any runner to see its available options.

## Run the simulation studies

The commands below set the sample sizes and replication counts used in the study. The full runs include hyperparameter tuning. Use a fresh output directory for each experiment because rerunning a simulation can overwrite previous results.

### Section 3.1 — Parameter sensitivity

```sh
python Simulations/run_section_3_1_simulations.py --replications 50 --output-dir Results/section_3_1
```

Each sweep varies one parameter and holds the other two at their baseline values. The script defaults to three replications per condition. The command above produces 450 rows across the three sweeps.

| Parameter | Values | Baseline |
| --- | --- | --- |
| Sample size | 200, 500, 1,000 | 500 |
| Observation noise standard deviation | 0.05, 0.10, 0.20 | 0.10 |
| Gaussian process length scale for the coefficient curves | 0.1, 0.2, 0.4 | 0.2 |

The main study uses three distributional predictors, 100 quantile levels, and 100 dropout passes. The pointwise 95% intervals for the mean response and coefficient functions use empirical dropout percentiles. Predictive intervals also include estimated observation noise. The generated `config.json` note incorrectly describes the coefficient intervals as normal approximations.

### Section 3.1 — Computation time

```sh
python Simulations/run_section_3_1_timing.py --output-dir Results/timing
```

The default timing grid crosses five sample sizes with five quantile grid sizes and runs 20 replications per combination. Add `--dry-run` to inspect the 500-fit plan before training. The timing script resumes compatible runs in the same directory. It records fitting and uncertainty calculations separately in `timings_by_run.csv` and `summary_timing.csv`.

### Section 3.2 — Three scenarios

```sh
python Simulations/run_section_3_2_simulations.py --scenarios common,lqd,quantile --n-values 500 --replications 50 --output-dir Results/section_3_2_dnn
```

This fits the DNN on 300 simulated datasets, with one row per replication and condition. The explicit sample sizes exclude the runner’s additional default of 1,000. The `--dnn-only` flag is optional.

| Scenario | How the response is generated |
| --- | --- |
| `common` | The mean response quantile is 0.85 times the predictor quantile. |
| `lqd` | The conditional mean LQD is linear in the scalar predictor and predictor LQD, with coefficients that vary by quantile level. |
| `quantile` | The conditional mean quantile includes a nonlinear effect of the predictor quantile. |

The target is the conditional mean LQD, $E[\log Q'_Y(p)\mid X,z]$. The reported 95% intervals quantify uncertainty in that mean. Section 3.2 uses 500 dropout passes and evaluates centered quantiles separately.

## Optional DORQF comparison

The paired run fits both methods using the same 80/20 training and test split for each replication. It requires two R files.

| File | Where it comes from |
| --- | --- |
| [DORQF/dorqf_bridge.R](DORQF/dorqf_bridge.R) | Included adapter between the Python runner and the R estimator. |
| `sourceDORgen.R` | Obtain separately from the [DORQF authors](https://doi.org/10.1080/01621459.2025.2460232). This repository does not redistribute their implementation. |

Install R and make `Rscript` available in your terminal. Then run the package installer from the repository root.

```sh
Rscript --version
Rscript install_R_packages.R
```

The installer checks `Matrix`, `MASS`, `quadprog`, `caret`, `restriktor`, and `refund`, installs missing packages, and prints their versions.

The commands below assume the external estimator is in a folder named `Private` **beside the repository folder**. Replace `"../Private/sourceDORgen.R"` with the actual path to your copy. If you keep it locally inside `DORQF/`, use `"DORQF/sourceDORgen.R"` instead. Keep the third-party file out of version control.

On Windows, verify both paths in PowerShell. Both commands should print `True`.

```powershell
Test-Path -LiteralPath "DORQF/dorqf_bridge.R" -PathType Leaf
Test-Path -LiteralPath "../Private/sourceDORgen.R" -PathType Leaf
```

First test one paired fit. The smoke test uses `--with-r`.

```sh
python smoke_test.py --with-r --r-bridge DORQF/dorqf_bridge.R --r-author "../Private/sourceDORgen.R"
```

For the full comparison, the simulation runner uses `--with-dorqf`. Pass `--r-bridge` explicitly to select the included adapter. The paired run also fits the DNN, so you can skip the separate DNN-only run if you want both models.

```sh
python Simulations/run_section_3_2_simulations.py --with-dorqf --r-bridge DORQF/dorqf_bridge.R --r-author "../Private/sourceDORgen.R" --scenarios common,lqd,quantile --n-values 500 --replications 50 --output-dir Results/section_3_2_paired
```

The external script must define `cv.DOD.con()` and `DOR.est()`. The bridge uses the projected coefficient draws returned by `DOR.est()` when available. Otherwise it captures the local `betagenmat` matrix as an in-memory copy of the function exits. It leaves the source file unchanged. Keep `--dorqf-draws` at 2,000 for this implementation. By default, Python selects 500 of those draws without replacement to evaluate the intervals.

If the runner cannot find a file, check both paths from the repository root. If `Rscript` is outside your system path, pass its full executable path with `--rscript`. If R starts but the fit fails, inspect `r_log.txt` in the affected replication directory. A missing `betagenmat` error can indicate an incompatible version of the estimator.

## Reading the results

| Output | Contents |
| --- | --- |
| `config.json` | Simulation settings, seed, and paths for the run |
| `results_by_run.csv` | One row per condition and replication for each fitted model |
| `summary_by_condition.csv` | Means, standard deviations, and standard errors by condition |
| `hyperparameter_tuning.csv` and `hyperparameter_trials.csv` | Section 3.1 selections and candidate scores when tuning is enabled |
| `dnn_tuning_by_condition.csv` and `dnn_tuning_trials.csv` | Section 3.2 selections and candidate scores under default tuning |

Mean integrated squared error for the conditional mean LQD appears as `y_mu_mise` in Section 3.1 and `mu_mise` in Section 3.2. For paired comparisons, match rows by `scenario`, `n`, and `rep`, then compare the two `model` values. A complete paired run has 600 rows.

## Reproducibility

- Both studies tune depth, dropout, and L2 regularization on separately generated data. Section 3.1 reuses the selection for identical baseline conditions. Section 3.2 tunes once per scenario and sample size by default.
- Default seeds are `42` for Section 3.1, `137` for timing, and `20261018` for Section 3.2. Preserve the order `common,lqd,quantile` for direct replication comparisons because the scenario index enters the seed.
- Record the software versions, hardware, and external estimator revision alongside the results. Numerical values and execution times can vary across environments. Review configuration files for local paths before sharing them.

## Code organization

| Directory | Contents |
| --- | --- |
| [Simulations/](Simulations/) | Section 3.1 and 3.2 runners, timing study, and shared module loader |
| [LQD_DNN/](LQD_DNN/) | Simulation generators, LQD transformations, model definitions, training, tuning, uncertainty estimates, and metrics |
| [DORQF/](DORQF/) | R adapter and Python functions for converting the fitted quantile model to the LQD scale |

## DORQF reference

Ghosal, R., Ghosh, S. K., Schrack, J. A., & Zipunnikov, V. (2025). [Distributional Outcome Regression via Quantile Functions and its Application to Modelling Continuously Monitored Heart Rate and Physical Activity](https://doi.org/10.1080/01621459.2025.2460232). *Journal of the American Statistical Association*, 120(551), 1347–1359.
