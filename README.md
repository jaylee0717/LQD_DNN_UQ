# Sections 3.1 and 3.2

Extract the archive into a new project directory. Keep `Simulations/`, `LQD_DNN/`, and `DORQF/` beside one another. Run commands from that directory. The Python scripts share modules, so copy the full tree when moving the study.

For Section 3.2, put your original `sourceDORgen.R` in `DORQF/` beside `dorqf.py`. Keep `run_dorqf_native_sim1.R` in `Simulations/` or put it in `DORQF/` too. Both R files are external to this archive. The runner resolves each file independently. Explicit `--r-bridge` and `--r-author` paths take priority, followed by `Simulations/` and then `DORQF/`. Use `--rscript` for a custom executable.

## Running the studies

Use your existing environment to preserve numerical behavior. The pilots used Python 3.12, NumPy 2, SciPy, pandas, Matplotlib, TensorFlow, Keras, and scikit-learn. KDEpy is optional for these studies. Keep its availability the same as for your previous runs to preserve the Section 3.2 integration path.

These quick checks skip model fitting. The explicit output folders keep the checks separate from earlier results.

```sh
python Simulations/run_section_3_1_simulations.py --data-only --output-dir checks/data31
python Simulations/run_section_3_1_timing.py --dry-run --output-dir checks/timing
python Simulations/run_section_3_2_simulations.py --data-only --output-dir checks/data32
```

For a full study use the corresponding command with your original flags and without the quick-check option. Defaults and output schemas are preserved. Use a fresh `--output-dir` for comparisons. The timing study resumes an existing compatible run. The simulation scripts can replace outputs in a reused directory.

| Entry point under Simulations/ | Default output |
| --- | --- |
| run_section_3_1_simulations.py | Results/section_3_1_results/ |
| run_section_3_1_timing.py | Simulations/section31_timing_results/ relative to the working directory |
| run_section_3_2_simulations.py | Simulations/section_3_2_three_scenarios_results/ |

The previous command using `run_section_3_2_three_scenarios_merged.py` forwards to the new Section 3.2 runner. The helper `Simulations/_project.py` supports `--source-dir` for an external copy of the supplied training code.

## Where the code lives

| Module | Responsibility |
| --- | --- |
| LQD_DNN/models.py | Original model definitions, unchanged |
| LQD_DNN/training.py | Formatting, centering, fitting and one grid search shared by tune_dnn and the original tune_hyperparameters interface |
| LQD_DNN/uncertainty.py | Raw MC dropout, predictive noise and coefficient intervals |
| LQD_DNN/transformations.py | PDF mixing, grid-based LQD conversion, centered quantiles and reconstruction with a caller-supplied correction |
| LQD_DNN/data_simulations.py | Original PDF generator, Section 3.1 mixture and timing generators, and Section 3.2 three-scenario generator |
| LQD_DNN/metrics.py | Coverage, interval scores, integrated errors and refit diagnostics |
| LQD_DNN/utils.py | Plotting and compatibility imports for existing metric callers |
| DORQF/dorqf.py | R exchange, basis derivatives, coefficient conversion and quantile evaluation |

## Reproducibility notes

- The search preserves each caller's grid order, seeds, loss handling, tie rules and model retention. The runners control tuning datasets, caching, refits and saved trial records.
- Section 3.1 estimates predictive noise after averaging the training draws. The timing study keeps its own per-pass noise calculation, normal coefficient bands and timer boundaries.
- The original Section 3.1 config note describes normal coefficient intervals. The supplied uncertainty function defaults to empirical quantiles for the main study. The original call and config output were preserved. For interpretation, use the empirical quantiles.
- Section 3.2 uses raw dropout draws for mean estimation. The DNN reconstruction adds half the noise variance before exponentiation. DORQF subtracts it after log differentiation.
- The original metric functions keep their integral scaling. The study metrics retain their grid-span normalization.

Small CPU TensorFlow runs compared both versions using a controlled clock. All 42 Section 3.1 files agreed after normalizing working-directory paths in six logs and configs. All 98 Section 3.2 files agreed using fixed test coefficients in place of the unavailable R estimator. Tests included tuning, fixed parameters, timing and resume, all three scenarios, and per-replication tuning. The full default studies and the external R estimator were not run. Wall times and nondeterministic hardware or library effects can vary.
