#!/usr/bin/env python3
"""Section 3.1: Dist-Dist DNN LQD simulation experiments.

One-factor-at-a-time sweeps of:
    1. sample size N,
    2. LQD observation-noise standard deviation sigma,
    3. GP length scale ell for coefficient curves alpha_m(p).

Model, fitting, and uncertainty calculations reuse your project modules:
    Dist-Dist DFN/
      Simulations/run_section_3_1_simulations.py
      LQD_DNN/models.py
      LQD_DNN/training.py
      LQD_DNN/uncertainty.py

Data generation follows data_simulations.py (3-6 component normal-mixture PDFs
by default, or optional skew-normal mixtures, LQD transform, RBF-GP alpha
curves, concurrent linear response with gridwise Gaussian noise).

Y bands:
    epistemic: empirical 2.5/97.5 percentiles of MC dropout predictions;
    predictive: project's get_uq_for_y_predictions, which adds estimated
                independent gridwise Gaussian residual noise.
Alpha bands:
    pointwise MC-dropout quantiles from the supplied get_uq_for_alphas default.

Hyperparameter tuning (ON by default): one independent tuning dataset for each
unique (N, sigma, ell), not used in evaluation replications. Choose depth,
dropout and L2 by the minimum validation loss from training.train_model,
which uses early stopping and a validation split. Cache the identical baseline
condition shared across the three sweeps. Evaluation datasets never affect
selection. Use --no-tune to revert to fixed parameters.

Outputs (by default in Results/section_3_1_results/):
    hyperparameter_tuning.csv  selected hyperparameters, validation loss,
                               one-off tuning time and cache status
    hyperparameter_trials.csv  every candidate's validation score and time
    results_by_run.csv         per replicate metrics and wall-clock seconds
    summary_by_condition.csv   mean, SD and SE by sweep condition
    summary_panels.png         overview of accuracy, coverage, and timing
    curves/*.png               Y and alpha recovery (representative replicates)
    curves/*.npz               curves used to make the corresponding figures
    config.json                settings and interpretation

Dependencies: numpy, scipy, pandas, matplotlib, tensorflow, keras, scikit-learn.
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Resolve the project beside this script even when launched from another directory.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from LQD_DNN.data_simulations import simulate_pdf_mixture
from LQD_DNN.metrics import band_stats, integral_mse

from Simulations._project import load_models


@dataclass(frozen=True)
class Condition:
    study: str
    value: float
    n: int
    sigma: float
    length_scale: float

    @property
    def slug(self) -> str:
        val = format(self.value, ".6g").replace(".", "p")
        return f"{self.study}_{val}"


def parse_numbers(raw: str, cast):
    vals = [cast(x.strip()) for x in raw.split(",") if x.strip()]
    if not vals:
        raise argparse.ArgumentTypeError("Expected comma-separated values")
    return vals


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    script_dir = Path(__file__).resolve().parent
    add = parser.add_argument
    add("--output-dir", type=Path, default=script_dir.parent / "Results/section_3_1_results",
        help="Results directory (default: Results/section_3_1_results)")
    add("--source-dir", type=Path, default=script_dir.parent / "LQD_DNN",
        help="Directory containing models.py, training.py, uncertainty.py "
             "(default: sibling LQD_DNN/ directory)")
    add("--replications", type=int, default=3,
        help="Independent simulation repeats per condition (recommend 30-50+ for publication)")
    add("--n-values", default="200,500,1000", help="Sweep total N")
    add("--sigma-values", default="0.05,0.1,0.2", help="Sweep gridwise noise SD")
    add("--length-values", default="0.1,0.2,0.4", help="Sweep coefficient GP length scale")
    add("--baseline-n", type=int, default=500)
    add("--baseline-sigma", type=float, default=0.1)
    add("--baseline-length", type=float, default=0.2)
    add("--m", type=int, default=3, help="Number of LQD predictors (default: 3)")
    add("--k", type=int, default=100, help="Quantile grid size (default: 100)")
    add("--pdf-family", choices=("normal", "skew-normal"), default="normal",
        help="Predictor component family: Gaussian mixture (default) "
             "or original skew-normal mixture")
    add("--eps", type=float, default=0.001, help="Quantile endpoint trimming")
    add("--z-min", type=float, default=-6.)
    add("--z-max", type=float, default=6.)
    add("--n-z", type=int, default=400, help="Grid size used to generate PDFs")
    add("--density-mix", type=float, default=0.1,
        help="Uniform density mixing fraction, support-width corrected")

    add("--test-fraction", type=float, default=0.2)
    add("--hidden-dim", type=int, default=128)
    add("--depth", type=int, default=3)
    add("--activation", default="relu")
    add("--dropout", type=float, default=0.15, help="Fixed dropout when --no-tune is used")
    add("--l2", type=float, default=1e-6, help="Fixed L2 regularization when --no-tune is used")

    toggle = parser.add_mutually_exclusive_group()
    toggle.add_argument("--tune", dest="tune", action="store_true", default=True,
                        help="Tune once per distinct DGP condition (default)")
    toggle.add_argument("--no-tune", dest="tune", action="store_false",
                        help="Use --depth, --dropout and --l2 for all replications")
    add("--tuning-depths", default="3,4, 5", help="Depths for validation search (default: 3,4,5)")
    add("--tuning-dropouts", default="0.1,0.15,0.2", help="Dropout rates for validation search")
    add("--tuning-l2", default="1e-5,1e-6", help="L2 penalties for validation search")
    add("--tuning-epochs", type=int, default=200, help="Maximum epochs for each tuning candidate")
    add("--tuning-patience", type=int, default=15, help="Early stopping patience during tuning")
    add("--tuning-replicate", type=int, default=1000003,
        help="Dedicated RNG replicate index, disjoint from evaluated replicates")

    add("--epochs", type=int, default=300)
    add("--batch-size", type=int, default=64)
    add("--patience", type=int, default=20)
    add("--mc-passes", type=int, default=100)
    add("--seed", type=int, default=42)
    add("--example-subjects", type=int, default=3)
    add("--plot-replicates", type=int, default=1,
        help="Number of replicate plots to save PER condition (0 disables)")
    add("--data-only", action="store_true", help="Smoke test DGP/plots only; does not import TensorFlow")

    args = parser.parse_args()
    args.n_values = parse_numbers(args.n_values, int)
    args.sigma_values = parse_numbers(args.sigma_values, float)
    args.length_values = parse_numbers(args.length_values, float)
    args.tuning_depths = parse_numbers(args.tuning_depths, int)
    args.tuning_dropouts = parse_numbers(args.tuning_dropouts, float)
    args.tuning_l2 = parse_numbers(args.tuning_l2, float)
    if args.replications < 1 or args.baseline_n < 10 or min(args.n_values) < 10:
        parser.error("Need at least one replicate and N >= 10")
    if args.k < 5 or args.m < 1 or args.n_z < 20:
        parser.error("Need K>=5, M>=1, n_z>=20")
    if not (0 <= args.density_mix < 1) or not (0 < args.test_fraction < 0.5):
        parser.error("Require 0 <= density-mix < 1 and 0 < test-fraction < 0.5")
    if not (0 < args.eps < 0.5) or args.z_min >= args.z_max:
        parser.error("Invalid support or quantile trimming")
    if min(args.sigma_values) < 0 or args.baseline_sigma < 0 or min(args.length_values) <= 0:
        parser.error("Noise SD must be nonnegative and length scale must be positive")
    if args.tuning_replicate < 0:
        parser.error("Tuning-replicate seed must be nonnegative")
    if args.mc_passes < 10 and not args.data_only:
        parser.error("Use at least 10 MC passes")
    if (args.epochs < 1 or args.patience < 1 or args.batch_size < 1 or
        args.tuning_epochs < 1 or args.tuning_patience < 1 or
        args.tuning_replicate < args.replications):
        parser.error("Epochs, patience, batch size must be positive and "
                     "tuning-replicate must be >= replications")
    if (min(args.tuning_depths) < 1 or
        not all(0 <= q < 1 for q in args.tuning_dropouts) or
        min(args.tuning_l2) < 0):
        parser.error("Tuning depths must be >=1, dropout in [0,1), L2 >=0")
    return args


def conditions(args):
    # Repeat the baseline in each panel but share its tuning result.
    return (
        [Condition("N", float(n), n, args.baseline_sigma, args.baseline_length)
         for n in args.n_values] +
        [Condition("sigma", float(s), args.baseline_n, s, args.baseline_length)
         for s in args.sigma_values] +
        [Condition("length_scale", float(ell), args.baseline_n, args.baseline_sigma, ell)
         for ell in args.length_values]
    )


def generate_data(condition, args, replicate):
    return simulate_pdf_mixture(
        condition.n, condition.sigma, condition.length_scale,
        seed=args.seed, replicate=replicate, m=args.m, k=args.k, eps=args.eps,
        z_min=args.z_min, z_max=args.z_max, n_z=args.n_z,
        pdf_family=args.pdf_family, density_mix=args.density_mix,
    )


def plot_uncertainty(p, subset, y_hat, mu_hat, y_ep_lo, y_ep_hi, y_pi_lo,
                     y_pi_hi, alpha_true, alpha_mean, alpha_lo, alpha_hi,
                     title, destination, count):
    """One figure per condition: test Y curves above, each alpha_m below."""
    n_examples = min(count, len(subset["y_test"]))
    cols = max(len(alpha_true), n_examples)
    fig, axes = plt.subplots(2, cols, figsize=(4.7 * cols, 8.2), squeeze=False,
                             constrained_layout=True)
    for i in range(n_examples):
        ax = axes[0, i]
        ax.plot(p, subset["mu_test"][i], linewidth=1.8, label="True conditional mean LQD")
        ax.plot(p, subset["y_test"][i], color="blue", linewidth=1.8, label="True test LQD")
        ax.plot(p, y_hat[i], color="red", linestyle="--", linewidth=2, label="Predicted mean LQD")
        ax.fill_between(p, y_pi_lo[i], y_pi_hi[i], color="salmon", alpha=0.25,
                        label="95% predictive interval")
        ax.set_title(f"Y: test subject {i + 1}")

    for m, truth in enumerate(alpha_true):
        ax = axes[1, m]
        ax.plot(p, truth, linewidth=2, label="True alpha")
        ax.plot(p, alpha_mean[m], linestyle="--", linewidth=1.8, label="MC dropout alpha hat")
        ax.fill_between(p, alpha_lo[m], alpha_hi[m], alpha=.23, label="Approx. 95% pointwise band")
        ax.axhline(0, linewidth=.65, alpha=.5)
        ax.set_title(f"Coefficient alpha_{m+1}(p)")

    for row, used, ylabel in ((axes[0], n_examples, "LQD"), (axes[1], len(alpha_true), "Coefficient")):
        for i, ax in enumerate(row):
            if i >= used:
                ax.axis("off")
            elif i == 0:
                ax.legend(fontsize=8, loc="best")
            ax.set_xlabel("Quantile p")
            ax.set_ylabel(ylabel)
            ax.grid(alpha=.18)

    fig.suptitle(title, fontsize=13)
    fig.savefig(destination, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_dgp(p, X, y, alpha, output):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.3), constrained_layout=True)
    for i in range(min(20, len(X))):
        axes[0].plot(p, X[i, 0], linewidth=.8, alpha=.65)
        axes[1].plot(p, y[i], linewidth=.8, alpha=.65)
    for m in range(len(alpha)):
        axes[2].plot(p, alpha[m], linewidth=2, label=f"alpha_{m+1}")
    axes[0].set_title("Generated predictor LQDs")
    axes[1].set_title("Generated response LQDs")
    axes[2].set_title("True GP coefficient curves")
    axes[2].legend()
    for a in axes:
        a.set_xlabel("p")
        a.grid(alpha=.2)
    fig.savefig(output, dpi=180)
    plt.close(fig)


def plot_summary(summary, output):
    metrics = [
        ("y_mu_mise", "Y mean integrated squared error"),
        ("y_predictive_coverage", "Y predictive pointwise coverage"),
        ("alpha_mise", "Alpha integrated squared error"),
        ("time_total_s", "Total runtime (seconds)"),
    ]
    studies = [("N", "Total sample size N"),
               ("sigma", "Observation noise SD"),
               ("length_scale", "Alpha GP length scale")]
    fig, axes = plt.subplots(3, 4, figsize=(17, 11), constrained_layout=True)
    for row, (study, xlabel) in enumerate(studies):
        part = summary.loc[summary.study == study].sort_values("value")
        x = part["value"].to_numpy()
        for col, (metric, ylabel) in enumerate(metrics):
            ax = axes[row, col]
            mean = part[f"{metric}_mean"].to_numpy()
            se = part[f"{metric}_se"].to_numpy()
            ax.errorbar(x, mean, yerr=se, marker="o", capsize=3)
            if metric == "y_predictive_coverage":
                ax.axhline(.95, linestyle="--", linewidth=1, alpha=.55)
                ax.set_ylim(0, 1)
            ax.set_title(ylabel)
            ax.set_xlabel(xlabel)
            ax.grid(alpha=.18)
    fig.suptitle("Section 3.1 parameter sensitivity (mean +/- 1 SE)", fontsize=15)
    fig.savefig(output, dpi=180, bbox_inches="tight")
    plt.close(fig)


def summarize(df):
    metrics = [c for c in df.columns if c.startswith(("y_", "alpha_", "time_"))]
    fields = ["study", "value", "N", "sigma", "length_scale"]
    grouped = df.groupby(fields, sort=False)
    chunks = []
    for key, part in grouped:
        row = dict(zip(fields, key))
        row["repetitions"] = len(part)
        for name in metrics:
            arr = part[name].to_numpy(dtype=float)
            row[f"{name}_mean"] = float(np.mean(arr))
            row[f"{name}_sd"] = float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.
            row[f"{name}_se"] = row[f"{name}_sd"] / np.sqrt(len(arr))
        chunks.append(row)
    return pd.DataFrame(chunks)


HP_FIELDS = ("depth", "dropout", "l2")


def fixed_hyperparameters(args):
    return {key: getattr(args, key) for key in HP_FIELDS}


def tuning_record(cond, chosen, candidates=0, score=np.nan, data_s=0., total_s=0.):
    return dict(study=cond.study, value=cond.value, N=cond.n, sigma=cond.sigma,
                length_scale=cond.length_scale, tune_enabled=bool(candidates),
                reused_from="", tuning_cache_hit=False, tuning_candidates=candidates,
                best_validation_mse=score, time_tuning_data_s=data_s, time_tuning_s=total_s,
                **chosen)


def condition_key(cond):
    return (int(cond.n), float(cond.sigma), float(cond.length_scale))


def tune_condition(cond, args, training, outdir):
    """Select by validation loss on a separate dataset using the same fit as evaluation."""
    tuning_start = time.perf_counter()
    p, X, y, truth_mu, _ = generate_data(cond, args, args.tuning_replicate)
    subset = training.split_center_and_format(
        p, X, y, truth_mu, args.test_fraction,
        seed=args.seed + args.tuning_replicate * 91001 + 19,
    )
    time_tuning_data = time.perf_counter() - tuning_start
    count = len(args.tuning_depths) * len(args.tuning_dropouts) * len(args.tuning_l2)
    print(f"[TUNE] {cond.slug}: {count} models on a separate N={cond.n} dataset", flush=True)
    log = outdir / "hyperparameter_trials.csv"

    def log_trial(j, trial, epochs, elapsed):
        depth, dropout, l2 = trial["depth"], trial["dropout_p"], trial["l2_reg"]
        score = trial["val_loss"]
        row = dict(N=cond.n, sigma=cond.sigma, length_scale=cond.length_scale,
                   study=cond.study, value=cond.value, candidate=j + 1,
                   depth=depth, dropout=dropout, l2=l2, activation=args.activation,
                   hidden_dim=args.hidden_dim, best_validation_mse=score,
                   epochs_run=epochs, time_candidate_s=elapsed)
        pd.DataFrame.from_records([row]).to_csv(log, index=False, mode="a", header=not log.exists())
        print(f"[TUNE {j+1:02d}/{count}] {cond.slug} "
              f"depth={depth} dropout={dropout:g} l2={l2:g} "
              f"val={score:.6g} time={elapsed:.1f}s", flush=True)

    params, trials, _ = training.tune_dnn(
        subset["train_inputs"], subset["train_y"], depths=args.tuning_depths,
        dropouts=args.tuning_dropouts, l2s=args.tuning_l2, activation=args.activation,
        seed=args.seed + args.tuning_replicate, seed_step=100003, hidden_dim=args.hidden_dim,
        max_epochs=args.tuning_epochs, patience=args.tuning_patience, batch_size=args.batch_size,
        ignore_nan=True, on_trial=log_trial,
    )
    tuning_time = time.perf_counter() - tuning_start
    chosen = dict(depth=params["depth"], dropout=params["dropout_p"], l2=params["l2_reg"])
    best_score = min(t["val_loss"] for t in trials)
    record = tuning_record(cond, chosen, count, best_score, time_tuning_data, tuning_time)
    print(f"[TUNE SELECTED] {cond.slug}: {chosen} "
          f"| validation MSE={best_score:.6g} "
          f"| one-off time={tuning_time:.1f}s", flush=True)
    return chosen, record


def run_condition(cond, rep, args, training, uq, tf, outdir, selected, tuning_info):
    start = time.perf_counter()
    p, X, y, truth_mu, alpha_true = generate_data(cond, args, rep)
    time_data = time.perf_counter() - start
    subset = training.split_center_and_format(p, X, y, truth_mu,
        args.test_fraction, seed=args.seed + 91001 * rep + 19)
    time_preproc = time.perf_counter() - start - time_data

    tf.keras.utils.set_random_seed(args.seed + 97003 * rep + 73)
    train_start = time.perf_counter()
    model, extractor, history = training.train_model(
        subset["train_inputs"], subset["train_y"], dropout_p=selected["dropout"],
        l2_reg=selected["l2"], activation=args.activation, depth=selected["depth"],
        mc=True, hidden_dim=args.hidden_dim, max_epochs=args.epochs,
        batch_size=args.batch_size, patience=args.patience, verbose=0,
    )
    time_train = time.perf_counter() - train_start

    uq_y_start = time.perf_counter()
    (y_centered_hat, y_centered_pi_lo, y_centered_pi_hi,
     mc_y, total_y) = uq.get_uq_for_y_predictions(
         model, args.k, subset["train_inputs"], subset["test_inputs"],
         subset["train_y"], subset["test_y"],
         band_type="quantile", num_passes=args.mc_passes)
    y_shift = subset["ymean"][None, :]
    y_hat = y_centered_hat + y_shift
    pi_lo = y_centered_pi_lo + y_shift
    pi_hi = y_centered_pi_hi + y_shift
    ep_lo = np.percentile(mc_y, 2.5, axis=0) + y_shift
    ep_hi = np.percentile(mc_y, 97.5, axis=0) + y_shift
    time_uq_y = time.perf_counter() - uq_y_start

    uq_a_start = time.perf_counter()
    a_p, alpha_res = uq.get_uq_for_alphas(
        extractor, args.k, args.m, dummy_pk=p.reshape(1, args.k, 1),
        num_passes=args.mc_passes)
    if not np.allclose(p, a_p):
        raise RuntimeError("Alpha UQ returned a different quantile grid")
    alpha_mean, alpha_lo, alpha_hi = (
        np.stack([alpha_res[f"covariate_{m+1}"][field] for m in range(args.m)])
        for field in ("mean", "lower", "upper")
    )
    time_uq_alpha = time.perf_counter() - uq_a_start
    time_total = time.perf_counter() - start

    result = dict(study=cond.study, value=cond.value, replicate=rep,
                  N=cond.n, sigma=cond.sigma, length_scale=cond.length_scale,
                  train_n=len(subset["train_idx"]), test_n=len(subset["test_idx"]),
                  epochs_run=len(history.history.get("loss", [])),
                  tuned=bool(args.tune),
                  **{f"selected_{k}": selected[k] for k in HP_FIELDS},
                  best_tuning_validation_mse=tuning_info["best_validation_mse"],
                  time_tuning_once_s=tuning_info["time_tuning_s"],
                  time_tuning_marginal_s=(
                      0.0 if tuning_info["tuning_cache_hit"]
                      else tuning_info["time_tuning_s"]),
                  y_mu_mise=integral_mse(y_hat, subset["mu_test"], p),
                  y_observed_mise=integral_mse(y_hat, subset["y_test"], p),
                  alpha_mise=integral_mse(alpha_mean, alpha_true, p),
                  time_data_s=time_data, time_preprocess_s=time_preproc,
                  time_train_s=time_train, time_uq_y_s=time_uq_y,
                  time_uq_alpha_s=time_uq_alpha, time_total_s=time_total)
    for key, truth, low, high in (
        ("y_epistemic", subset["mu_test"], ep_lo, ep_hi),
        ("y_predictive", subset["y_test"], pi_lo, pi_hi),
        ("alpha", alpha_true, alpha_lo, alpha_hi),
    ):
        stats = band_stats(truth, low, high)
        result.update({f"{key}_{k}": v for k, v in stats.items()})

    if rep < args.plot_replicates:
        path = outdir / "curves" / f"{cond.slug}_rep{rep+1:02d}"
        plot_uncertainty(p, subset, y_hat, subset["mu_test"], ep_lo, ep_hi,
            pi_lo, pi_hi, alpha_true, alpha_mean, alpha_lo, alpha_hi,
            title=f"{cond.study} = {cond.value:g}; N={cond.n}, "
                  f"sigma={cond.sigma:g}, ell={cond.length_scale:g}, rep={rep+1}",
            destination=path.with_suffix(".png"), count=args.example_subjects)
        np.savez_compressed(path.with_suffix(".npz"),
            p=p, y_true=subset["y_test"], y_true_mean=subset["mu_test"],
            y_pred_mean=y_hat, y_epistemic_lower=ep_lo,
            y_epistemic_upper=ep_hi, y_predictive_lower=pi_lo,
            y_predictive_upper=pi_hi, alpha_true=alpha_true,
            alpha_mean=alpha_mean, alpha_lower=alpha_lo, alpha_upper=alpha_hi)

    result["time_tuning_amortized_s"] = result["time_tuning_marginal_s"] / args.replications
    result["time_total_amortized_s"] = time_total + result["time_tuning_amortized_s"]
    del model, extractor, history, mc_y, total_y
    tf.keras.backend.clear_session()
    gc.collect()
    return result


def select_parameters(cond, args, training, outdir, cache):
    key = condition_key(cond)
    if key in cache:
        chosen, record = cache[key]
        origin = record["study"] + "_" + format(record["value"], ".6g")
        info = dict(record, study=cond.study, value=cond.value, reused_from=origin, tuning_cache_hit=True)
        print(f"[TUNE CACHED] {cond.slug}: {chosen}", flush=True)
        return chosen, info
    if args.tune:
        chosen, info = tune_condition(cond, args, training, outdir)
    else:
        chosen = fixed_hyperparameters(args)
        info = tuning_record(cond, chosen)
    cache[key] = (chosen, info)
    return chosen, info


def prepare_output(args):
    outdir = args.output_dir.resolve()
    outdir.mkdir(parents=True, exist_ok=True)
    (outdir / "curves").mkdir(exist_ok=True)
    cfg = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    cfg["note"] = (
        "Sweeps are one-factor-at-a-time, with common innovations per replicate. "
        "Y epistemic bands use dropout only; Y predictive bands additionally "
        "include an estimated independent normal residual at each quantile; "
        "alpha bands are pointwise MC-dropout normal approximations. "
        "No simultaneous-curve coverage claims. Results are LQD-space metrics. "
        "PDFs use the selected pdf_family (normal by default; skew-normal "
        "optional), with 3-6 components per density. "
        "Uniform mixing uses 1/(z_max-z_min). "
        "When enabled, hyperparameters are selected ONCE for each distinct DGP "
        "using a separate generated tuning dataset, validation_split=0.2 "
        "within the representative dataset's training subset, and the "
        "minimum validation MSE. Identical baseline conditions share a cache. "
        "Per-replication time_total_s excludes one-time hyperparameter tuning; "
        "time_total_amortized_s adds the tuning cost divided by replications "
        "only for the first condition using each cached selection."
    )
    (outdir / "config.json").write_text(json.dumps(cfg, indent=2))
    return outdir


def main():
    args = parse_args()
    outdir = prepare_output(args)

    if args.data_only:
        cond = Condition("baseline", args.baseline_n, args.baseline_n,
                         args.baseline_sigma, args.baseline_length)
        p, X, y, truth_mu, alpha = generate_data(cond, args, 0)
        plot_dgp(p, X, y, alpha, outdir / "dgp_diagnostic.png")
        np.savez_compressed(outdir / "dgp_diagnostic.npz",
                            p=p, X=X, y=y, y_true_mean=truth_mu, alpha=alpha)
        print(f"DGP validated: X={X.shape}, y={y.shape}, alpha={alpha.shape}")
        print(f"Data-only diagnostic saved to {outdir}")
        return

    training, uncertainty, tf = load_models(args.source_dir, predictive=True)
    experiment_conditions = conditions(args)
    records = []
    hyperparameter_records = []
    tuning_cache = {}
    trial_log = outdir / "hyperparameter_trials.csv"
    if trial_log.exists():
        trial_log.unlink()
    unique_dgps = len({condition_key(c) for c in experiment_conditions})
    n_grid = (len(args.tuning_depths) * len(args.tuning_dropouts) *
              len(args.tuning_l2))
    print(f"Running {len(experiment_conditions)} sweep conditions x "
          f"{args.replications} replications = "
          f"{len(experiment_conditions)*args.replications} evaluation fits. "
          f"Tuning: {'ON' if args.tune else 'OFF'}, "
          f"{unique_dgps} distinct DGPs x {n_grid} candidates. ", flush=True)
    for cond in experiment_conditions:
        chosen, tuning_info = select_parameters(cond, args, training, outdir, tuning_cache)
        hyperparameter_records.append(tuning_info)
        pd.DataFrame.from_records(hyperparameter_records).to_csv(
            outdir / "hyperparameter_tuning.csv", index=False)
        for rep in range(args.replications):
            label = f"{cond.study}={cond.value:g} rep {rep+1}/{args.replications}"
            print(f"[START] {label}", flush=True)
            row = run_condition(cond, rep, args, training, uncertainty,
                                tf, outdir, chosen, tuning_info)
            records.append(row)
            pd.DataFrame.from_records(records).to_csv(outdir / "results_by_run.csv",
                                                       index=False)
            print(f"[DONE] {label} | Y(mean) MISE={row['y_mu_mise']:.5f} "
                  f"| alpha MISE={row['alpha_mise']:.5f} "
                  f"| Y predictive coverage={row['y_predictive_coverage']:.3f} "
                  f"| seconds={row['time_total_s']:.1f}", flush=True)

    summary = summarize(pd.DataFrame.from_records(records))
    summary.to_csv(outdir / "summary_by_condition.csv", index=False)
    plot_summary(summary, outdir / "summary_panels.png")
    columns = ["study", "value", "y_mu_mise_mean", "y_predictive_coverage_mean",
               "alpha_mise_mean", "time_train_s_mean", "time_total_s_mean",
               "time_tuning_once_s_mean"]
    print("\nSummary (mean across repeats):\n" + summary[columns].to_string(index=False))
    unique_tuning_seconds = sum(r["time_tuning_s"] for r in hyperparameter_records
                                if not r["tuning_cache_hit"])
    print(f"\nOne-off tuning time (no double counting cached baselines): "
          f"{unique_tuning_seconds:.1f} seconds")
    print("Per-replicate time_total_s excludes one-off tuning; "
          "time_total_amortized_s includes an allocated share.")
    print(f"\nOutputs saved in: {outdir}")


if __name__ == "__main__":
    main()
