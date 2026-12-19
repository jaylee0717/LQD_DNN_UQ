#!/usr/bin/env python3
"""Section 3.2 native-UQ benchmark: common, LQD, and quantile DGPs.

Shared protocol: same data/split for DNN and author's DORQF; 80/20 train/test;
pointwise 95% estimation intervals for E[log Q'_Y(p) | X,z], not prediction
intervals. DNN uses original training.train_model + MC dropout, DORQF uses
original DOR.est projected coefficient draws through thin R bridge.

Use --data-only to check the generators without TensorFlow or R.
Use --dnn-only for DNN fits without R. Paired runs require separately obtained
R files. Pass --r-bridge and --r-author to keep both outside this repository.
The estimator must return projected coefficient draws in fit$betagenmat.

LQD_DNN supplies input formatting, simpleQQ training, quantile reconstruction
and coverage metrics. This study uses paired Beta predictors and GP residuals,
so it generates its own subjects and computes intervals from raw dropout draws.
The package's prediction intervals include additional observation noise.
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Resolve the project beside this script even when launched from another directory.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from DORQF.dorqf import dorqf_qpoint, run_r, transform_dorqf, write_train_for_r
from LQD_DNN.data_simulations import SCENARIOS
from LQD_DNN.data_simulations import simulate_three_scenarios as generate_subjects
from LQD_DNN.metrics import diagnostic_from_refits, estimation_metrics
from LQD_DNN.transformations import reconstruct_mean_quantile
from LQD_DNN.uncertainty import sample_mc_dropout

from Simulations._project import load_models


def subset(dat: dict, indices: np.ndarray) -> dict:
    return {key: val[indices] for key, val in dat.items()}


def train_test_split(dat: dict, rng: np.random.Generator, fraction: float = 0.20):
    n = len(dat["z"])
    order = rng.permutation(n)
    ntest = max(1, round(fraction * n))
    return subset(dat, order[ntest:]), subset(dat, order[:ntest])


# DNN training, hyperparameter selection and MC dropout


def select_parameters(training, inputs, y, args, run_id):
    if args.no_tune:
        return {"depth": args.depth, "dropout_p": args.dropout, "l2_reg": args.l2}, [], 0.0
    return training.tune_dnn(
        inputs, y, depths=args.depths, dropouts=args.dropouts, l2s=args.l2s,
        seed=args.seed + run_id * 100000, hidden_dim=args.hidden_dim,
        max_epochs=args.tuning_epochs, patience=args.patience, batch_size=args.batch_size,
    )


def fit_dnn(
    training,
    train: dict,
    test: dict,
    fixed_eval: dict | None,
    p: np.ndarray,
    args,
    unique_seed: int,
    rep: int,
    frozen_hp=None,
):
    import tensorflow as tf

    tf.keras.backend.clear_session()
    ti, y = training.dnn_data(train, p)
    if frozen_hp is None:
        params, trials, tune_seconds = select_parameters(training, ti, y, args, unique_seed)
    else:
        params, trials, tune_seconds = dict(frozen_hp), [], 0.0
    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(args.seed + unique_seed * 100000 + 991)
    tic = time.perf_counter()
    model, alpha, history = training.train_model(
        ti,
        y,
        dropout_p=params["dropout_p"],
        l2_reg=params["l2_reg"],
        activation="relu",
        depth=params["depth"],
        mc=True,
        hidden_dim=args.hidden_dim,
        max_epochs=args.epochs,
        patience=args.patience,
        batch_size=args.batch_size,
        verbose=0,
    )
    fit_seconds = time.perf_counter() - tic
    del alpha
    tic = time.perf_counter()

    def sample(model, part):
        inp, _ = training.dnn_data(part, p)
        return sample_mc_dropout(model, inp, args.mc_passes)

    test_mc = sample(model, test)
    fixed_mc = sample(model, fixed_eval) if fixed_eval is not None else None
    uq_seconds = time.perf_counter() - tic
    result = {
        "test_draws": test_mc,
        "test_point": test_mc.mean(axis=0),
        "fixed_point": fixed_mc.mean(axis=0) if fixed_mc is not None else None,
        "fixed_var": fixed_mc.var(axis=0, ddof=1) if fixed_mc is not None else None,
        "fixed_bounds": np.percentile(fixed_mc, [2.5, 97.5], axis=0)
        if fixed_mc is not None
        else None,
        "params": params,
        "trials": trials,
        "tune_sec": tune_seconds,
        "fit_sec": fit_seconds,
        "uq_sec": uq_seconds,
        "epochs_run": len(history.history["loss"]),
    }
    del model, history
    tf.keras.backend.clear_session()
    gc.collect()
    return result


def plot_example(p, test, preds, output):
    fig, axes = plt.subplots(1, len(preds), figsize=(6 * len(preds), 3.8), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, (model, entry) in zip(axes, preds.items()):
        ax.plot(p, test["mu"][0], lw=1.7, color="black", label="True conditional mean LQD")
        ax.plot(p, entry["point"][0], lw=1.7, ls="--", color="tab:blue", label="Estimated mean")
        ax.fill_between(
            p,
            entry["lo"][0],
            entry["hi"][0],
            color="tab:blue",
            alpha=0.23,
            label="95% estimation interval",
        )
        ax.set(title=model, xlabel="Quantile level p")
        ax.grid(alpha=0.2)
    axes[0].set_ylabel("LQD")
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(output / "mean_estimation_intervals.png", dpi=180)
    plt.close(fig)


def plot_dgp(p, subjects, folder, label):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    for i in range(min(10, len(subjects["z"]))):
        axes[0].plot(p, subjects["qy"][i], alpha=0.6)
        axes[1].plot(p, subjects["psi_y"][i], alpha=0.6)
    axes[0].set_title(f"{label}: observed quantiles")
    axes[1].set_title(f"{label}: observed LQD")
    for ax in axes:
        ax.set_xlabel("Quantile level p")
        ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(folder / "dgp_diagnostic.png", dpi=180)
    plt.close(fig)


def parse_csv_values(text, cast):
    return [cast(x) for x in text.split(",") if x.strip()]


def validate_args(ap, args):
    args.scenarios = parse_csv_values(args.scenarios, str)
    args.n_values = parse_csv_values(args.n_values, int)
    args.depths = parse_csv_values(args.depths, int)
    args.dropouts = parse_csv_values(args.dropouts, float)
    args.l2s = parse_csv_values(args.l2s, float)
    args.r_degrees = parse_csv_values(args.r_degrees, int)
    if not args.scenarios or any(x not in SCENARIOS for x in args.scenarios):
        ap.error(f"--scenarios must be subset of {SCENARIOS}")
    if any(x < 60 for x in args.n_values) or not args.n_values:
        ap.error("Each N must be >=60")
    if args.k < 20 or args.replications < 1 or args.mc_passes < 20 or args.dorqf_draws < 20:
        ap.error("Require K>=20, replications>=1, and >=20 draws per method")
    if args.sigma < 0 or args.gp_length_scale <= 0:
        ap.error("Noise SD>=0 and length scale>0 required")
    if args.fixed_eval_n < 0:
        ap.error("fixed-eval-n must be >=0")
    if not args.no_tune and not (args.depths and args.dropouts and args.l2s):
        ap.error("Tuning grid must be nonempty")
    if args.r_fixed_degree != -1 and args.r_fixed_degree < 2:
        ap.error("Fixed R degree must be >=2")
    here = Path(__file__).resolve().parent
    args.output_dir = (
        Path(args.output_dir).resolve()
        if args.output_dir
        else here / ("section_3_2_dnn_results" if args.dnn_only else "section_3_2_three_scenarios_results")
    )
    args.source_dir = (
        Path(args.source_dir).resolve() if args.source_dir else here.parent / "LQD_DNN"
    )

    def r_path(override, filename):
        if override:
            return Path(override).resolve()
        original = here / filename
        alternative = here.parent / "DORQF" / filename
        return alternative if not original.exists() and alternative.is_file() else original

    args.r_bridge = r_path(args.r_bridge, "run_dorqf_native_sim1.R")
    args.r_author = r_path(args.r_author, "sourceDORgen.R")
    if args.r_bridge.suffix.lower() != ".r" or args.r_author.suffix.lower() != ".r":
        ap.error("R bridge/author paths must point to .R scripts, not CSV files")


def get_args():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    ap.add_argument("--scenarios", default="common,lqd,quantile")
    ap.add_argument("--n-values", default="200,500,1000")
    ap.add_argument("--replications", type=int, default=50)
    ap.add_argument("--k", type=int, default=100)
    ap.add_argument("--seed", type=int, default=20261018)
    ap.add_argument("--sigma", type=float, default=0.15)
    ap.add_argument("--gp-length-scale", type=float, default=0.2)
    ap.add_argument("--mc-passes", type=int, default=500)
    ap.add_argument("--dorqf-draws", type=int, default=2000)
    ap.add_argument("--r-degrees", default="3,4,5")
    ap.add_argument("--r-fixed-degree", type=int, default=-1)
    ap.add_argument("--rscript", default="Rscript", help="Rscript executable name or full path")
    ap.add_argument("--r-author", default=None,
                    help="External R estimator returning betares and betagenmat")
    ap.add_argument("--r-bridge", default=None, help="External R bridge script")
    ap.add_argument(
        "--source-dir",
        default=None,
        help="Path to the LQD_DNN package directory (default ../LQD_DNN relative to this script)",
    )
    ap.add_argument("--output-dir", default=None)
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--data-only", action="store_true")
    mode.add_argument("--dnn-only", action="store_true")
    mode.add_argument("--with-dorqf", dest="dnn_only", action="store_false")
    ap.set_defaults(dnn_only=True)
    ap.add_argument("--max-invalid-rate", type=float, default=0.001)
    ap.add_argument("--no-tune", action="store_true")
    ap.add_argument(
        "--tune-each-rep",
        action="store_true",
        help="Retune the DNN for every replication (expensive); default caches tuning once per scenario/N on separate data",
    )
    ap.add_argument("--depth", type=int, default=2)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--l2", type=float, default=1e-6)
    ap.add_argument("--depths", default="2,3,4")
    ap.add_argument("--dropouts", default="0.05,0.1,0.15")
    ap.add_argument("--l2s", default="1e-5,1e-6")
    ap.add_argument("--hidden-dim", type=int, default=128)
    ap.add_argument("--epochs", type=int, default=500)
    ap.add_argument("--tuning-epochs", type=int, default=200)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--patience", type=int, default=20)
    ap.add_argument(
        "--fixed-eval-n",
        type=int,
        default=50,
        help="Number of fixed held-out predictor subjects for across-refit diagnostic; 0 disables",
    )
    args = ap.parse_args()
    validate_args(ap, args)
    return args


def main():
    args = get_args()
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    p = np.linspace(0.005, 0.995, args.k)
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    config.update(
        {
            "evaluation_target": "E[log QYprime | X,z]",
            "native_UQ": "DNN dropout percentiles vs projected DORQF coefficient percentiles",
            "oracle_noise_law_shift_from_log_E_Qprime": -0.5 * args.sigma**2,
            "splits": "80% train / 20% test",
            "prediction_intervals": "NOT calculated",
            "DORQF_method": "Author original estimator, degree CV, projection draws",
            "tuning_strategy": "independent one-time per scenario/N by default; --tune-each-rep overrides",
        }
    )
    if args.dnn_only:
        config["native_UQ"] = "DNN dropout percentiles"
        config["DORQF_method"] = None
        for name in ("r_author", "r_bridge", "rscript", "r_degrees", "r_fixed_degree",
                     "dorqf_draws", "max_invalid_rate"):
            config.pop(name, None)
    (out / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    if args.data_only:
        for j, scenario in enumerate(args.scenarios):
            for n in args.n_values:
                data = generate_subjects(
                    scenario, n, p, args.seed + 1000 * j + n, args.sigma, args.gp_length_scale
                )
                train, test = train_test_split(
                    data, np.random.default_rng(args.seed + 1234 + j + n)
                )
                folder = out / scenario / f"N_{n}"
                folder.mkdir(parents=True, exist_ok=True)
                plot_dgp(p, test, folder, scenario)
                write_train_for_r(train, p, folder / "data_only_export")
                print(
                    f"[DGP] {scenario:8s} N={n}: train={len(train['z'])} test={len(test['z'])} "
                    f"min_diff_QY={np.min(np.diff(test['qy'], axis=1)):.4g}",
                    flush=True,
                )
        print("Data-only generation/monotonicity tests passed: ", out)
        return
    if not args.source_dir.exists():
        raise FileNotFoundError(f"LQD_DNN not found: {args.source_dir}")
    if not args.dnn_only and not (args.r_bridge.is_file() and args.r_author.is_file()):
        raise SystemExit(
            "Paired estimation requires external R files. Supply --r-bridge and --r-author "
            "(the estimator must return betagenmat), or use --dnn-only to skip DORQF."
        )
    training, coverage_fn, integrator = load_models(args.source_dir)
    rows = []
    tuning_rows = []
    refit_rows = []
    tuning_summary = []
    for j, scenario in enumerate(args.scenarios):
        for n in args.n_values:
            group = out / scenario / f"N_{n}"
            group.mkdir(parents=True, exist_ok=True)
            fixed_eval = (
                generate_subjects(
                    scenario,
                    args.fixed_eval_n,
                    p,
                    args.seed + 900000 + j * 1000 + n,
                    args.sigma,
                    args.gp_length_scale,
                )
                if args.fixed_eval_n
                else None
            )
            fixed_points = []
            fixed_vars = []
            fixed_bounds = []
            chosen_hp = None
            if not args.no_tune and not args.tune_each_rep:
                # Tune once on a SEPARATE, independently generated dataset.
                # Evaluation refits never use this dataset's observations.
                tuning_data = generate_subjects(
                    scenario,
                    n,
                    p,
                    args.seed + 7000000 + j * 100000 + n,
                    args.sigma,
                    args.gp_length_scale,
                )
                tuning_train, _ = train_test_split(
                    tuning_data, np.random.default_rng(args.seed + 7100000 + j * 100000 + n)
                )
                ti, ty = training.dnn_data(tuning_train, p)
                chosen_hp, candidates, seconds = select_parameters(training, ti, ty, args, j * 10000 + n)
                tuning_rows.extend(
                    [
                        {"scenario": scenario, "n": n, "rep": "independent_tuning", **trial}
                        for trial in candidates
                    ]
                )
                tuning_summary.append(
                    {"scenario": scenario, "n": n, "tune_sec": seconds, **chosen_hp}
                )
                pd.DataFrame(tuning_summary).to_csv(
                    out / "dnn_tuning_by_condition.csv", index=False
                )
                pd.DataFrame(tuning_rows).to_csv(out / "dnn_tuning_trials.csv", index=False)
                print(
                    f"[TUNE {scenario}, N={n}] independently chosen {chosen_hp} ({seconds:.1f}s)",
                    flush=True,
                )
            for rep in range(args.replications):
                tic = time.perf_counter()
                unique_id = j * 10000 + n * 10 + rep
                data = generate_subjects(
                    scenario, n, p, args.seed + unique_id * 17, args.sigma, args.gp_length_scale
                )
                train, test = train_test_split(
                    data, np.random.default_rng(args.seed + unique_id * 37)
                )
                repfolder = group / f"rep_{rep:03d}"
                repfolder.mkdir(exist_ok=True)
                dn = fit_dnn(
                    training, train, test, fixed_eval, p, args, unique_id, rep, frozen_hp=chosen_hp
                )
                tuning_rows += [
                    {"scenario": scenario, "n": n, "rep": rep, **trial} for trial in dn["trials"]
                ]
                if fixed_eval is not None:
                    fixed_points.append(dn["fixed_point"])
                    fixed_vars.append(dn["fixed_var"])
                    fixed_bounds.append(dn["fixed_bounds"])
                if not args.dnn_only:
                    print(
                        f"[{scenario} N={n} rep {rep + 1}/{args.replications}] "
                        f"DNN complete; fitting author DORQF...",
                        flush=True,
                    )
                    info, coefpoint, coefdraws, r_wall = run_r(
                        args.r_bridge, args.r_author, train, p, repfolder, args, unique_id
                    )
                    tic2 = time.perf_counter()
                    rg = np.random.default_rng(args.seed + unique_id * 101 + 89)
                    chosen = rg.choice(
                        len(coefdraws), size=min(len(coefdraws), args.mc_passes), replace=False
                    )
                    degree = int(info["N1"])
                    m1 = float(info["m1"])
                    m2 = float(info["m2"])
                    gd, diag = transform_dorqf(coefdraws[chosen], test, p, degree, m1, m2, args.sigma)
                    gp, gdiag = transform_dorqf(coefpoint, test, p, degree, m1, m2, args.sigma)
                    gp = gp[0]
                    gq = dorqf_qpoint(coefpoint, test, p, degree, m1, m2)
                dq = reconstruct_mean_quantile(
                    p, dn["test_point"], log_correction=0.5 * args.sigma**2, integrator=integrator
                )
                if not args.dnn_only:
                    rtransform = time.perf_counter() - tic2
                    invalid = max(
                        diag["nonpositive_derivative_rate"], gdiag["nonpositive_derivative_rate"]
                    )
                    if invalid > args.max_invalid_rate:
                        raise RuntimeError(
                            f"Invalid DORQF derivative rate {invalid:.3%} exceeds "
                            f"{args.max_invalid_rate:.3%}; inspect {repfolder}"
                        )
                dm, db = estimation_metrics(
                    test["mu"],
                    test["psi_y"],
                    dn["test_point"],
                    dn["test_draws"],
                    p,
                    coverage_fn=coverage_fn, true_qbar=test["qbar"],
                    point_qbar=dq,
                )
                estimates = {"DNN": (dm, dn["test_point"], db)}
                if not args.dnn_only:
                    gm, gb = estimation_metrics(
                        test["mu"],
                        test["psi_y"],
                        gp,
                        gd,
                        p,
                        coverage_fn=coverage_fn, true_qbar=test["qbar"],
                        point_qbar=gq,
                    )
                    estimates["DORQF"] = (gm, gp, gb)
                for model, (metrics, _, _) in estimates.items():
                    rows.append(
                        {
                            "scenario": scenario,
                            "n": n,
                            "rep": rep,
                            "model": model,
                            "n_train": len(train["z"]),
                            "n_test": len(test["z"]),
                            "K": args.k,
                            "sigma": args.sigma,
                            "gp_length_scale": args.gp_length_scale,
                            "mean_lqd_oracle_shift": -0.5 * args.sigma**2,
                            "dnn_tune_sec": dn["tune_sec"] if model == "DNN" else np.nan,
                            "dnn_fit_sec": dn["fit_sec"] if model == "DNN" else np.nan,
                            "dnn_uq_sec": dn["uq_sec"] if model == "DNN" else np.nan,
                            "dnn_epochs": dn["epochs_run"] if model == "DNN" else np.nan,
                            "dorqf_cv_sec": float(info["cv_seconds"])
                            if model == "DORQF"
                            else np.nan,
                            "dorqf_fit_sec": float(info["fit_seconds"])
                            if model == "DORQF"
                            else np.nan,
                            "dorqf_r_total_sec": r_wall if model == "DORQF" else np.nan,
                            "dorqf_transform_sec": rtransform if model == "DORQF" else np.nan,
                            "dorqf_degree": degree if model == "DORQF" else np.nan,
                            "dorqf_invalid_derivative_rate": invalid
                            if model == "DORQF"
                            else np.nan,
                            "dorqf_outside_support_rate": diag[
                                "predictor_outside_training_support_rate"
                            ]
                            if model == "DORQF"
                            else np.nan,
                            "depth": dn["params"]["depth"] if model == "DNN" else np.nan,
                            "dropout": dn["params"]["dropout_p"] if model == "DNN" else np.nan,
                            "l2": dn["params"]["l2_reg"] if model == "DNN" else np.nan,
                            **metrics,
                        }
                    )
                    if args.dnn_only:
                        rows[-1] = {k: v for k, v in rows[-1].items() if not k.startswith("dorqf_")}
                frame = pd.DataFrame(rows)
                frame.to_csv(out / "results_by_run.csv", index=False)
                if tuning_rows:
                    pd.DataFrame(tuning_rows).to_csv(out / "dnn_tuning_trials.csv", index=False)
                if rep == 0:
                    plot_example(
                        p,
                        test,
                        {
                            model: {"point": point, "lo": bands["mean_lo"], "hi": bands["mean_hi"]}
                            for model, (_, point, bands) in estimates.items()
                        },
                        group,
                    )
                    plot_dgp(p, test, group, scenario)
                if args.dnn_only:
                    print(
                        f"[{scenario} N={n} rep={rep + 1}] MISE DNN {dm['mu_mise']:.4g} | "
                        f"coverage DNN {dm['mean_coverage']:.3f} | {time.perf_counter() - tic:.1f}s",
                        flush=True,
                    )
                else:
                    print(
                        f"[{scenario} N={n} rep={rep + 1}] "
                        f"MISE DNN {dm['mu_mise']:.4g}, DORQF {gm['mu_mise']:.4g} | "
                        f"coverage DNN {dm['mean_coverage']:.3f}, DORQF {gm['mean_coverage']:.3f} | "
                        f"{time.perf_counter() - tic:.1f}s",
                        flush=True,
                    )
            if fixed_eval is not None:
                stats = diagnostic_from_refits(
                    fixed_points, fixed_vars, fixed_bounds, fixed_eval["mu"], p, scenario, n
                )
                if stats is not None:
                    refit_rows.append(stats)
                    pd.DataFrame(refit_rows).to_csv(
                        out / "refit_diagnostics_by_condition.csv", index=False
                    )
                    np.savez_compressed(
                        group / "fixed_refit_data.npz",
                        p=p,
                        truth_mu=fixed_eval["mu"],
                        point=np.stack(fixed_points),
                        dropout_variance=np.stack(fixed_vars),
                    )
    allrows = pd.DataFrame(rows)
    metric_cols = [
        "mu_mise",
        "tail_mu_mise",
        "centered_q_mise",
        "mean_coverage",
        "mean_tail_coverage",
        "mean_simultaneous_coverage",
        "mean_width",
        "mean_tail_width",
        "mean_interval_score",
        "dnn_tune_sec",
        "dnn_fit_sec",
        "dnn_uq_sec",
        "dorqf_cv_sec",
        "dorqf_fit_sec",
        "dorqf_transform_sec",
        "dorqf_r_total_sec",
    ]
    if args.dnn_only:
        metric_cols = [c for c in metric_cols if not c.startswith("dorqf_")]
    summary = allrows.groupby(["scenario", "n", "model"])[metric_cols].agg(["mean", "std", "count"])
    summary.columns = ["_".join(k) for k in summary.columns]
    for k in metric_cols:
        summary[k + "_se"] = summary[k + "_std"] / np.sqrt(summary[k + "_count"])
    summary.to_csv(out / "summary_by_condition.csv")
    print(
        "\nDNN summary:\n" if args.dnn_only else "\nComparison summary:\n",
        allrows.groupby(["scenario", "n", "model"])[
            ["mu_mise", "centered_q_mise", "mean_coverage", "mean_width", "mean_interval_score"]
        ]
        .mean()
        .to_string(),
    )
    print("\nAll results at:", out)


if __name__ == "__main__":
    main()
