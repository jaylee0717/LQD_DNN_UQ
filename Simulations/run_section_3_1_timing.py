#!/usr/bin/env python3
"""Section 3.1 DNN computational-time benchmark.

Runs a 5x5 N-by-K grid with independent model refits and optional MC-dropout UQ.
Uses the project's get_model_simpleQQ architecture, with FIXED hyperparameters.

The fast synthetic LQD generator is a timing proxy: it produces valid LQD
functions, but does NOT reproduce the full Section 3.1 distribution-mixture DGP.
Data generation is timed separately from fitting/UQ.

Example (PowerShell):
    python Simulations/run_section_3_1_timing.py `
      --n-values 100,200,500,1000,2000 `
      --k-values 25,50,100,200,400 `
      --replications 20 --epochs 100 --uq-mode full

For the actual fitted Section 3.1 model, supply your desired depth/width/dropout.
"""
from __future__ import annotations

import argparse
import csv
import importlib
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

# Resolve the project beside this script even when launched from another directory.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from LQD_DNN.data_simulations import make_timing_data

TIME_COLS = ("data_s", "model_build_s", "fit_s", "fit_s_per_epoch", "y_uq_s", "alpha_uq_s",
             "total_model_s", "total_pipeline_s")
RUN_FIELDS = ("early_stopping", "batch_size", "depth", "hidden_dim", "dropout", "l2",
              "mc_passes", "alpha_passes", "uq_mode")
HEADER = [
    "n_total", "n_train", "n_test", "k", "replication", "seed", "m",
    "epochs_requested", "epochs_trained", *RUN_FIELDS, *TIME_COLS,
    "final_train_loss", "final_val_loss", "device",
]
CONFIG_FIELDS = (
    "epochs", "early_stopping", "patience", "batch_size", "test_fraction", "validation_split",
    "m", "noise_sigma", "depth", "hidden_dim", "dropout", "l2", "activation", "uq_mode",
    "mc_passes", "alpha_passes", "seed",
)


def parse_int_csv(value: str) -> list[int]:
    vals = [int(item.strip()) for item in value.split(",") if item.strip()]
    if not vals or any(v <= 0 for v in vals) or len(set(vals)) != len(vals):
        raise argparse.ArgumentTypeError("Expected distinct positive integers separated by commas")
    return vals


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    add = parser.add_argument
    add("--n-values", type=parse_int_csv, default=parse_int_csv("100,200,500,1000,2000"),
        help="Total subjects N (training/test split follows)")
    add("--k-values", type=parse_int_csv, default=parse_int_csv("25,50,100,200,400"),
        help="Number of quantile grid points")
    add("--replications", type=int, default=20)
    add("--epochs", type=int, default=100)
    add("--early-stopping", action="store_true",
        help="Turn on validation-loss early stopping; otherwise fit all epochs")
    add("--patience", type=int, default=20)
    add("--batch-size", type=int, default=64)
    add("--test-fraction", type=float, default=0.20)
    add("--validation-split", type=float, default=0.20)
    add("--m", type=int, default=3, help="Number of LQD predictor functions")
    add("--noise-sigma", type=float, default=0.1)
    add("--depth", type=int, default=3)
    add("--hidden-dim", type=int, default=128)
    add("--dropout", type=float, default=0.1)
    add("--l2", type=float, default=1e-6)
    add("--activation", type=str, default="relu")
    add("--uq-mode", choices=["full", "none"], default="full",
        help="full: time Y predictive UQ and coefficient UQ, none: fit only")
    add("--mc-passes", type=int, default=50)
    add("--alpha-passes", type=int, default=50)
    add("--seed", type=int, default=137)
    add("--output-dir", type=Path, default=Path("Simulations/section31_timing_results"))
    add("--no-warmup", action="store_true",
        help="Skip one unrecorded tiny fit used to initialize TF/Keras")
    add("--dry-run", action="store_true", help="Print the experiment plan without importing TensorFlow")
    add("--summarize-only", action="store_true", help="Summarize existing results without training")
    add("--overwrite", action="store_true", help="Start again, replacing the existing run CSV")
    add("--no-figures", action="store_true")
    add("--verbose", type=int, choices=[0, 1, 2], default=0)

    args = parser.parse_args(argv)
    if args.replications < 1 or args.epochs < 1 or args.m < 1:
        parser.error("--replications, --epochs and --m must be positive")
    if not (0 < args.test_fraction < 1) or not (0 < args.validation_split < 1):
        parser.error("test/validation fractions must be in (0,1)")
    if args.noise_sigma < 0 or not (0 <= args.dropout < 1):
        parser.error("noise sigma must be nonnegative and dropout in [0,1)")
    if args.early_stopping and args.patience < 1:
        parser.error("patience must be positive")
    if args.uq_mode == "full" and (args.mc_passes < 2 or args.alpha_passes < 2):
        parser.error("For full UQ, both pass counts must be at least 2")
    for n in args.n_values:
        if int(n * (1 - args.test_fraction)) * (1 - args.validation_split) < 10:
            parser.error(f"N={n} leaves too few training subjects")
    return args


def import_project_model():
    """Find get_model_simpleQQ in LQD_DNN/models.py or a flat models.py."""
    script = Path(__file__).resolve()
    candidates = [Path.cwd(), script.parent, script.parent.parent,
                  script.parent.parent.parent]
    for root in candidates:
        if str(root) not in sys.path:
            sys.path.insert(0, str(root))
    errors = []
    for module_name in ("LQD_DNN.models", "models"):
        try:
            module = importlib.import_module(module_name)
            return module.get_model_simpleQQ
        except (ImportError, AttributeError) as exc:
            errors.append(f"{module_name}: {exc}")
    raise ImportError("Cannot find get_model_simpleQQ. Place this script in "
                      "Simulations/ under your project root, with models.py "
                      "at the root or LQD_DNN/models.py. Details: " + "; ".join(errors))


def sync_tensor(tensor):
    """Synchronize GPU work before stopping the timer."""
    return tensor.numpy()


def time_y_predictive_uq(model, inputs_train, y_train, inputs_test,
                         n_passes: int, rng: np.random.Generator):
    """Estimate noise per pass and grid point. Store only the test draws in float32."""
    y_train_2d = y_train[:, :, 0]
    n_test = inputs_test[0].shape[0]
    k = y_train.shape[1]
    tau_sq = np.empty((n_passes, k), dtype=np.float32)
    test_draws = np.empty((n_passes, n_test, k), dtype=np.float32)
    for b in range(n_passes):
        y_hat = sync_tensor(model(inputs_train, training=True))[:, :, 0]
        tau_sq[b] = np.mean((y_train_2d - y_hat) ** 2, axis=0)
    np.maximum(tau_sq, 1e-8, out=tau_sq)
    for b in range(n_passes):
        test_draws[b] = sync_tensor(model(inputs_test, training=True))[:, :, 0]
    noise = rng.standard_normal(test_draws.shape, dtype=np.float32)
    total_draws = test_draws + noise * np.sqrt(tau_sq)[:, None, :]
    lower, upper = np.percentile(total_draws, (2.5, 97.5), axis=0)
    return float(np.mean(upper - lower))


def time_alpha_uq(alpha_extractor, p_grid, m: int, n_passes: int):
    k = len(p_grid)
    dummy = [p_grid.reshape(1, k, 1)] + [
        np.zeros((1, k, 1), dtype=np.float32) for _ in range(m)]
    samples = np.empty((m, n_passes, k), dtype=np.float32)
    for b in range(n_passes):
        out = alpha_extractor(dummy, training=True)
        if m == 1:
            out = [out]
        for j in range(m):
            samples[j, b] = sync_tensor(out[j]).reshape(-1)
    center = samples.mean(axis=1)
    sd = samples.std(axis=1)
    lower, upper = center - 1.96 * sd, center + 1.96 * sd
    return float(np.mean(upper - lower))


def make_run_seed(base: int, n_idx: int, k_idx: int, rep: int) -> int:
    return int((base + n_idx * 100_003 + k_idx * 10_007 + rep * 1_009) % (2**31-1))


def existing_keys(path: Path):
    return {(int(r["n_total"]), int(r["k"]), int(r["replication"])) for r in read_rows(path)}


def read_rows(path):
    if path.exists():
        with path.open(newline="", encoding="utf-8") as f:
            yield from csv.DictReader(f)


def load_numeric_rows(path: Path):
    rows = list(read_rows(path))
    for row in rows:
        for col in ("n_total", "k", "replication", "n_train", "n_test",
                    "epochs_trained"):
            row[col] = int(row[col])
        for col in TIME_COLS:
            row[col] = float(row[col])
    return rows


def summarize(path: Path, output_dir: Path, make_figures=True, target_reps=None):
    rows = load_numeric_rows(path)
    if not rows:
        print("No saved timings found.")
        return []
    groups = defaultdict(list)
    for row in rows:
        groups[(row["n_total"], row["k"])].append(row)
    output_rows = []
    for (n, k), run_rows in sorted(groups.items()):
        out = {"n_total": n, "k": k, "completed_reps": len(run_rows)}
        if target_reps is not None:
            out["target_reps"] = target_reps
            out["status"] = "complete" if len(run_rows) >= target_reps else "partial"
        for key in TIME_COLS + ("epochs_trained",):
            a = np.array([float(r[key]) for r in run_rows], dtype=float)
            out[f"{key}_mean"] = float(np.mean(a))
            out[f"{key}_median"] = float(np.median(a))
            out[f"{key}_sd"] = float(np.std(a, ddof=1)) if len(a) > 1 else float("nan")
            out[f"{key}_p10"] = float(np.percentile(a, 10))
            out[f"{key}_p90"] = float(np.percentile(a, 90))
        output_rows.append(out)
    output_path = output_dir / "summary_timing.csv"
    with output_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(output_rows[0]))
        writer.writeheader()
        writer.writerows(output_rows)
    print(f"\nSaved {len(rows)} individual timings, {len(groups)} conditions -> {output_path}")
    print(f"{'N':>7} {'K':>6} {'reps':>5} {'fit s':>11} {'Y UQ s':>11} {'alpha UQ s':>12} {'model total s':>15}")
    for row in output_rows:
        print(f"{row['n_total']:7d} {row['k']:6d} {row['completed_reps']:5d} "
              f"{row['fit_s_mean']:11.1f} {row['y_uq_s_mean']:11.1f} "
              f"{row['alpha_uq_s_mean']:12.1f} {row['total_model_s_mean']:15.1f}")
    if make_figures:
        try:
            plot_summary(output_rows, output_dir)
        except ImportError:
            print("matplotlib not installed; skipping figures.")
    return output_rows


def plot_summary(summary_rows, output_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def save_figure(fig, name):
        fig.savefig(output_dir / f"{name}.png", dpi=200)
        fig.savefig(output_dir / f"{name}.pdf")
        plt.close(fig)

    n_values = sorted({row['n_total'] for row in summary_rows})
    k_values = sorted({row['k'] for row in summary_rows})
    # Heatmap: leave missing combinations as NaN, no invented values.
    data = np.full((len(n_values), len(k_values)), np.nan)
    for row in summary_rows:
        data[n_values.index(row["n_total"]), k_values.index(row["k"])] = row["total_model_s_mean"]
    fig, ax = plt.subplots(figsize=(8.5, 5.5), layout="constrained")
    im = ax.imshow(data, aspect="auto", origin="lower", cmap="viridis")
    ax.set_xticks(range(len(k_values)), k_values)
    ax.set_yticks(range(len(n_values)), n_values)
    ax.set(xlabel="Quantile grid size K", ylabel="Total subjects N",
           title="DNN mean model runtime (build + fit + UQ)")
    for (i, j), value in np.ndenumerate(data):
        if np.isfinite(value):
            color = "white" if value < np.nanmax(data) * 0.7 else "black"
            ax.text(j, i, f"{value:.0f}s", ha="center", va="center", fontsize=9, color=color)
    fig.colorbar(im, ax=ax, label="Seconds")
    save_figure(fig, "timing_heatmap")

    fig, ax = plt.subplots(figsize=(8.5, 5.5), layout="constrained")
    for k in k_values:
        points = sorted((r["n_total"], r["fit_s_mean"]) for r in summary_rows if r["k"] == k)
        ax.plot(*zip(*points), marker="o", label=f"K={k}")
    ax.set(xlabel="Total subjects N", ylabel="Mean model fit time (seconds)",
           title="Section 3.1 DNN scaling with N and K")
    ax.grid(alpha=0.2)
    ax.legend(frameon=False, ncol=min(3, len(k_values)))
    save_figure(fig, "training_scaling")


def check_config(args, path):
    config_path = path.parent / "run_config.json"
    # Prevent an interrupted run from silently mixing different time protocols.
    config = {name: getattr(args, name) for name in CONFIG_FIELDS}
    if args.overwrite:
        for f in (path, config_path):
            if f.exists():
                f.unlink()
    if config_path.exists():
        previous = json.loads(config_path.read_text(encoding="utf-8"))
        if previous != config:
            raise SystemExit("Existing results use different timing settings. "
                "Choose a new --output-dir or use --overwrite to start fresh. "
                "Only N/K lists and target replications may change when resuming.")
    elif path.exists() and path.stat().st_size:
        raise SystemExit("A results CSV exists without run_config.json. "
            "Choose a new --output-dir or use --overwrite to start fresh.")
    else:
        config_path.write_text(json.dumps(config, indent=2), encoding="utf-8")


def run_grid(args):
    """Yield original grid indices with each key so resumed runs keep their seeds."""
    for ni, n in enumerate(args.n_values):
        for ki, k in enumerate(args.k_values):
            for rep in range(1, args.replications + 1):
                yield ni, ki, (n, k, rep)


def run(args):
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / "timings_by_run.csv"

    def report():
        summarize(path, output_dir, not args.no_figures, target_reps=args.replications)

    if args.summarize_only:
        report()
        return
    print("Section 3.1 DNN timing study")
    print(f"N={args.n_values}; K={args.k_values}; reps={args.replications}; "
          f"fits={len(args.n_values)*len(args.k_values)*args.replications}")
    print(f"epochs={args.epochs}; early_stopping={args.early_stopping}; "
          f"UQ={args.uq_mode}; MC passes Y/alpha={args.mc_passes}/{args.alpha_passes}")
    if args.dry_run:
        print("DRY RUN: No training started, TensorFlow not imported.")
        return
    check_config(args, path)
    done = existing_keys(path)
    planned = {key for _, _, key in run_grid(args)}
    completed = len(done & planned)
    print(f"Previously completed: {completed} / {len(planned)}. "
          "Results are appended after every completed replication.")

    import tensorflow as tf
    from keras import Model
    from keras.callbacks import EarlyStopping

    get_model_simpleQQ = import_project_model()

    def build_model(k):
        return get_model_simpleQQ(
            n_grid=k, n_covariates=args.m, hidden_dim=args.hidden_dim,
            dropout_p=args.dropout, l2_reg=args.l2, activation=args.activation,
            depth=args.depth, mc=True, loss="mse",
        )

    device_names = [d.name for d in tf.config.list_physical_devices()]
    device = "GPU" if any("GPU" in d for d in device_names) else "CPU"
    print("Device:", device, device_names)

    if not args.no_warmup and completed < len(planned):
        print("Running one untimed tiny warm-up fit...")
        tf.keras.backend.clear_session()
        tf.keras.utils.set_random_seed(args.seed)
        p, itr, ytr, ite, yte = make_timing_data(36, 25, args.m, args.noise_sigma, args.seed, .2)
        model = build_model(25)
        model.fit(itr, ytr, epochs=1, batch_size=args.batch_size,
                  validation_split=args.validation_split, verbose=0)
        _ = sync_tensor(model(ite, training=True))
        del model
        tf.keras.backend.clear_session()

    write_header = not path.exists() or path.stat().st_size == 0
    with path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=HEADER)
        if write_header:
            writer.writeheader()
            f.flush()
        for ni, ki, key in run_grid(args):
            if key in done:
                continue
            n, k, rep = key
            seed = make_run_seed(args.seed, ni, ki, rep)
            tf.keras.backend.clear_session()
            tf.keras.utils.set_random_seed(seed)
            rng = np.random.default_rng(seed + 77)

            t0 = time.perf_counter()
            p, inputs_train, y_train, inputs_test, y_test = make_timing_data(
                n, k, args.m, args.noise_sigma, seed, args.test_fraction)
            data_s = time.perf_counter() - t0
            t0 = time.perf_counter()
            model = build_model(k)
            model_build_s = time.perf_counter() - t0

            callbacks = []
            if args.early_stopping:
                callbacks.append(EarlyStopping(monitor="val_loss", patience=args.patience,
                                               restore_best_weights=True, verbose=0))
            t0 = time.perf_counter()
            history = model.fit(inputs_train, y_train, epochs=args.epochs,
                                batch_size=args.batch_size, validation_split=args.validation_split,
                                callbacks=callbacks, verbose=args.verbose, shuffle=True)
            fit_s = time.perf_counter() - t0

            y_uq_s = alpha_uq_s = 0.0
            if args.uq_mode == "full":
                # As before, creating the extractor is outside both UQ timers.
                outputs = [model.get_layer(f"alpha_{j}_out").output for j in range(args.m)]
                extractor = Model(inputs=model.inputs, outputs=outputs)
                t0 = time.perf_counter()
                time_y_predictive_uq(model, inputs_train, y_train, inputs_test, args.mc_passes, rng)
                y_uq_s = time.perf_counter() - t0
                t0 = time.perf_counter()
                time_alpha_uq(extractor, p, args.m, args.alpha_passes)
                alpha_uq_s = time.perf_counter() - t0

            total_model_s = model_build_s + fit_s + y_uq_s + alpha_uq_s
            epochs = len(history.history["loss"])
            times = (data_s, model_build_s, fit_s, fit_s / epochs, y_uq_s, alpha_uq_s,
                     total_model_s, total_model_s + data_s)
            row = {
                "n_total": n, "n_train": y_train.shape[0], "n_test": y_test.shape[0],
                "k": k, "replication": rep, "seed": seed, "m": args.m,
                "epochs_requested": args.epochs, "epochs_trained": epochs,
                **{name: getattr(args, name) for name in RUN_FIELDS},
                **{name: round(value, 6) for name, value in zip(TIME_COLS, times)},
                "final_train_loss": float(history.history["loss"][-1]),
                "final_val_loss": float(history.history["val_loss"][-1]),
                "device": device,
            }
            writer.writerow(row)
            f.flush()
            done.add(key)
            print(f"N={n:<5} K={k:<4} rep={rep:02d}/{args.replications} "
                  f"epochs={epochs:<4} fit={fit_s:7.1f}s UQ={y_uq_s+alpha_uq_s:7.1f}s "
                  f"total={total_model_s:7.1f}s", flush=True)
            del model, history
            tf.keras.backend.clear_session()
    report()


if __name__ == "__main__":
    run(parse_args())
