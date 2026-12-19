"""Quick installation check. Place beside Simulations/ and run python smoke_test.py.
Add --with-r for one paired DNN/DORQF fit. These small runs are for testing only.
"""
import argparse
import csv
import math
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent


def run(script, output, *flags):
    path = ROOT / "Simulations" / f"run_section_{script}.py"
    subprocess.run([sys.executable, str(path), "--output-dir", str(output), *flags],
                   cwd=ROOT, check=True)


def check_csv(path, count, *columns):
    with path.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != count:
        raise ValueError(f"{path} has {len(rows)} rows, expected {count}")
    for row in rows:
        for field in columns:
            if not math.isfinite(float(row[field])):
                raise ValueError(f"Nonfinite {field} in {path}")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--with-r", action="store_true", help="Also run the real DORQF estimator")
    parser.add_argument("--rscript", default="Rscript", help="Rscript executable name or path")
    args = parser.parse_args()
    if args.with_r:
        for name in ("run_dorqf_native_sim1.R", "sourceDORgen.R"):
            if not any((ROOT / d / name).is_file() for d in ("DORQF", "Simulations")):
                parser.error(f"Missing {name}. Place it in DORQF/ or Simulations/.")
        subprocess.run([args.rscript, "--version"], check=True)

    with tempfile.TemporaryDirectory(prefix="lqd-smoke-") as directory:
        root = Path(directory)
        small = ("--replications", "1", "--epochs", "1", "--hidden-dim", "8",
                 "--mc-passes", "20")
        run("3_1_simulations", root / "study", *small, "--n-values", "40", "--baseline-n",
            "40", "--sigma-values", "0.1", "--length-values", "0.2", "--k", "25",
            "--tuning-depths", "2", "--tuning-dropouts", "0.1", "--tuning-l2", "1e-6",
            "--tuning-epochs", "1", "--plot-replicates", "0")
        check_csv(root / "study/results_by_run.csv", 3, "y_mu_mise", "alpha_mise",
                  "y_predictive_coverage", "best_tuning_validation_mse")
        run("3_1_timing", root / "timing", *small, "--n-values", "40", "--k-values", "25",
            "--alpha-passes", "5", "--no-warmup", "--no-figures")
        check_csv(root / "timing/timings_by_run.csv", 1, "fit_s", "final_train_loss",
                  "y_uq_s", "alpha_uq_s")
        run("3_2_simulations", root / "data", "--data-only", "--n-values", "60", "--k", "25")
        for scenario in ("common", "lqd", "quantile"):
            folder = root / "data" / scenario / "N_60/data_only_export"
            check_csv(folder / "dorqf_train.csv", 48, "z", "QX_000", "QY_024")
            check_csv(folder / "grid.csv", 25, "p")
        print("PASS  Section 3.1 training, tuning, UQ and timing plus Section 3.2 data export.")
        if not args.with_r:
            print("SKIP  Section 3.2 paired estimation. Use --with-r to test this.")
            return
        run("3_2_simulations", root / "paired", *small, "--n-values", "200",
            "--scenarios", "common", "--no-tune", "--rscript", args.rscript)
        rows = check_csv(root / "paired/results_by_run.csv", 2, "mu_mise", "mean_coverage")
        if {r["model"] for r in rows} != {"DNN", "DORQF"}:
            raise ValueError("Expected results from both estimators")
        print("PASS  Section 3.2 paired estimation for the common scenario.")


if __name__ == "__main__":
    main()
