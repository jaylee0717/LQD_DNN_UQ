"""Pointwise interval and integrated-error metrics with study-specific scaling."""
import io
from contextlib import redirect_stdout

import numpy as np

if __package__:
    from .transformations import centered_quantile
else:
    from transformations import centered_quantile


def calculate_y_coverage_metrics(y_true, y_lower, y_upper, y_pred, p_grid=None):
    """
    Calculates:
      - Empirical Coverage Rate (ECR)
      - Mean Interval Width (MIW)
      - Mean Interval Score (MIS)
      - Mean Integrated Squared Error (MISE)

    Shapes:
      y_true, y_lower, y_upper, y_pred: (N_test, K)
      p_grid: (K,)
    """

    y_true = np.asarray(y_true)
    y_lower = np.asarray(y_lower)
    y_upper = np.asarray(y_upper)
    y_pred = np.asarray(y_pred)

    N_test, K = y_true.shape

    if p_grid is None:
        p_grid = np.linspace(0, 1, K)
    else:
        p_grid = np.asarray(p_grid).reshape(-1)

    # Global Metrics
    is_covered = (y_true >= y_lower) & (y_true <= y_upper)
    global_ecr = np.mean(is_covered)
    global_miw = np.mean(y_upper - y_lower)

    # Quantile-Specific Metrics
    k_specific_ecr = np.mean(is_covered, axis=0)
    k_specific_miw = np.mean(y_upper - y_lower, axis=0)

    # Interval Score
    alpha = 0.05

    width_penalty = y_upper - y_lower
    lower_penalty = (2.0 / alpha) * (y_lower - y_true) * (y_true < y_lower)
    upper_penalty = (2.0 / alpha) * (y_true - y_upper) * (y_true > y_upper)

    pointwise_scores = width_penalty + lower_penalty + upper_penalty
    mean_interval_score = np.mean(pointwise_scores)

    # Mean Integrated Squared Error (MISE)
    squared_errors = (y_true - y_pred) ** 2

    # Trapezoidal integration across p for each test subject
    ise_per_subject = np.sum(
        0.5 * (squared_errors[:, :-1] + squared_errors[:, 1:])
        * np.diff(p_grid)[None, :],
        axis=1
    )

    mise = np.mean(ise_per_subject)

    print("=== y Prediction UQ Metrics ===")
    print("Target Coverage:    0.9500")
    print(f"Actual Empirical Coverage Rate (global): {global_ecr:.4f}")
    print(f"Mean Width (global): {global_miw:.4f}")
    print(f"Mean Interval Score (global): {mean_interval_score:.4f}")
    print(f"Mean Integrated Squared Error (MISE): {mise:.6f}\n")

    return (
        global_ecr,
        global_miw,
        k_specific_ecr,
        k_specific_miw,
        mean_interval_score,
        mise
    )


def calculate_alpha_coverage_metrics(alpha_uq_dict, true_alphas_list, p_grid=None):
    """
    Calculates ECR, MIW, and ISE for each varying coefficient.

    Args:
        alpha_uq_dict: Dictionary output from get_uq_for_alphas()
        true_alphas_list: List [true_a1, true_a2, ...]
        p_grid: Quantile grid of shape (K,)
    """
    print("=== Alpha Coefficient UQ Metrics ===")

    results = {}

    for i, (cov_name, uq_data) in enumerate(alpha_uq_dict.items()):
        if i >= len(true_alphas_list):
            break

        true_alpha = np.asarray(true_alphas_list[i]).flatten()
        mean_alpha = np.asarray(uq_data['mean']).flatten()
        lower_bound = np.asarray(uq_data['lower']).flatten()
        upper_bound = np.asarray(uq_data['upper']).flatten()

        K = len(true_alpha)

        if p_grid is None:
            p = np.linspace(0.001, 0.999, K)
        else:
            p = np.asarray(p_grid).flatten()

        if not all(len(a) == K for a in
                   (mean_alpha, lower_bound, upper_bound, p)):
            raise ValueError("Coefficient arrays and p_grid must have matching lengths.")

        if np.any(np.diff(p) <= 0):
            raise ValueError("p_grid must be strictly increasing.")

        # Coverage
        is_covered = (
            (true_alpha >= lower_bound) &
            (true_alpha <= upper_bound)
        )
        ecr = np.mean(is_covered)

        # Mean Interval Width
        miw = np.mean(upper_bound - lower_bound)

        # Integrated Squared Error
        squared_error = (mean_alpha - true_alpha) ** 2

        ise = np.sum(
            0.5 * (squared_error[:-1] + squared_error[1:])
            * np.diff(p)
        )

        results[cov_name] = {
            'ECR': ecr,
            'MIW': miw,
            'ISE': ise
        }

        print(f"{cov_name}:")
        print(f"  Empirical Coverage Rate: {ecr:.4f}")
        print(f"  Mean Interval Width:     {miw:.4f}")
        print(f"  Integrated Squared Error: {ise:.6f}")

    return results


def integral_mse(pred, target, p):
    """Mean (across subjects/functions) normalized integrated squared error."""
    loss = (np.asarray(pred) - np.asarray(target))**2
    return float(np.mean(np.trapezoid(loss, p, axis=-1) / (p[-1] - p[0])))


def band_stats(truth, lower, upper):
    truth = np.asarray(truth)
    width = np.asarray(upper) - np.asarray(lower)
    covered = (truth >= lower) & (truth <= upper)
    mis_score = width + (2.0 / 0.05) * (
        np.maximum(lower - truth, 0) + np.maximum(truth - upper, 0)
    )
    return dict(coverage=float(covered.mean()), width=float(width.mean()),
                interval_score=float(mis_score.mean()))


def estimation_metrics(
    true_mu, observed, point, draws, p, tail_p=0.05, true_qbar=None, point_qbar=None,
    *, coverage_fn=calculate_y_coverage_metrics,
):
    """95% estimation intervals only; truth is E[psi_Y|X,z], NEVER noisy Y."""
    lo, hi = np.percentile(draws, [2.5, 97.5], axis=0)
    # Suppress the helper's prediction report. The benchmark prints its own summary.
    with redirect_stdout(io.StringIO()):
        coverage, width, coverage_p, width_p, score, mise = coverage_fn(
            true_mu, lo, hi, point, p_grid=p
        )
    # LQD_DNN returns the integral. Section 3.2 reports the average over the grid span.
    span = p[-1] - p[0]
    sq = (point - true_mu) ** 2
    mask = (p <= tail_p) | (p >= 1 - tail_p)

    def average_integral(s):
        return float(np.mean(np.trapezoid(s, p, axis=-1) / span))

    result = {
        "mu_mise": float(mise / span),
        "tail_mu_mise": float(np.mean(sq[:, mask])),  # evenly spaced tail-grid quadrature
        "observed_mise": average_integral((point - observed) ** 2),
        "mean_coverage": float(coverage),
        "mean_width": float(width),
        "mean_interval_score": float(score),
        "mean_simultaneous_coverage": float(
            np.mean(np.all((true_mu >= lo) & (true_mu <= hi), axis=1))
        ),
        "mean_tail_coverage": float(np.mean(coverage_p[mask])),
        "mean_tail_width": float(np.mean(width_p[mask])),
    }
    if true_qbar is not None and point_qbar is not None:
        result["centered_q_mise"] = average_integral(
            (centered_quantile(point_qbar, p) - centered_quantile(true_qbar, p)) ** 2
        )
    return result, {"mean_lo": lo, "mean_hi": hi}


def diagnostic_from_refits(points, variances, bounds, true_mu, p, scenario, n):
    points = np.stack(points)
    variances = np.stack(variances)
    bounds = np.stack(bounds)  # (rep,2,N_fixed,K)
    if len(points) < 3:
        return None
    v_mc = float(np.mean(variances))
    v_refit = float(np.mean(points.var(axis=0, ddof=1)))
    avg = points.mean(axis=0)
    sq_bias = (avg - true_mu) ** 2
    return {
        "scenario": scenario,
        "n": n,
        "refits": len(points),
        "rms_dropout_sd": np.sqrt(v_mc),
        "rms_across_refit_sd": np.sqrt(v_refit),
        "dropout_to_across_sd_ratio": np.sqrt(v_mc / v_refit) if v_refit > 0 else np.nan,
        "rms_bias_of_mean_refit": np.sqrt(np.mean(sq_bias)),
        "refit_rmse": float(np.sqrt(np.mean((points - true_mu[None]) ** 2))),
        "fixed_eval_coverage": float(
            np.mean((true_mu[None] >= bounds[:, 0]) & (true_mu[None] <= bounds[:, 1]))
        ),
    }
