"""Separate generators for the original package, sensitivity study and benchmark."""
from __future__ import annotations

import numpy as np
from scipy.integrate import cumulative_trapezoid
from scipy.linalg import cholesky
from scipy.stats import beta as beta_dist
from scipy.stats import norm, skewnorm

from .transformations import lqd_from_pdf, mix_pdf, mix_pdf_corrected

SCENARIOS = ("common", "lqd", "quantile")


def random_pdf(z_grid, rng, distribution="skew-normal"):
    """Generate a normal or skew-normal mixture using the predictor RNG."""
    if distribution not in ("normal", "skew-normal"):
        raise ValueError("distribution must be 'normal' or 'skew-normal'")
    f = np.zeros_like(z_grid)
    lo, hi = z_grid[0] + 1.5, z_grid[-1] - 1.5
    for _ in range(rng.integers(3, 7)):
        mu = rng.uniform(0.6 * lo, 0.6 * hi)
        scale = 10 ** rng.uniform(-0.5, 0.4)
        if distribution == "skew-normal":
            shape = rng.uniform(-6.0, 6.0)
            component = skewnorm.pdf(z_grid, a=shape, loc=mu, scale=scale)
        else:
            component = norm.pdf(z_grid, loc=mu, scale=scale)
        weight = rng.exponential(1.0)
        f += weight * component
    f = np.maximum(f, 1e-8)
    return f / np.trapezoid(f, z_grid)


def simulate_distributions_from_pdf(n_samples=500, M=2, K=100,
                                    z_range=(-6, 6), n_z=400,
                                    alpha = 0.1, sigma=0.1, length_scale=0.2, eps=1e-3, seed=42):
    """
    Simulate X covariate distributions from smooth PDFs, build Y's LQD as the
    model postulates (linear combination of centered X LQDs + Gaussian noise),
    and return centered LQD tensors plus true_weights.

    Returns:
        p_grid       : (K,)
        X_lqd   : (n_samples, M, K)
        y_lqd   : (n_samples, K)
        true_weights : (M, K)
    """
    rng = np.random.default_rng(seed)
    z_grid = np.linspace(z_range[0], z_range[1], n_z)

    # Fixed linear-combination weights (the ground truth to recover)
    X_lqd = np.zeros((n_samples, M, K))
    y_lqd = np.zeros((n_samples, K))
    p_grid = np.linspace(eps, 1 - eps, K)

    # --- Generate ground-truth weights ---
    true_weights = np.zeros((M, K))
    sqdist = (p_grid.reshape(-1, 1) - p_grid.reshape(1, -1)) ** 2
    cov_matrix = np.exp(-0.5 * sqdist / (length_scale ** 2)) + 1e-8 * np.eye(K)
    for m in range(M):
        true_weights[m, :] = rng.multivariate_normal(np.zeros(K), cov_matrix)

    for i in range(n_samples):
        y_lqd_k = np.zeros(K)
        for m in range(M):
            f_vals = random_pdf(z_grid, rng)
            f_vals = mix_pdf(z_grid, alpha=alpha, f=f_vals)
            p_grid, x_lqd_k, _ = lqd_from_pdf(z_grid, f_vals, m_out=K, eps=eps)
            X_lqd[i, m, :] = x_lqd_k
            y_lqd_k += true_weights[m] * x_lqd_k   # use fixed weights
        noise = rng.normal(0, sigma, K)
        y_lqd_k += noise
        y_lqd[i, :] = y_lqd_k

    return p_grid, X_lqd, y_lqd, true_weights

def plot_data_generation_example(X, y, true_weights, p_grid=None, sample_idx=0):
    """
    Plots the data generation process for a concurrent functional linear model.
    """
    M = X.shape[1]
    K = X.shape[2]
    if p_grid is None:
        p_grid = np.linspace(0.001, 0.999, K)

    # Create the M+1 by 2 grid
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(M + 1, 2, figsize=(7, 2 * (M + 1)), constrained_layout=True)

    # --- Rows 1 to M: Plot X_m and alpha_m ---
    for m in range(M):
        # Flatten the trailing dimension if it exists (K, 1) -> (K,)
        x1 = X[sample_idx][m].flatten()

        # Column 1: The X Covariates
        ax_x = axes[m, 0]
        ax_x.plot(p_grid, x1, color='dodgerblue', linewidth=2, label='Sample A')
        ax_x.set_title(f"Covariate $X_{m+1}$ (Uncentered LQD)")
        ax_x.set_ylabel("LQD Value")
        ax_x.grid(True, linestyle='--', alpha=0.5)
        if m == 0:
            ax_x.legend()

        # Column 2: The True Weight Curve
        ax_w = axes[m, 1]
        ax_w.plot(p_grid, true_weights[m, :], color='crimson', linewidth=2, linestyle='--')
        ax_w.axhline(0, color='black', linewidth=1, linestyle=':')
        ax_w.set_title(f"True Weight Curve $\\alpha_{m+1}(p)$")
        ax_w.set_ylabel("Weight Value")
        ax_w.grid(True, linestyle='--', alpha=0.5)

    # --- Row M+1: Plot Y and the Component Breakdown ---

    # Column 1: The resulting Y Target
    y1 = y[sample_idx].flatten()

    ax_y = axes[M, 0]
    ax_y.plot(p_grid, y1, color='dodgerblue', linewidth=2, label='Sample A Target')
    ax_y.set_title("Resulting Target $Y$ (Uncentered LQD)")
    ax_y.set_xlabel("Quantile (p)")
    ax_y.set_ylabel("LQD Value")
    ax_y.grid(True, linestyle='--', alpha=0.5)
    ax_y.legend()

    # Column 2: Component Breakdown for Sample A (How Y is made)
    ax_breakdown = axes[M, 1]

    # Plot the individual alpha * X terms
    for m in range(M):
        x1 = X[sample_idx][m].flatten()
        component = x1 * true_weights[m]
        ax_breakdown.plot(p_grid, component, linewidth=1.5, alpha=0.8,
                          label=f'Term {m+1}: $\\alpha_{m+1} \\cdot X_{m+1}$')

    # Plot the final summed Y (Sample A) as a thick dashed line over the top
    ax_breakdown.plot(p_grid, y1, color='black', linewidth=3, linestyle='--', label='Final Summed $Y$')

    ax_breakdown.set_title("Component Breakdown for Sample " + str(sample_idx))
    ax_breakdown.set_xlabel("Quantile (p)")
    ax_breakdown.set_ylabel("Contribution to Y")
    ax_breakdown.grid(True, linestyle='--', alpha=0.5)
    ax_breakdown.legend(loc='best', fontsize='small')

    plt.suptitle(f"DGP for sample {sample_idx}", fontsize=16, fontweight='bold')
    plt.show()


def simulate_pdf_mixture(n, sigma, length_scale, *, seed, replicate, m, k, eps,
                         z_min, z_max, n_z, pdf_family, density_mix):
    """Return uncentered p, X, y, conditional mean and coefficients.

    Each replicate shares GP, predictor and noise innovations across sweeps.
    Larger N extends the same sequence of subjects.
    """
    p = np.linspace(eps, 1 - eps, k)
    seeds = np.random.SeedSequence([seed, replicate]).spawn(3)
    rng_gp, rng_pdf, rng_eps = [np.random.default_rng(s) for s in seeds]
    sqdist = (p[:, None] - p[None, :]) ** 2
    cov = np.exp(-0.5 * sqdist / length_scale**2)
    # Couple GP draws across length scales.
    L = np.linalg.cholesky(cov + 1e-8 * np.eye(k))
    alpha_true = rng_gp.standard_normal((m, k)) @ L.T

    z_grid = np.linspace(z_min, z_max, n_z)
    if z_grid[0] + 1.5 >= z_grid[-1] - 1.5:
        raise ValueError("z support must be wider than 3 for this PDF generator")
    X = np.empty((n, m, k), dtype=np.float32)
    for i in range(n):
        for j in range(m):
            f = random_pdf(z_grid, rng_pdf, distribution=pdf_family)
            f = mix_pdf_corrected(z_grid, f, density_mix)
            X[i, j, :] = lqd_from_pdf(z_grid, f, p_grid=p)[1]

    mean_y = np.einsum("nmk,mk->nk", X, alpha_true, optimize=True)
    y = mean_y + sigma * rng_eps.standard_normal(mean_y.shape)
    return (p, X, y.astype(np.float32), mean_y.astype(np.float32),
            alpha_true.astype(np.float32))


def gp_noise(
    n: int, p: np.ndarray, rng: np.random.Generator, sigma: float, length_scale: float
) -> np.ndarray:
    """Independent Gaussian processes across subjects, RBF within subjects."""
    d = p[:, None] - p[None, :]
    covariance = np.exp(-0.5 * (d / length_scale) ** 2)
    L = cholesky(covariance + 1e-10 * np.eye(len(p)), lower=True)
    return sigma * (rng.standard_normal((n, len(p))) @ L.T)


def simulate_three_scenarios(
    scenario: str,
    n: int,
    p: np.ndarray,
    seed: int,
    sigma: float = 0.15,
    gp_length_scale: float = 0.2,
) -> dict:
    """Generate the exact common LQD estimand, observed Q, and observed LQD.

    GP residuals have marginal N(0,sigma^2) at each p.  When E Q'_Y is
    available, E log Q'_Y = log (E Q'_Y) - sigma^2/2 under the designs below.
    The numerical Q observations use positive-increment quadrature, ensuring
    monotonicity and exact *gridwise* mean Q for common/quantile designs.
    """
    if scenario not in SCENARIOS:
        raise ValueError(f"Unknown scenario {scenario}")
    rng = np.random.default_rng(seed)
    a = rng.uniform(1.5, 6.0, n)
    b = rng.uniform(1.5, 6.0, n)
    z = rng.uniform(0, 1, n)
    qx = beta_dist.ppf(p[None, :], a[:, None], b[:, None])
    fx = beta_dist.pdf(qx, a[:, None], b[:, None])
    if np.any(~np.isfinite(fx)) or np.any(fx <= 0):
        raise RuntimeError("Beta quantile/density evaluation failed")
    qxp = 1.0 / fx
    psi_x = -np.log(fx)
    eps = gp_noise(n, p, rng, sigma, gp_length_scale)
    s2 = sigma**2
    if scenario == "common":
        # E[QY|X,z] = .85 QX (DORQF h(x)=.85x).
        # E[psiY|X,z] = log(.85)+psiX-sigma^2/2 (DNN concurrent model).
        qbar = 0.85 * qx
        qbar_prime = 0.85 * qxp
        mu = np.log(qbar_prime) - 0.5 * s2
        psi_y = mu + eps
        # Quadrature with Qbar as integration variable yields E[QY]=Qbar
        # exactly on the grid, avoiding bias from integrating steep QX' in p.
        qy = qbar[:, [0]] + cumulative_trapezoid(np.exp(eps - 0.5 * s2), x=qbar, axis=1, initial=0)
    elif scenario == "lqd":
        alpha0 = 0.35 + 0.15 * np.sin(2 * np.pi * p)
        alpha1 = 0.20 * np.cos(np.pi * p)
        alpha2 = 1.0 + 0.15 * np.sin(2 * np.pi * p)
        mu = alpha0[None, :] + z[:, None] * alpha1[None, :] + alpha2[None, :] * psi_x
        psi_y = mu + eps
        qbar_prime = np.exp(mu + 0.5 * s2)
        # Only location differences matter; all Q functions share p0 anchor 0.
        qbar = cumulative_trapezoid(qbar_prime, x=p, axis=1, initial=0)
        qy = cumulative_trapezoid(np.exp(psi_y), x=p, axis=1, initial=0)
    else:  # quantile
        qbar = (
            0.3
            + 1.8 * p[None, :]
            + 0.15 * p[None, :] ** 2
            + 0.12 * z[:, None] * np.sin(np.pi * p)[None, :]
            + 0.65 * qx
            + 0.15 * qx**2
        )
        qbar_prime = (
            1.8
            + 0.30 * p[None, :]
            + 0.12 * np.pi * z[:, None] * np.cos(np.pi * p)[None, :]
            + (0.65 + 0.30 * qx) * qxp
        )
        if np.any(qbar_prime <= 0):
            raise RuntimeError("Quantile DGP does not have positive derivative")
        mu = np.log(qbar_prime) - 0.5 * s2
        psi_y = mu + eps
        qy = qbar[:, [0]] + cumulative_trapezoid(np.exp(eps - 0.5 * s2), x=qbar, axis=1, initial=0)
    if not (
        np.all(np.isfinite(qy))
        and np.all(np.isfinite(psi_y))
        and np.all(np.diff(qy, axis=1) > 0)
        and np.all(qbar_prime > 0)
    ):
        raise RuntimeError("Invalid or nonmonotone generated response")
    return {
        "a": a,
        "b": b,
        "z": z,
        "qx": qx,
        "qx_prime": qxp,
        "psi_x": psi_x,
        "eps": eps,
        "qbar": qbar,
        "qbar_prime": qbar_prime,
        "mu": mu,
        "psi_y": psi_y,
        "qy": qy,
    }


def make_timing_data(n: int, k: int, m: int, sigma: float, seed: int,
                     test_fraction: float):
    """Generate smooth timing-only LQDs and center using training means."""
    rng = np.random.default_rng(seed)
    p = np.linspace(0.001, 0.999, k, dtype=np.float32)
    t = p[None, None, :]
    basis = np.stack([
        np.ones(k),
        np.sin(2 * np.pi * p),
        np.cos(2 * np.pi * p),
        2 * (p - 0.5),
        np.sin(4 * np.pi * p),
    ], axis=0).astype(np.float32)  # 5 x K
    x_weights = rng.normal(0, [0.38, 0.38, 0.30, 0.18, 0.10], size=(n, m, 5))
    x = np.einsum("nmb,bk->nmk", x_weights, basis, optimize=True).astype(np.float32)
    x += (0.12 * rng.normal(size=(n, m, 1))
          * np.cos((np.arange(m)[None, :, None] + 1.0) * np.pi * t)).astype(np.float32)
    alpha = np.stack([
        0.65 / (1 + 0.2*j)
        + 0.28 * np.sin((j+1) * np.pi * p + 0.35*j)
        + 0.10 * np.cos(2 * np.pi * p + j)
        for j in range(m)
    ], axis=0).astype(np.float32)
    y = np.einsum("nmk,mk->nk", x, alpha, optimize=True)
    y += rng.normal(0, sigma, size=(n, k)).astype(np.float32)

    n_train = n - max(1, int(round(n * test_fraction)))
    idx = rng.permutation(n)
    train_idx, test_idx = idx[:n_train], idx[n_train:]

    x_train_mean = x[train_idx].mean(axis=0, keepdims=True)
    y_train_mean = y[train_idx].mean(axis=0, keepdims=True)
    x = x - x_train_mean
    y = y - y_train_mean

    p_all = np.broadcast_to(p[None, :, None], (n, k, 1)).copy()

    def inputs(idx):
        return [p_all[idx]] + [np.ascontiguousarray(x[idx, j, :, None]) for j in range(m)]

    inputs_train, inputs_test = inputs(train_idx), inputs(test_idx)
    y_train = np.ascontiguousarray(y[train_idx, :, None])
    y_test = np.ascontiguousarray(y[test_idx, :, None])
    return p, inputs_train, y_train, inputs_test, y_test
