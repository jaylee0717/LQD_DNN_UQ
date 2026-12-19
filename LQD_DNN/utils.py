import numpy as np

# Re-export the original utility names for existing package and flat imports.
if __package__:
    from . import metrics as _metrics
else:
    import metrics as _metrics

import matplotlib.pyplot as plt
from scipy.integrate import cumulative_trapezoid
from scipy.interpolate import interp1d

calculate_y_coverage_metrics = _metrics.calculate_y_coverage_metrics
calculate_alpha_coverage_metrics = _metrics.calculate_alpha_coverage_metrics


def plot_x_and_y_for_observation(input_list, y_centered, true_weights, obs_index=0):
    """Plots the X covariates and Y target for a specific observation."""
    M = len(true_weights)
    if isinstance(input_list, list) and len(input_list) == M + 1:
        covs = input_list[1:]
    elif isinstance(input_list, list) and len(input_list) == M:
        covs = input_list
    else:
        covs = [input_list[:, i, :] for i in range(M)]

    K = covs[0].shape[1]

    ## CHECK FOR HARDCODING
    quantiles = np.linspace(0.001, 0.999, K)
    ##

    fig, axes = plt.subplots(1, M+1, figsize=(5 * (M+1), 4))
    axes[0].plot(quantiles, y_centered[obs_index].flatten(), label="Target LQD")
    axes[0].set_title(f"Target LQD for Observation {obs_index+1}")
    axes[0].legend()
    axes[0].grid(True)
    for i in range(M):
        ax = axes[i+1]
        ax.plot(quantiles, covs[i][obs_index].flatten(), label=f"Covariate {i+1} LQD", color="C0")
        if true_weights.ndim == 1:
            weight_str = f"True Weight: {true_weights[i]:.2f}"
            ax.set_title(f"Covariate {i+1} LQD\n({weight_str})")
            ax.legend(loc="upper left")
        else:
            ax.set_title(f"Covariate {i+1} LQD\n(Varying True Weight)")
            ax2 = ax.twinx()
            ax2.plot(quantiles, true_weights[i], label=f"True $\\alpha_{i+1}(p)$", color="crimson", linestyle="--")
            ax2.set_ylabel("Weight Value", color="crimson")
            ax2.tick_params(axis='y', labelcolor="crimson")
            lines_1, labels_1 = ax.get_legend_handles_labels()
            lines_2, labels_2 = ax2.get_legend_handles_labels()
            ax2.legend(lines_1 + lines_2, labels_1 + labels_2, loc="upper left")
        ax.grid(True)
    plt.tight_layout()
    plt.show()

def plot_keras_loss(history):
    plt.figure(figsize=(5, 3))

    # Extract loss from the history dictionary
    plt.plot(history.history['loss'], label='Training Loss', linewidth=2, color='blue')
    plt.plot(history.history['val_loss'], label='Validation Loss', linewidth=2, linestyle='--', color='orange')

    plt.title("Dist-Dist DNN: Loss Curve (Log Scale)")
    plt.xlabel("Epochs")
    plt.ylabel("Mean Squared Error (LQD Space)")
    plt.legend()
    plt.grid(True, which="both", ls="--", alpha=0.5)

    # Crucial for diagnosing Mean Collapse on centered data
    plt.yscale('log')

    plt.tight_layout()
    plt.show()

def plot_lqd_uncertainty(y_true, y_mean, y_lower, y_upper, y_mean_curve=None, num_samples=5, p_grid=np.linspace(0.001, 0.999, 100),
    figsize=None,
    xlabel="Quantile (p)",
    ylabel="LQD Value",
    title_prefix="Test Observation",
    legend_loc="best",
    band_kwargs=None,
    true_kwargs=None,
    mean_kwargs=None,
    grid_kwargs=None
):
    """
    Plots the True LQD, the Predicted Mean LQD, and Confidence Bands.
    Allows full styling customization through optional parameters and dictionary unpacking.
    """
    # 1. Define default style dictionaries
    default_band = {'color': 'salmon', 'alpha': 0.4, 'label': '95% Confidence Band'}
    default_true = {'color': 'blue', 'linewidth': 2, 'label': 'True LQD'}
    default_mean = {'color': 'red', 'linestyle': '--', 'linewidth': 2, 'label': 'Predicted Mean'}
    default_grid = {'visible': True, 'linestyle': '-', 'alpha': 0.3}

    # 2. Merge user-provided customizations with defaults
    if band_kwargs:
        default_band.update(band_kwargs)
    if true_kwargs:
        default_true.update(true_kwargs)
    if mean_kwargs:
        default_mean.update(mean_kwargs)
    if grid_kwargs:
        default_grid.update(grid_kwargs)

    # Add in mean curve to uncentered data if provided
    if y_mean_curve is not None:
        y_true = y_true + y_mean_curve
        y_mean = y_mean + y_mean_curve
        y_lower = y_lower + y_mean_curve
        y_upper = y_upper + y_mean_curve

    # 3. Handle default figsize dynamically based on number of samples
    if figsize is None:
        figsize = (5 * num_samples, 5)

    # Create subplot layout
    fig, axes = plt.subplots(1, num_samples, figsize=figsize)

    # Ensure axes is iterable even for a single sample
    if num_samples == 1:
        axes = [axes]

    for i in range(num_samples):
        ax = axes[i]

        # 1. Uncertainty Band
        ax.fill_between(p_grid, y_lower[i], y_upper[i], **default_band)

        # 2. True LQD
        ax.plot(p_grid, y_true[i], **default_true)

        # 3. Model Mean Prediction
        ax.plot(p_grid, y_mean[i], **default_mean)

        # Formatting
        ax.set_title(f"{title_prefix} {i+1}")
        ax.set_xlabel(xlabel)
        if i == 0:
            ax.set_ylabel(ylabel)

        ax.grid(**default_grid)
        ax.legend(loc=legend_loc)

    plt.tight_layout()
    plt.show()


def plot_alpha_uq(quantiles, alpha_uq_dict, true_alphas=None, title="Alpha UQ (95% Credible Intervals)"):
    """
    Plots the posterior mean and 95% credible intervals for varying coefficients.

    Args:
        quantiles: 1D array of the quantile grid (p_k)
        alpha_uq_dict: Dictionary containing 'mean', 'lower', 'upper' for each covariate
        true_alphas: Optional list of true alpha arrays to overlay [true_alpha_1, true_alpha_2, ...]
    """
    num_plots = len(alpha_uq_dict)
    fig, axes = plt.subplots(1, num_plots, figsize=(6 * num_plots, 4))

    # Handle the case where num_plots is 1
    if num_plots == 1:
        axes = [axes]

    for i, (cov_name, uq_data) in enumerate(alpha_uq_dict.items()):
        ax = axes[i]

        # 1. Extract the UQ data
        mean_curve = uq_data['mean']
        lower_bound = uq_data['lower']
        upper_bound = uq_data['upper']

        # 2. Plot the 95% Credible Interval Band
        ax.fill_between(quantiles, lower_bound, upper_bound,
                        color='red', alpha=0.2, label='95% Credible Band')

        # 3. Plot the Posterior Mean
        ax.plot(quantiles, mean_curve, color='red', linestyle='--',
                linewidth=2, label='Posterior Mean')

        # 4. (Optional) Overlay the True Alpha if provided
        if true_alphas is not None and i < len(true_alphas):
            ax.plot(quantiles, true_alphas[i], color='blue', linestyle='-',
                    linewidth=2, label='True Alpha')

        # 5. Add the Zero Reference Line (Crucial for statistical significance)
        ax.axhline(0, color='black', linestyle='--', linewidth=1)

        # Formatting
        ax.set_title(f"{cov_name}")
        ax.set_xlabel("Quantile (p)")
        ax.set_ylabel("Coefficient Value")
        ax.legend(loc="best")
        ax.grid(True, alpha=0.3)

    fig.suptitle(title, fontsize=14, y=1.05)
    plt.tight_layout()
    plt.show()


def plot_distribution_uq(mc_lqd_samples, quantiles, plot_type="pdf",
                         common_x_grid=None, starting_x_anchor=0.0,
                         true_lqd=None, title=None):
    """
    Transforms LQD samples into either PDFs or Quantile functions, calculates
    uncertainty, and plots the result with the true function overlaid.

    Args:
        mc_lqd_samples: 2D array (num_passes, K)
        quantiles: 1D array (K,) representing the p-grid
        plot_type: "pdf" or "quantile"
        common_x_grid: 1D array for the PDF x-axis (Required if plot_type="pdf")
        starting_x_anchor: Float to anchor the integration (min value of data)
        true_lqd: (Optional) 1D array (K,) of the true LQD
        title: (Optional) String plot title
    """
    num_passes, K = mc_lqd_samples.shape

    if plot_type == "quantile":
        # ==========================================
        # MODE 1: QUANTILE FUNCTION, Q(p)
        # ==========================================
        q_samples = np.zeros((num_passes, K))

        # 1. Transform each pass
        for i in range(num_passes):
            lqd_pass = mc_lqd_samples[i, :]
            q_density = np.exp(lqd_pass)
            # Since the x-axis is the fixed p-grid, no interpolation is needed!
            q_samples[i, :] = cumulative_trapezoid(q_density, quantiles, initial=0) + starting_x_anchor

        # 2. Calculate UQ Percentiles directly on the p-grid
        mean_curve = np.mean(q_samples, axis=0)
        lower_curve = np.percentile(q_samples, 2.5, axis=0)
        upper_curve = np.percentile(q_samples, 97.5, axis=0)

        # 3. Handle the True Function
        true_curve = None
        if true_lqd is not None:
            q_density_true = np.exp(true_lqd)
            true_curve = cumulative_trapezoid(q_density_true, quantiles, initial=0) + starting_x_anchor

        # 4. Plot Quantile
        plt.figure(figsize=(8, 5))
        plt.fill_between(quantiles, lower_curve, upper_curve, color='red', alpha=0.2, label='95% Credible Band')
        plt.plot(quantiles, mean_curve, color='red', linestyle='--', linewidth=2.5, label='Posterior Mean')
        if true_curve is not None:
            plt.plot(quantiles, true_curve, color='blue', linewidth=2, label='True Quantile Q(p)')

        plt.title(title if title else "Predicted Quantile Function Q(p)", fontsize=14)
        plt.xlabel("Quantile Probability (p)", fontsize=12)
        plt.ylabel("Data Domain (x)", fontsize=12)

        # Quantile functions must be strictly increasing, so grid lines help visual tracking
        plt.grid(True, alpha=0.3)
        plt.legend(loc='best')
        plt.tight_layout()
        plt.show()

        return quantiles, mean_curve, lower_curve, upper_curve

    elif plot_type == "pdf":
        # ==========================================
        # MODE 2: PROBABILITY DENSITY, f(x)
        # ==========================================
        if common_x_grid is None:
            raise ValueError("common_x_grid must be provided for PDF plotting.")

        pdf_samples_interp = np.zeros((num_passes, len(common_x_grid)))

        # 1. Transform and Interpolate each pass
        for i in range(num_passes):
            lqd_pass = mc_lqd_samples[i, :]
            q_density = np.exp(lqd_pass)
            Q_p = cumulative_trapezoid(q_density, quantiles, initial=0) + starting_x_anchor
            pdf_p = np.exp(-lqd_pass)

            interpolator = interp1d(Q_p, pdf_p, kind='linear', bounds_error=False, fill_value=0.0)
            pdf_samples_interp[i, :] = interpolator(common_x_grid)

        # 2. Calculate UQ Percentiles on the Common X-Grid
        mean_curve = np.mean(pdf_samples_interp, axis=0)
        lower_curve = np.percentile(pdf_samples_interp, 2.5, axis=0)
        upper_curve = np.percentile(pdf_samples_interp, 97.5, axis=0)

        # 3. Handle the True Function
        true_curve = None
        if true_lqd is not None:
            q_density_true = np.exp(true_lqd)
            Q_p_true = cumulative_trapezoid(q_density_true, quantiles, initial=0) + starting_x_anchor
            pdf_p_true = np.exp(-true_lqd)

            interp_true = interp1d(Q_p_true, pdf_p_true, kind='linear', bounds_error=False, fill_value=0.0)
            true_curve = interp_true(common_x_grid)

        # 4. Plot PDF
        plt.figure(figsize=(8, 5))
        plt.fill_between(common_x_grid, lower_curve, upper_curve, color='red', alpha=0.2, label='95% Credible Band')
        plt.plot(common_x_grid, mean_curve, color='red', linestyle='--', linewidth=2.5, label='Posterior Mean')
        if true_curve is not None:
            plt.plot(common_x_grid, true_curve, color='blue', linewidth=2, label='True PDF f(x)')

        plt.title(title if title else "Predicted Probability Density f(x)", fontsize=14)
        plt.xlabel("Data Domain (x)", fontsize=12)
        plt.ylabel("Density f(x)", fontsize=12)
        plt.ylim(bottom=0)

        plt.grid(True, alpha=0.3)
        plt.legend(loc='best')
        plt.tight_layout()
        plt.show()

        return common_x_grid, mean_curve, lower_curve, upper_curve

    else:
        raise ValueError("plot_type must be either 'quantile' or 'pdf'")


def cross_quantile_covariance(y_true, y_mean, p_grid,
                              trust_range=(0.05, 0.90),
                              standardize_diag=True, title=None,
                              cov_clim=None, corr_clim=(-1.0, 1.0)):
    """
    Parameters
    ----------
    cov_clim : tuple (vmin, vmax) or None, default=None
        Color limits for the covariance heatmap. If None, defaults symmetrically
        to (-max(|Sigma|), max(|Sigma|)).
    corr_clim : tuple (vmin, vmax) or None, default=(-1.0, 1.0)
        Color limits for the correlation heatmap. If None, defaults to (-1.0, 1.0).
    """
    resid = y_true - y_mean                         # (N, K)

    # --- Restrict to trustworthy bulk range ---
    lo, hi = trust_range
    mask = (p_grid >= lo) & (p_grid <= hi)
    k_idx = np.where(mask)[0]
    r = resid[:, k_idx]                             # (N, K_trust)
    p_trust = p_grid[k_idx]

    # --- Center residuals across observations ---
    r_centered = r - r.mean(axis=0, keepdims=True)

    # --- Empirical covariance across quantiles ---
    Sigma = np.cov(r_centered, rowvar=False)        # (K_trust, K_trust)

    # --- Correlation matrix ---
    Corr = None
    if standardize_diag:
        d = np.sqrt(np.clip(np.diag(Sigma), 1e-12, None))
        Corr = Sigma / np.outer(d, d)

    # --- Resolve colorbar limits ---
    if cov_clim is not None:
        cov_vmin, cov_vmax = cov_clim
    else:
        max_abs = np.max(np.abs(Sigma))
        cov_vmin, cov_vmax = -max_abs, max_abs

    if corr_clim is not None:
        corr_vmin, corr_vmax = corr_clim
    else:
        corr_vmin, corr_vmax = -1.0, 1.0

    # --- Visualize ---
    ncols = 2 if Corr is not None else 1
    fig, axes = plt.subplots(1, ncols, figsize=(7 * ncols, 6), squeeze=False)

    im0 = axes[0, 0].imshow(Sigma, origin='lower', aspect='auto',
                            extent=[p_trust[0], p_trust[-1],
                                    p_trust[0], p_trust[-1]],
                            cmap='RdBu_r',
                            vmin=cov_vmin,
                            vmax=cov_vmax)
    axes[0, 0].set_title(title if title else "Residual cross-quantile COVARIANCE")
    axes[0, 0].set_xlabel("Quantile p_j")
    axes[0, 0].set_ylabel("Quantile p_k")
    fig.colorbar(im0, ax=axes[0, 0], fraction=0.046)

    if Corr is not None:
        im1 = axes[0, 1].imshow(Corr, origin='lower', aspect='auto',
                                extent=[p_trust[0], p_trust[-1],
                                        p_trust[0], p_trust[-1]],
                                cmap='RdBu_r',
                                vmin=corr_vmin,
                                vmax=corr_vmax)
        axes[0, 1].set_title(f"{title} - CORRELATION" if title else "Residual cross-quantile CORRELATION")
        axes[0, 1].set_xlabel("Quantile p_j")
        axes[0, 1].set_ylabel("Quantile p_k")
        fig.colorbar(im1, ax=axes[0, 1], fraction=0.046)

    plt.tight_layout()
    plt.show()

    # --- Quick numeric summary of off-diagonal structure ---
    if Corr is not None:
        off = Corr[~np.eye(Corr.shape[0], dtype=bool)]
        print(f"Trusted quantiles: {len(k_idx)}  (p in [{lo}, {hi}])")
        print(f"Mean off-diagonal correlation: {off.mean():.3f}")
        print(f"Max  off-diagonal correlation: {off.max():.3f}")
        Kt = Corr.shape[0]
        lag_corr = [np.mean(np.diag(Corr, k)) for k in range(1, min(Kt, 20))]
        print("Avg correlation by lag (1..):", np.round(lag_corr, 3))

    return Sigma, Corr, p_trust
