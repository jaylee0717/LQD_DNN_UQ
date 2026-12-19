from importlib.util import find_spec

import numpy as np
from scipy.integrate import cumulative_trapezoid
from scipy.stats import gaussian_kde

_has_bandwidth_module = find_spec("KDEpy") is not None


### Samples to PDF
def compute_common_support(*train_data, kappa_L=1.0, kappa_U=1.0,
                            robust=True, q_low=0.001, q_high=0.999):
    """
    Compute a common support [a,b] for all training distributions, using
    either the exact min/max (robust=False) or quantiles (robust=True).  The support is then expanded by a κ·s/√N buffer on each side.

    Parameters:
    - train_data: List of training distributions (each can be a 1D array or list of samples)
    - kappa_L: float, multiplier for the lower buffer (default: 1.0)
    - kappa_U: float, multiplier for the upper buffer (default: 1.0)
    - robust: bool, whether to use quantiles for robust support estimation (default: True)
    - q_low: float, lower quantile for robust support estimation (default: 0.001)
    - q_high: float, upper quantile for robust support estimation (default: 0.999)

    Returns:
    - a: float, lower bound of the common support
    - b: float, upper bound of the common support
    """
    pooled = np.concatenate([
        np.asarray(dist).ravel()
        for collection in train_data
        for dist in collection
    ])

    N = pooled.size
    s = np.std(pooled, ddof=1)
    se = s / np.sqrt(N)

    if robust:
        lo = np.quantile(pooled, q_low)
        hi = np.quantile(pooled, q_high)
    else:
        lo = pooled.min()
        hi = pooled.max()

    a = lo - kappa_L * se
    b = hi + kappa_U * se
    return a, b

def standardize(data, a, b):
    z = [(np.asarray(x) - a) / (b - a) for x in data]  # → [0,1]
    return [x[(x >= 0) & (x <= 1)] for x in z]


def select_global_bandwidth(std_train_X, std_train_Y):
    """
    Compute a Sheather-Jones bandwidth for EACH training
    distribution (both fidelities), then take the MEDIAN as one fixed,
    shared bandwidth.

    Operates on already-standardized ([0,1]) training data.
    """
    from KDEpy.bw_selection import improved_sheather_jones

    sj_bws = []
    for dist in list(std_train_X) + list(std_train_Y):
        z = np.asarray(dist).ravel()
        # KDEpy expects a 2D column vector
        bw = improved_sheather_jones(z.reshape(-1, 1))
        sj_bws.append(bw)

    global_bw = np.median(sj_bws)
    print(f"[Bandwidth] SJ bandwidths: "
          f"min={np.min(sj_bws):.4f}, median={global_bw:.4f}, max={np.max(sj_bws):.4f}")
    return global_bw

def mix_pdf(z_grid, alpha, f):
    u = np.ones_like(z_grid) / (z_grid[-1] - z_grid[0])           # uniform density on [0,1]
    f_alpha = (1 - alpha) * f + alpha * u
    # renormalize (should already integrate to ~1, but be safe)
    f_alpha = f_alpha / np.trapezoid(f_alpha, z_grid)

    return f_alpha


def compute_pdf(data, global_bw, m=100, alpha=0.0, eps_grid=False):
    """
    Build a stabilized PDF on [0,1] from standardized samples.

    Steps:
      1. Gaussian KDE with the FIXED shared bandwidth (converted for scipy)
      2. Evaluate on a grid, normalize to integrate to 1
      3. Mix with uniform:  f^(α) = (1-α) f + α · 1   (guarantees f ≥ α > 0)

    Parameters:
    - data : 1D array of standardized samples in [0,1]
    - global_bw : float
        Fixed absolute bandwidth (in standardized units).
    - m : int
        Number of grid points on [0,1].
    - alpha : float
        Uniform mixing weight. 0 = no mixing. Paper suggests [0.2, 0.5]
        ONLY if density hits near-zero. Keep small if not needed.
    - eps_grid : bool
        Whether to trim the grid endpoints slightly to avoid exact-boundary issues.

    Returns:
    - z_grid : (m,) grid on [0,1]
    - f_alpha : (m,) stabilized PDF on the grid
    """
    z = np.asarray(data).ravel()

    # Grid on [0,1]; optionally trim endpoints to avoid exact-boundary issues
    if eps_grid:
        eps = 1e-3
        z_grid = np.linspace(eps, 1 - eps, m)
    else:
        z_grid = np.linspace(0.0, 1.0, m)

    # --- 1. KDE with FIXED bandwidth ---
    # scipy's bw_method is a MULTIPLIER on σ·n^(-1/5), so to force an
    # absolute bandwidth `global_bw` we divide by the data std.
    kde = gaussian_kde(z)

    # kde.set_bandwidth(bw_method=global_bw / np.std(z, ddof=1))
    kde.set_bandwidth(bw_method = global_bw)
    f = kde(z_grid)

    # --- 2. Normalize to integrate to 1 on [0,1] ---
    f = np.clip(f, 1e-8, None)                 # kill tiny negatives from numerics
    f = f / np.trapezoid(f, z_grid)

    # --- 3. Mix with uniform (u(z) = 1 on [0,1]) ---
    if alpha > 0:
        f_alpha = mix_pdf(z_grid, alpha, f)
    else:
        f_alpha = f

    return z_grid, f_alpha

def build_all_pdfs(std_data_list, global_bw, m=100, alpha=0.1):
    z_grid = None
    pdfs = []
    for data in std_data_list:
        z_grid, f_alpha = compute_pdf(data, global_bw, m=m, alpha=alpha)
        pdfs.append(f_alpha)
    return z_grid, np.array(pdfs)

### PDF to LQD
def lqd_from_pdf(z_grid, f_alpha, m_out=100, eps=0.001, fine_factor=10, *, p_grid=None):
    """
    LQD from a PDF via fine-grid CDF inversion (stable in the tails).
    """
    # --- 1. Interpolate density onto a FINE grid ---
    z_fine = np.linspace(z_grid[0], z_grid[-1], len(z_grid) * fine_factor)
    f_fine = np.interp(z_fine, z_grid, f_alpha)
    f_fine = np.clip(f_fine, 1e-10, None)        # keep strictly positive
    dz = z_fine[1] - z_fine[0]

    # --- 2. Build CDF on the fine grid ---
    cdf = np.cumsum(f_fine) * dz
    cdf = cdf / cdf[-1]                           # ensure ends exactly at 1

    # --- 3. Invert CDF -> quantile (on fine grid = stable) ---
    if p_grid is None:
        p_grid = np.linspace(eps, 1 - eps, m_out)
    Q = np.interp(p_grid, cdf, z_fine)            # <-- fine grid makes this smooth

    # --- 4. LQD = -log f(Q(p)) ---
    f_at_Q = np.interp(Q, z_fine, f_fine)
    f_at_Q = np.clip(f_at_Q, 1e-8, None)          # prevent log-blowup
    lqd = -np.log(f_at_Q)

    return p_grid, lqd, Q[0]

def build_all_lqd_from_pdf(pdf_list, z_grid, m_out=100):
    p_grid, lqds, locs = None, [], []
    for f_alpha in pdf_list:
        p_grid, lqd, loc = lqd_from_pdf(z_grid, f_alpha, m_out=m_out)
        lqds.append(lqd)
        locs.append(loc)
    return p_grid, np.array(lqds), np.array(locs)

def center_lqd(lqd_array):
    """
    Center the LQD array by subtracting the mean across quantiles for each distribution.
    """
    lqd_mean = np.mean(lqd_array, axis=0, keepdims=True)
    lqd_centered = lqd_array - lqd_mean
    return lqd_centered, lqd_mean


### LQD to Quantiles
def lqd_to_quantile(p_grid, lqd, support=(0.0, 1.0)):
    a, b = support
    q_density = np.exp(lqd)
    Q_raw = np.concatenate([[0.0], np.cumsum(0.5 * (q_density[1:] + q_density[:-1])
                                             * np.diff(p_grid))])
    # DON'T stretch to full [a,b] — just shift+scale by the integral's natural span
    # The exp(LQD) integral already has the right *shape* and *scale* in z-units
    # because LQD was built as -log(f) on the standardized [0,1] support.
    Q = a + Q_raw   # only add the location offset, no rescaling
    return Q


def lqd_to_pdf(p_grid, lqd, z_grid, support=(0.0, 1.0)):
    """
    Reconstruct the PDF f(z) on z_grid from an LQD curve.

    Steps:
      1. LQD -> quantile Q(p)          (via lqd_to_quantile)
      2. density at the quantile points: f(Q(p)) = exp(-LQD(p))
      3. resample onto the regular z_grid via interpolation
      4. renormalize to integrate to 1

    Parameters:

    - p_grid  : (K,) probability grid
    - lqd     : (K,) LQD values
    - z_grid  : (M,) regular grid on the support to evaluate the PDF
    - support : (a, b) support used for the quantile rescaling

    Returns:
    - f : (M,) reconstructed PDF on z_grid
    """
    # 1. quantile function (the z-locations)
    Q = lqd_to_quantile(p_grid, lqd, support=support)

    # 2. density value at each quantile location
    f_at_Q = np.exp(-lqd)                      # f(Q(p)) = exp(-LQD)

    # 3. Q may be non-monotone due to numerical noise — enforce sorting
    order = np.argsort(Q)
    Q_sorted = Q[order]
    f_sorted = f_at_Q[order]
    # remove duplicate Q values (interp needs strictly increasing x)
    Q_unique, uidx = np.unique(Q_sorted, return_index=True)
    f_unique = f_sorted[uidx]

    # interpolate onto the regular z_grid
    f = np.interp(z_grid, Q_unique, f_unique, left=0.0, right=0.0)

    # 4. renormalize to integrate to 1
    f = np.clip(f, 0, None)
    area = np.trapezoid(f, z_grid)
    if area > 0:
        f = f / area
    return f

def unmix_pdf(f_alpha, alpha, support_width=1.0):
    """
    Reverse the uniform mixing:  f = (f^(α) - α·u) / (1 - α)
    On [0,1], u(z) = 1.  Renormalize + clip for safety.
    """
    if alpha <= 0:
        return f_alpha
    u = 1.0 / support_width          # uniform density on the standardized support
    f = (f_alpha - alpha * u) / (1 - alpha)
    f = np.clip(f, 0, None)          # un-mixing can push slightly negative
    return f


def unstandardize_grid(z_grid, a, b):
    """Map the standardized [0,1] grid back to the original data scale [a,b]."""
    return a + (b - a) * z_grid

def reconstruct_from_prediction(pred_centered_lqd, mean_curve, p_grid, z_grid,
                                alpha=0.0, support_std=(0.0, 1.0),
                                orig_support=None):
    """
    Full reconstruction from an NN's centered-LQD prediction.

    Parameters:
    - pred_centered_lqd : (K,) NN output (centered LQD)
    - mean_curve        : (K,) training mean LQD curve (to un-center)
    - p_grid, z_grid    : grids
    - alpha             : mixing weight used in forward transform
    - support_std       : standardized support for quantile rescaling, usually (0,1)
    - orig_support      : (a, b) original data support to un-standardize onto.
                        If None, results stay on the standardized [0,1] scale.

    Returns:
        dict with 'lqd', 'quantile', 'pdf' (and un-standardized versions if given)
    """
    # 1. Un-center: add training mean back
    lqd = pred_centered_lqd.ravel() + mean_curve.ravel()

    # 2. Reconstruct quantile + pdf (on standardized support)
    Q_std = lqd_to_quantile(p_grid, lqd, support=support_std)
    f_std = lqd_to_pdf(p_grid, lqd, z_grid, support=support_std)

    # 3. Un-mix (remove uniform contribution)
    f_std = unmix_pdf(f_std, alpha)
    f_std = f_std / np.trapezoid(f_std, z_grid)     # renormalize after un-mix

    out = {'lqd': lqd, 'quantile': Q_std, 'pdf': f_std}

    # 4. Optionally un-standardize back to original data scale
    if orig_support is not None:
        a, b = orig_support
        out['z_original']        = unstandardize_grid(z_grid, a, b)
        out['quantile_original'] = a + (b - a) * Q_std   # Q was on [0,1]
        # density transforms with a Jacobian: f_orig(x) = f_std(z) / (b - a)
        out['pdf_original']      = f_std / (b - a)

    return out


def mix_pdf_corrected(z_grid, f, mixing_weight):
    """Section 3.1 skips normalization when mixing is disabled."""
    return f if mixing_weight == 0 else mix_pdf(z_grid, mixing_weight, f)


def reconstruct_mean_quantile(p, mean_lqd, log_correction=0.0, *, integrator=lqd_to_quantile):
    """Integrate corrected mean LQDs from zero, one row per subject.

    Section 3.2 supplies sigma squared / 2 under its Gaussian noise model.
    Preserve the original vectorized fallback when KDEpy is unavailable.
    """
    corrected = mean_lqd + log_correction
    if integrator is None or not _has_bandwidth_module:
        return cumulative_trapezoid(np.exp(corrected), p, axis=-1, initial=0)
    return np.stack([integrator(p, curve) for curve in corrected])


def centered_quantile(x, p):
    return x - (np.trapezoid(x, p, axis=-1) / (p[-1] - p[0]))[..., None]
