"""DORQF R interface, Bernstein derivatives, and transformations for Section 3.2."""
from __future__ import annotations

import shutil
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import beta as beta_dist


def write_train_for_r(d, p, folder):
    folder.mkdir(parents=True, exist_ok=True)
    xcols = {f"QX_{k:03d}": d["qx"][:, k] for k in range(len(p))}
    ycols = {f"QY_{k:03d}": d["qy"][:, k] for k in range(len(p))}
    pd.DataFrame({"z": d["z"], **xcols, **ycols}).to_csv(folder / "dorqf_train.csv", index=False)
    pd.DataFrame({"p": p}).to_csv(folder / "grid.csv", index=False)


def run_r(script, author, split, p, folder, args, rep):
    write_train_for_r(split, p, folder)
    rfolder = folder / "dorqf_output"
    rfolder.mkdir(exist_ok=True)
    # Honor --rscript and retain the original Windows installation as a fallback.
    rscript = args.rscript
    if rscript == "Rscript" and shutil.which(rscript) is None:
        fallback = Path("C:/Program Files/R/R-4.5.1/bin/Rscript.exe")
        if fallback.is_file():
            rscript = str(fallback)
    cmd = [
        rscript,
        str(script),
        str(folder / "dorqf_train.csv"),
        str(folder / "grid.csv"),
        str(rfolder),
        str(author),
        str(args.dorqf_draws),
        ",".join(str(x) for x in args.r_degrees),
        str(args.seed + rep * 47),
        str(args.r_fixed_degree),
    ]
    start = time.perf_counter()
    proc = subprocess.run(
        cmd, check=False, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
    )
    sec = time.perf_counter() - start
    (folder / "r_log.txt").write_text(proc.stdout, encoding="utf-8")
    if proc.returncode != 0:
        raise RuntimeError(
            f"R failed (code {proc.returncode}), see {folder / 'r_log.txt'}:\n"
            + proc.stdout[-3000:]
        )
    info = pd.read_csv(rfolder / "fit_info.csv").iloc[0]
    point = np.loadtxt(rfolder / "beta_point.csv", delimiter=",", ndmin=2)
    draw = np.loadtxt(rfolder / "beta_draws.csv", delimiter=",", ndmin=2)
    return info, point, draw, sec


def beta_basis_derivative(x, degree):
    """Derivative of author's dbeta(x,k+1,N-k+1) basis, for k=0..N."""
    xx = np.clip(np.asarray(x, dtype=float), 1e-9, 1 - 1e-9)
    out = []
    for k in range(degree + 1):
        value = beta_dist.pdf(xx, k + 1, degree - k + 1)
        out.append(value * (k / xx - (degree - k) / (1 - xx)))
    return np.stack(out, axis=-1)


def analytic_dorqf_lqd(
    coeff,
    qx,
    qx_prime,
    z,
    p,
    degree,
    xmin,
    xmax,
    mean_log_correction=0.0,
    chunk=32,
    return_invalid=True,
):
    """Transform native DORQF coefficient vectors into whole LQD-function draws.

    coeff shape (B,2*(degree+1)+degree). Returns (B,N,K) log Q'(p).
    Training support uses author's affine scaling and clamping of QX.
    Where test QX falls outside training scaling range, derivative of the
    clamped covariate is zero (correct chain rule for the extension).
    """
    coeff = np.atleast_2d(np.asarray(coeff, dtype=float))
    qx = np.asarray(qx)
    qx_prime = np.asarray(qx_prime)
    z = np.asarray(z)
    B = coeff.shape[0]
    N, K = qx.shape
    L = degree + 1
    if coeff.shape[1] != 2 * L + degree:
        raise ValueError(f"DORQF coefficient length mismatch: {coeff.shape[1]}")
    if xmax <= xmin:
        raise ValueError("Invalid training predictor support")
    dp = beta_basis_derivative(p, degree)  # K,L
    fixed0 = coeff[:, :L] @ dp.T
    fixed1 = coeff[:, L : 2 * L] @ dp.T
    hcoef = coeff[:, 2 * L :]  # B,degree ; author dropped basis k=0
    answer = np.empty((B, N, K), dtype=np.float64)
    count_nonpositive = 0
    count_total = 0
    clipped_count = 0
    for lo in range(0, N, chunk):
        hi = min(N, lo + chunk)
        raw = (qx[lo:hi] - xmin) / (xmax - xmin)
        interior = (raw >= 0) & (raw <= 1)
        clipped_count += int((~interior).sum())
        xnorm = np.clip(raw, 0.0, 1.0)
        dh_basis = beta_basis_derivative(xnorm, degree)[..., 1:]  # batch,K,degree
        hprime = np.einsum("nkl,bl->bnk", dh_basis, hcoef, optimize=True)
        scaled_dq = qx_prime[lo:hi] / (xmax - xmin) * interior
        dQ = (
            fixed0[:, None, :]
            + z[lo:hi][None, :, None] * fixed1[:, None, :]
            + hprime * scaled_dq[None, :, :]
        )
        count_nonpositive += int((~np.isfinite(dQ) | (dQ <= 0)).sum())
        count_total += dQ.size
        answer[:, lo:hi, :] = np.log(np.clip(dQ, 1e-8, None)) - mean_log_correction
    diagnostics = {
        "nonpositive_derivative_rate": count_nonpositive / count_total,
        "predictor_outside_training_support_rate": clipped_count / (N * K),
    }
    return (answer, diagnostics) if return_invalid else answer


def transform_dorqf(coef, part, p, degree, xmin, xmax, sigma):
    # DORQF is fitted to E(QY).  Native response LQD target E(log QY')
    # requires subtracting known sigma^2/2 in all three DGPs.
    return analytic_dorqf_lqd(
        coef,
        part["qx"],
        part["qx_prime"],
        part["z"],
        p,
        degree,
        xmin,
        xmax,
        mean_log_correction=0.5 * sigma**2,
    )


def dorqf_qpoint(
    coeff, part: dict, p: np.ndarray, degree: int, xmin: float, xmax: float
) -> np.ndarray:
    """Evaluate the *constrained* author DORQF Q point function; no derivative."""
    cf = np.asarray(coeff, dtype=float).reshape(-1)
    L = degree + 1
    if len(cf) != 2 * L + degree:
        raise ValueError("Coefficient dimensions do not match DORQF degree")
    basis = beta_dist.pdf(
        p[:, None], np.arange(1, L + 1)[None, :], np.arange(L, 0, -1)[None, :]
    )  # (K,L)
    xs = np.clip((part["qx"] - xmin) / (xmax - xmin), 0, 1)
    # Last block omits the first basis (author's identifiability constraint).
    hbasis = beta_dist.pdf(xs[..., None], np.arange(2, L + 1), np.arange(L - 1, 0, -1))
    return (
        (basis @ cf[:L])[None, :]
        + part["z"][:, None] * (basis @ cf[L : 2 * L])[None, :]
        + hbasis @ cf[2 * L :]
    )
