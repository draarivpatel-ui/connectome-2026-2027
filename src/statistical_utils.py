"""Deterministic covariate adjustment, blocked null tests, and resampling.

Freedman-Lane residual permutations are restricted to the declared exchangeability
blocks. Standardized effects use fixed complete-case reference standard deviations.
"""
from __future__ import annotations

import hashlib
import numpy as np
from scipy.stats import t as t_distribution

SEED = 42
N_PERMUTATIONS = 5000
N_BOOTSTRAPS = 5000


def stable_seed(label, seed=SEED):
    return (int(hashlib.sha256(str(label).encode()).hexdigest()[:8], 16) + seed) % (2**32)


def bh_fdr(pvalues):
    p = np.asarray(pvalues, dtype=float)
    if not np.all(np.isfinite(p)) or np.any((p < 0) | (p > 1)):
        raise ValueError("FDR requires finite p values in [0, 1]")
    order = np.argsort(p, kind="stable")
    q_sorted = np.minimum.accumulate((p[order] * len(p) / np.arange(1, len(p) + 1))[::-1])[::-1]
    q = np.empty_like(p)
    q[order] = np.minimum(q_sorted, 1)
    return q


def block_indices(labels):
    labels = np.asarray(labels)
    return [np.flatnonzero(labels == b) for b in np.unique(labels)]


def bootstrap_indices(rng, labels, count):
    groups = block_indices(labels)
    return np.concatenate([rng.choice(g, (count, len(g)), replace=True) for g in groups], axis=1)


def standardized_design(x, covariates):
    x = np.asarray(x, float)
    covariates = np.asarray(covariates, float)
    if not np.all(np.isfinite(x)) or not np.all(np.isfinite(covariates)):
        raise ValueError("Design contains non-finite values")
    if covariates.ndim == 1:
        covariates = covariates[:, None]
    xs = x.std(ddof=0)
    if xs < 1e-12:
        raise ValueError("The predictor is constant")
    z = (x - x.mean()) / xs
    columns = [np.ones(len(x))]
    for c in covariates.T:
        scale = c.std(ddof=0)
        if scale > 1e-12:
            columns.append((c - c.mean()) / scale)
    nuisance = np.column_stack(columns)
    full = np.column_stack([nuisance, z])
    if np.linalg.matrix_rank(full) != full.shape[1]:
        raise ValueError("The declared model has a rank-deficient design")
    if len(x) <= full.shape[1] + 8:
        raise ValueError("Too few complete cases for the declared model")
    return nuisance, full, xs


def batched_ols(design, outcome, indices):
    xd = design[indices]
    yd = outcome[indices]
    xx = np.einsum("bni,bnj->bij", xd, xd, optimize=True)
    xy = np.einsum("bni,bn->bi", xd, yd, optimize=True)
    full_rank = np.linalg.matrix_rank(xx) == xx.shape[1]
    coefficients = np.full((len(indices), design.shape[1]), np.nan)
    if np.any(full_rank):
        coefficients[full_rank] = np.linalg.solve(xx[full_rank], xy[full_rank, :, None])[..., 0]
    return coefficients


def fit_test(x, y, covariates, permutation_blocks, bootstrap_blocks, label,
             n_permutations=N_PERMUTATIONS, n_bootstraps=N_BOOTSTRAPS):
    """Return OLS effect, HC3 uncertainty, blocked permutation p, and bootstrap CI."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    if not np.all(np.isfinite(x)) or not np.all(np.isfinite(y)):
        raise ValueError("Caller must supply complete cases")
    nuisance, design, xs = standardized_design(x, covariates)
    ys = y.std(ddof=0)
    if ys < 1e-12:
        raise ValueError("The outcome is constant")
    yz = (y - y.mean()) / ys
    q, _ = np.linalg.qr(nuisance, mode="reduced")
    xr = design[:, -1] - q @ (q.T @ design[:, -1])
    yr = yz - q @ (q.T @ yz)
    if not np.all(np.isfinite(xr)) or not np.all(np.isfinite(yr)):
        raise FloatingPointError("Non-finite covariate-adjusted values")
    xss = float(xr @ xr)
    beta = float(xr @ yr / xss)
    residual = yr - xr * beta
    df = len(y) - design.shape[1]
    se = np.sqrt(float(residual @ residual) / df / xss)
    observed_t = beta / se
    inv = np.linalg.inv(design.T @ design)
    leverage = np.einsum("ni,ij,nj->n", design, inv, design)
    robust_weights = residual / np.maximum(1 - leverage, 1e-12)
    meat = (design * robust_weights[:, None]).T @ (design * robust_weights[:, None])
    hc3_cov = inv @ meat @ inv
    hc3_se = float(np.sqrt(max(0, hc3_cov[-1, -1])))
    rng = np.random.default_rng(stable_seed(label))
    null = np.empty(n_permutations)
    groups = block_indices(permutation_blocks)
    for start in range(0, n_permutations, 250):
        count = min(250, n_permutations - start)
        indices = np.broadcast_to(np.arange(len(y)), (count, len(y))).copy()
        for group in groups:
            indices[:, group] = group[np.argsort(rng.random((count, len(group))), axis=1)]
        permuted = yr[indices]
        b = permuted @ xr / xss
        projected = permuted @ q
        sse = np.sum(permuted**2, axis=1) - np.sum(projected**2, axis=1) - b**2 * xss
        null[start:start + count] = b / np.sqrt(np.maximum(sse, 1e-15) / df / xss)
    if not np.all(np.isfinite(null)):
        raise FloatingPointError("Non-finite permutation statistic")
    p_perm = (1 + np.count_nonzero(np.abs(null) >= abs(observed_t))) / (n_permutations + 1)
    boot_rng = np.random.default_rng(stable_seed(label + " bootstrap"))
    boot = np.empty(n_bootstraps)
    start, rejected = 0, 0
    while start < n_bootstraps:
        count = min(200, n_bootstraps - start)
        idx = bootstrap_indices(boot_rng, bootstrap_blocks, count)
        draws = batched_ols(design, yz, idx)[:, -1]
        valid = np.isfinite(draws)
        accepted = int(valid.sum())
        rejected += int((~valid).sum())
        if rejected > n_bootstraps:
            raise ValueError("Excessive rank-deficient bootstrap draws")
        boot[start:start + accepted] = draws[valid]
        start += accepted
    if not np.all(np.isfinite(boot)):
        raise FloatingPointError("Non-finite bootstrap effect")
    lower, upper = np.quantile(boot, [0.025, 0.975])
    result = dict(
        test_id=label, n=len(y), residual_df=df, beta_standardized=beta,
        beta_raw=beta * ys / xs,
        ci95_standardized=[float(lower), float(upper)],
        ci95_raw=[float(lower * ys / xs), float(upper * ys / xs)],
        hc3_standard_error=hc3_se,
        hc3_p=float(2 * t_distribution.sf(abs(beta / hc3_se), df)),
        t_statistic=float(observed_t), p_permutation=float(p_perm),
        n_permutations=n_permutations, n_bootstraps=n_bootstraps,
        rejected_rank_deficient_bootstrap_draws=rejected,
        seed=stable_seed(label), predictor_reference_sd=float(xs),
        outcome_reference_sd=float(ys),
        permutation_block_sizes=[len(g) for g in groups],
    )
    return result, null, boot


def descriptive_indirect_effect(x, mediator, y, covariates, blocks, label):
    """Bootstrap a descriptive product of paths on an identical complete-case sample."""
    x, mediator, y = [np.asarray(a, float) for a in (x, mediator, y)]
    _, a_design, xs = standardized_design(x, covariates)
    ms, ys = mediator.std(ddof=0), y.std(ddof=0)
    mz, yz = (mediator - mediator.mean()) / ms, (y - y.mean()) / ys
    b_design = np.column_stack([a_design, mz])
    if np.linalg.matrix_rank(b_design) != b_design.shape[1]:
        raise ValueError("Rank-deficient indirect-effect model")
    a = np.linalg.lstsq(a_design, mz, rcond=None)[0][-1]
    b = np.linalg.lstsq(b_design, yz, rcond=None)[0][-1]
    rng = np.random.default_rng(stable_seed(label))
    products = np.empty(N_BOOTSTRAPS)
    start, rejected = 0, 0
    while start < N_BOOTSTRAPS:
        count = min(200, N_BOOTSTRAPS - start)
        idx = bootstrap_indices(rng, blocks, count)
        draws = batched_ols(a_design, mz, idx)[:, -1] * batched_ols(b_design, yz, idx)[:, -1]
        valid = np.isfinite(draws)
        accepted = int(valid.sum())
        rejected += int((~valid).sum())
        if rejected > N_BOOTSTRAPS:
            raise ValueError("Excessive rank-deficient indirect-effect bootstrap draws")
        products[start:start + accepted] = draws[valid]
        start += accepted
    return dict(n=len(x), path_a=float(a), path_b=float(b), product=float(a * b),
                ci95=list(map(float, np.quantile(products, [0.025, 0.975]))),
                n_bootstraps=N_BOOTSTRAPS, seed=stable_seed(label),
                rejected_rank_deficient_bootstrap_draws=rejected,
                causal_interpretation=False, unit="standardized outcome per standardized exposure",
                limitation="Cross-sectional descriptive path product; no causal mediation claim"), products
