"""Official OpenProblems v1.0.0 metrics and paired statistical tests for perturbation prediction.

Matches exact formulas in:
- openproblems-bio/task_perturbation_prediction/src/metrics/mean_rowwise_error/script.R
- openproblems-bio/task_perturbation_prediction/src/metrics/mean_rowwise_correlation/script.R
"""

from __future__ import annotations

import math
from typing import Any
import numpy as np
from scipy.stats import rankdata, wilcoxon


def compute_rowwise_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, np.ndarray]:
    """Compute exact per-row (per cell_type x compound) OpenProblems metrics.

    Args:
        y_true: Ground-truth array of shape (R, G), e.g. clipped_sign_log10_pval.
        y_pred: Predicted array of shape (R, G).

    Returns:
        Dictionary mapping metric name to per-row float64 vector of length R.
    """
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64).copy()
    if np.isnan(yt).any():
        raise ValueError("NaN values present in y_true")
    if np.isnan(yp).any():
        yp[np.isnan(yp)] = 0.0

    diff = yt - yp
    row_rmse = np.sqrt(np.mean(diff * diff, axis=1))
    row_mae = np.mean(np.abs(diff), axis=1)

    # Rowwise Pearson correlation (finite fallback to 0.0 as in script.R)
    yt_c = yt - yt.mean(axis=1, keepdims=True)
    yp_c = yp - yp.mean(axis=1, keepdims=True)
    denom_p = np.linalg.norm(yt_c, axis=1) * np.linalg.norm(yp_c, axis=1)
    row_pearson = np.zeros(yt.shape[0], dtype=np.float64)
    valid_p = denom_p > 0.0
    row_pearson[valid_p] = np.sum(yt_c[valid_p] * yp_c[valid_p], axis=1) / denom_p[valid_p]
    row_pearson[~np.isfinite(row_pearson)] = 0.0

    # Rowwise Spearman correlation (average ranks for ties, matching R cor(..., method="spearman"))
    rt = np.apply_along_axis(rankdata, 1, yt)
    rp = np.apply_along_axis(rankdata, 1, yp)
    rt_c = rt - rt.mean(axis=1, keepdims=True)
    rp_c = rp - rp.mean(axis=1, keepdims=True)
    denom_s = np.linalg.norm(rt_c, axis=1) * np.linalg.norm(rp_c, axis=1)
    row_spearman = np.zeros(yt.shape[0], dtype=np.float64)
    valid_s = denom_s > 0.0
    row_spearman[valid_s] = np.sum(rt_c[valid_s] * rp_c[valid_s], axis=1) / denom_s[valid_s]
    row_spearman[~np.isfinite(row_spearman)] = 0.0

    # Rowwise Cosine similarity
    denom_c = np.linalg.norm(yt, axis=1) * np.linalg.norm(yp, axis=1)
    row_cosine = np.zeros(yt.shape[0], dtype=np.float64)
    valid_c = denom_c > 0.0
    row_cosine[valid_c] = np.sum(yt[valid_c] * yp[valid_c], axis=1) / denom_c[valid_c]
    row_cosine[~np.isfinite(row_cosine)] = 0.0

    return {
        "rowwise_rmse": row_rmse,
        "rowwise_mae": row_mae,
        "rowwise_pearson": row_pearson,
        "rowwise_spearman": row_spearman,
        "rowwise_cosine": row_cosine,
    }


def summarize_openproblems_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Compute scalar OpenProblems v1.0.0 leaderboard summary metrics."""
    rows = compute_rowwise_metrics(y_true, y_pred)
    return {
        "mean_rowwise_rmse": float(np.mean(rows["rowwise_rmse"])),
        "mean_rowwise_mae": float(np.mean(rows["rowwise_mae"])),
        "mean_rowwise_pearson": float(np.mean(rows["rowwise_pearson"])),
        "mean_rowwise_spearman": float(np.mean(rows["rowwise_spearman"])),
        "mean_rowwise_cosine": float(np.mean(rows["rowwise_cosine"])),
    }


def paired_comparison(
    row_a: np.ndarray,
    row_b: np.ndarray,
    *,
    lower_is_better: bool = True,
    n_boot: int = 10000,
    seed: int = 20261223,
) -> dict[str, Any]:
    """Compare Method B against Baseline A across R paired test perturbations.

    Returns mean delta (B - A), improvement sign, paired Wilcoxon two-sided p-value,
    win count, and 95% paired bootstrap confidence interval.
    """
    a = np.asarray(row_a, dtype=np.float64)
    b = np.asarray(row_b, dtype=np.float64)
    if a.shape != b.shape or a.ndim != 1:
        raise ValueError(f"Expected matching 1D arrays, got {a.shape} and {b.shape}")
    if not (all(math.isfinite(float(x)) for x in a) and all(math.isfinite(float(x)) for x in b)):
        raise ValueError("Non-finite values in paired_comparison inputs")

    delta = b - a
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(delta), size=(n_boot, len(delta)))
    boot_means = delta[idx].mean(axis=1)
    ci_low, ci_high = np.percentile(boot_means, [2.5, 97.5])

    nonzero = np.abs(delta) > 1e-12
    if int(nonzero.sum()) >= 5:
        _, p_val = wilcoxon(b[nonzero], a[nonzero], alternative="two-sided")
    else:
        p_val = 1.0

    if lower_is_better:
        wins = int(np.sum(b < a - 1e-12))
        losses = int(np.sum(b > a + 1e-12))
    else:
        wins = int(np.sum(b > a + 1e-12))
        losses = int(np.sum(b < a - 1e-12))

    return {
        "n_pairs": int(len(delta)),
        "mean_a": float(np.mean(a)),
        "mean_b": float(np.mean(b)),
        "mean_delta_b_minus_a": float(np.mean(delta)),
        "ci95_delta": [float(ci_low), float(ci_high)],
        "wilcoxon_p_two_sided": float(p_val),
        "wins_b": wins,
        "losses_b": losses,
        "ties": int(len(delta) - wins - losses),
    }


def cluster_bootstrap_ci(
    row_values: np.ndarray,
    cluster_ids: np.ndarray | list[str],
    *,
    n_boot: int = 10000,
    seed: int = 20261223,
) -> dict[str, Any]:
    """Cluster bootstrap 95% confidence interval grouping rows by compound (`sm_name`).

    Draws `n_clusters` clusters with replacement in each replicate and computes the exact
    row-weighted mean over all rows belonging to the drawn clusters (preserving within-compound
    correlation across cell types).
    """
    vals = np.asarray(row_values, dtype=np.float64)
    clusters = np.asarray([str(c) for c in cluster_ids])
    if vals.ndim != 1 or len(vals) != len(clusters):
        raise ValueError(f"Mismatched shapes: values={vals.shape}, clusters={clusters.shape}")
    if not all(math.isfinite(float(x)) for x in vals):
        raise ValueError("Non-finite values in cluster_bootstrap_ci inputs")

    uniq = sorted(set(clusters.tolist()))
    c_sums = np.empty(len(uniq), dtype=np.float64)
    c_counts = np.empty(len(uniq), dtype=np.float64)
    for i, u in enumerate(uniq):
        mask = clusters == u
        c_sums[i] = float(np.sum(vals[mask]))
        c_counts[i] = float(np.sum(mask))

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(uniq), size=(n_boot, len(uniq)))
    boot_means = c_sums[idx].sum(axis=1) / c_counts[idx].sum(axis=1)
    ci_low, ci_high = np.percentile(boot_means, [2.5, 97.5])

    return {
        "n_rows": int(len(vals)),
        "n_clusters": int(len(uniq)),
        "n_boot": int(n_boot),
        "point_estimate": float(np.mean(vals)),
        "boot_se": float(np.std(boot_means, ddof=1)),
        "ci95": [float(ci_low), float(ci_high)],
    }


def paired_cluster_comparison(
    row_a: np.ndarray,
    row_b: np.ndarray,
    cluster_ids: np.ndarray | list[str],
    *,
    lower_is_better: bool = True,
    n_boot: int = 10000,
    seed: int = 20261223,
) -> dict[str, Any]:
    """Paired cluster-bootstrap comparison of Method B vs Baseline A grouped by compound.

    Computes:
    - Exact row-weighted cluster-bootstrap 95% CI and two-sided bootstrap p-value for delta (B - A).
    - Compound-level paired Wilcoxon signed-rank test on per-compound mean scores (n = n_clusters).
    - Win/loss/tie counts at both compound level and row level.
    """
    a = np.asarray(row_a, dtype=np.float64)
    b = np.asarray(row_b, dtype=np.float64)
    clusters = np.asarray([str(c) for c in cluster_ids])
    if a.shape != b.shape or a.ndim != 1 or len(a) != len(clusters):
        raise ValueError(f"Mismatched shapes: a={a.shape}, b={b.shape}, clusters={clusters.shape}")
    if not (all(math.isfinite(float(x)) for x in a) and all(math.isfinite(float(x)) for x in b)):
        raise ValueError("Non-finite values in paired_cluster_comparison inputs")

    delta = b - a
    uniq = sorted(set(clusters.tolist()))
    c_delta_sums = np.empty(len(uniq), dtype=np.float64)
    c_counts = np.empty(len(uniq), dtype=np.float64)
    c_mean_a = np.empty(len(uniq), dtype=np.float64)
    c_mean_b = np.empty(len(uniq), dtype=np.float64)

    for i, u in enumerate(uniq):
        mask = clusters == u
        c_delta_sums[i] = float(np.sum(delta[mask]))
        c_counts[i] = float(np.sum(mask))
        c_mean_a[i] = float(np.mean(a[mask]))
        c_mean_b[i] = float(np.mean(b[mask]))

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(uniq), size=(n_boot, len(uniq)))
    boot_deltas = c_delta_sums[idx].sum(axis=1) / c_counts[idx].sum(axis=1)
    ci_low, ci_high = np.percentile(boot_deltas, [2.5, 97.5])

    # Two-sided cluster-bootstrap sign p-value around 0
    p_ge = float((np.sum(boot_deltas >= 0.0) + 1) / (n_boot + 1))
    p_le = float((np.sum(boot_deltas <= 0.0) + 1) / (n_boot + 1))
    boot_p_two_sided = float(min(1.0, 2.0 * min(p_ge, p_le)))

    c_delta_means = c_mean_b - c_mean_a
    nonzero_c = np.abs(c_delta_means) > 1e-12
    if int(nonzero_c.sum()) >= 5:
        _, wilcoxon_p = wilcoxon(c_mean_b[nonzero_c], c_mean_a[nonzero_c], alternative="two-sided")
    else:
        wilcoxon_p = 1.0

    if lower_is_better:
        c_wins = int(np.sum(c_mean_b < c_mean_a - 1e-12))
        c_losses = int(np.sum(c_mean_b > c_mean_a + 1e-12))
        r_wins = int(np.sum(b < a - 1e-12))
        r_losses = int(np.sum(b > a + 1e-12))
    else:
        c_wins = int(np.sum(c_mean_b > c_mean_a + 1e-12))
        c_losses = int(np.sum(c_mean_b < c_mean_a - 1e-12))
        r_wins = int(np.sum(b > a + 1e-12))
        r_losses = int(np.sum(b < a - 1e-12))

    return {
        "n_rows": int(len(delta)),
        "n_clusters": int(len(uniq)),
        "n_boot": int(n_boot),
        "mean_a": float(np.mean(a)),
        "mean_b": float(np.mean(b)),
        "mean_delta_b_minus_a": float(np.mean(delta)),
        "boot_se_delta": float(np.std(boot_deltas, ddof=1)),
        "ci95_delta": [float(ci_low), float(ci_high)],
        "bootstrap_p_two_sided": boot_p_two_sided,
        "compound_wilcoxon_p_two_sided": float(wilcoxon_p),
        "compound_wins_b": c_wins,
        "compound_losses_b": c_losses,
        "compound_ties": int(len(uniq) - c_wins - c_losses),
        "row_wins_b": r_wins,
        "row_losses_b": r_losses,
        "row_ties": int(len(delta) - r_wins - r_losses),
    }
