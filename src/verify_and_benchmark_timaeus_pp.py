"""Reproducible verification, 5-fold CV, single-variable ablation, and cluster-bootstrap
benchmark suite for the shipped `viash_component/timaeus_pp/script.py` component.

Directly invokes and verifies the exact shipped `viash_component/timaeus_pp/script.py`:
1. End-to-end subprocess CLI execution (full process startup + load + compute + gzip `.h5ad`
   serialization wall time and peak RSS) for `timaeus_pp` (`--n_seeds 5` and `--n_seeds 1`),
   `Operator B only` (`--flow_weight 0.0`), and `Operator A only (rank-4)` (`--flow_weight 1.0`).
2. Single-variable ablation on both `de_test.h5ad` (151 rows across 76 unique compounds) and
   strict 5-fold compound-grouped CV inside `de_train.h5ad` (119 non-control B/Myeloid rows
   across 61 unique compounds) holding every seed, batch order, and hyperparameter fixed while
   toggling only `flow_weight` and FP64->FP32 SVD rank-4 truncation (`r=4` vs un-truncated `r=16`).
3. 10,000-draw compound-grouped cluster bootstrap 95% confidence intervals and paired
   compound-cluster tests (76 unique compounds on `de_test.h5ad`, 61 unique compounds on CV).
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import importlib.util
import json
import math
import os
from pathlib import Path
import platform
import re
import subprocess
import sys
import tempfile
import time
from typing import Any, Iterator

import anndata as ad
import numpy as np
import pandas as pd
import torch

from cv_harness import build_5fold_de_train_cv
from metrics import (
    cluster_bootstrap_ci,
    compute_rowwise_metrics,
    paired_cluster_comparison,
    summarize_openproblems_metrics,
)


METRIC_KEYS = [
    "mean_rowwise_rmse",
    "mean_rowwise_mae",
    "mean_rowwise_pearson",
    "mean_rowwise_spearman",
    "mean_rowwise_cosine",
]
ROW_KEY_FOR_METRIC = {
    "mean_rowwise_rmse": ("rowwise_rmse", True),
    "mean_rowwise_mae": ("rowwise_mae", True),
    "mean_rowwise_pearson": ("rowwise_pearson", False),
    "mean_rowwise_spearman": ("rowwise_spearman", False),
    "mean_rowwise_cosine": ("rowwise_cosine", False),
}

# Published OpenProblems v1.0.0 aggregate table (Seqera Cloud; unmatched hardware, no per-row predictions).
# Source: https://openproblems.bio/benchmarks/perturbation_prediction/?version=v1.0.0
UPSTREAM_V1_REFERENCE_TABLE: list[dict[str, Any]] = [
    {
        "method_name": "nn_retraining_with_pseudolabels",
        "regime": "transductive_test_pseudolabels",
        "mean_rowwise_rmse": 0.7562,
        "mean_rowwise_mae": 0.5464,
        "mean_rowwise_pearson": 0.4909,
        "mean_rowwise_spearman": 0.4627,
        "mean_rowwise_cosine": 0.4941,
        "upstream_seqera_wall_sec": 2546.0,
        "upstream_seqera_peak_mem_mb": 52736.0,
    },
    {
        "method_name": "scape",
        "regime": "inductive",
        "mean_rowwise_rmse": 0.7748,
        "mean_rowwise_mae": 0.5722,
        "mean_rowwise_pearson": 0.4728,
        "mean_rowwise_spearman": 0.4417,
        "mean_rowwise_cosine": 0.4758,
        "upstream_seqera_wall_sec": 8392.0,
        "upstream_seqera_peak_mem_mb": 44237.0,
    },
    {
        "method_name": "lstm_gru_cnn_ensemble",
        "regime": "inductive",
        "mean_rowwise_rmse": 0.7921,
        "mean_rowwise_mae": 0.5756,
        "mean_rowwise_pearson": 0.4514,
        "mean_rowwise_spearman": 0.4247,
        "mean_rowwise_cosine": 0.4552,
        "upstream_seqera_wall_sec": 6026.0,
        "upstream_seqera_peak_mem_mb": 50279.0,
    },
    {
        "method_name": "py_boost",
        "regime": "inductive",
        "mean_rowwise_rmse": 0.7957,
        "mean_rowwise_mae": 0.5609,
        "mean_rowwise_pearson": 0.4607,
        "mean_rowwise_spearman": 0.4390,
        "mean_rowwise_cosine": 0.4638,
        "upstream_seqera_wall_sec": 151.0,
        "upstream_seqera_peak_mem_mb": 22221.0,
    },
    {
        "method_name": "mean_per_cell_type_and_gene",
        "regime": "control",
        "mean_rowwise_rmse": 0.8925,
        "mean_rowwise_mae": 0.6437,
        "mean_rowwise_pearson": 0.2972,
        "mean_rowwise_spearman": 0.2806,
        "mean_rowwise_cosine": 0.3017,
        "upstream_seqera_wall_sec": 3.0,
        "upstream_seqera_peak_mem_mb": 5735.0,
    },
    {
        "method_name": "jn_ap_op2",
        "regime": "inductive",
        "mean_rowwise_rmse": 0.8965,
        "mean_rowwise_mae": 0.6518,
        "mean_rowwise_pearson": 0.3267,
        "mean_rowwise_spearman": 0.3054,
        "mean_rowwise_cosine": 0.3289,
        "upstream_seqera_wall_sec": 3061.0,
        "upstream_seqera_peak_mem_mb": 16077.0,
    },
    {
        "method_name": "transformer_ensemble",
        "regime": "inductive",
        "mean_rowwise_rmse": 0.8988,
        "mean_rowwise_mae": 0.6339,
        "mean_rowwise_pearson": 0.2212,
        "mean_rowwise_spearman": 0.2164,
        "mean_rowwise_cosine": 0.2267,
        "upstream_seqera_wall_sec": 3933.0,
        "upstream_seqera_peak_mem_mb": 18944.0,
    },
    {
        "method_name": "mean_per_gene",
        "regime": "control",
        "mean_rowwise_rmse": 0.8992,
        "mean_rowwise_mae": 0.6356,
        "mean_rowwise_pearson": 0.2198,
        "mean_rowwise_spearman": 0.2117,
        "mean_rowwise_cosine": 0.2264,
        "upstream_seqera_wall_sec": 5.3,
        "upstream_seqera_peak_mem_mb": 5632.0,
    },
    {
        "method_name": "zeros",
        "regime": "control",
        "mean_rowwise_rmse": 0.9179,
        "mean_rowwise_mae": 0.6351,
        "mean_rowwise_pearson": 0.0,
        "mean_rowwise_spearman": 0.0,
        "mean_rowwise_cosine": 0.0,
        "upstream_seqera_wall_sec": 5.8,
        "upstream_seqera_peak_mem_mb": 5837.0,
    },
    {
        "method_name": "mean_per_compound_and_gene",
        "regime": "control",
        "mean_rowwise_rmse": 0.9428,
        "mean_rowwise_mae": 0.6979,
        "mean_rowwise_pearson": 0.2594,
        "mean_rowwise_spearman": 0.2425,
        "mean_rowwise_cosine": 0.2628,
        "upstream_seqera_wall_sec": 6.4,
        "upstream_seqera_peak_mem_mb": 5940.0,
    },
    {
        "method_name": "sample",
        "regime": "control",
        "mean_rowwise_rmse": 1.3636,
        "mean_rowwise_mae": 0.9633,
        "mean_rowwise_pearson": 0.0524,
        "mean_rowwise_spearman": 0.0562,
        "mean_rowwise_cosine": 0.0547,
        "upstream_seqera_wall_sec": 8.9,
        "upstream_seqera_peak_mem_mb": 3584.0,
    },
]


def make_seed_arm_keys(n_seeds: int) -> dict[str, str]:
    """Build dynamic method arm keys parameterized by `n_seeds` (never hardcoding `5seed` when `n_seeds != 5`)."""
    n = int(n_seeds)
    if n < 1:
        raise ValueError(f"n_seeds must be >= 1, got {n}")
    return {
        "timaeus_n": f"timaeus_pp_{n}seed",
        "timaeus_n_cli": f"timaeus_pp_{n}seed_cli_output",
        "operator_a_r4_n": f"operator_a_r4_{n}seed",
        "operator_a_r16_n": f"operator_a_r16_untruncated_{n}seed",
        "op_b_plus_op_a_r16_n": f"op_b_plus_op_a_r16_untruncated_{n}seed",
    }


def _atomic_write_json(path: Path, payload: Any) -> None:
    """Write JSON atomically via temp file + `os.replace` with `allow_nan=False`."""
    path.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(payload, indent=2, allow_nan=False)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(serialized)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, path)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def resolve_data_dir(task_dir: Path, cli_data_dir: str | None) -> tuple[Path, str]:
    """Resolve `neurips-2023-data` prioritizing CLI flag, then task-local data dir, then read-only fallback."""
    if cli_data_dir:
        p = Path(cli_data_dir).expanduser().resolve()
        if not (p / "de_train.h5ad").exists():
            raise FileNotFoundError(f"Missing de_train.h5ad under --data_dir={p}")
        return p, "cli_override"

    local_default = (task_dir / "data" / "neurips-2023-data").resolve()
    if (local_default / "de_train.h5ad").exists():
        return local_default, "task_local_default"

    # Optional read-only local workspace cache fallback (never written to)
    fallback_candidates = [
        task_dir.parents[2] / "experiments" / "openproblems_bio" / "data" / "neurips-2023-data",
    ]
    for cand in fallback_candidates:
        if (cand / "de_train.h5ad").exists():
            return cand.resolve(), "workspace_readonly_fallback"

    raise FileNotFoundError(
        f"Dataset not found at {local_default}. Download via:\n"
        "  aws s3 sync --no-sign-request "
        "s3://openproblems-bio/public/neurips-2023-competition/workflow-resources/neurips-2023-data/ "
        f"{local_default}\n"
        "or pass --data_dir /path/to/neurips-2023-data"
    )


def load_shipped_component(script_path: Path) -> Any:
    spec = importlib.util.spec_from_file_location("timaeus_pp_shipped", str(script_path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load module from {script_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@contextmanager
def disable_svd_truncation(component_mod: Any) -> Iterator[None]:
    """Single-variable ablation context: keep LoRA rank-16 un-truncated while holding all else identical."""
    orig = component_mod.LoRALinear.svd_truncate

    def _noop_svd_truncate(self: Any, target_rank: int) -> None:
        return None

    component_mod.LoRALinear.svd_truncate = _noop_svd_truncate
    try:
        yield
    finally:
        component_mod.LoRALinear.svd_truncate = orig


def run_cli_timed(
    python_exe: str,
    script_path: Path,
    de_train_path: Path,
    id_map_path: Path,
    output_path: Path,
    *,
    n_seeds: int,
    flow_weight: float,
    n_threads: int,
) -> dict[str, Any]:
    """Invoke the exact shipped Viash `script.py` via subprocess CLI and measure end-to-end wall time & peak RSS."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.exists():
        output_path.unlink()

    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = str(n_threads)
    env["OPENBLAS_NUM_THREADS"] = str(n_threads)
    env["MKL_NUM_THREADS"] = str(n_threads)
    env["NUMEXPR_NUM_THREADS"] = str(n_threads)

    base_cmd = [
        python_exe,
        str(script_path),
        "--de_train",
        str(de_train_path),
        "--id_map",
        str(id_map_path),
        "--output",
        str(output_path),
        "--n_seeds",
        str(n_seeds),
        "--flow_weight",
        str(flow_weight),
    ]

    sys_name = platform.system()
    if sys_name == "Darwin" and Path("/usr/bin/time").exists():
        cmd = ["/usr/bin/time", "-l", *base_cmd]
    elif sys_name == "Linux" and Path("/usr/bin/time").exists():
        cmd = ["/usr/bin/time", "-v", *base_cmd]
    else:
        cmd = base_cmd

    t0 = time.perf_counter()
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True, check=False)
    wall_sec = time.perf_counter() - t0
    if proc.returncode != 0:
        raise RuntimeError(
            f"CLI run failed (rc={proc.returncode}): {' '.join(base_cmd)}\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )

    stderr = proc.stderr
    stdout = proc.stdout
    peak_rss_mb: float | None = None
    peak_footprint_mb: float | None = None
    user_sec: float | None = None
    sys_sec: float | None = None
    internal_sec: float | None = None

    m_in = re.search(r"in\s+([0-9.]+)s\.", stdout)
    if m_in:
        internal_sec = float(m_in.group(1))

    if sys_name == "Darwin":
        m_rss = re.search(r"^\s*(\d+)\s+maximum resident set size", stderr, re.MULTILINE)
        if m_rss:
            peak_rss_mb = float(int(m_rss.group(1)) / (1024.0 * 1024.0))
        m_fp = re.search(r"^\s*(\d+)\s+peak memory footprint", stderr, re.MULTILINE)
        if m_fp:
            peak_footprint_mb = float(int(m_fp.group(1)) / (1024.0 * 1024.0))
        m_t = re.search(r"^\s*([0-9.]+)\s+real\s+([0-9.]+)\s+user\s+([0-9.]+)\s+sys", stderr, re.MULTILINE)
        if m_t:
            user_sec = float(m_t.group(2))
            sys_sec = float(m_t.group(3))
    elif sys_name == "Linux":
        m_rss = re.search(r"Maximum resident set size \(kbytes\):\s*(\d+)", stderr)
        if m_rss:
            peak_rss_mb = float(int(m_rss.group(1)) / 1024.0)

    return {
        "command": " ".join(
            [
                f"OMP_NUM_THREADS={n_threads}",
                f"OPENBLAS_NUM_THREADS={n_threads}",
                f"MKL_NUM_THREADS={n_threads}",
                "python",
                "viash_component/timaeus_pp/script.py",
                "--de_train",
                "<de_train.h5ad>",
                "--id_map",
                "<id_map.csv>",
                "--output",
                output_path.name,
                "--n_seeds",
                str(n_seeds),
                "--flow_weight",
                str(flow_weight),
            ]
        ),
        "n_seeds": int(n_seeds),
        "flow_weight": float(flow_weight),
        "output_path": f"work/{output_path.name}",
        "output_sha256": sha256_file(output_path),
        "output_size_bytes": int(output_path.stat().st_size),
        "wall_time_end_to_end_sec": float(wall_sec),
        "internal_run_method_sec": internal_sec,
        "user_cpu_sec": user_sec,
        "sys_cpu_sec": sys_sec,
        "peak_rss_mb": peak_rss_mb,
        "peak_memory_footprint_mb": peak_footprint_mb,
    }


def extract_cell_log_counts(obs_all_cts: list[str], sc_obs: pd.DataFrame | None) -> dict[str, float]:
    """Exact mirror of `script.py` lines 858-871 for CV fold evaluation."""
    cell_log_counts: dict[str, float] = {c: 5.0 for c in obs_all_cts}
    if sc_obs is not None and "cell_type" in sc_obs.columns and "sm_name" in sc_obs.columns:
        controls3 = {"Dabrafenib", "Belinostat", "Dimethyl Sulfoxide"}
        sub = sc_obs[~sc_obs["sm_name"].astype(str).isin(controls3)]
        if len(sub) == 0:
            sub = sc_obs
        means = sub.groupby(["cell_type", "sm_name"], observed=True).size().groupby("cell_type", observed=True).mean()
        t_sub_vals = [float(v) for k, v in means.items() if str(k).startswith("T ")]
        for c in obs_all_cts:
            if c in means.index:
                cell_log_counts[c] = float(np.log1p(means.loc[c]))
            elif c == "T cells" and t_sub_vals:
                cell_log_counts[c] = float(np.log1p(np.sum(t_sub_vals)))
    return cell_log_counts


def compute_controls(
    train_obs: pd.DataFrame,
    y_train_de: np.ndarray,
    target_id_map: pd.DataFrame,
    gene_names: list[str],
) -> dict[str, np.ndarray]:
    n_te = len(target_id_map)
    n_genes = y_train_de.shape[1]
    df_de = pd.DataFrame(y_train_de, columns=gene_names)
    df_de["sm_name"] = train_obs["sm_name"].astype(str).values
    df_de["cell_type"] = train_obs["cell_type"].astype(str).values

    ct_mean = df_de.groupby("cell_type")[gene_names].mean()
    sm_mean = df_de.groupby("sm_name")[gene_names].mean()
    return {
        "zeros": np.zeros((n_te, n_genes), dtype=np.float64),
        "mean_per_cell_type_and_gene": ct_mean.reindex(target_id_map["cell_type"].astype(str)).fillna(0.0).values,
        "mean_per_compound_and_gene": sm_mean.reindex(target_id_map["sm_name"].astype(str)).fillna(0.0).values,
    }


def summarize_with_celltypes(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    id_map: pd.DataFrame,
) -> dict[str, Any]:
    overall = summarize_openproblems_metrics(y_true, y_pred)
    by_ct: dict[str, Any] = {}
    for ct in sorted(id_map["cell_type"].astype(str).unique().tolist()):
        mask = (id_map["cell_type"].astype(str) == ct).to_numpy()
        by_ct[ct] = {
            "n_rows": int(mask.sum()),
            "n_compounds": int(id_map.loc[mask, "sm_name"].astype(str).nunique()),
            **summarize_openproblems_metrics(y_true[mask], y_pred[mask]),
        }
    return {"overall": overall, "by_cell_type": by_ct}


def summarize_cluster_boot_all_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    cluster_ids: np.ndarray,
    *,
    n_boot: int,
    seed: int,
) -> dict[str, Any]:
    row_m = compute_rowwise_metrics(y_true, y_pred)
    out: dict[str, Any] = {}
    for m_idx, mk in enumerate(METRIC_KEYS):
        rk, _ = ROW_KEY_FOR_METRIC[mk]
        out[mk] = cluster_bootstrap_ci(row_m[rk], cluster_ids, n_boot=n_boot, seed=seed + m_idx)
    return out


def summarize_paired_cluster_all_metrics(
    y_true: np.ndarray,
    pred_a: np.ndarray,
    pred_b: np.ndarray,
    cluster_ids: np.ndarray,
    *,
    n_boot: int,
    seed: int,
) -> dict[str, Any]:
    rm_a = compute_rowwise_metrics(y_true, pred_a)
    rm_b = compute_rowwise_metrics(y_true, pred_b)
    out: dict[str, Any] = {}
    for m_idx, mk in enumerate(METRIC_KEYS):
        rk, lower_is_better = ROW_KEY_FOR_METRIC[mk]
        out[mk] = paired_cluster_comparison(
            rm_a[rk],
            rm_b[rk],
            cluster_ids,
            lower_is_better=lower_is_better,
            n_boot=n_boot,
            seed=seed + m_idx,
        )
    return out


def run_shipped_operators_in_memory(
    component_mod: Any,
    obs: pd.DataFrame,
    raw_target: np.ndarray,
    raw_t: np.ndarray,
    raw_lfc: np.ndarray,
    sc_obs: pd.DataFrame | None,
    id_map: pd.DataFrame,
    *,
    n_seeds: int,
    clip_val: float | None = 4.0,
) -> dict[str, Any]:
    """Run exact `script.py` Operator B, Operator A (rank-4), and single-variable Operator A (rank-16 un-truncated)."""
    all_cts = sorted(obs["cell_type"].astype(str).unique().tolist())
    target_cts = sorted(id_map["cell_type"].astype(str).unique().tolist())
    source_cts = [c for c in all_cts if c not in target_cts]
    if not source_cts:
        source_cts = list(all_cts)

    cell_log_counts = extract_cell_log_counts(all_cts, sc_obs)

    t_b0 = time.perf_counter()
    pred_op_b = component_mod.run_wiener_dual_operator(
        obs=obs,
        raw_target_layer=raw_target,
        raw_t_layer=raw_t,
        raw_lfc_layer=raw_lfc,
        sc_obs=sc_obs,
        id_map=id_map,
        source_cts=source_cts,
        target_cts=target_cts,
        all_cts=all_cts,
        clip_val=clip_val,
    )
    t_b = time.perf_counter() - t_b0

    y_tr_t = component_mod.de_to_t_score(np.clip(raw_target, -4.0, 4.0) if clip_val is not None else np.clip(raw_target, -12.0, 12.0))
    smiles_24 = component_mod.build_smiles_map(obs, n_dim=24)

    flow_r4_seeds: list[np.ndarray] = []
    flow_r16_seeds: list[np.ndarray] = []
    t_r4_seeds: list[float] = []
    t_r16_seeds: list[float] = []

    for s_i in range(n_seeds):
        ts = time.perf_counter()
        fp_r4 = component_mod.run_gaussian_t_flow_seed(
            obs=obs,
            y_train_de=raw_target,
            y_train_t=y_tr_t,
            y_train_lfc=raw_lfc.astype(np.float32),
            cell_log_counts=cell_log_counts,
            smiles_map=smiles_24,
            id_map=id_map,
            source_cts=source_cts,
            target_cts=target_cts,
            all_cts=all_cts,
            clip_val=clip_val,
            seed_idx=s_i,
        )
        t_r4_seeds.append(time.perf_counter() - ts)
        flow_r4_seeds.append(fp_r4)

        ts16 = time.perf_counter()
        with disable_svd_truncation(component_mod):
            fp_r16 = component_mod.run_gaussian_t_flow_seed(
                obs=obs,
                y_train_de=raw_target,
                y_train_t=y_tr_t,
                y_train_lfc=raw_lfc.astype(np.float32),
                cell_log_counts=cell_log_counts,
                smiles_map=smiles_24,
                id_map=id_map,
                source_cts=source_cts,
                target_cts=target_cts,
                all_cts=all_cts,
                clip_val=clip_val,
                seed_idx=s_i,
            )
        t_r16_seeds.append(time.perf_counter() - ts16)
        flow_r16_seeds.append(fp_r16)

    def _clip(arr: np.ndarray) -> np.ndarray:
        out = np.clip(arr, -clip_val, clip_val) if clip_val is not None else arr
        return np.nan_to_num(out, nan=0.0, posinf=4.0, neginf=-4.0)

    arm_keys = make_seed_arm_keys(n_seeds)
    op_a_r4_n = _clip(np.mean(flow_r4_seeds, axis=0))
    op_a_r4_1 = _clip(flow_r4_seeds[0])
    op_a_r16_n = _clip(np.mean(flow_r16_seeds, axis=0))
    op_a_r16_1 = _clip(flow_r16_seeds[0])

    preds = {
        "operator_b_only": _clip(pred_op_b),
        "operator_a_r4_1seed": op_a_r4_1,
        arm_keys["operator_a_r4_n"]: op_a_r4_n,
        "operator_a_r16_untruncated_1seed": op_a_r16_1,
        arm_keys["operator_a_r16_n"]: op_a_r16_n,
        "timaeus_pp_1seed": _clip(0.55 * pred_op_b + 0.45 * op_a_r4_1),
        arm_keys["timaeus_n"]: _clip(0.55 * pred_op_b + 0.45 * op_a_r4_n),
        "op_b_plus_op_a_r16_untruncated_1seed": _clip(0.55 * pred_op_b + 0.45 * op_a_r16_1),
        arm_keys["op_b_plus_op_a_r16_n"]: _clip(0.55 * pred_op_b + 0.45 * op_a_r16_n),
    }

    per_seed_preds = {
        "operator_a_r4": [_clip(fp) for fp in flow_r4_seeds],
        "operator_a_r16_untruncated": [_clip(fp) for fp in flow_r16_seeds],
        "timaeus_pp": [_clip(0.55 * pred_op_b + 0.45 * fp) for fp in flow_r4_seeds],
        "op_b_plus_op_a_r16_untruncated": [_clip(0.55 * pred_op_b + 0.45 * fp) for fp in flow_r16_seeds],
    }

    timings = {
        "operator_b_compute_sec": float(t_b),
        "operator_a_r4_per_seed_sec": [float(x) for x in t_r4_seeds],
        "operator_a_r16_per_seed_sec": [float(x) for x in t_r16_seeds],
    }
    return {"preds": preds, "per_seed_preds": per_seed_preds, "timings": timings}


def verify_h5ad_contract(
    pred_path: Path,
    expected_obs_ids: list[str],
    expected_genes: list[str],
    expected_method_id: str = "timaeus_pp",
) -> tuple[np.ndarray, dict[str, Any]]:
    ad_pred = ad.read_h5ad(pred_path)
    assert "prediction" in ad_pred.layers, f"Missing layers['prediction'] in {pred_path}"
    arr = np.asarray(ad_pred.layers["prediction"], dtype=np.float64)
    assert arr.shape == (len(expected_obs_ids), len(expected_genes)), f"Unexpected shape {arr.shape}"
    assert list(ad_pred.obs_names) == expected_obs_ids, "obs_names mismatch vs id_map"
    assert list(ad_pred.var_names) == expected_genes, "var_names mismatch vs de_train"
    assert ad_pred.uns.get("method_id") == expected_method_id, f"method_id={ad_pred.uns.get('method_id')}"
    assert np.isfinite(arr).all(), "Non-finite entries in prediction"
    assert float(np.min(arr)) >= -4.0001 and float(np.max(arr)) <= 4.0001, "Predictions outside [-4, 4]"
    return arr, {
        "shape": [int(arr.shape[0]), int(arr.shape[1])],
        "method_id": str(ad_pred.uns.get("method_id")),
        "dataset_id": str(ad_pred.uns.get("dataset_id")),
        "min_val": float(np.min(arr)),
        "max_val": float(np.max(arr)),
        "all_finite": True,
        "obs_names_exact_match": True,
        "var_names_exact_match": True,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify and benchmark shipped viash_component/timaeus_pp/script.py.")
    parser.add_argument("--data_dir", default=None, help="Path to neurips-2023-data directory.")
    parser.add_argument("--n_seeds", type=int, default=5, help="Number of flow seeds (default: 5).")
    parser.add_argument("--n_boot", type=int, default=10000, help="Cluster bootstrap replicates (default: 10000).")
    parser.add_argument("--threads", type=int, default=2, help="CPU thread cap for OMP/BLAS/PyTorch (default: 2).")
    parser.add_argument("--output", default=None, help="Output JSON path.")
    args = parser.parse_args()

    n_threads = max(1, int(args.threads))
    os.environ["OMP_NUM_THREADS"] = str(n_threads)
    os.environ["OPENBLAS_NUM_THREADS"] = str(n_threads)
    os.environ["MKL_NUM_THREADS"] = str(n_threads)
    torch.set_num_threads(n_threads)

    task_dir = Path(__file__).resolve().parents[1]
    script_path = task_dir / "viash_component" / "timaeus_pp" / "script.py"
    config_path = task_dir / "viash_component" / "timaeus_pp" / "config.vsh.yaml"
    work_dir = task_dir / "work"
    work_dir.mkdir(parents=True, exist_ok=True)
    out_json = Path(args.output) if args.output else (task_dir / "runs" / "results_perturbation_prediction.json")
    out_json.parent.mkdir(parents=True, exist_ok=True)

    data_dir, data_source_mode = resolve_data_dir(task_dir, args.data_dir)
    de_train_path = data_dir / "de_train.h5ad"
    id_map_path = data_dir / "id_map.csv"
    de_test_path = data_dir / "de_test.h5ad"

    print(f"[verify] Resolved dataset ({data_source_mode}): {data_dir}", flush=True)
    component_mod = load_shipped_component(script_path)
    master_seed = int(component_mod.MASTER_SEED)
    seed_schedule = {
        f"seed_{s_i}": {
            "codec": int(component_mod.derive_seed(master_seed, "viash_timaeus", "codec", s_i)),
            "base": int(component_mod.derive_seed(master_seed, "viash_timaeus", "base", s_i)),
            "wm_d": int(component_mod.derive_seed(master_seed, "viash_timaeus", "wm_d", s_i)),
            "snap": int(component_mod.derive_seed(master_seed, "viash_timaeus", "snap", s_i)),
        }
        for s_i in range(args.n_seeds)
    }

    # Load ground truth for scoring & contract verification
    de_train = ad.read_h5ad(de_train_path)
    de_test = ad.read_h5ad(de_test_path)
    id_map = pd.read_csv(id_map_path)
    gene_names = [str(g) for g in de_train.var_names]
    assert gene_names == [str(g) for g in de_test.var_names], "de_train/de_test gene mismatch"
    assert list(id_map["cell_type"].astype(str)) == list(de_test.obs["cell_type"].astype(str))
    assert list(id_map["sm_name"].astype(str)) == list(de_test.obs["sm_name"].astype(str))

    tr_pairs = set(zip(de_train.obs["cell_type"].astype(str), de_train.obs["sm_name"].astype(str)))
    te_pairs = set(zip(de_test.obs["cell_type"].astype(str), de_test.obs["sm_name"].astype(str)))
    assert len(tr_pairs & te_pairs) == 0, "Zero-leakage check failed: overlapping (cell_type, sm_name) pairs"

    expected_obs_ids = [str(x) for x in (id_map["id"] if "id" in id_map.columns else id_map.index)]
    y_test_de = np.asarray(de_test.layers["clipped_sign_log10_pval"], dtype=np.float64)
    test_compounds = id_map["sm_name"].astype(str).to_numpy()
    assert len(test_compounds) == 151 and len(set(test_compounds.tolist())) == 76

    # -------------------------------------------------------------------------
    # Stage 1: End-to-End Subprocess CLI Runs of Shipped `script.py`
    # -------------------------------------------------------------------------
    print("\n[Stage 1] Subprocess CLI end-to-end verification of viash_component/timaeus_pp/script.py ...", flush=True)
    arm_keys = make_seed_arm_keys(args.n_seeds)
    k_tim_n = arm_keys["timaeus_n"]
    k_tim_n_cli = arm_keys["timaeus_n_cli"]
    k_opa_r4_n = arm_keys["operator_a_r4_n"]
    k_opa_r16_n = arm_keys["operator_a_r16_n"]
    k_opb_a_r16_n = arm_keys["op_b_plus_op_a_r16_n"]

    cli_specs: list[tuple[str, Path, int, float]] = [
        (k_tim_n, work_dir / f"pred_{args.n_seeds}seed.h5ad", args.n_seeds, 0.45),
    ]
    if args.n_seeds != 1:
        cli_specs.append(("timaeus_pp_1seed", work_dir / "pred_smoke_1seed.h5ad", 1, 0.45))
    cli_specs.append(("operator_b_only", work_dir / "pred_op_b_only.h5ad", 0, 0.0))
    if args.n_seeds != 1:
        cli_specs.append(("operator_a_r4_1seed", work_dir / "pred_op_a_r4_1seed.h5ad", 1, 1.0))
    cli_specs.append((k_opa_r4_n, work_dir / f"pred_op_a_r4_{args.n_seeds}seed.h5ad", args.n_seeds, 1.0))
    cli_runs: dict[str, Any] = {}
    cli_preds: dict[str, np.ndarray] = {}
    for name, out_p, ns, fw in cli_specs:
        print(f"  -> CLI {name} (--n_seeds {ns} --flow_weight {fw}) ...", flush=True)
        run_info = run_cli_timed(
            sys.executable,
            script_path,
            de_train_path,
            id_map_path,
            out_p,
            n_seeds=ns,
            flow_weight=fw,
            n_threads=n_threads,
        )
        pred_arr, contract = verify_h5ad_contract(out_p, expected_obs_ids, gene_names)
        cli_preds[name] = pred_arr
        run_info["contract"] = contract
        run_info["metrics"] = summarize_with_celltypes(y_test_de, pred_arr, id_map)
        cli_runs[name] = run_info
        m = run_info["metrics"]["overall"]
        for mk, mv in m.items():
            if not math.isfinite(float(mv)):
                raise ValueError(f"Non-finite CLI metric {mk}={mv} for {name}")
        print(
            f"     MRRMSE={m['mean_rowwise_rmse']:.6f}, MAE={m['mean_rowwise_mae']:.6f}, "
            f"Pearson={m['mean_rowwise_pearson']:.6f} | "
            f"wall={run_info['wall_time_end_to_end_sec']:.2f}s, "
            f"peak_rss={run_info['peak_rss_mb']:.1f} MB",
            flush=True,
        )

    # Verify algebraic consistency across independent subprocess CLI invocations (FP32 multi-thread tolerance)
    recon_n = np.clip(0.55 * cli_preds["operator_b_only"] + 0.45 * cli_preds[k_opa_r4_n], -4.0, 4.0)
    recon_1 = np.clip(0.55 * cli_preds["operator_b_only"] + 0.45 * cli_preds["operator_a_r4_1seed"], -4.0, 4.0)
    cli_diff_n = float(np.max(np.abs(cli_preds[k_tim_n] - recon_n)))
    cli_diff_1 = float(np.max(np.abs(cli_preds["timaeus_pp_1seed"] - recon_1)))
    cli_mad_n = float(np.mean(np.abs(cli_preds[k_tim_n] - recon_n)))
    cli_mad_1 = float(np.mean(np.abs(cli_preds["timaeus_pp_1seed"] - recon_1)))
    print(
        f"  -> CLI cross-run determinism check: max_abs_diff({args.n_seeds}seed)={cli_diff_n:.3e} (mad={cli_mad_n:.3e}), "
        f"max_abs_diff(1seed)={cli_diff_1:.3e} (mad={cli_mad_1:.3e})",
        flush=True,
    )
    assert cli_diff_n < 1e-3 and cli_diff_1 < 1e-3, f"CLI parity failed: {cli_diff_n}, {cli_diff_1}"

    # -------------------------------------------------------------------------
    # Stage 2: Single-Variable Ablation on `de_test.h5ad` (Exact `script.py`)
    # -------------------------------------------------------------------------
    print("\n[Stage 2] Single-variable ablation on de_test.h5ad (rank-4 vs un-truncated rank-16, all else identical) ...", flush=True)
    obs_tr = de_train.obs.reset_index(drop=True).copy()
    obs_tr["cell_type"] = obs_tr["cell_type"].astype(str)
    obs_tr["sm_name"] = obs_tr["sm_name"].astype(str)
    raw_target_tr = np.asarray(de_train.layers["clipped_sign_log10_pval"], dtype=np.float64)
    raw_t_tr = np.asarray(de_train.layers["t"], dtype=np.float64)
    raw_lfc_tr = np.asarray(de_train.layers["logFC"], dtype=np.float64)
    sc_obs_tr = de_train.uns.get("single_cell_obs")

    test_controls = compute_controls(obs_tr, raw_target_tr, id_map, gene_names)
    test_control_metrics = {k: summarize_with_celltypes(y_test_de, v, id_map) for k, v in test_controls.items()}

    # 4-decimal parity assertions against published OpenProblems v1.0.0 controls
    assert round(test_control_metrics["zeros"]["overall"]["mean_rowwise_rmse"], 4) == 0.9179
    assert round(test_control_metrics["mean_per_cell_type_and_gene"]["overall"]["mean_rowwise_rmse"], 4) == 0.8925
    assert round(test_control_metrics["mean_per_compound_and_gene"]["overall"]["mean_rowwise_rmse"], 4) == 0.9428

    test_inmem = run_shipped_operators_in_memory(
        component_mod,
        obs_tr,
        raw_target_tr,
        raw_t_tr,
        raw_lfc_tr,
        sc_obs_tr,
        id_map,
        n_seeds=args.n_seeds,
        clip_val=4.0,
    )
    inmem_preds = test_inmem["preds"]
    inmem_parity = {
        f"{k_tim_n}_max_abs_diff_vs_cli": float(np.max(np.abs(inmem_preds[k_tim_n] - cli_preds[k_tim_n]))),
        "timaeus_pp_1seed_max_abs_diff_vs_cli": float(np.max(np.abs(inmem_preds["timaeus_pp_1seed"] - cli_preds["timaeus_pp_1seed"]))),
        "operator_b_only_max_abs_diff_vs_cli": float(np.max(np.abs(inmem_preds["operator_b_only"] - cli_preds["operator_b_only"]))),
        f"{k_opa_r4_n}_max_abs_diff_vs_cli": float(np.max(np.abs(inmem_preds[k_opa_r4_n] - cli_preds[k_opa_r4_n]))),
    }
    print(f"  -> In-memory vs subprocess CLI parity: {inmem_parity}", flush=True)
    for pk, pv in inmem_parity.items():
        assert pv < 1e-3, f"Parity check failed for {pk}: {pv}"

    test_ablation_arms: dict[str, Any] = {}
    for arm_name, pred_arr in inmem_preds.items():
        test_ablation_arms[arm_name] = summarize_with_celltypes(y_test_de, pred_arr, id_map)

    # Directly score the generated CLI `.h5ad` output alongside the in-memory output
    direct_cli_output_scores: dict[str, Any] = {
        k_tim_n_cli: summarize_with_celltypes(y_test_de, cli_preds[k_tim_n], id_map),
    }
    test_ablation_arms[k_tim_n_cli] = direct_cli_output_scores[k_tim_n_cli]
    print(
        f"  [de_test CLI direct] {k_tim_n_cli:36s}: "
        f"MRRMSE={direct_cli_output_scores[k_tim_n_cli]['overall']['mean_rowwise_rmse']:.6f}, "
        f"MAE={direct_cli_output_scores[k_tim_n_cli]['overall']['mean_rowwise_mae']:.6f}, "
        f"Pearson={direct_cli_output_scores[k_tim_n_cli]['overall']['mean_rowwise_pearson']:.6f}, "
        f"Cosine={direct_cli_output_scores[k_tim_n_cli]['overall']['mean_rowwise_cosine']:.6f}",
        flush=True,
    )

    # Record per-seed single-run mean +- SD across all seeds
    test_per_seed_stats: dict[str, Any] = {}
    for fam, seed_list in test_inmem["per_seed_preds"].items():
        per_s = [summarize_openproblems_metrics(y_test_de, sp) for sp in seed_list]
        test_per_seed_stats[fam] = {
            "per_seed": per_s,
            "single_seed_mean": {k: float(np.mean([d[k] for d in per_s])) for k in METRIC_KEYS},
            "single_seed_std": {k: float(np.std([d[k] for d in per_s], ddof=1)) if len(per_s) > 1 else 0.0 for k in METRIC_KEYS},
        }

    for arm_name, info in test_ablation_arms.items():
        m = info["overall"]
        print(
            f"  [de_test] {arm_name:36s}: MRRMSE={m['mean_rowwise_rmse']:.6f}, "
            f"MAE={m['mean_rowwise_mae']:.6f}, Pearson={m['mean_rowwise_pearson']:.6f}, "
            f"Cosine={m['mean_rowwise_cosine']:.6f}",
            flush=True,
        )

    # -------------------------------------------------------------------------
    # Stage 3: 10,000-Draw 76-Compound Cluster Bootstrap 95% CIs on `de_test`
    # -------------------------------------------------------------------------
    print(f"\n[Stage 3] Computing {args.n_boot}-draw 76-compound cluster bootstrap CIs on de_test.h5ad ...", flush=True)
    boot_arms = list(
        dict.fromkeys(
            [
                k_tim_n,
                "timaeus_pp_1seed",
                "operator_b_only",
                k_opa_r4_n,
                "operator_a_r4_1seed",
                k_opa_r16_n,
                k_opb_a_r16_n,
            ]
        )
    )
    test_cluster_cis: dict[str, Any] = {}
    for idx_a, arm_name in enumerate(boot_arms):
        test_cluster_cis[arm_name] = summarize_cluster_boot_all_metrics(
            y_test_de,
            inmem_preds[arm_name],
            test_compounds,
            n_boot=args.n_boot,
            seed=master_seed + 1000 + idx_a * 20,
        )
    test_cluster_cis[k_tim_n_cli] = summarize_cluster_boot_all_metrics(
        y_test_de,
        cli_preds[k_tim_n],
        test_compounds,
        n_boot=args.n_boot,
        seed=master_seed + 1000,
    )

    paired_specs: list[tuple[str, str, str]] = [
        (f"{k_tim_n}_vs_operator_b_only", "operator_b_only", k_tim_n),
    ]
    if args.n_seeds != 1:
        paired_specs.append(("timaeus_pp_1seed_vs_operator_b_only", "operator_b_only", "timaeus_pp_1seed"))
    paired_specs.extend(
        [
            (f"{k_tim_n}_vs_{k_opa_r4_n}", k_opa_r4_n, k_tim_n),
            (f"{k_opa_r4_n}_vs_{k_opa_r16_n}", k_opa_r16_n, k_opa_r4_n),
            (f"{k_tim_n}_vs_{k_opb_a_r16_n}", k_opb_a_r16_n, k_tim_n),
        ]
    )
    if args.n_seeds != 1:
        paired_specs.append((f"{k_tim_n}_vs_timaeus_pp_1seed", "timaeus_pp_1seed", k_tim_n))
    test_paired_cluster: dict[str, Any] = {}
    for idx_p, (label, arm_a, arm_b) in enumerate(paired_specs):
        test_paired_cluster[label] = {
            "baseline_a": arm_a,
            "method_b": arm_b,
            "delta_definition": f"{arm_b} - {arm_a}",
            "metrics": summarize_paired_cluster_all_metrics(
                y_test_de,
                inmem_preds[arm_a],
                inmem_preds[arm_b],
                test_compounds,
                n_boot=args.n_boot,
                seed=master_seed + 2000 + idx_p * 20,
            ),
        }
        mr = test_paired_cluster[label]["metrics"]["mean_rowwise_rmse"]
        print(
            f"  [paired 76-compound] {label}: delta_MRRMSE={mr['mean_delta_b_minus_a']:+.6f} "
            f"(95% CI [{mr['ci95_delta'][0]:+.6f}, {mr['ci95_delta'][1]:+.6f}], "
            f"boot_p={mr['bootstrap_p_two_sided']:.4g}, wilcoxon_p={mr['compound_wilcoxon_p_two_sided']:.4g}, "
            f"compound_wins={mr['compound_wins_b']}/{mr['n_clusters']})",
            flush=True,
        )

    # -------------------------------------------------------------------------
    # Stage 4: Strict 5-Fold Compound-Grouped CV Inside `de_train.h5ad`
    # -------------------------------------------------------------------------
    print("\n[Stage 4] Running strict 5-fold compound-grouped CV inside de_train.h5ad using exact script.py ...", flush=True)
    t_cv0 = time.perf_counter()
    folds, bm_obs, y_bm_all = build_5fold_de_train_cv(data_dir, n_folds=5)
    cv_compounds = bm_obs["sm_name"].astype(str).to_numpy()

    cv_arm_names = list(
        dict.fromkeys(
            [
                "zeros",
                "mean_per_cell_type_and_gene",
                "mean_per_compound_and_gene",
                "operator_b_only",
                "operator_a_r4_1seed",
                k_opa_r4_n,
                "operator_a_r16_untruncated_1seed",
                k_opa_r16_n,
                "timaeus_pp_1seed",
                k_tim_n,
                "op_b_plus_op_a_r16_untruncated_1seed",
                k_opb_a_r16_n,
            ]
        )
    )
    oof_preds = {k: np.zeros_like(y_bm_all, dtype=np.float64) for k in cv_arm_names}
    seen_mask = np.zeros(len(y_bm_all), dtype=bool)
    fold_records: list[dict[str, Any]] = []

    for f in folds:
        tf0 = time.perf_counter()
        ctrl_f = compute_controls(f.train_obs, f.layers_train["clipped_sign_log10_pval"], f.val_id_map, f.gene_names)
        for ck, cv_arr in ctrl_f.items():
            oof_preds[ck][f.val_global_bm_positions] = cv_arr

        fold_res = run_shipped_operators_in_memory(
            component_mod,
            f.train_obs,
            f.layers_train["clipped_sign_log10_pval"],
            f.layers_train["t"],
            f.layers_train["logFC"],
            f.sc_obs_train,
            f.val_id_map,
            n_seeds=args.n_seeds,
            clip_val=4.0,
        )
        for ak, ap in fold_res["preds"].items():
            oof_preds[ak][f.val_global_bm_positions] = ap
        seen_mask[f.val_global_bm_positions] = True

        f_elapsed = time.perf_counter() - tf0
        m_fn = summarize_openproblems_metrics(f.y_val_de, fold_res["preds"][k_tim_n])
        m_fb = summarize_openproblems_metrics(f.y_val_de, fold_res["preds"]["operator_b_only"])
        print(
            f"  [CV fold {f.fold_idx+1}/5 | n_val={len(f.val_id_map)} | {f_elapsed:.1f}s] "
            f"Op B={m_fb['mean_rowwise_rmse']:.4f} | timaeus_pp({args.n_seeds}s)={m_fn['mean_rowwise_rmse']:.4f}",
            flush=True,
        )
        fold_records.append(
            {
                "fold_idx": int(f.fold_idx),
                "n_train_rows": int(len(f.train_obs)),
                "n_val_rows": int(len(f.val_id_map)),
                "n_val_compounds": int(f.val_id_map["sm_name"].astype(str).nunique()),
                "elapsed_sec": float(f_elapsed),
                f"{k_tim_n}_mrrmse": m_fn["mean_rowwise_rmse"],
                "operator_b_only_mrrmse": m_fb["mean_rowwise_rmse"],
            }
        )

    assert seen_mask.all(), "Not all 119 OOF rows covered in 5-fold CV"
    cv_elapsed = time.perf_counter() - t_cv0

    cv_arms_summary: dict[str, Any] = {}
    for ak in cv_arm_names:
        cv_arms_summary[ak] = summarize_with_celltypes(y_bm_all, oof_preds[ak], bm_obs)
        m = cv_arms_summary[ak]["overall"]
        print(
            f"  [5-fold CV] {ak:36s}: MRRMSE={m['mean_rowwise_rmse']:.6f}, "
            f"MAE={m['mean_rowwise_mae']:.6f}, Pearson={m['mean_rowwise_pearson']:.6f}, "
            f"Cosine={m['mean_rowwise_cosine']:.6f}",
            flush=True,
        )

    cv_cluster_cis = {
        arm_name: summarize_cluster_boot_all_metrics(
            y_bm_all,
            oof_preds[arm_name],
            cv_compounds,
            n_boot=args.n_boot,
            seed=master_seed + 3000 + idx_a * 20,
        )
        for idx_a, arm_name in enumerate(boot_arms)
    }
    cv_paired_cluster = {
        label: {
            "baseline_a": arm_a,
            "method_b": arm_b,
            "delta_definition": f"{arm_b} - {arm_a}",
            "metrics": summarize_paired_cluster_all_metrics(
                y_bm_all,
                oof_preds[arm_a],
                oof_preds[arm_b],
                cv_compounds,
                n_boot=args.n_boot,
                seed=master_seed + 4000 + idx_p * 20,
            ),
        }
        for idx_p, (label, arm_a, arm_b) in enumerate(paired_specs)
    }

    # -------------------------------------------------------------------------
    # Assemble Canonical Provenance-Verified Results JSON
    # -------------------------------------------------------------------------
    payload = {
        "schema_version": "timaeus_pp_audit_v2",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "component": {
            "method_id": "timaeus_pp",
            "script_path": "viash_component/timaeus_pp/script.py",
            "script_sha256": sha256_file(script_path),
            "config_path": "viash_component/timaeus_pp/config.vsh.yaml",
            "config_sha256": sha256_file(config_path),
            "default_n_seeds": 5,
            "default_flow_weight": 0.45,
            "master_seed": master_seed,
            "seed_namespace": "viash_timaeus",
            "derived_seeds": seed_schedule,
            "flow_interpolation": "linear_conditional_flow: z_t = (1 - t) * z_0 + t * z_1",
            "svd_truncation": "Effective rank-4 SVD adapter projection (exact FP64 SVD zero-padded to rank-16, cast back to FP32)",
        },
        "environment": {
            "platform": platform.platform(),
            "machine": platform.machine(),
            "python_version": sys.version.split()[0],
            "cpu_count": os.cpu_count(),
            "omp_num_threads": n_threads,
            "openblas_num_threads": n_threads,
            "mkl_num_threads": n_threads,
            "torch_num_threads": torch.get_num_threads(),
            "packages": {
                pkg: importlib.metadata.version(pkg)
                for pkg in ["torch", "numpy", "scipy", "scikit-learn", "anndata", "pandas"]
            },
        },
        "inputs": {
            "dataset_id": str(de_train.uns.get("dataset_id", "neurips-2023-data")),
            "data_acquisition_command": (
                "aws s3 sync --no-sign-request "
                "s3://openproblems-bio/public/neurips-2023-competition/workflow-resources/neurips-2023-data/ "
                "tasks/perturbation_prediction/data/neurips-2023-data/"
            ),
            "data_resolution_mode": data_source_mode,
            "files": {
                "de_train.h5ad": {
                    "sha256": sha256_file(de_train_path),
                    "size_bytes": int(de_train_path.stat().st_size),
                    "shape": [int(de_train.shape[0]), int(de_train.shape[1])],
                },
                "id_map.csv": {
                    "sha256": sha256_file(id_map_path),
                    "size_bytes": int(id_map_path.stat().st_size),
                    "n_rows": int(len(id_map)),
                    "n_unique_compounds": int(len(set(test_compounds.tolist()))),
                },
                "de_test.h5ad": {
                    "sha256": sha256_file(de_test_path),
                    "size_bytes": int(de_test_path.stat().st_size),
                    "shape": [int(de_test.shape[0]), int(de_test.shape[1])],
                },
            },
            "zero_overlap_train_test_pairs_verified": True,
        },
        "cli_end_to_end_verification": {
            "n_seeds_evaluated": int(args.n_seeds),
            "runs": cli_runs,
            "cross_run_algebraic_parity": {
                f"{k_tim_n}_vs_0.55_op_b_plus_0.45_op_a_max_abs_diff": cli_diff_n,
                "timaeus_pp_1seed_vs_0.55_op_b_plus_0.45_op_a_max_abs_diff": cli_diff_1,
            },
            "in_memory_vs_cli_parity": inmem_parity,
        },
        "de_test_benchmark": {
            "n_train_rows": int(len(obs_tr)),
            "n_test_rows": int(len(id_map)),
            "n_test_compounds": int(len(set(test_compounds.tolist()))),
            "n_genes": int(len(gene_names)),
            "local_controls_4decimal_parity_verified": True,
            "controls": test_control_metrics,
            "direct_cli_output_scores": direct_cli_output_scores,
            "single_variable_ablation_arms": test_ablation_arms,
            "per_seed_distributions": test_per_seed_stats,
            "in_memory_compute_timings": test_inmem["timings"],
            "compound_cluster_bootstrap_95ci": {
                "n_boot": int(args.n_boot),
                "cluster_column": "sm_name",
                "n_clusters": int(len(set(test_compounds.tolist()))),
                "n_rows": int(len(test_compounds)),
                "arms": test_cluster_cis,
                "paired_comparisons": test_paired_cluster,
                "external_comparison_note": (
                    "A paired compound-cluster significance test against upstream methods such as "
                    "scape (published aggregate MRRMSE 0.7748) requires per-row prediction matrices, "
                    "which are not distributed in the upstream OpenProblems v1.0.0 aggregate results table."
                ),
            },
        },
        "five_fold_cv_inside_de_train": {
            "n_folds": 5,
            "n_oof_rows": int(len(y_bm_all)),
            "n_oof_compounds": int(len(set(cv_compounds.tolist()))),
            "elapsed_seconds": float(cv_elapsed),
            "folds": fold_records,
            "single_variable_ablation_arms": cv_arms_summary,
            "compound_cluster_bootstrap_95ci": {
                "n_boot": int(args.n_boot),
                "cluster_column": "sm_name",
                "n_clusters": int(len(set(cv_compounds.tolist()))),
                "n_rows": int(len(cv_compounds)),
                "arms": cv_cluster_cis,
                "paired_comparisons": cv_paired_cluster,
            },
        },
        "published_upstream_reference_table": {
            "source": "openproblems_v1.0.0_published_seqera_cloud",
            "url": "https://openproblems.bio/benchmarks/perturbation_prediction/?version=v1.0.0",
            "hardware_matched": False,
            "note": (
                "Published OpenProblems v1.0.0 metrics, durations, and peak memory were measured on "
                "Seqera Cloud containers and are NOT hardware-matched to local CPU runs. Do not compute "
                "cross-hardware speedup ratios or claim an unsubmitted official leaderboard rank."
            ),
            "methods": UPSTREAM_V1_REFERENCE_TABLE,
        },
        "historical_note": {
            "summary": (
                "Prior pre-rename component builds used earlier HMAC-SHA256 seed derivation namespaces "
                "with identical architecture and hyperparameters; renaming the seed namespace string "
                "changed the deterministic pseudo-random draws for Operator A's neural flow training."
            ),
            "prior_seed_namespace_records": [
                {
                    "stage": "initial_pre_rename_component",
                    "de_test_mrrmse_5seed": 0.767077,
                    "de_test_mrrmse_1seed": 0.767687,
                    "note": "Original development seed namespace prior to repository packaging rename.",
                },
                {
                    "stage": "intermediate_pre_release_component",
                    "de_test_mrrmse_5seed": 0.767182,
                    "de_test_mrrmse_1seed": 0.768951,
                    "note": "Intermediate pre-release seed namespace prior to canonical `viash_timaeus` namespace.",
                },
                {
                    "stage": "legacy_v2_prototype_kernel_weight_0.65",
                    "de_train_5fold_cv_mrrmse": 0.854743,
                    "de_test_mrrmse_5seed": 0.780076,
                    "de_test_mrrmse_1seed_mean": 0.780442,
                    "note": (
                        "Older v2 exploratory prototype (`src/spectral_bridge_world_model_v2.py` with "
                        "kernel weight 0.65) previously stored in `runs/results_perturbation_prediction.json` "
                        "before this audit replaced it with direct verification of shipped `script.py`."
                    ),
                },
            ],
        },
    }

    _atomic_write_json(out_json, payload)
    print(f"\n[verify] Wrote verified audit results to {out_json}", flush=True)


if __name__ == "__main__":
    main()
