"""Fast, fixture-free unit tests for `timaeus_pp` metrics, cluster inference, and SVD adapter projection.

Uses `importlib.util.spec_from_file_location` (zero `from src...` imports) for full compatibility
with `pytest --import-mode=importlib`.

Run directly or via pytest:
    OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 \
      pytest --import-mode=importlib tasks/perturbation_prediction/src/test_pp_metrics_and_primitives.py
"""

from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import re
import sys
from typing import Any

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
os.environ.setdefault("TORCH_NUM_THREADS", "2")

import numpy as np
import pytest
import torch

TASK_ROOT = Path(__file__).resolve().parent.parent


def _load_local_module(alias: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(alias, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[alias] = mod
    spec.loader.exec_module(mod)
    return mod


if str(TASK_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(TASK_ROOT / "src"))

_pp_metrics = _load_local_module("timaeus_pp_metrics_unit", TASK_ROOT / "src" / "metrics.py")
_pp_script = _load_local_module(
    "timaeus_pp_viash_script_unit",
    TASK_ROOT / "viash_component" / "timaeus_pp" / "script.py",
)
_pp_verify = _load_local_module(
    "timaeus_pp_verify_unit",
    TASK_ROOT / "src" / "verify_and_benchmark_timaeus_pp.py",
)

compute_rowwise_metrics = _pp_metrics.compute_rowwise_metrics
summarize_openproblems_metrics = _pp_metrics.summarize_openproblems_metrics
cluster_bootstrap_ci = _pp_metrics.cluster_bootstrap_ci
paired_cluster_comparison = _pp_metrics.paired_cluster_comparison

LoRALinear = _pp_script.LoRALinear
de_to_t_score = _pp_script.de_to_t_score
t_score_to_de = _pp_script.t_score_to_de

torch.set_num_threads(2)


def test_rowwise_mrrmse_and_summary_metrics() -> None:
    """Verify exact rowwise MRRMSE, MAE, Pearson, Spearman, Cosine, and NaN/zero-variance handling."""
    y_true = np.array(
        [
            [1.0, 2.0, 3.0, 4.0],
            [-2.0, 0.0, 2.0, 4.0],
            [0.5, -0.5, 1.5, -1.5],
        ],
        dtype=np.float64,
    )
    y_pred = np.array(
        [
            [1.0, 2.0, 3.0, 4.0],  # exact match -> RMSE=0, MAE=0, corr=1
            [-1.0, 0.0, 1.0, 3.0],  # diff = [-1, 0, 1, 1] -> RMSE = sqrt(3/4)
            [0.0, 0.0, 0.0, 0.0],  # zero variance prediction -> corr fallback 0.0
        ],
        dtype=np.float64,
    )
    rows = compute_rowwise_metrics(y_true, y_pred)
    expected_rmse = np.array([0.0, np.sqrt(0.75), np.sqrt(np.mean(y_true[2] ** 2))], dtype=np.float64)
    np.testing.assert_allclose(rows["rowwise_rmse"], expected_rmse, atol=1e-12)
    np.testing.assert_allclose(rows["rowwise_mae"], np.array([0.0, 0.75, 1.0]), atol=1e-12)
    np.testing.assert_allclose(rows["rowwise_pearson"][0], 1.0, atol=1e-12)
    np.testing.assert_allclose(rows["rowwise_spearman"][0], 1.0, atol=1e-12)
    np.testing.assert_allclose(rows["rowwise_cosine"][0], 1.0, atol=1e-12)
    assert rows["rowwise_pearson"][2] == 0.0
    assert rows["rowwise_spearman"][2] == 0.0
    assert rows["rowwise_cosine"][2] == 0.0

    summary = summarize_openproblems_metrics(y_true, y_pred)
    assert abs(summary["mean_rowwise_rmse"] - float(np.mean(expected_rmse))) < 1e-12

    # NaN in predictions falls back to 0.0 (matching OpenProblems script.R); NaN in y_true raises
    y_pred_nan = y_pred.copy()
    y_pred_nan[2, 0] = np.nan
    rows_nan = compute_rowwise_metrics(y_true, y_pred_nan)
    np.testing.assert_allclose(rows_nan["rowwise_rmse"], expected_rmse, atol=1e-12)

    y_true_nan = y_true.copy()
    y_true_nan[0, 0] = np.nan
    try:
        compute_rowwise_metrics(y_true_nan, y_pred)
        raise AssertionError("Expected ValueError for NaN in y_true")
    except ValueError:
        pass


def test_cluster_bootstrap_ci_and_paired_cluster_comparison() -> None:
    """Verify exact row-weighted cluster bootstrap CI, determinism, and compound-level Wilcoxon."""
    rng = np.random.default_rng(123)
    # 20 compounds: 19 with 2 rows (B & Myeloid), 1 singleton compound (matching 75x2 + 1x1 structure)
    clusters: list[str] = []
    for c_i in range(19):
        clusters.extend([f"cmpd_{c_i:02d}", f"cmpd_{c_i:02d}"])
    clusters.append("cmpd_19")

    n_rows = len(clusters)
    row_a = rng.normal(loc=0.80, scale=0.08, size=n_rows)
    # Method B improves systematically by ~0.04 on every compound with small noise
    row_b = row_a - 0.04 + rng.normal(loc=0.0, scale=0.005, size=n_rows)

    ci1 = cluster_bootstrap_ci(row_b, clusters, n_boot=2000, seed=42)
    ci2 = cluster_bootstrap_ci(row_b, clusters, n_boot=2000, seed=42)
    assert ci1 == ci2, "Cluster bootstrap must be deterministic for fixed seed"
    assert ci1["n_rows"] == n_rows
    assert ci1["n_clusters"] == 20
    assert abs(ci1["point_estimate"] - float(np.mean(row_b))) < 1e-12
    assert ci1["ci95"][0] < ci1["point_estimate"] < ci1["ci95"][1]

    comp = paired_cluster_comparison(row_a, row_b, clusters, lower_is_better=True, n_boot=2000, seed=42)
    assert comp["n_rows"] == n_rows
    assert comp["n_clusters"] == 20
    assert abs(comp["mean_delta_b_minus_a"] - float(np.mean(row_b - row_a))) < 1e-12
    assert comp["ci95_delta"][1] < 0.0, "95% CI should lie strictly below 0 for systematic improvement"
    assert comp["bootstrap_p_two_sided"] < 0.01
    assert comp["compound_wilcoxon_p_two_sided"] < 0.01
    assert comp["compound_wins_b"] == 20
    assert comp["compound_losses_b"] == 0
    assert comp["row_wins_b"] == n_rows


def test_lora_adapter_effective_rank4_svd_projection() -> None:
    """Verify `LoRALinear.svd_truncate(4)` produces an exact zero-padded effective rank-4 SVD projection."""
    torch.manual_seed(7)
    layer = LoRALinear(in_f=48, out_f=32, rank=16)
    layer.lora_enabled = True
    with torch.no_grad():
        layer.lora_A.copy_(torch.randn(16, 48, dtype=torch.float32))
        layer.lora_B.copy_(torch.randn(32, 16, dtype=torch.float32))

    delta_before = layer.delta_weight().detach().cpu().numpy().astype(np.float64)
    assert np.linalg.matrix_rank(delta_before, tol=1e-5) == 16
    u_ref, s_ref, vh_ref = np.linalg.svd(delta_before, full_matrices=False)
    expected_rank4 = (u_ref[:, :4] * s_ref[:4][None, :]) @ vh_ref[:4, :]

    layer.svd_truncate(target_rank=4)

    assert layer.active_rank == 4
    # Unused rank slots beyond k=4 must be zero-padded
    assert float(torch.max(torch.abs(layer.lora_B[:, 4:])).item()) == 0.0
    assert float(torch.max(torch.abs(layer.lora_A[4:, :])).item()) == 0.0

    # Effective rank of delta_weight and full (B @ A) must be <= 4
    delta_after = layer.delta_weight().detach().cpu().numpy().astype(np.float64)
    full_prod = (layer.lora_B @ layer.lora_A).detach().cpu().numpy().astype(np.float64)
    assert np.linalg.matrix_rank(delta_after, tol=1e-5) <= 4
    assert np.linalg.matrix_rank(full_prod, tol=1e-5) <= 4
    np.testing.assert_allclose(delta_after, full_prod, atol=1e-6)
    np.testing.assert_allclose(delta_after, expected_rank4, atol=1e-4)

    # Forward pass must match base(x) + x @ delta_after.T
    x = torch.randn(5, 48, dtype=torch.float32)
    with torch.no_grad():
        y_fwd = layer(x)
        y_exp = layer.base(x) + x @ layer.delta_weight().T
    torch.testing.assert_close(y_fwd, y_exp, atol=1e-5, rtol=1e-5)

    # Zero-delta edge case must remain finite and set active_rank=4
    zero_layer = LoRALinear(in_f=16, out_f=12, rank=16)
    zero_layer.svd_truncate(target_rank=4)
    assert zero_layer.active_rank == 4
    assert np.all(np.isfinite(zero_layer.delta_weight().detach().cpu().numpy()))


def test_de_t_score_round_trip() -> None:
    """Verify signed -log10(p) <-> Gaussian probit t-score bijection within clipping range."""
    de = np.array([-3.5, -1.301, -0.2, 0.0, 0.2, 1.301, 3.5], dtype=np.float64)
    t_val = de_to_t_score(de)
    de_rec = t_score_to_de(t_val, clip_val=4.0)
    np.testing.assert_allclose(de_rec, de, atol=1e-5)


def test_pp_hygiene_and_terminology() -> None:
    """Verify zero Cyrillic characters and zero forbidden terms in perturbation_prediction files."""
    cyrillic_re = re.compile(r"[\u0400-\u04FF]")
    forbidden_tokens = [
        bytes.fromhex(h).decode("ascii")
        for h in ("6b6c696d6f76", "6d6f6e746573736f7269", "74686561657465747573", "352d6c6177", "356c6177")
    ]
    forbidden_re = re.compile(r"\b(" + "|".join(re.escape(t) for t in forbidden_tokens) + r")\b", re.IGNORECASE)
    files_to_check = [
        TASK_ROOT / "README.md",
        TASK_ROOT / "viash_component" / "timaeus_pp" / "config.vsh.yaml",
        TASK_ROOT / "viash_component" / "timaeus_pp" / "script.py",
        *sorted((TASK_ROOT / "src").glob("*.py")),
    ]
    for path in files_to_check:
        text = path.read_text(encoding="utf-8")
        assert not cyrillic_re.search(text), f"Cyrillic character found in {path}"
        assert not forbidden_re.search(text), f"Forbidden term found in {path}"


def test_none_safe_par_reads_and_dynamic_seed_keys() -> None:
    """Verify None-safe optional `par`/`meta` reads in `script.py` and dynamic `n_seeds` labeling."""
    layer, n_seeds, flow_w, method_id = _pp_script._resolve_optional_par(
        {"layer": None, "n_seeds": None, "flow_weight": None},
        {"name": None},
    )
    assert layer == "clipped_sign_log10_pval"
    assert n_seeds == 5
    assert flow_w == 0.45
    assert method_id == "timaeus_pp"

    layer2, n_seeds2, flow_w2, method_id2 = _pp_script._resolve_optional_par(
        {"layer": "t", "n_seeds": 2, "flow_weight": 0.0},
        {"name": "custom_pp"},
    )
    assert (layer2, n_seeds2, flow_w2, method_id2) == ("t", 2, 0.0, "custom_pp")

    keys_2 = _pp_verify.make_seed_arm_keys(2)
    assert keys_2["timaeus_n"] == "timaeus_pp_2seed"
    assert keys_2["timaeus_n_cli"] == "timaeus_pp_2seed_cli_output"
    assert keys_2["operator_a_r4_n"] == "operator_a_r4_2seed"
    assert all("5seed" not in v for v in keys_2.values())

    keys_5 = _pp_verify.make_seed_arm_keys(5)
    assert keys_5["timaeus_n"] == "timaeus_pp_5seed"
    assert keys_5["timaeus_n_cli"] == "timaeus_pp_5seed_cli_output"


def test_metrics_non_finite_win_guards() -> None:
    """Verify paired comparison and cluster bootstrap reject non-finite inputs rather than corrupting wins."""
    a = np.array([0.8, 0.7, 0.6], dtype=np.float64)
    b_nan = np.array([0.7, np.nan, 0.5], dtype=np.float64)
    clusters = ["c1", "c2", "c3"]

    with pytest.raises(ValueError, match="Non-finite"):
        _pp_metrics.paired_comparison(a, b_nan)
    with pytest.raises(ValueError, match="Non-finite"):
        cluster_bootstrap_ci(b_nan, clusters, n_boot=100, seed=0)
    with pytest.raises(ValueError, match="Non-finite"):
        paired_cluster_comparison(a, b_nan, clusters, n_boot=100, seed=0)


def test_direct_cli_output_metrics_recorded() -> None:
    """Verify `runs/results_perturbation_prediction.json` records directly scored `timaeus_pp_5seed_cli_output`."""
    res_path = TASK_ROOT / "runs" / "results_perturbation_prediction.json"
    assert res_path.is_file(), f"Missing {res_path}"
    data = json.loads(res_path.read_text(encoding="utf-8"))
    de_bench = data["de_test_benchmark"]
    assert "timaeus_pp_5seed_cli_output" in de_bench["direct_cli_output_scores"]
    assert "timaeus_pp_5seed_cli_output" in de_bench["single_variable_ablation_arms"]
    cli_m = de_bench["direct_cli_output_scores"]["timaeus_pp_5seed_cli_output"]["overall"]
    inmem_m = de_bench["single_variable_ablation_arms"]["timaeus_pp_5seed"]["overall"]
    assert abs(cli_m["mean_rowwise_rmse"] - inmem_m["mean_rowwise_rmse"]) < 1e-4


def test_optional_h5ad_fixture_contract_if_present() -> None:
    """Skip cleanly when external `.h5ad` fixtures are absent unless `TIMAEUS_REQUIRE_FIXTURES=1`."""
    try:
        data_dir, _ = _pp_verify.resolve_data_dir(TASK_ROOT, None)
    except FileNotFoundError as exc:
        if os.environ.get("TIMAEUS_REQUIRE_FIXTURES") == "1":
            raise AssertionError(f"Required perturbation_prediction fixtures missing: {exc}") from exc
        pytest.skip(f"External neurips-2023-data fixtures not downloaded: {exc}")

    assert (data_dir / "de_train.h5ad").is_file()
    assert (data_dir / "id_map.csv").is_file()
    assert (data_dir / "de_test.h5ad").is_file()
