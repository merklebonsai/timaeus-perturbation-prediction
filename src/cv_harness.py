"""Strict compound-grouped 5-fold cross-validation harness inside `de_train.h5ad`.

Never loads `de_test.h5ad`. Evaluates out-of-fold predictions across all 119 non-control
`{B cells, Myeloid cells}` rows in `de_train.h5ad` by holding out 1/5 of the non-control
compounds from `{B cells, Myeloid cells}` in each fold while keeping `{T cells, NK cells}`
observations available, mirroring the exact official OpenProblems test geometry.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import anndata as ad
import numpy as np
import pandas as pd

from metrics import summarize_openproblems_metrics


@dataclass(frozen=True)
class RichFoldData:
    fold_idx: int
    gene_names: list[str]
    train_obs: pd.DataFrame
    layers_train: dict[str, np.ndarray]   # clipped_sign_log10_pval, sign_log10_pval, t, logFC
    sc_obs_train: pd.DataFrame            # single_cell_obs filtered so held-out (B/Myeloid, fold_sm) cells are removed!
    val_id_map: pd.DataFrame              # columns: cell_type, sm_name
    y_val_de: np.ndarray                  # ground-truth clipped_sign_log10_pval for scoring ONLY
    val_global_bm_positions: np.ndarray   # index into the 119 out-of-fold B/Myeloid table


def build_5fold_de_train_cv(data_dir: str | Path, n_folds: int = 5) -> tuple[list[RichFoldData], pd.DataFrame, np.ndarray]:
    """Construct 5 stratified compound-grouped folds strictly inside `de_train.h5ad`."""
    dp = Path(data_dir)
    de_train = ad.read_h5ad(dp / "de_train.h5ad")
    gene_names = [str(g) for g in de_train.var_names]

    obs = de_train.obs.reset_index(drop=True).copy()
    obs["cell_type"] = obs["cell_type"].astype(str)
    obs["sm_name"] = obs["sm_name"].astype(str)
    obs["split"] = obs["split"].astype(str)
    obs["is_control"] = obs["control"].astype(bool)

    layers_all = {
        k: np.asarray(de_train.layers[k], dtype=np.float64)
        for k in ["clipped_sign_log10_pval", "sign_log10_pval", "t", "logFC"]
    }
    sc_obs_all = de_train.uns["single_cell_obs"].copy()

    # Identify all non-control rows in B cells and Myeloid cells (119 rows across 61 compounds)
    is_bm_nonctrl = obs["cell_type"].isin(["B cells", "Myeloid cells"]) & (~obs["is_control"])
    bm_nonctrl_indices = np.flatnonzero(is_bm_nonctrl.to_numpy())
    bm_obs = obs.iloc[bm_nonctrl_indices].reset_index(drop=True)
    y_bm_all = layers_all["clipped_sign_log10_pval"][bm_nonctrl_indices]

    # Stratify the unique non-control B/Myeloid compounds by their lymphoid RMS magnitude into 5 folds
    unique_sms = sorted(bm_obs["sm_name"].unique().tolist())
    lymph_mask = obs["cell_type"].isin(["T cells", "NK cells"]).to_numpy()
    lymph_df = pd.DataFrame(
        {
            "sm_name": obs.loc[lymph_mask, "sm_name"].to_numpy(),
            "rms": np.sqrt(np.mean(layers_all["clipped_sign_log10_pval"][lymph_mask] ** 2, axis=1)),
        }
    ).groupby("sm_name")["rms"].mean()

    sms_sorted_by_mag = sorted(unique_sms, key=lambda s: float(lymph_df.get(s, 0.0)))
    fold_of_sm: dict[str, int] = {}
    for rank_i, sm in enumerate(sms_sorted_by_mag):
        # Serpentine assignment across 5 folds for balanced compound amplitude distributions
        block = rank_i // n_folds
        rem = rank_i % n_folds
        f_id = rem if (block % 2 == 0) else (n_folds - 1 - rem)
        fold_of_sm[sm] = f_id

    folds: list[RichFoldData] = []
    for f_id in range(n_folds):
        held_sms = {sm for sm, ff in fold_of_sm.items() if ff == f_id}
        is_val_row = (obs["cell_type"].isin(["B cells", "Myeloid cells"]) & obs["sm_name"].isin(held_sms)).to_numpy()
        is_tr_row = ~is_val_row

        # Map validation rows back to positions 0..118 in bm_obs
        val_orig_idxs = np.flatnonzero(is_val_row)
        pos_map = {orig_i: pos_i for pos_i, orig_i in enumerate(bm_nonctrl_indices)}
        val_bm_pos = np.array([pos_map[orig_i] for orig_i in val_orig_idxs], dtype=np.int64)

        # Strictly strip held-out (B/Myeloid, held_sms) single cells from single_cell_obs too!
        sc_leak_mask = sc_obs_all["cell_type"].astype(str).isin(["B cells", "Myeloid cells"]) & sc_obs_all[
            "sm_name"
        ].astype(str).isin(held_sms)
        sc_tr = sc_obs_all.loc[~sc_leak_mask].copy()

        folds.append(
            RichFoldData(
                fold_idx=f_id,
                gene_names=gene_names,
                train_obs=obs.loc[is_tr_row].reset_index(drop=True),
                layers_train={k: v[is_tr_row] for k, v in layers_all.items()},
                sc_obs_train=sc_tr,
                val_id_map=obs.loc[is_val_row, ["cell_type", "sm_name"]].reset_index(drop=True),
                y_val_de=layers_all["clipped_sign_log10_pval"][is_val_row],
                val_global_bm_positions=val_bm_pos,
            )
        )

    return folds, bm_obs[["cell_type", "sm_name"]], y_bm_all


def evaluate_5fold_cv(
    folds: list[RichFoldData],
    y_bm_all: np.ndarray,
    predict_fn: Callable[[RichFoldData], np.ndarray],
) -> dict[str, float]:
    oof_pred = np.zeros_like(y_bm_all, dtype=np.float64)
    seen = np.zeros(len(y_bm_all), dtype=bool)
    for fold in folds:
        p = predict_fn(fold)
        oof_pred[fold.val_global_bm_positions] = p
        seen[fold.val_global_bm_positions] = True
    assert seen.all(), "Not all 119 OOF rows were covered"
    return summarize_openproblems_metrics(y_bm_all, oof_pred)
