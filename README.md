# Timaeus Perturbation Prediction (`timaeus_pp`) — OpenProblems `task_perturbation_prediction` (`v1.0.0`)

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25614320.svg)](https://doi.org/10.5281/zenodo.25614320) [![CI](https://github.com/merklebonsai/timaeus-perturbation-prediction/actions/workflows/ci.yml/badge.svg)](https://github.com/merklebonsai/timaeus-perturbation-prediction/actions/workflows/ci.yml)

Standalone Viash method component (`timaeus_pp`) and reproducible verification, 5-fold cross-validation, single-variable ablation, and compound-grouped cluster-bootstrap suite for **OpenProblems `task_perturbation_prediction` (`v1.0.0`, `neurips-2023-data`)** — evaluating **missing compound × cell-type DE response prediction for 76 compounds whose T/NK source-lineage responses are observed in `de_train.h5ad`** (144 total small-molecule perturbations across primary human PBMC cell types, 5,317 differentially expressed genes, with target cell-type identities given in `id_map.csv`), rather than zero-shot extrapolation to unseen chemical entities.

All numbers below are generated directly from the shipped [script.py](viash_component/timaeus_pp/script.py) via [verify_and_benchmark_timaeus_pp.py](src/verify_and_benchmark_timaeus_pp.py) and stored with full provenance in [results_perturbation_prediction.json](runs/results_perturbation_prediction.json).

### Notation & Terms

- **`PP` / `DE` / `PBMC`**: Perturbation Prediction (`timaeus_pp`); Differential Expression (signed $-\log_{10} p$ statistics clipped to `[-4, 4]` in `clipped_sign_log10_pval`); Peripheral Blood Mononuclear Cells (primary human immune cell types: `T cells`, `NK cells`, `B cells`, `Myeloid cells`).
- **`Timaeus` / `Timaeus+` flow stage / `Timaeus+` (`Full`)**: `Timaeus` is the statistical core (linear/kernel spectral predictor, `--flow_weight 0.0`); the `Timaeus+` flow stage is the optional neural conditional flow predictor (`--flow_weight 1.0`); `Timaeus+` (`Full`, `timaeus_pp`, default `--flow_weight 0.45`, `--n_seeds 5`) is the fixed convex blend `0.55 * Timaeus + 0.45 * Timaeus+ flow`.
- **`MRRMSE` / `MAE` / `LOO` / `logFC`**: Mean Rowwise Root Mean Squared Error (primary benchmark metric, lower is better); Mean Absolute Error; Leave-One-Anchor-Out conditional calibration; $\log_2$ fold-change (`layers["logFC"]`).
- **`SMILES` / `DMSO`**: Simplified Molecular-Input Line-Entry System chemical string; Dimethyl Sulfoxide (negative-control vehicle used upstream when computing compound-vs-vehicle DE statistics).
- **`SVD` / `LoRA` / `effective rank-4` / `frozen chart`**: Singular Value Decomposition; Low-Rank Adaptation (`rank-16` adapter weights); keeping the top 4 singular components of each `rank-16` adapter zero-padded back into the rank-16 buffers (`active_rank = 4`); a gene-program spectral codec fitted and frozen before flow dynamics training.
- **`CI` / `CLI` / `MiB` / `GiB` / `RSS`**: Depending on context, `CI` denotes either a 95% **confidence interval** (`95% CI`) or the fast 1-seed **continuous-integration** smoke configuration (`--n_seeds 1, CI fast`); `CLI` is standalone command-line invocation; `MiB`/`GiB` are binary mebibytes ($2^{20}$ B) and gibibytes ($2^{30}$ B); `RSS` is peak Resident Set Size memory.

---

## 1. Method Specification, Inputs & Limitations

`timaeus_pp` (`Timaeus+` / `Full`) computes a fixed convex blend `0.55 * Timaeus + 0.45 * Timaeus+ flow` (`--flow_weight 0.45`, `--n_seeds 5` default) from two predictors fit solely on `de_train.h5ad`:

- **Actual inputs**: `de_train.h5ad` (`layers["clipped_sign_log10_pval"]`, optional `layers["t"]`, `layers["logFC"]`, `obs["SMILES"]`, and `uns["single_cell_obs"]`) and `id_map.csv` (`cell_type`, `sm_name`). `script.py` never opens or reads `de_test.h5ad`.
- **Test-side inputs visible during fitting**: `id_map.csv` supplies the target cell-type names (`B cells`, `Myeloid cells`), and `de_train.h5ad` contains source-lineage (`T cells`, `NK cells`) profiles for all 144 compounds, including the 76 test compounds. During `Timaeus+` flow adaptation (`script.py`, lines 704–711), an unlabeled velocity anchor evaluates the frozen source-lineage `base_model` on `(z_0, cond)` states constructed from all `de_train.obs["sm_name"]` compounds paired with target cell-type identifiers. No `de_test.h5ad` target labels or target-row pseudolabels are ever used.
- **Timaeus (Statistical Core) — Wiener-Filtered Multi-View Spectral & Kernel Predictor (`K = 48`)**:
  - Estimates a per-cell-type **inverse-squared-RMS weighted shared-compound background offset** with a `0.30` stabilization term ($w_m \propto 1 / (0.30 + \mathrm{RMS}_m^2)$ over source-lineage compound amplitudes) — a statistical background adjustment inferred from shared compounds rather than a directly measured plate effect or raw `DMSO` negative-control well subtraction (since `de_train.h5ad` provides precomputed compound-vs-DMSO DE statistics rather than negative-control wells).
  - Applies `soft_t` (`8.0 * arcsinh(x / 8.0)`) soft compression to unclipped Limma `t`-statistics (falling back to Gaussian probit normal scores $\Phi^{-1}$ when `layers["t"]` is absent), projects centered `(soft_t, de, logFC)` together with character n-gram `SMILES` and source cell-count covariates into a rank-48 multi-view SVD basis with Wiener-style shrinkage $w_k = s_k^2 / (s_k^2 + 0.55 \cdot \mathrm{median}(s^2))$, combines a Ridge spectral residual map (`alpha = 70.0`) with an exponential cosine similarity kernel (`k_t = 5.5`), and calibrates background and compound amplitudes via conditional leave-one-anchor-out (`LOO`) Ridge regression (`alpha = 10.0, 6.0`, conditioned on the shared `de_train` background/SVD basis; likewise the `Timaeus+` flow stage's `LOO` prior search conditions on the pre-fitted `de_train` spectral codec, whereas Section 3's outer 5-fold CV refits the entire pipeline from scratch per fold).
- **Timaeus+ (Residual Flow Stage) — Gaussian-Probit Linear Conditional Flow Transfer (`K = 64`, effective `rank-4` SVD adapter projection)**:
  - Maps signed $-\log_{10} p$ values via the Gaussian probit transform into **normal scores** ($\Phi^{-1}$, rather than Student-$t$ statistics), trains and freezes a zero-pinned (`0 -> 0`) spectral gene-program codec (`K = 64`, the frozen chart), and fits a source-lineage velocity backbone using **straight linear conditional flow interpolation** $z_t = (1 - t) z_0 + t z_1$ with velocity target $z_1 - z_0$ (`script.py`, lines 686 and 754).
  - Adapts a rank-16 LoRA velocity adapter on target-lineage anchors under a dropout-free (`eval()`-mode) velocity anchor (`weight = 0.35`), two-level uniform lineage $\times$ magnitude-quartile batching, and 15% identity transitions; applies an **effective rank-4 SVD adapter projection** (exact FP64 SVD keeping the top 4 singular components zero-padded back into the rank-16 adapter buffers and cast to FP32, with `active_rank = 4`); and runs a 60-step (10% budget) rowwise-RMSE interface calibration of the adapter and `LineageSusceptibilityHead`.
- **Fixed vs fitted parameters**: Architecture widths (`K_B = 48`, `K_A = 64`, `hidden = 192`), fixed blend weight `flow_weight = 0.45` (the 5-fold CV in `results_perturbation_prediction.json` evaluates this fixed `w_A = 0.45` blend against standalone `Timaeus` and the standalone `Timaeus+` flow stage, rather than a multi-weight grid search), `n_seeds = 5`, Ridge penalties, LoRA ranks (`16 -> 4` effective SVD projection), and training step counts (`180 / 700 / 600 / 60`) are fixed; `(a_prior, b_prior)` prior weights, codec weights, flow backbones/adapters, readout heads, and Wiener Ridge regressions are fit per training split.
- **Observed failure cases & biological scope limits**:
  - **Biological task scope**: `neurips-2023-data` evaluates **missing compound × cell-type DE response prediction for 76 compounds whose T/NK source-lineage responses are observed in `de_train.h5ad`** (with target cell-type identity given in `id_map.csv`), not zero-shot extrapolation to unseen chemical entities lacking any cellular perturbation profile.
  - Error is substantially higher on `Myeloid cells` (`MRRMSE = 0.8631`, `n = 75`) than on `B cells` (`MRRMSE = 0.6719`, `n = 76`), reflecting stronger myeloid-specific transcriptional shifts and higher inter-compound variance.
  - Because `151` test rows span `76` unique compounds (`75` observed in both `B cells` and `Myeloid cells`, `1` in `B cells` only), compound-grouped 95% confidence intervals are wide (`±0.06` MRRMSE) due to extreme-amplitude compounds.
  - As shown in the single-variable ablation below, **the effective rank-4 SVD adapter projection (zero-padded rank-4 singular projection) does not improve MRRMSE over un-truncated rank-16** when every other setting is held fixed (`rank-4 minus rank-16 = +0.0007`, 95% CI `[-0.0003, +0.0018]`, `p = 0.1538`); the gain over `Timaeus` comes from fusing the two complementary coordinate representations (`Timaeus` + `Timaeus+` flow).

---

## 2. Data Acquisition & Reproducible Execution

Download the public OpenProblems `neurips-2023-data` dataset:

```bash
aws s3 sync --no-sign-request \
  s3://openproblems-bio/public/neurips-2023-competition/workflow-resources/neurips-2023-data/ \
  data/neurips-2023-data/
```

Run the standalone component directly:

```bash
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 \
python viash_component/timaeus_pp/script.py \
  --de_train data/neurips-2023-data/de_train.h5ad \
  --id_map data/neurips-2023-data/id_map.csv \
  --output work/pred_5seed.h5ad \
  --n_seeds 5 \
  --flow_weight 0.45
```

Reproduce the full verification, 5-fold CV, single-variable ablation, and 10,000-draw compound-cluster bootstrap audit:

```bash
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 \
python src/verify_and_benchmark_timaeus_pp.py \
  --data_dir data/neurips-2023-data \
  --n_seeds 5 \
  --n_boot 10000 \
  --threads 2
```

---

## 3. Strict 5-Fold Compound-Grouped CV Inside `de_train.h5ad` (`n = 119` Rows, `61` Compounds)

All 119 non-control `{B cells, Myeloid cells}` rows inside `de_train.h5ad` are partitioned into 5 amplitude-stratified compound folds ([cv_harness.py](src/cv_harness.py)), stripping held-out `(B/Myeloid, compound)` single-cell entries from `single_cell_obs` and never touching `de_test.h5ad`. Every arm below runs the exact shipped `script.py` code under the canonical `viash_timaeus` seed namespace; the `rank-16 un-truncated` arms disable only `LoRALinear.svd_truncate` while holding every other seed, batch, and hyperparameter identical.

| Arm (Exact `script.py` Components, `viash_timaeus` Seeds) | 5-Fold CV `MRRMSE` ($\downarrow$) | `MAE` ($\downarrow$) | `Pearson` ($\uparrow$) | `Spearman` ($\uparrow$) | `Cosine` ($\uparrow$) |
|---|---:|---:|---:|---:|---:|
| `zeros` control | `1.0055` | `0.6947` | `0.0000` | `0.0000` | `0.0000` |
| `mean_per_compound_and_gene` control | `1.0003` | `0.7384` | `0.2976` | `0.2761` | `0.2998` |
| `mean_per_cell_type_and_gene` control | `0.9689` | `0.6976` | `0.3061` | `0.2809` | `0.3090` |
| `Timaeus+ flow only (rank-4 SVD, 1-seed)` (`--flow_weight 1.0`) | `0.8666` | `0.6178` | `0.4436` | `0.4211` | `0.4452` |
| `Timaeus+ flow only (rank-16 un-truncated, 1-seed)` | `0.8655` | `0.6180` | `0.4474` | `0.4248` | `0.4490` |
| `Timaeus+ flow only (rank-4 SVD, 5-seed)` (`--flow_weight 1.0`) | `0.8626` | `0.6137` | `0.4554` | `0.4324` | `0.4569` |
| `Timaeus+ flow only (rank-16 un-truncated, 5-seed)` | `0.8599` | `0.6128` | `0.4596` | `0.4366` | `0.4611` |
| `Timaeus` core only (`--flow_weight 0.0`) | `0.8548` | `0.6242` | `0.4701` | `0.4400` | `0.4713` |
| `timaeus_pp` (`1-seed`, `0.55 Timaeus + 0.45 Timaeus+ flow r4`) | `0.8419` | `0.6059` | `0.4837` | `0.4550` | `0.4852` |
| `Timaeus + Timaeus+ flow rank-16 un-truncated (1-seed)` | `0.8414` | `0.6061` | `0.4846` | `0.4558` | `0.4860` |
| **`timaeus_pp` (`Timaeus+`, `--n_seeds 5`, shipped default)** | **`0.8409`** | **`0.6049`** | **`0.4864`** | **`0.4573`** | **`0.4877`** |
| `Timaeus + Timaeus+ flow rank-16 un-truncated (5-seed)` | `0.8401` | `0.6049` | `0.4870` | `0.4579` | `0.4883` |

On 5-fold CV (61-compound cluster bootstrap, 10,000 draws), fusing `Timaeus + Timaeus+ flow` improves `MRRMSE` over `Timaeus` core only by **$-0.0139$** (`95% CI [-0.0215, -0.0072]`, `boot_p = 0.0002`, compound Wilcoxon `p = 9.5e-6`, `49/61` compounds) and over `Timaeus+ flow only (r4, 5-seed)` by **$-0.0217$** (`95% CI [-0.0305, -0.0144]`, `49/61` compounds).

---

## 4. Held-Out `de_test.h5ad` Evaluation, Single-Variable Ablation & 76-Compound Cluster Bootstrap (`n = 151` Rows, `76` Compounds)

[metrics.py](src/metrics.py) reproduces the official OpenProblems `v1.0.0` control scores (`zeros = 0.9179`, `mean_per_cell_type_and_gene = 0.8925`, `mean_per_compound_and_gene = 0.9428`) to four decimal places. All local CLI runs below were timed end-to-end on identical hardware (`OMP_NUM_THREADS=2`, `OPENBLAS_NUM_THREADS=2`, `MKL_NUM_THREADS=2`, `torch.set_num_threads(2)`, Apple Silicon arm64 macOS) including Python startup, `de_train.h5ad` loading, model fitting, and gzip `.h5ad` serialization.

### 4.1 Local Single-Variable Ablation & Matched-Hardware CPU Resources (`de_test.h5ad`)

| Arm (Local Matched-Hardware Evaluation) | `MRRMSE` [76-Compound 95% CI] ($\downarrow$) | `MAE` ($\downarrow$) | `Pearson` ($\uparrow$) | `Spearman` ($\uparrow$) | `Cosine` ($\uparrow$) | Local CLI Wall Time (Load+Run+Write) | Local Peak RSS |
|---|---:|---:|---:|---:|---:|---:|---:|
| `zeros` control (local parity check) | `0.9179` | `0.6351` | `0.0000` | `0.0000` | `0.0000` | — | — |
| `mean_per_cell_type_and_gene` (local parity check) | `0.8925` | `0.6437` | `0.2972` | `0.2806` | `0.3017` | — | — |
| `Timaeus+ flow only (rank-4 SVD, 1-seed)` | `0.7934` `[0.7314, 0.8595]` | `0.5665` | `0.4386` | `0.4169` | `0.4415` | `10.02s` | `1,568.0 MiB` |
| `Timaeus+ flow only (rank-4 SVD, 5-seed)` | `0.7901` `[0.7275, 0.8587]` | `0.5643` | `0.4484` | `0.4256` | `0.4511` | `36.71s` | `1,592.0 MiB` |
| `Timaeus+ flow only (rank-16 un-truncated, 1-seed)` | `0.7904` | `0.5657` | `0.4464` | `0.4237` | `0.4489` | in-process | — |
| `Timaeus+ flow only (rank-16 un-truncated, 5-seed)` | `0.7873` `[0.7278, 0.8528]` | `0.5640` | `0.4531` | `0.4297` | `0.4557` | in-process | — |
| `Timaeus` core only (`--flow_weight 0.0`) | `0.7741` `[0.7193, 0.8376]` | `0.5675` | `0.4644` | `0.4353` | `0.4668` | `3.48s` | `1,291.5 MiB` |
| `timaeus_pp` (`Timaeus+`, `--n_seeds 1`, CI fast) | `0.7673` `[0.7109, 0.8301]` | `0.5537` | `0.4769` | `0.4490` | `0.4795` | `9.94s` | `1,565.1 MiB` |
| `Timaeus + Timaeus+ flow rank-16 un-truncated (1-seed)` | `0.7669` | `0.5542` | `0.4781` | `0.4499` | `0.4806` | in-process | — |
| `timaeus_pp` (`Timaeus+`, `--n_seeds 5`, shipped CLI `.h5ad` direct score) | **`0.7669`** `[0.7102, 0.8278]` | **`0.5536`** | **`0.4790`** | **`0.4508`** | **`0.4816`** | **`34.39s`** | **`1,587.6 MiB`** |
| **`timaeus_pp` (`Timaeus+`, `--n_seeds 5`, in-memory reference)** | **`0.7669`** `[0.7102, 0.8278]` | **`0.5536`** | **`0.4790`** | **`0.4508`** | **`0.4816`** | in-process | — |
| `Timaeus + Timaeus+ flow rank-16 un-truncated (5-seed)` | `0.7661` `[0.7104, 0.8287]` | `0.5540` | `0.4799` | `0.4517` | `0.4824` | in-process | — |

Across the 5 individual seeds on `de_test.h5ad`, single-seed `timaeus_pp` achieves `MRRMSE = 0.7680 ± 0.0004` (`0.7673` for seed 0), and 5-seed trajectory averaging improves to `0.7669` (`B cells = 0.6719`, `Myeloid cells = 0.8631`). Both the directly scored standalone CLI output (`timaeus_pp_5seed_cli_output` from `work/pred_5seed.h5ad`: `MRRMSE = 0.766883`, `MAE = 0.553624`, `Pearson = 0.479047`, `Spearman = 0.450840`, `Cosine = 0.481583`) and the in-memory reference (`timaeus_pp_5seed`: `MRRMSE = 0.766883`, `max_abs_diff = 2.74e-6`) are recorded side-by-side in `runs/results_perturbation_prediction.json`. Cross-process algebraic parity between `work/pred_5seed.h5ad` and the clipped `0.55 / 0.45` convex blend of the standalone `Timaeus` core and 5-seed `Timaeus+` flow CLI outputs is `1.45e-5` max abs diff (`1.28e-7` mean abs diff, standard FP32 2-thread reduction rounding).

### 4.2 Paired 76-Compound Cluster Bootstrap Comparisons (`de_test.h5ad`, 10,000 Draws)

| Paired Comparison (`Method B - Baseline A`) | $\Delta\text{MRRMSE}$ ($\downarrow$ better) | 76-Compound 95% CI | Cluster Bootstrap $p$ | Compound Wilcoxon $p$ | Compound Wins (`n = 76`) | $\Delta\text{Pearson}$ [95% CI] |
|---|---:|---:|---:|---:|---:|---:|
| `timaeus_pp (5-seed) - Timaeus core only` | **`-0.0072`** | **`[-0.0133, -0.0003]`** | `0.0402` | `1.08e-5` | `62 / 76` | `+0.0146 [+0.0096, +0.0197]` |
| `timaeus_pp (1-seed) - Timaeus core only` | `-0.0068` | `[-0.0127, +0.0001]` | `0.0542` | `8.28e-6` | `60 / 76` | `+0.0125 [+0.0077, +0.0175]` |
| `timaeus_pp (5-seed) - Timaeus+ flow r4 (5-seed)` | **`-0.0232`** | **`[-0.0348, -0.0137]`** | `0.0002` | `1.09e-8` | `60 / 76` | `+0.0306 [+0.0221, +0.0397]` |
| `Timaeus+ flow r4 (5-seed) - Timaeus+ flow r16 un-trunc (5-seed)` | `+0.0028` | `[+0.0002, +0.0056]` | `0.0326` | `0.0313` | `28 / 76` | `-0.0047 [-0.0088, -0.0003]` |
| `timaeus_pp (5-seed) - [Timaeus + Timaeus+ flow r16 un-trunc (5-seed)]` | `+0.0007` | `[-0.0003, +0.0018]` | `0.1538` | `0.1938` | `31 / 76` | `-0.0009 [-0.0022, +0.0005]` |
| `timaeus_pp (5-seed) - timaeus_pp (1-seed)` | `-0.0004` | `[-0.0011, +0.0003]` | `0.2948` | `0.2028` | `41 / 76` | `+0.0022 [+0.0008, +0.0035]` |

**Key ablation & statistical inference takeaway**:
- **Dual-stage fusion**: Fusing `0.55 * Timaeus + 0.45 * Timaeus+ flow` beats both standalone stages on both CV and `de_test.h5ad` (`62/76` compounds vs `Timaeus` core only, `60/76` compounds vs `Timaeus+` flow only).
- **Complementary inference & multiplicity**: The row-weighted compound-cluster bootstrap (`boot_p = 0.0402` for 5-seed vs `Timaeus` core only; `boot_p = 0.0542` for 1-seed, computed as twice the smaller empirical percentile-bootstrap tail probability) evaluates the exact row-weighted mean `MRRMSE` difference and is heavily influenced by a handful of extreme-amplitude compounds, whereas the compound-level Wilcoxon signed-rank test (`p = 1.08e-5`) ranks compounds by absolute paired difference magnitude (one paired mean difference per compound) alongside the unweighted directional win count (`62/76` compounds). Thus these summaries capture distinct properties of the effect distribution. For the prespecified 6-MRRMSE ablation comparison family ($\alpha = 0.05 / 6 = 0.0083$), the compound signed-rank test (`p = 1.08e-5`, Bonferroni-adjusted `6.47e-5`) remains significant while the row-weighted percentile bootstrap (`boot_p = 0.0402`, Bonferroni-adjusted `0.2412`) is exploratory; all secondary p-values across the broader `6 comparisons x 5 metrics x 2 tests x {CV, test}` (`120` nominal tests in `results_perturbation_prediction.json`) are strictly descriptive.
- **Effective rank-4 SVD adapter projection**: Holding every other knob fixed, applying the zero-padded effective rank-4 SVD projection (`rank-16 -> rank-4`) slightly worsens standalone `Timaeus+` flow (`+0.0028` MRRMSE, `boot_p = 0.0326`) and shows no significant effect on the full ensemble (`rank-4 minus rank-16 = +0.0007`, 95% CI `[-0.0003, +0.0018]`, `boot_p = 0.1538`, marginally lower `MAE` `0.5536` vs `0.5540`). The shipped component remains frozen at effective rank-4 to avoid post-hoc tuning on `de_test.h5ad`.

---

## 5. Published OpenProblems `v1.0.0` Reference Table (Unmatched Hardware)

For context only, the table below lists the published aggregate scores and Seqera Cloud resource measurements from the [OpenProblems `v1.0.0` benchmark table](https://openproblems.bio/benchmarks/perturbation_prediction/?version=v1.0.0) alongside our local `timaeus_pp` runs. **Important methodological caveats**:

- **No official rank claim**: `timaeus_pp` has been evaluated locally against `de_test.h5ad`, not yet submitted to and executed on the upstream OpenProblems Seqera Cloud workflow.
- **No cross-hardware speedup ratio**: Upstream durations and peak memory were measured on Seqera Cloud containers and are **not hardware-matched** to local MacBook Pro (Apple M4 Max, 2 CPU threads) timings (`34.39s`, `1,587.6 MiB` / `1.55 GiB` peak RSS).
- **Point-estimate reference only vs `scape`**: The comparison between `timaeus_pp` (`0.7669`, Overall `0.4549`) and published `scape` (`0.7748`, Overall `0.4456`) is strictly a point-estimate reference without paired predictions; a paired compound-cluster significance test requires `scape`'s `151 x 5,317` per-row prediction matrix, which is not distributed in the upstream aggregate leaderboard table.

| Method | Source & Evaluation Regime | `Overall` ($\uparrow$) | `MRRMSE` ($\downarrow$) | `MAE` ($\downarrow$) | `Pearson` ($\uparrow$) | `Spearman` ($\uparrow$) | `Cosine` ($\uparrow$) | Reported Wall Time & Peak RAM (Note Hardware) |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `nn_retraining_with_pseudolabels` | Upstream `v1.0.0` (transductive test pseudolabels) | `0.4652` | `0.7562` | `0.5464` | `0.4909` | `0.4627` | `0.4941` | `2,546s`, `52.7 GB` *(Seqera Cloud, unmatched)* |
| **`timaeus_pp` (`--n_seeds 5`, default)** | **Local CLI (`script.py`, MacBook Pro M4 Max)** | **`0.4549`** | **`0.7669`** | **`0.5536`** | **`0.4790`** | **`0.4508`** | **`0.4816`** | **`34.39s`, `1,587.6 MiB` (`1.55 GiB`) RSS *(2-thread CPU)*** |
| **`timaeus_pp` (`--n_seeds 5`, Viash Docker)** | **Official Viash container (`linux/amd64`, `openproblems/base_python:1`)** | **`0.4543`** | **`0.7674`** | **`0.5542`** | **`0.4784`** | **`0.4503`** | **`0.4810`** | **`138.1s` *(x86_64 Docker emulation, 2 threads)*** |
| `timaeus_pp` (`--n_seeds 1`, CI fast) | Local CLI (`script.py`, MacBook Pro M4 Max) | `0.4536` | `0.7673` | `0.5537` | `0.4769` | `0.4490` | `0.4795` | `9.94s`, `1,565.1 MiB` (`1.53 GiB`) RSS *(2-thread CPU)* |
| `scape` | Upstream `v1.0.0` (inductive) | `0.4456` | `0.7748` | `0.5722` | `0.4728` | `0.4417` | `0.4758` | `8,392s`, `44.2 GB` *(Seqera Cloud, unmatched)* |
| `Timaeus` core only (`--flow_weight 0.0`, Local / Docker) | Local CLI & Viash Docker (`linux/amd64`) | `0.4419` | `0.7741` | `0.5675` | `0.4644` | `0.4353` | `0.4668` | `3.48s` native / `6.1s` Docker, `1,291.5 MiB` RSS |
| `py_boost` | Upstream `v1.0.0` (inductive) | `0.4395` | `0.7957` | `0.5609` | `0.4607` | `0.4390` | `0.4638` | `151s`, `22.2 GB` *(Seqera Cloud, unmatched)* |
| `lstm_gru_cnn_ensemble` | Upstream `v1.0.0` (inductive) | `0.4306` | `0.7921` | `0.5756` | `0.4514` | `0.4247` | `0.4552` | `6,026s`, `50.3 GB` *(Seqera Cloud, unmatched)* |
| `mean_per_cell_type_and_gene` | Upstream `v1.0.0` (control; local parity verified) | `0.3113` | `0.8925` | `0.6437` | `0.2972` | `0.2806` | `0.3017` | `3.0s`, `5.7 GB` *(Seqera Cloud, unmatched)* |
| `zeros` | Upstream `v1.0.0` (control; local parity verified) | `0.0000` | `0.9179` | `0.6351` | `0.0000` | `0.0000` | `0.0000` | `5.8s`, `5.8 GB` *(Seqera Cloud, unmatched)* |

---

## 6. Provenance & SHA-256 Digests

- **Shipped component SHA-256**: `viash_component/timaeus_pp/script.py` = `da3b9d77062fed8a959781605396139fec38e2dac13f82a9b7f90bc86732368b`
- **Input dataset SHA-256**:
  - `de_train.h5ad`: `532d0ffa616233ba571d2300813cffc8bcdd0f83a78de7119cb229df8334e375` (`402 x 5,317`)
  - `id_map.csv`: `e19b02ecb3f9a69c235798ffb5ab1f50d6d1961b4f296580652b36a622669025` (`151` rows, `76` unique compounds)
  - `de_test.h5ad`: `5746d870d61e453b8b404b512dbe310b961f38f1a5b5ca1c67ca243d673e868d` (`151 x 5,317`)
- **Seed derivation**: `MASTER_SEED = 20261223`, HMAC-SHA256 namespace `"viash_timaeus"` (`codec`, `base`, `wm_d`, `snap` for `seed_idx = 0..4`; full integer schedule recorded in [results_perturbation_prediction.json](runs/results_perturbation_prediction.json)).

---

## 7. Standalone Viash Component

Copy `viash_component/timaeus_pp/` (`config.vsh.yaml` + `script.py`) into `openproblems-bio/task_perturbation_prediction/src/methods/timaeus_pp/` and register `timaeus_pp` in `src/workflows/run_benchmark/main.nf` before running upstream Viash component tests.

---

## 8. Authors & Contact

- **Merkle, B.** — Independent researcher, Here.build; [x.com/merkle_bonsai](https://x.com/merkle_bonsai); Immunefi top-50 whitehat (ethical hacker); email: `merklebonsai@pm.me`
- **Vsevolod Rodionov** — Independent researcher, Here.build; email: `v@here.build`
