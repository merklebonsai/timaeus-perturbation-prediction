"""Generate publication-grade vector PDF figures for the Timaeus-PP technical report (v0.1.1)."""
from __future__ import annotations

import json
from pathlib import Path

import anndata as ad
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

# Palette matching Montessori / design-science
PRIMARY = "#1D4ED8"
PRIMARY_LIGHT = "#93C5FD"
TEAL = "#0F766E"
SLATE = "#475569"
SLATE_LIGHT = "#94A3B8"
AMBER = "#B45309"
BOX_BG = "#F8FAFC"
RULE = "#CBD5E1"
TINT = "#EFF6FF"

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Palatino", "DejaVu Serif"],
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "axes.edgecolor": RULE,
    "axes.linewidth": 0.8,
    "xtick.color": "#1E293B",
    "ytick.color": "#1E293B",
    "text.color": "#0F172A",
    "legend.frameon": True,
    "legend.facecolor": "white",
    "legend.edgecolor": RULE,
    "legend.fontsize": 8.2,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

REPO = Path("/Users/jabher/.gemini/antigravity/brain/d5abed00-440d-4fe3-a5ae-1d223cb4e294/scratch/timaeus_pp_repo")
FIG_DIR = REPO / "paper" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

res = json.load(open(REPO / "runs" / "results_perturbation_prediction.json"))
tb_arms = res["de_test_benchmark"]["single_variable_ablation_arms"]
tb_cis = res["de_test_benchmark"]["compound_cluster_bootstrap_95ci"]["arms"]
cv_arms = res["five_fold_cv_inside_de_train"]["single_variable_ablation_arms"]

core_te = tb_arms["operator_b_only"]["overall"]["mean_rowwise_rmse"]
core_ci = tuple(tb_cis["operator_b_only"]["mean_rowwise_rmse"]["ci95"])
plus_te = tb_arms["timaeus_pp_5seed"]["overall"]["mean_rowwise_rmse"]
plus_ci = tuple(tb_cis["timaeus_pp_5seed"]["mean_rowwise_rmse"]["ci95"])

# ---------------------------------------------------------------------------
# Figure 1: Benchmark Overview (Panel A) & CV vs Held-out Ablation (Panel B)
# ---------------------------------------------------------------------------
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.3), gridspec_kw={"width_ratios": [1.28, 1.0]})

methods = [
    ("zeros (control)", 0.9179, None, SLATE_LIGHT, "control"),
    ("mean_per_cell_type (control)", 0.8925, None, SLATE_LIGHT, "control"),
    ("py_boost (v1.0.0 inductive)", 0.7957, None, SLATE, "upstream"),
    ("lstm_gru_cnn (v1.0.0 inductive)", 0.7921, None, SLATE, "upstream"),
    ("scape (v1.0.0 best inductive)", 0.7748, None, "#334155", "upstream"),
    ("Timaeus core (w=0.0, 3.5s CPU)", core_te, core_ci, TEAL, "ours_core"),
    ("Timaeus+ (v0.1.0 Viash Docker)", 0.7674, None, PRIMARY_LIGHT, "ours_docker"),
    ("Timaeus+ (v0.1.1 CPU, 5-seed)", plus_te, plus_ci, PRIMARY, "ours"),
    ("nn_retraining* (transductive)", 0.7562, None, AMBER, "transductive"),
]

y_pos = np.arange(len(methods))
for i, (label, val, ci, col, kind) in enumerate(methods):
    alpha = 0.95 if kind.startswith("ours") else 0.82
    hatch = "///" if kind == "transductive" else None
    ax1.barh(i, val, height=0.62, color=col, alpha=alpha, edgecolor="white", linewidth=0.6, hatch=hatch)
    if ci is not None:
        ax1.errorbar(
            val, i,
            xerr=[[val - ci[0]], [ci[1] - val]],
            fmt="none", ecolor="#0F172A", elinewidth=1.0, capsize=2.5, zorder=5,
        )
    text_x = (ci[1] + 0.004) if ci is not None else (val + 0.005)
    weight = "bold" if kind.startswith("ours") else "normal"
    ax1.text(
        text_x, i, f"{val:.4f}", va="center", ha="left", fontsize=8.2, fontweight=weight,
        bbox=dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor="none", alpha=0.88),
        zorder=6,
    )

ax1.axvline(0.7748, color="#334155", linestyle="--", linewidth=0.9, alpha=0.65)
ax1.set_yticks(y_pos)
ax1.set_yticklabels([m[0] for m in methods], fontsize=8.4)
ax1.invert_yaxis()
ax1.set_xlim(0.70, 0.965)
ax1.set_xlabel("Mean Rowwise RMSE (MRRMSE, lower is better)")
ax1.set_title("A. Official neurips-2023-data (de_test, n = 151 rows)")
ax1.grid(axis="x", linestyle=":", alpha=0.45, color=RULE)
ax1.spines["top"].set_visible(False)
ax1.spines["right"].set_visible(False)
ax1.text(
    0.0, -0.22,
    "*nn_retraining uses transductive test pseudolabels; error bars = 76-compound 95% bootstrap CI.",
    transform=ax1.transAxes, fontsize=7.2, color=SLATE, style="italic",
)

# Panel B: 5-Fold CV vs Held-out de_test Ablation (read directly from JSON)
arm_keys = [
    ("Flow only\n(rank-4)", "operator_a_r4_5seed"),
    ("Flow only\n(rank-16)", "operator_a_r16_untruncated_5seed"),
    ("Timaeus\ncore only", "operator_b_only"),
    ("Timaeus+\n(rank-4)", "timaeus_pp_5seed"),
    ("Timaeus+\n(rank-16)", "op_b_plus_op_a_r16_untruncated_5seed"),
]
arms = [a[0] for a in arm_keys]
cv_vals = [cv_arms[k]["overall"]["mean_rowwise_rmse"] for _, k in arm_keys]
test_vals = [tb_arms[k]["overall"]["mean_rowwise_rmse"] for _, k in arm_keys]

x = np.arange(len(arms))
w = 0.34
b1 = ax2.bar(x - w / 2, cv_vals, width=w, color=SLATE_LIGHT, label="5-Fold CV (de_train, 61 cmpds)", edgecolor="white")
b2 = ax2.bar(x + w / 2, test_vals, width=w, color=PRIMARY, label="Held-out de_test (76 cmpds)", edgecolor="white")

for rect in b1:
    h = rect.get_height()
    ax2.text(rect.get_x() + rect.get_width() / 2, h + 0.002, f"{h:.4f}", ha="center", va="bottom", fontsize=7.4, color=SLATE)
for rect in b2:
    h = rect.get_height()
    ax2.text(rect.get_x() + rect.get_width() / 2, h + 0.002, f"{h:.4f}", ha="center", va="bottom", fontsize=7.4, color=PRIMARY, fontweight="bold")

ax2.set_xticks(x)
ax2.set_xticklabels(arms, fontsize=8.0)
ax2.set_ylim(0.735, 0.885)
ax2.set_ylabel("MRRMSE (lower is better)")
ax2.set_title("B. Single-Variable Ablation (5-Seed Ensemble)")
ax2.legend(loc="upper right", fontsize=7.8)
ax2.grid(axis="y", linestyle=":", alpha=0.45, color=RULE)
ax2.spines["top"].set_visible(False)
ax2.spines["right"].set_visible(False)

plt.tight_layout(w_pad=2.0)
fig.savefig(FIG_DIR / "fig1_benchmark_overview.pdf", bbox_inches="tight")
plt.close(fig)

# ---------------------------------------------------------------------------
# Figure 2: Paired Per-Compound Analysis & Cell-Type Breakdown (v0.1.1 CLI)
# ---------------------------------------------------------------------------
de_test = ad.read_h5ad("/Users/jabher/WebstormProjects/montessori/experiments/openproblems_bio/data/neurips-2023-data/de_test.h5ad")
pred_core = ad.read_h5ad(REPO / "work" / "pred_op_b_only.h5ad")
pred_plus = ad.read_h5ad(REPO / "work" / "pred_5seed.h5ad")

Y_true = np.asarray(de_test.layers["clipped_sign_log10_pval"], dtype=np.float64)
Y_core = np.asarray(pred_core.layers["prediction"], dtype=np.float64)
Y_plus = np.asarray(pred_plus.layers["prediction"], dtype=np.float64)

rr_core = np.sqrt(np.mean((Y_core - Y_true) ** 2, axis=1))
rr_plus = np.sqrt(np.mean((Y_plus - Y_true) ** 2, axis=1))
cts = de_test.obs["cell_type"].astype(str).to_numpy()
sms = de_test.obs["sm_name"].astype(str).to_numpy()

uniq_sm = np.unique(sms)
c_core = np.array([rr_core[sms == s].mean() for s in uniq_sm])
c_plus = np.array([rr_plus[sms == s].mean() for s in uniq_sm])
n_wins = int(np.sum(c_plus < c_core))

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 4.1), gridspec_kw={"width_ratios": [1.15, 1.0]})

lim_lo, lim_hi = 0.25, 2.05
ax1.plot([lim_lo, lim_hi], [lim_lo, lim_hi], linestyle="--", color=SLATE_LIGHT, linewidth=1.0, label="Equal error (y = x)")
better = c_plus < c_core
ax1.scatter(c_core[better], c_plus[better], s=26, color=PRIMARY, alpha=0.82, edgecolor="white", linewidth=0.4, label=f"Timaeus+ wins ({n_wins}/{len(uniq_sm)})")
ax1.scatter(c_core[~better], c_plus[~better], s=26, color=AMBER, alpha=0.82, edgecolor="white", linewidth=0.4, label=f"Timaeus core wins ({len(uniq_sm) - n_wins}/{len(uniq_sm)})")
ax1.set_xlim(lim_lo, lim_hi)
ax1.set_ylim(lim_lo, lim_hi)
ax1.set_xlabel("Timaeus Core Only — Compound Mean MRRMSE")
ax1.set_ylabel("Timaeus+ (5-Seed) — Compound Mean MRRMSE")
ax1.set_title("A. Paired Per-Compound Error (n = 76 Compounds, v0.1.1)")
ax1.legend(loc="upper left", fontsize=8.0)
ax1.grid(linestyle=":", alpha=0.45, color=RULE)
ax1.spines["top"].set_visible(False)
ax1.spines["right"].set_visible(False)

b_mask = cts == "B cells"
m_mask = cts == "Myeloid cells"
groups = [rr_core[b_mask], rr_plus[b_mask], rr_core[m_mask], rr_plus[m_mask]]
positions = [1.0, 1.55, 2.65, 3.20]
colors = [TEAL, PRIMARY, TEAL, PRIMARY]

bp = ax2.boxplot(
    groups, positions=positions, widths=0.38, patch_artist=True,
    showfliers=False, medianprops={"color": "#0F172A", "linewidth": 1.3},
    whiskerprops={"color": SLATE, "linewidth": 0.9}, capprops={"color": SLATE, "linewidth": 0.9},
)
for patch, col in zip(bp["boxes"], colors):
    patch.set_facecolor(col)
    patch.set_alpha(0.32)
    patch.set_edgecolor(col)
    patch.set_linewidth(1.1)

rng = np.random.default_rng(0)
for pos, vals, col in zip(positions, groups, colors):
    jitter = rng.uniform(-0.10, 0.10, size=len(vals))
    ax2.scatter(pos + jitter, vals, s=11, color=col, alpha=0.55, edgecolor="none")
    ax2.scatter([pos], [vals.mean()], s=38, color=col, marker="D", edgecolor="white", linewidth=0.6, zorder=6)
    ax2.text(
        pos, vals.mean() + 0.075, f"{vals.mean():.3f}", ha="center", va="bottom",
        fontsize=7.6, fontweight="bold", color="#0F172A",
        bbox=dict(boxstyle="round,pad=0.16", facecolor="white", edgecolor=RULE, linewidth=0.5, alpha=0.92),
        zorder=7,
    )

ax2.set_xticks([1.275, 2.925])
ax2.set_xticklabels([f"B cells (n = {int(b_mask.sum())})", f"Myeloid cells (n = {int(m_mask.sum())})"], fontsize=8.8)
ax2.set_ylim(0.18, 2.20)
ax2.set_ylabel("Rowwise RMSE (lower is better)")
ax2.set_title("B. Error Distribution by Target Lineage (v0.1.1)")
legend_handles = [
    mpatches.Patch(facecolor=TEAL, alpha=0.45, edgecolor=TEAL, label="Timaeus core (w=0.0)"),
    mpatches.Patch(facecolor=PRIMARY, alpha=0.45, edgecolor=PRIMARY, label="Timaeus+ (5-seed, w=0.45)"),
]
ax2.legend(handles=legend_handles, loc="upper left", fontsize=7.8)
ax2.grid(axis="y", linestyle=":", alpha=0.45, color=RULE)
ax2.spines["top"].set_visible(False)
ax2.spines["right"].set_visible(False)

plt.tight_layout(w_pad=2.0)
fig.savefig(FIG_DIR / "fig2_paired_compounds.pdf", bbox_inches="tight")
plt.close(fig)

# ---------------------------------------------------------------------------
# Figure 3: Architecture Schematic (v0.1.1 clean spec)
# ---------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(10.5, 3.6))
ax.set_xlim(0, 10.5)
ax.set_ylim(0, 3.6)
ax.axis("off")

def draw_box(x, y, w, h, title, body, fc=BOX_BG, ec=RULE, title_col="#0F172A"):
    rect = mpatches.FancyBboxPatch(
        (x, y), w, h, boxstyle="round,pad=0.06,rounding_size=0.10",
        facecolor=fc, edgecolor=ec, linewidth=1.1,
    )
    ax.add_patch(rect)
    ax.text(x + w / 2, y + h - 0.24, title, ha="center", va="top", fontsize=8.8, fontweight="bold", color=title_col)
    ax.text(x + w / 2, y + h - 0.50, body, ha="center", va="top", fontsize=7.6, color="#334155", linespacing=1.28)

def arrow(x1, y1, x2, y2, col=SLATE):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="-|>,head_length=0.5,head_width=0.28", color=col, lw=1.2))

draw_box(0.15, 1.05, 1.85, 1.55, "Observed Inputs", "de_train.h5ad\n(T / NK source DE,\nLimma t, logFC,\ncell counts)\n+ id_map.csv", fc="#F1F5F9", ec=SLATE_LIGHT)

draw_box(2.55, 2.00, 4.75, 1.38, "Timaeus Statistical Core (w = 0.55; standalone 3.5s CPU)",
         "1. Unweighted shared-anchor mean background offset\n"
         "2. Multi-view Wiener-shrunk SVD (K = 48): soft_t + DE + logFC\n"
         "3. Ridge spectral residual map + exp. cosine kernel + LOO amplitude calibration",
         fc="#F0FDFA", ec=TEAL, title_col=TEAL)

draw_box(2.55, 0.20, 4.75, 1.52, "Conditional Flow Residual Branch (w = 0.45; 5-seed CPU ensemble)",
         "1. Gaussian probit transform $\\rightarrow$ frozen zero-pinned spectral codec (K = 64)\n"
         "2. Source-lineage straight conditional flow $z_t = (1-t)z_0 + t z_1$ (700 steps)\n"
         "3. Target-lineage rank-16 LoRA (eval-mode velocity anchor) $\\rightarrow$ rank-4 SVD\n"
         "4. 10%-budget (60-step) rowwise-RMSE readout interface calibration",
         fc=TINT, ec=PRIMARY, title_col=PRIMARY)

draw_box(7.85, 0.90, 2.50, 1.85, "Convex Fusion & Output",
         "clip(0.55 Timaeus\n   + 0.45 Flow,\n   [$-4$, $4$])\n\n$\\rightarrow$ 151 $\\times$ 5,317 DE\n(B & Myeloid cells)",
         fc="#EFF6FF", ec=PRIMARY, title_col=PRIMARY)

arrow(2.05, 2.15, 2.50, 2.60, TEAL)
arrow(2.05, 1.50, 2.50, 0.96, PRIMARY)
arrow(7.35, 2.60, 7.80, 2.10, TEAL)
arrow(7.35, 0.96, 7.80, 1.55, PRIMARY)

fig.savefig(FIG_DIR / "fig3_architecture.pdf", bbox_inches="tight")
plt.close(fig)
print("ALL_3_FIGURES_GENERATED")
