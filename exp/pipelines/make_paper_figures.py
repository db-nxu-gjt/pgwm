# -*- coding: utf-8 -*-
"""绘制论文级图表：paper/figures/*.pdf + *.png（300 dpi）。

风格：单栏 3.5in / 双栏 7.2in，serif 字体，色盲友好配色，矢量 PDF。
全部数据取自 results/*.csv（与 experiments.xlsx 同源），不改写数值。
"""
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
R = REPO_ROOT / "results"
F = REPO_ROOT / "figures"
F.mkdir(parents=True, exist_ok=True)

mpl.rcParams.update({
    "font.family": "serif", "font.serif": ["STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix", "font.size": 8, "axes.labelsize": 8,
    "axes.titlesize": 8.5, "legend.fontsize": 6.8, "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5, "axes.linewidth": 0.7, "lines.linewidth": 1.2,
    "errorbar.capsize": 2, "figure.dpi": 150, "savefig.dpi": 300,
    "savefig.bbox": "tight", "axes.spines.top": False, "axes.spines.right": False,
})
C = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9"]


def save(fig, name):
    fig.savefig(F / f"{name}.pdf")
    fig.savefig(F / f"{name}.png")
    plt.close(fig)
    print("saved", name)


def load(name):
    return pd.read_csv(R / name)


# ============ Fig 1: A3 双骨干残差增益（P0-2） ============
a3 = load("A3_backbone_multiseed.csv")
fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.6))
for j, h in enumerate(["h1", "h6"]):
    ax = axes[j]
    for i, row in a3.iterrows():
        ax.bar(i - 0.17, row[f"bb_nmae_{h}"], 0.32, color=C[5], label="Backbone only" if i == 0 else None)
        ax.bar(i + 0.17, row[f"gnn_nmae_{h}_mean"], 0.32, yerr=row[f"gnn_nmae_{h}_std"],
               color=C[0], label="+ GNN residual" if i == 0 else None)
        g = row[f"gain_{h}_mean"] * 100
        s = row[f"gain_{h}_std"] * 100
        top = row[f"gnn_nmae_{h}_mean"] + row[f"gnn_nmae_{h}_std"]
        ax.annotate(f"{g:+.1f}%±{s:.1f}", (i + 0.17, top), textcoords="offset points",
                    xytext=(0, 4), ha="center", fontsize=7,
                    color=C[2] if g > 0 else C[1], fontweight="bold")
    ax.set_xticks(range(len(a3)), a3["backbone"])
    ax.set_ylabel(f"NMAE (h={h})")
    ax.set_ylim(0, a3[f"bb_nmae_{h}"].max() * 1.18)
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncols=2)
save(fig, "fig1_a3_backbone_gain")

# ============ Fig 2: A5 基线多 seed（双场站） ============
a5 = load("A5_multiseed.csv")
a5 = a5[a5["model"] != "anomaly_transformer"].reset_index(drop=True)  # 探针模型无 h6，不进主表
a5p = pd.concat([pd.read_csv(R / f"A5_baseline_comparison_penmanshiel_seed{s}.csv").assign(seed=s)
                 for s in (2026, 2027, 2028)])
fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.6))
for j, h in enumerate(["h1", "h6"]):
    ax = axes[j]
    models = a5["model"]
    ax.bar(range(len(models)), a5[f"nmae_{h}_mean"], 0.6, yerr=a5[f"nmae_{h}_std"],
           color=[C[5], C[2], C[2], C[1], C[0]], label="Kelmarsh (3 seeds)")
    pen = [a5p.loc[a5p["model"] == m, f"nmae_{h}"].mean() for m in models]
    pen_s = [a5p.loc[a5p["model"] == m, f"nmae_{h}"].std() for m in models]
    ax.errorbar([i + 0.0 for i in range(len(models))], pen, yerr=pen_s, fmt="_",
                color="k", markersize=14, markeredgewidth=1.6, label="Penmanshiel (3 seeds, mean)")
    ax.set_xticks(range(len(models)), [m.replace("_", "\n") for m in models])
    ax.set_ylabel(f"NMAE (h={h})")
    ax.set_ylim(0, a5[[f"nmae_{h}_mean", f"nmae_{h}_std"]].max().max() * 1.5)
axes[0].legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncols=2)
save(fig, "fig2_a5_baselines_multiseed")

# ============ Fig 3: A4 机制消融 ============
a4 = load("A4_ablation_multiseed.csv")
fig, ax = plt.subplots(figsize=(3.5, 2.7))
ax2 = ax.twinx()
ax2.spines["right"].set_visible(True)
x = np.arange(len(a4))
ax.bar(x, a4["nmae_farm_mean"], 0.58, yerr=a4["nmae_farm_std"], color=C[5], label="NMAE (farm)")
ax2.plot(x, np.maximum(a4["thermal_viol_rate_mean"], 1e-5), "o-", color=C[1],
         label="Thermal violation rate")
for i, r in a4.iterrows():
    ax.annotate(f"{r['kcl_log10_mean']:.1f}", (i, r["nmae_farm_mean"] - r["nmae_farm_std"]),
                textcoords="offset points", xytext=(0, -9), ha="center",
                fontsize=6, color=C[0])
ax.set_xticks(x, a4["config"], rotation=20, ha="right")
ax.set_ylabel("NMAE (farm)")
ax2.set_ylabel("Thermal violation rate")
ax2.set_yscale("log")
ax.set_ylim(0, a4["nmae_farm_mean"].max() * 1.3)
h1, l1 = ax.get_legend_handles_labels()
h2, l2 = ax2.get_legend_handles_labels()
ax.legend(h1 + h2, l1 + l2, frameon=False, loc="lower center",
          bbox_to_anchor=(0.5, 1.0), ncols=2)
ax.annotate("log$_{10}$ KCL residual", (0.99, 0.97), xycoords="axes fraction",
            fontsize=6, color=C[0], va="top", ha="right")
save(fig, "fig3_a4_mechanism_ablation")

# ============ Fig 4: B1 数据量消融（12ep vs 24ep） ============
b1 = load("B1_multiseed.csv")
b1p = pd.concat([pd.read_csv(R / f"B1_grid2op_topology_cond_ep24seed{s}.csv") for s in (2026, 2027, 2028)])
fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.6))
for j, env in enumerate(["case14_sandbox", "ieee39_g2o"]):
    ax = axes[j]
    sub = b1[b1["env"] == env]["improvement_pct"]
    imp12m, imp12s = sub.mean(), np.std(sub)
    ax.bar(-0.18, imp12m, 0.32, yerr=imp12s, color=C[5], label="12 episodes")
    ax.annotate(f"{imp12m:+.1f}%±{imp12s:.1f}", (-0.18, imp12m + np.std(sub)),
                textcoords="offset points", xytext=(0, 6), ha="center", fontsize=7, color="#333")
    if env == "ieee39_g2o":
        sub24 = b1p[b1p["env"] == env]["improvement_pct"]
        ax.bar(0.18, sub24.mean(), 0.32, yerr=np.std(sub24), color=C[0], label="24 episodes")
        ax.plot([0.18] * len(sub24), sub24, "_", color=C[1], markersize=12, markeredgewidth=1.6)
        ax.annotate(f"{sub24.mean():+.1f}%±{np.std(sub24):.1f}", (0.18, sub24.mean() + np.std(sub24)),
                    textcoords="offset points", xytext=(0, 6), ha="center", fontsize=7, color=C[1])
        ax.legend(frameon=False, loc="upper left")
    else:
        ax.annotate("24 ep not run\n(already stable)", (0.18, 0), ha="center", va="bottom",
                    fontsize=6.5, color="gray")
    ax.axhline(0, color="k", lw=0.6)
    ax.set_xticks([-0.18, 0.18], ["12 episodes", "24 episodes"])
    ax.set_title(env)
    ax.set_ylabel("Improvement over persistence (%)")
    ax.set_ylim(0, max(imp12m + imp12s, ax.get_ylim()[1]) * 1.25)
save(fig, "fig4_b1_scaling")

# ============ Fig 5: B4 ieee118 扩样 + robustness ============
b4ms = load("B4_tsa_multiseed.csv")
b4rob = load("B4_ieee118_robustness.csv")
b4ext = pd.concat([pd.read_csv(R / f"B4_ieee118ext_seed{s}.csv") for s in (2026, 2027, 2028)])
fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.7))
ax = axes[0]
labels = ["logreg_summary", "tsa4_cwce", "tsa4_focal"]
sub = b4ms[b4ms["dataset"] == "ieee118"]
m12 = dict(zip(sub["model"], sub["macro_f1_mean"]))
e12 = dict(zip(sub["model"], sub["macro_f1_std"]))
ext = b4ext.groupby("model")["macro_f1"].agg(["mean", "std"])
x = np.arange(len(labels))
ax.bar(x - 0.18, [m12.get(l, np.nan) for l in labels], 0.32,
       yerr=[e12.get(l, np.nan) for l in labels], color=C[5], label="1.2k scenarios")
ax.bar(x + 0.18, [ext.loc[l, "mean"] if l in ext.index else np.nan for l in labels], 0.32,
       yerr=[ext.loc[l, "std"] if l in ext.index else np.nan for l in labels],
       color=C[0], label="6.5k scenarios (ext)")
ax.axhline(0.612, color=C[3], ls="--", lw=0.9)
ax.annotate("logreg @1.2k = 0.612", (0.05, 0.617), fontsize=6.5, color=C[3], va="bottom")
ax.set_xticks(x, [l.replace("_", "\n") for l in labels])
ax.set_ylabel("Macro-F1 (ieee118)")
ax.set_ylim(0.30, 0.75)
ax.legend(frameon=False, loc="lower left", fontsize=6.2)
ax = axes[1]
rob = b4rob.groupby("model")["macro_f1"].agg(["mean", "std"]).reindex(
    ["focal", "focal_summary", "focal_noweight", "focal_ens3", "focal_summary_ens3"])
x = np.arange(len(rob))
ax.bar(x, rob["mean"], 0.58, yerr=rob["std"], color=[C[5], C[0], C[1], C[4], C[2]])
ax.axhline(0.612, color=C[3], ls="--", lw=0.9)
ax.annotate("logreg baseline 0.612", (0.02, 0.618), fontsize=6.5, color=C[3], va="bottom")
ax.set_xticks(x, [i.replace("_", "\n") for i in rob.index])
ax.set_ylabel("Macro-F1 (ieee118)")
ax.set_ylim(0.45, 0.78)
save(fig, "fig5_b4_ieee118_scaling_robustness")

# ============ Fig 6: B5 CARE 预警主表 ============
b5 = load("B5_care_warning.csv")
fig, ax = plt.subplots(figsize=(3.5, 2.7))
metrics = ["F_beta_bar", "Acc_bar", "EF_beta", "WS_bar"]
labels = ["$F_{0.5}$", "Acc", "EF$_{0.5}$", "WS (h)"]
x = np.arange(len(metrics))
for i, m in enumerate(b5["model"]):
    ax.bar(x + (i - 1) * 0.26, b5.loc[b5["model"] == m, metrics].iloc[0], 0.24, color=C[i], label=m)
ax.set_xticks(x, labels)
ax.set_ylabel("Score (CARE protocol)")
ax.set_ylim(0, 1.12)
ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncols=1, fontsize=6.2)
save(fig, "fig6_b5_care_warning")

# ============ Fig 7: B3 PDMP 校准 ============
b3 = load("B3_pdmp_calibration.csv")
fig, ax = plt.subplots(figsize=(3.5, 2.9))
ax.plot([0, b3["down_frac_real"].max() * 1.15], [0, b3["down_frac_real"].max() * 1.15],
        "--", color="gray", lw=0.8, label="y = x")
ax.errorbar(b3["down_frac_real"], b3["down_frac_sim"], fmt="o", color=C[0],
            label="PDMP simulated")
for _, r in b3.iterrows():
    ax.annotate(f"WT{int(r['turbine']):02d}", (r["down_frac_real"], r["down_frac_sim"]),
                textcoords="offset points", xytext=(5, 2), fontsize=6)
ax.set_xlabel("Real downtime fraction")
ax.set_ylabel("Simulated downtime fraction")
ax.legend(frameon=False, loc="lower right", fontsize=6.5)
save(fig, "fig7_b3_pdmp_calibration")

# ============ Fig 8: 跨场站增益总览（P0-3） ============
# 数据源：results/P0_crosssite.csv 汇总（与 views.md P0-3 节一致）
gain = pd.DataFrame({
    "task": ["A5 station gain\n(NMAE h6)", "A3 residual\n(NMAE h6)", "A3 residual\n(RMSE h6)"],
    "Kelmarsh": [5.8, 6.1, 7.7], "Penmanshiel": [3.7, 0.3, 5.5],
})
fig, ax = plt.subplots(figsize=(4.2, 2.6))
x = np.arange(len(gain))
ax.bar(x - 0.19, gain["Kelmarsh"], 0.36, color=C[0], label="Kelmarsh (6 turbines)")
ax.bar(x + 0.19, gain["Penmanshiel"], 0.36, color=C[1], label="Penmanshiel (7 turbines)")
for xi, (a, b) in enumerate(zip(gain["Kelmarsh"], gain["Penmanshiel"])):
    ax.annotate(f"{a:.1f}", (xi - 0.19, a), textcoords="offset points", xytext=(0, 3),
                ha="center", fontsize=7)
    ax.annotate(f"{b:.1f}", (xi + 0.19, b), textcoords="offset points", xytext=(0, 3),
                ha="center", fontsize=7)
ax.axhline(5, color=C[3], ls="--", lw=0.9)
ax.annotate("A6 decision line 5%", (2.45, 5.2), fontsize=6.5, color=C[3], ha="center")
ax.set_xticks(x, gain["task"])
ax.set_ylabel("Improvement (%)")
ax.legend(frameon=False, loc="upper left", fontsize=6.5)
save(fig, "fig8_p0_crosssite_overview")

print("ALL FIGURES DONE ->", F)
