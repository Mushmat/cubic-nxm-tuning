#!/usr/bin/env python3
import os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
"""(1) KPI correlation matrix (lower: across all runs, upper: within each network)
   (2) best beta and our delay reduction vs buffer-to-BDP ratio (two y-axes)."""
import glob, json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

for f in glob.glob("/usr/share/texmf/fonts/opentype/public/tex-gyre/texgyretermes-*.otf"):
    font_manager.fontManager.addfont(f)
OURS, INK, MUTED, GRID = "#1f6fd1", "#1f2328", "#6b7280", "#e5e7eb"
plt.rcParams.update({"font.family": "Liberation Serif", "mathtext.fontset": "stix", "font.size": 9,
                     "axes.edgecolor": MUTED, "axes.linewidth": 0.6, "axes.labelcolor": INK, "xtick.color": INK,
                     "ytick.color": MUTED, "pdf.fonttype": 42, "ps.fonttype": 3, "legend.frameon": False})
D = ROOT
d = pd.read_csv(f"{D}/data/multi_user_multi_link_10x10_deep.csv")
d["beta"], d["cubic_c"] = d.beta.round(2), d.cubic_c.round(2)
caps = d[[f"cap{i}" for i in range(1, 11)]].replace(0, np.nan)
dels = d[[f"delay{i}" for i in range(1, 11)]]
bufs = d[[f"buffer{i}" for i in range(1, 11)]].replace(0, np.nan)
bi = np.nanargmin(caps.values, axis=1)
d["rtt_prop_ms"] = 2 * dels.sum(axis=1) + 0.4
d["bott_buffer"] = bufs.values[np.arange(len(d)), bi]
d["buffer_bdp"] = d.bott_buffer * 1500 * 8 / (d.bottleneck_capacity_mbps * 1e6 * d.rtt_prop_ms / 1000)
K6 = pd.DataFrame({"T_N": d.aggregate_throughput_mbps / d.bottleneck_capacity_mbps, "A_N": d.availability,
                   "D_N": (d.rtt_mean_ms - d.rtt_prop_ms) / d.rtt_prop_ms, "L_N": d.loss_packet_ratio,
                   "J_N": d.jitter_mean_ms / d.rtt_mean_ms, "E_N": d.retransmission_rate})

# ---------------- (1) correlation matrix ----------------
A = K6.corr().values
Wn = K6.groupby(d.scenario_id).transform(lambda s: s - s.mean()).corr().values
M = np.where(np.tril(np.ones((6, 6)), -1) == 1, A, np.where(np.triu(np.ones((6, 6)), 1) == 1, Wn, 1.0))
names = ["$T_N$", "$A_N$", "$D_N$", "$L_N$", "$J_N$", "$E_N$"]
fig, ax = plt.subplots(figsize=(3.45, 2.95))
im = ax.imshow(M, cmap="RdBu_r", vmin=-1, vmax=1, interpolation="nearest")
for i in range(6):
    for j in range(6):
        if i == j:
            ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, color="#f3f4f6"))
            continue
        v = M[i, j]
        ax.text(j, i, f"{v:.2f}".replace("-", "−"), ha="center", va="center", fontsize=7.6,
                color="white" if abs(v) > 0.6 else INK)
# highlight the redundant pair L_N - E_N in both triangles
for (i, j) in [(3, 5), (5, 3)]:
    ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, ec=INK, lw=1.4))
ax.set_xticks(range(6), names); ax.set_yticks(range(6), names)
ax.tick_params(length=0)
ax.text(5.45, -0.85, "Upper: within each network", ha="right", va="bottom", fontsize=7.4, color=INK)
ax.text(-0.45, 6.05, "Lower: across all runs", ha="left", va="top", fontsize=7.4, color=INK)
cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
cb.set_label("Pearson correlation", fontsize=8)
cb.ax.tick_params(labelsize=7.5)
fig.tight_layout(pad=0.3)
fig.savefig(f"{D}/figures/fig_kpi_corr.pdf"); fig.savefig(f"{D}/figures/fig_kpi_corr.png", dpi=600); fig.savefig(f"{D}/figures/fig_kpi_corr.eps")
plt.close(fig)

# ---------------- (2) best beta and delay reduction vs buffer/BDP ----------------
W = json.load(open(f"{D}/results/weights.json"))
K = K6.drop(columns="E_N")
d["U"] = sum((1 if c in ("T_N", "A_N") else -1) * W[c] * K[c] for c in K)
best = d.loc[d.groupby("scenario_id").U.idxmax(), ["scenario_id", "beta", "buffer_bdp"]].set_index("scenario_id")
k = pd.read_csv(f"{D}/results/per_network.csv").set_index("scenario_id")
best["red"] = (k.xgboost_rtt / k.default_rtt - 1) * 100          # per-network RTT change of ours
best["dflt_rtt"], best["ours_rtt"] = k.default_rtt, k.xgboost_rtt
edges = [0, 1, 2, 5, 10, 20, 50, np.inf]
labs = ["<1", "1–2", "2–5", "5–10", "10–20", "20–50", ">50"]
best["bin"] = pd.cut(best.buffer_bdp, edges, labels=labs, right=False)
g = best.groupby("bin", observed=True).agg(n=("beta", "size"), med=("beta", "median"),
                                           q1=("beta", lambda s: s.quantile(0.25)), q3=("beta", lambda s: s.quantile(0.75)),
                                           d=("dflt_rtt", "mean"), o=("ours_rtt", "mean")).reset_index()
g["rtt_red"] = (1 - g.o / g.d) * 100                                   # reduction of mean RTT in the bin
x = np.arange(len(g))
fig, ax = plt.subplots(figsize=(3.45, 2.75))
ax2 = ax.twinx()
# solid colours only (EPS has no transparency): IQR band drawn on the bar axis (ax2 = 37.5 x ax), behind the bars
ax2.fill_between(x, g.q1 * 37.5, g.q3 * 37.5, color="#e9e9ea", lw=0, zorder=0)
ax2.bar(x, g.rtt_red, width=0.62, color="#cedff5", lw=0, zorder=1)
for i, r in g.iterrows():
    ax2.text(i, r.rtt_red + 0.6, f"{r.rtt_red:.0f}%", ha="center", va="bottom", fontsize=7.2, color=OURS)
ax.set_zorder(ax2.get_zorder() + 1); ax.patch.set_visible(False)
for q in (g.q1, g.q3):
    ax.plot(x, q, color=MUTED, lw=0.5, ls=(0, (1, 1.5)))
ax.plot(x, g.med, color=INK, lw=1.7, marker="s", ms=3.6, label="Best $\\beta$ (median, band = middle 50%)")
ax.axhline(0.7, color=INK, lw=0.8, ls=(0, (4, 2)))
ax.text(len(g) - 0.6, 0.715, "default $\\beta = 0.7$", ha="right", va="bottom", fontsize=7.2, color=INK)
ax.set_ylim(0, 1.2)
ax.set_yticks([0.1, 0.3, 0.5, 0.7, 0.9])
ax2.set_ylim(0, 45)
ax2.set_yticks([0, 10, 20, 30])
ax2.set_yticklabels(["0%", "10%", "20%", "30%"])
ax.set_xticks(x, [f"{l}\n{n}" for l, n in zip(g.bin, g.n)], fontsize=7.4)
ax.set_xlabel("Bottleneck buffer / BDP  (number of networks below)", fontsize=8.5)
ax.set_ylabel("Best decrease factor $\\beta$")
ax2.set_ylabel("RTT reduction by our method", color=OURS)
ax2.tick_params(axis="y", colors=OURS)
ax2.spines["right"].set_color(OURS); ax2.spines["top"].set_visible(False); ax.spines["top"].set_visible(False)
ax.grid(axis="y", color=GRID, lw=0.6)
# short reading notes
ax.text(-0.3, 1.14, "Shallow buffer:\nkeep $\\beta$ high,\nlittle to gain", fontsize=7, color=INK, va="top")
ax.text(len(g) - 0.7, 1.14, "Deep buffer:\nlow $\\beta$ drains the\nqueue, large delay cut", fontsize=7, color=INK,
        va="top", ha="right")
ax.annotate("best $\\beta$ (median)", xy=(1, g.med[1]), xytext=(1.6, 0.86), fontsize=7.2, color=INK,
            arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.6))
ax.text(0.7, 0.31, "bars: RTT cut\nby our method", fontsize=7, color=OURS, ha="left", va="top")
fig.tight_layout(pad=0.3)
fig.savefig(f"{D}/figures/fig_beta_bdp.pdf"); fig.savefig(f"{D}/figures/fig_beta_bdp.png", dpi=600); fig.savefig(f"{D}/figures/fig_beta_bdp.eps")
plt.close(fig)
print(g.round(2).to_string(index=False))
