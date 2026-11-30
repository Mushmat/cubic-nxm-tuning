#!/usr/bin/env python3
import os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
"""Main-paper figures from the 500-network deep study: absolute throughput, absolute RTT,
utility as the scenario set grows."""
import glob
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

for f in glob.glob("/usr/share/texmf/fonts/opentype/public/tex-gyre/texgyretermes-*.otf"):
    font_manager.fontManager.addfont(f)
OUT = os.environ.get("OUTDIR", f"{ROOT}/results")
FIG = os.environ.get("FIGDIR", f"{ROOT}/figures")
OURS, INK, MUTED, GRID = "#1f6fd1", "#1f2328", "#6b7280", "#e5e7eb"
DEFC = "#4b5563"
plt.rcParams.update({
    "font.family": "Liberation Serif", "mathtext.fontset": "stix", "font.size": 9,
    "axes.edgecolor": MUTED, "axes.linewidth": 0.6, "axes.labelcolor": INK, "axes.labelsize": 9,
    "xtick.color": INK, "ytick.color": MUTED, "xtick.major.width": 0, "ytick.major.width": 0.6,
    "ytick.major.size": 2.5, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.axisbelow": True, "pdf.fonttype": 42, "ps.fonttype": 3, "legend.frameon": False})

k = pd.read_csv(f"{OUT}/per_network.csv")
S = len(k)
rng = np.random.default_rng(0)
boot = [rng.integers(0, S, S) for _ in range(2000)]
# (column prefix, label, colour, hatch)
BARS = [("default", "Default\nCUBIC", DEFC, None),
        ("static", "Static\ntuning", "#c3c8cf", None),
        ("qlearn5", "Q-\nlearning", "#b4bac3", None),
        ("cubiclearn5", "CUBIC-\nLearn", "#a3aab4", None),
        ("dqn5", "DQN", "#8e96a1", None),
        ("xgboost", "Ours", OURS, None),
        ("upper", "Upper\nbound", "white", "////")]


def bar_fig(kp, ylabel, name, fmt, better):
    fig, ax = plt.subplots(figsize=(3.45, 2.5))
    base = k[f"default_{kp}"].mean()
    vals = []
    for i, (m, lab, col, hatch) in enumerate(BARS):
        v = k[f"{m}_{kp}"].mean()
        lo, hi = np.percentile([k[f"{m}_{kp}"].values[b].mean() for b in boot], [2.5, 97.5])
        ax.bar(i, v, width=0.62, color=col, edgecolor=MUTED if hatch else col, hatch=hatch, linewidth=0.7)
        ax.errorbar(i, v, yerr=[[v - lo], [hi - v]], color=INK, lw=0.7, capsize=1.8, capthick=0.7)
        top = hi
        ax.text(i, top + ax.get_ylim()[1] * 0.0, fmt(v), ha="center", va="bottom", fontsize=7.6,
                color=OURS if m == "xgboost" else INK, fontweight="bold" if m == "xgboost" else "normal")
        vals.append((m, v, hi))
    ymax = max(h for _, _, h in vals) * 1.28
    ax.set_ylim(0, ymax)
    # re-place labels now that the scale is known: absolute value, then % vs default above it
    for t in list(ax.texts):
        t.remove()
    for i, (m, v, hi) in enumerate(vals):
        ax.text(i, hi + ymax * 0.015, fmt(v), ha="center", va="bottom", fontsize=7.4,
                color=OURS if m == "xgboost" else INK, fontweight="bold" if m == "xgboost" else "normal")
        if m != "default":
            pct = (v / base - 1) * 100
            ptxt = "0.0%" if abs(pct) < 0.05 else f"{pct:+.1f}%".replace("-", "−")
            ax.text(i, hi + ymax * 0.085, ptxt, ha="center", va="bottom",
                    fontsize=6.6, color=OURS if m == "xgboost" else MUTED,
                    fontweight="bold" if m == "xgboost" else "normal")
    ax.set_xticks(range(len(BARS)), [b[1] for b in BARS], fontsize=7.4)
    ax.set_xlim(-0.55, len(BARS) - 0.45)
    ax.set_ylabel(ylabel)
    fig.tight_layout(pad=0.3)
    fig.savefig(f"{FIG}/{name}.pdf"); fig.savefig(f"{FIG}/{name}.png", dpi=600); fig.savefig(f"{FIG}/{name}.eps")
    plt.close(fig)
    return vals


v1 = bar_fig("thr", "Mean aggregate throughput (Mb/s)", "fig_throughput", lambda v: f"{v:.1f}", "up")
v2 = bar_fig("rtt", "Mean RTT (ms)", "fig_delay", lambda v: f"{v:.0f}", "down")

# ---- utility as the scenario set grows (cumulative grids) ----
rows = []
for n in range(1, 11):
    s = k[(k.n_users <= n) & (k.n_links <= n)]
    rows.append(dict(grid=f"{n}×{n}", networks=len(s), default=s.default_U.mean(), ours=s.xgboost_U.mean(),
                     upper=s.upper_U.mean(),
                     gain=(s.xgboost_U.mean() - s.default_U.mean()) / abs(s.default_U.mean()) * 100))
g = pd.DataFrame(rows)
g.to_csv(f"{OUT}/utility_by_grid.csv", index=False)
fig, ax = plt.subplots(figsize=(3.45, 2.5))
xs = np.arange(len(g))
ax.fill_between(xs, g.default, g.ours, color="#e9f1fa", lw=0)
ax.plot(xs, g.upper, color=MUTED, ls=(0, (3, 2)), lw=1.0, label="Upper bound")
ax.plot(xs, g.ours, color=OURS, lw=1.8, marker="o", ms=3.6, mec="white", mew=0.6, label="Ours")
ax.plot(xs, g.default, color=INK, lw=1.3, marker="s", ms=3.2, mec="white", mew=0.6, label="Default CUBIC")
span = g[["default", "ours", "upper"]].values
lo, hi = span.min(), span.max()
pad = (hi - lo) * 0.18
for i, r in g.iterrows():
    ax.text(i, r.default - pad * 0.45, f"+{r.gain:.0f}%", ha="center", va="top", fontsize=6.6, color=OURS)
ax.set_xticks(xs, [f"{a}\n{b}" for a, b in zip(g.grid, g.networks)], fontsize=7)
ax.set_xlabel("Scenarios: up to n users × n links (number of networks)", labelpad=3)
ax.set_ylabel("Mean utility (higher is better)")
ax.set_ylim(lo - pad * 1.6, hi + pad * 0.6)
ax.set_xlim(-0.4, len(g) - 0.6)
ax.legend(fontsize=7.4, loc="best", handlelength=1.8)
fig.tight_layout(pad=0.3)
fig.savefig(f"{FIG}/fig_utility_scaling.pdf"); fig.savefig(f"{FIG}/fig_utility_scaling.png", dpi=600); fig.savefig(f"{FIG}/fig_utility_scaling.eps")
plt.close(fig)
print(g.round(3).to_string(index=False))
print("ok")
