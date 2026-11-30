import os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
import glob, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib import font_manager
for f in glob.glob("/usr/share/texmf/fonts/opentype/public/tex-gyre/texgyretermes-*.otf"): font_manager.fontManager.addfont(f)
OURS, INK, MUTED, GRID = "#1f6fd1", "#1f2328", "#6b7280", "#e5e7eb"
plt.rcParams.update({"font.family":"Liberation Serif","mathtext.fontset":"stix","font.size":9,"axes.edgecolor":MUTED,"axes.linewidth":0.6,
 "axes.labelcolor":INK,"xtick.color":MUTED,"ytick.color":MUTED,"axes.spines.top":False,"axes.spines.right":False,"axes.grid":True,
 "grid.color":GRID,"grid.linewidth":0.6,"axes.axisbelow":True,"pdf.fonttype":42,"ps.fonttype":3,"legend.frameon":False})
D = ROOT
k = pd.read_csv(f"{D}/results/per_network.csv"); c = pd.read_csv(f"{D}/results/online_curves.csv")
dU = k.default_U.mean(); uU = k.upper_U.mean()
gain = lambda u: (u - dU) / abs(dU) * 100              # improvement in mean utility over default CUBIC (%)
best = gain(uU); ours = gain(k.xgboost_U.mean()); static = gain(k.static_U.mean())
cv = c * (uU - dU) / abs(dU)                             # curves were stored as % of the best gain
t = (np.arange(len(c)) + 1) * 10 / 60
sm = lambda v: pd.Series(v).rolling(3, min_periods=1).mean().values
fig, ax = plt.subplots(figsize=(3.45, 2.5))
ax.axhline(0, color=INK, lw=1.0, ls=(0, (5, 2)))
ax.axhline(best, color=MUTED, lw=0.9, ls=(0, (1.5, 1.5)))
ax.plot(t, sm(cv.cubiclearn), color="#a3aab4", lw=1.3, label="CUBIC-Learn")
ax.plot(t, sm(cv.dqn), color="#6b7280", lw=1.3, ls="-.", label="DQN")
ax.plot(t, sm(cv.qlearn), color="#374151", lw=1.4, ls="--", label="Q-learning")
ax.axhline(ours, color=OURS, lw=2.0, label="Ours (one prediction)")
q = sm(cv.qlearn); x = int(np.argmax(q >= ours))
ax.plot([t[x]], [ours], "o", ms=3.8, color=INK, zorder=5)
ax.annotate(f"Q-learning matches ours\nonly after {t[x]:.0f} min", xy=(t[x], ours), xytext=(t[x] + 2.0, ours - 9),
            fontsize=7.4, color=INK, arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.6))
ax.text(29.6, best + 0.4, f"Best possible (+{best:.1f}%)", ha="right", va="bottom", fontsize=7.4, color=MUTED)
ax.text(29.6, 0.4, "Default CUBIC (0%)", ha="right", va="bottom", fontsize=7.4, color=INK)
ax.text(0.4, ours + 0.4, f"Ours +{ours:.1f}%", ha="left", va="bottom", fontsize=7.6, color=OURS, fontweight="bold")
ax.set_xlim(0, 30); ax.set_ylim(-4, 28)
ax.set_yticks([0, 5, 10, 15, 20, 25], ["0%", "+5%", "+10%", "+15%", "+20%", "+25%"])
ax.set_xlabel("Time since the connection started (min)")
ax.set_ylabel("Improvement over default CUBIC")
ax.legend(fontsize=7.2, loc="center right", bbox_to_anchor=(1.0, 0.36), handlelength=2.2, labelspacing=0.25)
fig.tight_layout(pad=0.3)
fig.savefig(f"{D}/figures/fig_convergence.pdf"); fig.savefig(f"{D}/figures/fig_convergence.png", dpi=600); fig.savefig(f"{D}/figures/fig_convergence.eps")
print(round(best,1), round(ours,1), round(static,1), round(t[x],1), [round(q[i],1) for i in (29,59,179)], [round(sm(cv.dqn)[i],1) for i in (29,179)], round(sm(cv.cubiclearn)[179],1))
