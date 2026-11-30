import os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
import json, numpy as np, pandas as pd
from scipy.stats import wilcoxon
O = f"{ROOT}/results"; k = pd.read_csv(f"{O}/per_network.csv"); S = len(k)
for m in ["static","qlearn5","qlearn30","cubiclearn5","cubiclearn30","dqn5","dqn30","knn","upper"]:
    dx = k.xgboost_U - k[f"{m}_U"]; print(m, "p=%.2g" % wilcoxon(dx[dx != 0]).pvalue)
bs = [np.random.default_rng(i).integers(0, S, S) for i in range(2000)]
ci = np.percentile([(k.xgboost_U.values[b].mean() - k.default_U.values[b].mean()) / abs(k.default_U.values[b].mean()) * 100 for b in bs], [2.5, 97.5])
print("ours U gain CI", ci.round(1))
print(k.groupby("bloat").apply(lambda g: pd.Series(dict(n=len(g), gain=(g.xgboost_U.mean()-g.default_U.mean())/abs(g.default_U.mean())*100,
      ub=(g.upper_U.mean()-g.default_U.mean())/abs(g.default_U.mean())*100, rtt=(g.xgboost_rtt.mean()/g.default_rtt.mean()-1)*100,
      better=(g.xgboost_U > g.default_U + 1e-9).mean()*100, worse=int((g.xgboost_U < g.default_U - 1e-9).sum())))).round(1))
print("loss default/ours/upper %", round(k.default_loss.mean()*100,2), round(k.xgboost_loss.mean()*100,2), round(k.upper_loss.mean()*100,2), "jain", round(k.default_jain.mean(),3), round(k.xgboost_jain.mean(),3))
k["grp"] = pd.cut(np.maximum(k.n_users, k.n_links), [0, 3, 6, 10], labels=["<=3", "4-6", "7-10"])
print(k.groupby("grp", observed=True).apply(lambda g: pd.Series({m: (g[f"{m}_U"].mean()-g.default_U.mean())/(g.upper_U.mean()-g.default_U.mean())*100 for m in ["static","xgboost","knn"]})).round(1))
c = pd.read_csv(f"{O}/online_curves.csv"); ours = (k.xgboost_U.mean()-k.default_U.mean())/(k.upper_U.mean()-k.default_U.mean())*100
for m in c:
    v = c[m].rolling(3, min_periods=1).mean().values; x = np.argmax(v >= ours) if (v >= ours).any() else None
    print(m, "reaches ours at epoch", x, "(%.1f min)" % ((x+1)*10/60) if x is not None else "", "final share %.1f" % v[-1], "at 5min %.1f" % v[29])
print("thr default mean util", round((k.default_thr).mean(),2))
