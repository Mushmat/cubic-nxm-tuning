import os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
import json, numpy as np, pandas as pd
from scipy.stats import wilcoxon
from xgboost import XGBRegressor
k = pd.read_csv(f"{ROOT}/results/per_network.csv"); S = len(k)
bs = [np.random.default_rng(i).integers(0, S, S) for i in range(2000)]
rows = [("default","Default CUBIC \\cite{rfc9438}","--"),("static","Static tuning \\cite{tcptuner}","Offline"),
("qlearn5","Q-learning \\cite{qtcp,knott}, 5 min","Per epoch"),("qlearn30","\\quad 30 min","Per epoch"),
("cubiclearn5","CUBIC-Learn \\cite{cubiclearn}, 5 min","Per epoch"),("cubiclearn30","\\quad 30 min","Per epoch"),
("dqn5","DQN \\cite{drl_cc}, 5 min","Per epoch"),("dqn30","\\quad 30 min","Per epoch"),
("knn","Proposed, $k$-NN","Once"),("xgboost","\\textbf{Proposed, XGBoost}","\\textbf{Once}"),("upper","Upper bound (\\ref{eq:ub})","48 trials")]
dU = k.default_U.mean(); uU = k.upper_U.mean(); L = []; mn = lambda s: s.replace("-", "$-$")
for m, name, dec in rows:
    u = k[f"{m}_U"]; g = (u.mean()-dU)/abs(dU)*100
    ci = np.percentile([(u.values[b].mean()-k.default_U.values[b].mean())/abs(k.default_U.values[b].mean())*100 for b in bs], [2.5, 97.5])
    sh = (u.mean()-dU)/(uU-dU)*100; thr = k[f"{m}_thr"].mean(); rtt = k[f"{m}_rtt"].mean(); loss = k[f"{m}_loss"].mean()*100
    bw = f"{int((u > k.default_U+1e-9).sum())} / {int((u < k.default_U-1e-9).sum())}"
    if m == "default":
        cells = [name, dec, "--", "--", f"{thr:.2f}", f"{rtt:.1f}", f"{loss:.2f}", "--", "--"]
    else:
        if m == "xgboost": p = "--"
        else:
            dx = k.xgboost_U-u; pv = wilcoxon(dx[dx != 0]).pvalue; p = "$<$0.001" if pv < 0.001 else f"{pv:.2f}"
        b = lambda s: f"\\textbf{{{s}}}" if m == "xgboost" else s
        tc = (thr/k.default_thr.mean()-1)*100; tc = "0.0" if abs(tc) < 0.05 else mn(f"{tc:+.1f}")
        cells = [name, dec, b(mn(f"{g:+.1f}"))+f" [{mn(f'{ci[0]:.1f}')}, {mn(f'{ci[1]:.1f}')}]", b(mn(f"{sh:.0f}")),
                 b(f"{thr:.2f}")+f" ({tc})", b(f"{rtt:.1f}")+f" ({mn(f'{(rtt/k.default_rtt.mean()-1)*100:+.1f}')})", f"{loss:.2f}", bw, p]
    L.append(" & ".join(cells)+" \\\\")
    if m in ("default","static","dqn30","xgboost"): L.append("\\midrule")
open(f"{ROOT}/results/tab_main_rows.tex","w").write("\n".join(L)+"\n"); print("\n".join(L))
# feature importance with the 5-KPI utility
exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "weights_and_lemma.py")).read().split("rows = []")[0])
FEAT = ["n_users","n_links","bottleneck_capacity_mbps","bott_buffer","total_delay_ms","capacity_ratio","fair_share","buffer_bdp","beta","cubic_c"]
m = XGBRegressor(n_estimators=300, max_depth=5, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, random_state=0, n_jobs=2, verbosity=0).fit(d[FEAT], d.U)
print(dict(sorted(zip(FEAT, (m.feature_importances_*100).round(1)), key=lambda x: -x[1])))
b = d.loc[d.groupby("scenario_id").U.idxmax()]; b["bm"] = b.bott_buffer*1500*8/(b.bottleneck_capacity_mbps*1e3)
print(b.groupby(b.bm > 60).beta.median())
