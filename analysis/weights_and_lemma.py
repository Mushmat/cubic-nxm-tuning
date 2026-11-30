import os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
import json, time, numpy as np, pandas as pd
d = pd.read_csv(f"{ROOT}/data/multi_user_multi_link_10x10_deep.csv"); d["beta"], d["cubic_c"] = d.beta.round(2), d.cubic_c.round(2)
caps = d[[f"cap{i}" for i in range(1, 11)]].replace(0, np.nan); dels = d[[f"delay{i}" for i in range(1, 11)]]
bufs = d[[f"buffer{i}" for i in range(1, 11)]].replace(0, np.nan); bi = np.nanargmin(caps.values, axis=1)
d["rtt_prop_ms"] = 2 * dels.sum(axis=1) + 0.4; d["bott_buffer"] = bufs.values[np.arange(len(d)), bi]
d["total_delay_ms"] = dels.sum(axis=1); d["capacity_ratio"] = caps.max(axis=1) / caps.min(axis=1); d["fair_share"] = d.bottleneck_capacity_mbps / d.n_users
d["buffer_bdp"] = d.bott_buffer * 1500 * 8 / (d.bottleneck_capacity_mbps * 1e6 * d.rtt_prop_ms / 1000)
K = pd.DataFrame({"T_N": d.aggregate_throughput_mbps / d.bottleneck_capacity_mbps, "A_N": d.availability,
    "D_N": (d.rtt_mean_ms - d.rtt_prop_ms) / d.rtt_prop_ms, "L_N": d.loss_packet_ratio, "J_N": d.jitter_mean_ms / d.rtt_mean_ms})
ben = ("T_N", "A_N")
nrm = pd.DataFrame({c: (K[c]-K[c].min())/(K[c].max()-K[c].min()) if c in ben else (K[c].max()-K[c])/(K[c].max()-K[c].min()) for c in K})
info = nrm.std() * (1 - nrm.corr()).sum(); W = (info / info.sum()).to_dict(); print("weights", {k: round(v, 3) for k, v in W.items()})
d["U"] = sum((1 if c in ben else -1) * W[c] * K[c] for c in K)
rows = []
for s, g in d.groupby("scenario_id"):
    tot = ((g.U - g.U.mean())**2).sum()
    if tot <= 0: continue
    sb = ((g.groupby("beta").U.transform("mean") - g.U.mean())**2).sum(); sc = ((g.groupby("cubic_c").U.transform("mean") - g.U.mean())**2).sum()
    rows.append((sb/tot, sc/tot, 1-sb/tot-sc/tot))
v = np.array(rows); print("variance share beta/C/interaction median", (np.median(v,0)*100).round(1), "mean", (v.mean(0)*100).round(1), "n", len(v))
print("networks where C explains >5%:", (v[:,1] > 0.05).sum(), " >10%:", (v[:,1] > 0.10).sum())
best = d.groupby("scenario_id").U.max(); dU = d[(d.beta==0.7)&(d.cubic_c==0.4)].set_index("scenario_id").U
for c in [0.05, 0.2, 0.4]:
    bc = d[d.cubic_c==c].groupby("scenario_id").U.max(); print(f"beta tuned, C fixed {c}: share {((bc-dU).mean()/(best-dU).mean()*100):.1f}%  exact-best nets {(abs(bc-best)<1e-12).mean()*100:.0f}%")
bb = d[d.beta==0.7].groupby("scenario_id").U.max(); print(f"C tuned, beta fixed 0.7: share {((bb-dU).mean()/(best-dU).mean()*100):.1f}%")
import sys
if len(sys.argv)>1: pass
for col, lab in [("aggregate_throughput_mbps","thr"),("rtt_mean_ms","rtt"),("loss_events_per_sec","lossev")]:
    t = d.groupby(["beta","cubic_c"])[col].mean().unstack(); rc = (t.max(axis=1)/t.min(axis=1)-1)*100; rb=(t.max(axis=0)/t.min(axis=0)-1)*100
    print(f"{lab}: max spread across C at fixed beta {rc.max():.1f}% (median {rc.median():.1f}%); spread across beta at fixed C {rb.min():.1f}-{rb.max():.1f}%")
g = d.groupby(["beta","cubic_c"]).loss_events_per_sec.median().unstack(); print("loss events ratio C0.4/C0.05 range", (g[0.4]/g[0.05]).min().round(2), (g[0.4]/g[0.05]).max().round(2))
# ---- timing: our model (train + one decision), on this machine, 1 thread for inference
from xgboost import XGBRegressor
FEAT = ["n_users","n_links","bottleneck_capacity_mbps","bott_buffer","total_delay_ms","capacity_ratio","fair_share","buffer_bdp","beta","cubic_c"]
tr = []
for _ in range(3):
    t0 = time.perf_counter(); m = XGBRegressor(n_estimators=300, max_depth=5, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, random_state=0, n_jobs=2, verbosity=0).fit(d[FEAT], d.U); tr.append(time.perf_counter()-t0)
m.set_params(n_jobs=1); X = d[d.scenario_id==d.scenario_id.iloc[0]][FEAT]; m.predict(X)
ts = []
for _ in range(500):
    t0 = time.perf_counter(); int(np.argmax(m.predict(X))); ts.append(time.perf_counter()-t0)
import pickle; print(f"ours: train {np.median(tr):.2f} s, decision {np.median(ts)*1e3:.2f} ms (p95 {np.percentile(ts,95)*1e3:.2f}), model {len(pickle.dumps(m))/1e6:.2f} MB")
# Q-learning per-decision compute
q = np.zeros(48); n = np.zeros(48); rng = np.random.default_rng(0); ts = []
for t in range(20000):
    t0 = time.perf_counter(); a = rng.integers(48) if rng.random() < 0.1 else int(np.argmax(q)); n[a] += 1; q[a] += (0.5 - q[a]) / n[a]; ts.append(time.perf_counter()-t0)
print(f"q-learning per decision {np.median(ts)*1e6:.1f} us")
# DQN forward pass 5->64->6
W1 = rng.normal(size=(5,64)); W2 = rng.normal(size=(64,6)); x = rng.normal(size=(1,5)); ts = []
for t in range(20000):
    t0 = time.perf_counter(); int(np.argmax(np.maximum(0, x@W1)@W2)); ts.append(time.perf_counter()-t0)
print(f"dqn per decision {np.median(ts)*1e6:.1f} us")
json.dump(W, open(f"{ROOT}/results/weights.json","w"))
