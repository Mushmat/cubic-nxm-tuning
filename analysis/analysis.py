#!/usr/bin/env python3
import os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
"""Deep study: 500 networks (5 per users x links cell, 1-10 x 1-10), 48 (beta, C) pairs each.

Utility   : 5 KPIs (T, A, D, L, J), delay against propagation RTT, CRITIC weights computed on this dataset.
Evaluation: 5-fold cross-validation grouped by network (every tested network unseen in training).
Methods   : default CUBIC, static tuning (TCPTuner), eps-greedy Q-learning (QTCP/Knott),
            CUBIC-Learn-style state Q-learning (Abedini & Nickray 2025),
            DQN (Aglamazlar et al. 2026) pretrained on training networks,
            ours (XGBoost; KNN reported too), upper bound (best of 48 pairs per network).
Online learners act on the same 48 pairs, one decision per 10 s epoch, observe noisy measurements
(noise as measured in our ns-3 online runs) and optimise the same utility.
"""
import json
import sys
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

SRC = sys.argv[1] if len(sys.argv) > 1 else f"{ROOT}/data/multi_user_multi_link_10x10_deep.csv"
OUT = os.environ.get("OUTDIR", f"{ROOT}/results")
T = 180                      # epochs (30 min at 10 s)
REPS = int(__import__("os").environ.get("REPS", 10))
R_QUIET, R_BLOAT = 0.054, 0.81
BETAS = [round(0.10 + 0.05 * i, 2) for i in range(16)]
CS = [0.05, 0.2, 0.4]

# ------------------------------------------------------------------ data + utility
d = pd.read_csv(SRC)
d["beta"], d["cubic_c"] = d.beta.round(2), d.cubic_c.round(2)
caps = d[[f"cap{i}" for i in range(1, 11)]].replace(0, np.nan)
dels = d[[f"delay{i}" for i in range(1, 11)]]
bufs = d[[f"buffer{i}" for i in range(1, 11)]].replace(0, np.nan)
bi = np.nanargmin(caps.values, axis=1)
d["rtt_prop_ms"] = 2 * dels.sum(axis=1) + 0.4
d["bott_buffer"] = bufs.values[np.arange(len(d)), bi]
d["total_delay_ms"] = dels.sum(axis=1)
d["capacity_ratio"] = caps.max(axis=1) / caps.min(axis=1)
d["fair_share"] = d.bottleneck_capacity_mbps / d.n_users
d["buffer_bdp"] = d.bott_buffer * 1500 * 8 / (d.bottleneck_capacity_mbps * 1e6 * d.rtt_prop_ms / 1000)
d["buf_ms"] = d.bott_buffer * 1500 * 8 / (d.bottleneck_capacity_mbps * 1e3)
K = pd.DataFrame({"T_N": d.aggregate_throughput_mbps / d.bottleneck_capacity_mbps,
                  "A_N": d.availability,
                  "D_N": (d.rtt_mean_ms - d.rtt_prop_ms) / d.rtt_prop_ms,
                  "L_N": d.loss_packet_ratio,
                  "J_N": d.jitter_mean_ms / d.rtt_mean_ms})   # retransmission rate dropped: r = 0.96 with L_N
ben = ("T_N", "A_N")
nrm = pd.DataFrame({c: (K[c] - K[c].min()) / (K[c].max() - K[c].min()) if c in ben
                    else (K[c].max() - K[c]) / (K[c].max() - K[c].min()) for c in K})
info = nrm.std() * (1 - nrm.corr()).sum()
W = (info / info.sum()).to_dict()
d["U"] = (W["T_N"] * K.T_N + W["A_N"] * K.A_N - W["D_N"] * K.D_N - W["L_N"] * K.L_N
          - W["J_N"] * K.J_N)
for c in K:
    d[c] = K[c]
d = d.sort_values(["scenario_id", "beta", "cubic_c"]).reset_index(drop=True)
FEAT = ["n_users", "n_links", "bottleneck_capacity_mbps", "bott_buffer", "total_delay_ms",
        "capacity_ratio", "fair_share", "buffer_bdp", "beta", "cubic_c"]
scen = d.scenario_id.unique()
S = len(scen)
# per-network arrays, pair index = beta index * 3 + C index
P = {k: d[k].values.reshape(S, 48) for k in ["U", "aggregate_throughput_mbps", "rtt_mean_ms", "T_N",
                                              "D_N", "L_N", "loss_packet_ratio", "jains_fairness_index"]}
assert (d.beta.values.reshape(S, 48)[0] == np.repeat(BETAS, 3)).all()
DEF = BETAS.index(0.7) * 3 + CS.index(0.4)
meta = d.groupby("scenario_id", sort=True).first()[["n_users", "n_links", "buf_ms"]].reset_index()
bloat = (meta.buf_ms > 60).values
sd = np.where(bloat, R_BLOAT, R_QUIET) * P["U"].std(axis=1)
folds = list(GroupKFold(n_splits=5).split(np.arange(S), groups=np.arange(S)))
rng_perm = np.random.default_rng(42).permutation(S)          # shuffle networks into folds
folds = [(rng_perm[tr], rng_perm[te]) for tr, te in folds]


def nb(a):                                                   # (beta, C) neighbours of pair a
    b, c = divmod(a, 3)
    return b, c


def move(a, db, dc):
    b, c = divmod(a, 3)
    return min(15, max(0, b + db)) * 3 + min(2, max(0, c + dc))


# ------------------------------------------------------------------ supervised picks
pick = {m: np.zeros(S, int) for m in ["static", "knn", "xgboost"]}
for tr, te in folds:
    trm = d.scenario_id.isin(scen[tr])
    g = d[trm].groupby(["beta", "cubic_c"]).U.mean().idxmax()
    pick["static"][te] = BETAS.index(g[0]) * 3 + CS.index(g[1])
    X, y = d.loc[trm, FEAT], d.loc[trm, "U"]
    xgb = XGBRegressor(n_estimators=300, max_depth=5, learning_rate=0.05, subsample=0.8,
                       colsample_bytree=0.8, random_state=0, n_jobs=2, verbosity=0).fit(X, y)
    knn = make_pipeline(StandardScaler(), KNeighborsRegressor(n_neighbors=5, weights="distance")).fit(X, y)
    for i in te:
        Xi = d.loc[d.scenario_id == scen[i], FEAT]
        pick["xgboost"][i] = int(np.argmax(xgb.predict(Xi)))
        pick["knn"][i] = int(np.argmax(knn.predict(Xi)))
    print("fold done", flush=True)
pick["default"] = np.full(S, DEF)
pick["upper"] = P["U"].argmax(axis=1)


# ------------------------------------------------------------------ online learners
def observe(i, a, rng):
    """noisy per-epoch measurement of pair a on network i (utility + state features)"""
    e = rng.normal(0, 1)
    rel = sd[i] / max(P["U"][i].std(), 1e-9)                  # noise level relative to the pair spread
    return (P["U"][i, a] + e * sd[i],
            np.array([P["T_N"][i, a] * (1 + rel * 0.05 * rng.normal()),
                      P["D_N"][i, a] * (1 + rel * 0.3 * rng.normal()),
                      P["L_N"][i, a] * (1 + rel * 0.3 * rng.normal())]))


def eps_greedy(i, rng):
    q = np.zeros(48); n = np.zeros(48); arms = np.empty(T, int)
    for t in range(T):
        eps = max(0.05, 0.97 ** t)
        a = DEF if t == 0 else (rng.integers(48) if rng.random() < eps else
                                int(np.argmax(np.where(n > 0, q, -np.inf))))
        y, _ = observe(i, a, rng); n[a] += 1; q[a] += (y - q[a]) / n[a]; arms[t] = a
    return arms


ACTS_CL = [(0, 0), (1, 0), (-1, 0), (0, 1), (0, -1)]          # keep, beta +/-, C +/-


def state_cl(f):
    """CUBIC-Learn: state from loss, throughput and latency, 3 levels each"""
    tl = 0 if f[0] < 0.85 else (1 if f[0] < 0.95 else 2)
    dl = 0 if f[1] < 0.2 else (1 if f[1] < 1.0 else 2)
    ll = 0 if f[2] < 0.001 else (1 if f[2] < 0.01 else 2)
    return tl * 9 + dl * 3 + ll


def cubic_learn(i, rng):
    Q = np.zeros((27, len(ACTS_CL))); a = DEF; arms = np.empty(T, int)
    y, f = observe(i, a, rng); s = state_cl(f)
    for t in range(T):
        arms[t] = a
        eps = max(0.05, 0.97 ** t)
        k = rng.integers(len(ACTS_CL)) if rng.random() < eps else int(np.argmax(Q[s]))
        a2 = move(a, *ACTS_CL[k])
        y2, f2 = observe(i, a2, rng); s2 = state_cl(f2)
        Q[s, k] += 0.1 * (y2 + 0.9 * Q[s2].max() - Q[s, k])
        a, s = a2, s2
    return arms


# ---- DQN (Aglamazlar et al. 2026): MLP 64 ReLU, Adam, replay, eps decaying; pretrained per fold
ACTS_DQN = [(0, 0), (1, 0), (-1, 0), (3, 0), (0, 1), (0, -1)]   # maintain, increase, decrease, rocket, C +/-


def dqn_state(a, f):
    b, c = divmod(a, 3)
    return np.array([b / 15, c / 2, f[0], np.log1p(max(f[1], 0)), np.log10(max(f[2], 1e-6)) / 6 + 1])


class MLP:
    def __init__(s, rng, nin=5, nh=64, nout=len(ACTS_DQN), lr=1e-3):
        s.W1 = rng.normal(0, np.sqrt(2 / nin), (nin, nh)); s.b1 = np.zeros(nh)
        s.W2 = rng.normal(0, np.sqrt(1 / nh), (nh, nout)); s.b2 = np.zeros(nout)
        s.lr = lr; s.m = [np.zeros_like(p) for p in s.params()]; s.v = [np.zeros_like(p) for p in s.params()]; s.t = 0

    def params(s):
        return [s.W1, s.b1, s.W2, s.b2]

    def fwd(s, x):
        h = np.maximum(0, x @ s.W1 + s.b1)
        return h @ s.W2 + s.b2, h

    def step(s, x, a, target):
        q, h = s.fwd(x)
        g = np.zeros_like(q); idx = np.arange(len(a))
        g[idx, a] = (q[idx, a] - target) / len(a)
        gW2 = h.T @ g; gb2 = g.sum(0); gh = g @ s.W2.T * (h > 0); gW1 = x.T @ gh; gb1 = gh.sum(0)
        s.t += 1
        for k, (p, gr) in enumerate(zip(s.params(), [gW1, gb1, gW2, gb2])):
            s.m[k] = 0.9 * s.m[k] + 0.1 * gr; s.v[k] = 0.999 * s.v[k] + 0.001 * gr ** 2
            p -= s.lr * (s.m[k] / (1 - 0.9 ** s.t)) / (np.sqrt(s.v[k] / (1 - 0.999 ** s.t)) + 1e-8)

    def copy_from(s, o):
        s.W1, s.b1, s.W2, s.b2 = [p.copy() for p in o.params()]


def train_dqn(train_idx, rng, episodes=int(__import__("os").environ.get("EP", 2000)), steps=30):
    net, tgt = MLP(rng), MLP(rng); tgt.copy_from(net)
    buf = []; total = episodes * steps; it = 0
    for ep in range(episodes):
        i = train_idx[rng.integers(len(train_idx))]
        scale = max(P["U"][i].std(), 1e-6)                     # reward scaled per network
        a = DEF; _, f = observe(i, a, rng); s = dqn_state(a, f)
        for _ in range(steps):
            eps = max(0.05, 1 - it / (0.6 * total)); it += 1
            k = rng.integers(len(ACTS_DQN)) if rng.random() < eps else int(np.argmax(net.fwd(s[None])[0]))
            a2 = move(a, *ACTS_DQN[k]); y, f2 = observe(i, a2, rng); s2 = dqn_state(a2, f2)
            buf.append((s, k, (y - P["U"][i, DEF]) / scale, s2)); buf = buf[-20000:]
            a, s = a2, s2
            if len(buf) >= 256:
                bt = [buf[j] for j in rng.integers(len(buf), size=64)]
                xs = np.array([b[0] for b in bt]); ks = np.array([b[1] for b in bt])
                rs = np.array([b[2] for b in bt]); x2 = np.array([b[3] for b in bt])
                net.step(xs, ks, rs + 0.9 * tgt.fwd(x2)[0].max(1))
            if it % 500 == 0:
                tgt.copy_from(net)
    return net


def dqn_run(net, i, rng):
    a = DEF; _, f = observe(i, a, rng); s = dqn_state(a, f); arms = np.empty(T, int)
    for t in range(T):
        arms[t] = a
        k = int(np.argmax(net.fwd(s[None])[0]))
        a = move(a, *ACTS_DQN[k]); _, f = observe(i, a, rng); s = dqn_state(a, f)
    return arms


rng = np.random.default_rng(0)
ARMS = {m: np.zeros((S, REPS, T), int) for m in ["qlearn", "cubiclearn", "dqn"]}
for fi, (tr, te) in enumerate(folds):
    net = train_dqn(tr, np.random.default_rng(100 + fi))
    for i in te:
        for r in range(REPS):
            ARMS["dqn"][i, r] = dqn_run(net, i, rng)
    print("dqn fold", fi, flush=True)
for i in range(S):
    for r in range(REPS):
        ARMS["qlearn"][i, r] = eps_greedy(i, rng)
        ARMS["cubiclearn"][i, r] = cubic_learn(i, rng)
np.savez_compressed(f"{OUT}/online_arms.npz", **ARMS)

# ------------------------------------------------------------------ per-network KPIs
rows = []
for i in range(S):
    r = dict(scenario_id=scen[i], n_users=meta.n_users[i], n_links=meta.n_links[i], bloat=bool(bloat[i]))
    for m in ["default", "static", "knn", "xgboost", "upper"]:
        a = pick[m][i]
        r.update({f"{m}_U": P["U"][i, a], f"{m}_thr": P["aggregate_throughput_mbps"][i, a],
                  f"{m}_rtt": P["rtt_mean_ms"][i, a], f"{m}_loss": P["loss_packet_ratio"][i, a],
                  f"{m}_jain": P["jains_fairness_index"][i, a]})
    for m in ARMS:
        for lab, h in [("5", 30), ("30", 180)]:
            a = ARMS[m][i, :, :h].ravel()
            r.update({f"{m}{lab}_U": P["U"][i, a].mean(), f"{m}{lab}_thr": P["aggregate_throughput_mbps"][i, a].mean(),
                      f"{m}{lab}_rtt": P["rtt_mean_ms"][i, a].mean(), f"{m}{lab}_loss": P["loss_packet_ratio"][i, a].mean(),
                      f"{m}{lab}_jain": P["jains_fairness_index"][i, a].mean()})
    rows.append(r)
k = pd.DataFrame(rows)
k.to_csv(f"{OUT}/per_network.csv", index=False)
# share of best gain per epoch (for convergence)
curve = {m: [(P["U"][np.arange(S)[:, None], ARMS[m][:, :, t]].mean() - k.default_U.mean())
             / (k.upper_U.mean() - k.default_U.mean()) * 100 for t in range(T)] for m in ARMS}
pd.DataFrame(curve).to_csv(f"{OUT}/online_curves.csv", index=False)
json.dump({"weights": W, "networks": S, "bufferbloated": int(bloat.sum())}, open(f"{OUT}/meta.json", "w"), indent=1)

# ------------------------------------------------------------------ summary
bs = [np.random.default_rng(b).integers(0, S, S) for b in range(1000)]
methods = ["default", "static", "qlearn5", "qlearn30", "cubiclearn5", "cubiclearn30", "dqn5", "dqn30",
           "knn", "xgboost", "upper"]
out = []
for m in methods:
    row = dict(method=m)
    for kp in ["U", "thr", "rtt", "loss", "jain"]:
        row[kp] = k[f"{m}_{kp}"].mean()
    row["thr_change_pct"] = (row["thr"] / k.default_thr.mean() - 1) * 100
    row["rtt_change_pct"] = (row["rtt"] / k.default_rtt.mean() - 1) * 100
    lo, hi = np.percentile([(k[f"{m}_rtt"].values[b].mean() / k.default_rtt.values[b].mean() - 1) * 100 for b in bs], [2.5, 97.5])
    row["rtt_ci"] = f"[{lo:.1f}, {hi:.1f}]"
    row["U_gain_pct"] = (row["U"] - k.default_U.mean()) / abs(k.default_U.mean()) * 100
    row["share_of_best_pct"] = (row["U"] - k.default_U.mean()) / (k.upper_U.mean() - k.default_U.mean()) * 100
    row["better_than_default"] = int((k[f"{m}_U"] > k.default_U + 1e-9).sum())
    row["worse_than_default"] = int((k[f"{m}_U"] < k.default_U - 1e-9).sum())
    out.append(row)
sm = pd.DataFrame(out)
sm.to_csv(f"{OUT}/summary.csv", index=False)
pd.set_option("display.width", 250)
print(json.dumps(W, indent=0))
print(sm.round(3).to_string(index=False))
