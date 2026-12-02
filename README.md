# Per-network selection of TCP CUBIC's β and C

Code, data and results for the paper *One Prediction per Network: Lightweight Tuning of TCP CUBIC for Multi-User, Multi-Link Paths*.

Every network has N users sharing M links in series (N, M = 1..10, 5 networks per (N, M) cell, 500 networks). Each network is simulated in ns-3 with all 48 (β, C) pairs of the grid (16 β values × 3 C values), giving 24,000 runs. A regressor trained on these runs picks (β, C) for networks it has not seen. It is compared with default CUBIC, static tuning, Q-learning, a CUBIC-Learn-style learner, a DQN, k-NN and the upper bound (best pair per network).

## Layout

| Path | What it is |
|---|---|
| `sim/multi-user-multi-link-cubic-generalized.cc` | ns-3 program: N users, M links in series, drop-tail buffers (copy into `ns-3/scratch/`) |
| `sim/generate_multi_user_multi_link_dataset.py` | Samples the networks and runs the full (β, C) sweep in parallel; `--preset deep` gives the paper's dataset |
| `sim/ns3-patch/tcp-cubic-delta-guard.patch` | One-line fix for an endless loop in ns-3 `TcpCubic` when β ≤ 0.2 |
| `data/multi_user_multi_link_10x10_deep.csv` | The 24,000 runs with all raw KPIs (one row per 60 s simulation) |
| `data/multi_user_multi_link_10x10_deep.csv.run.json` | Seed (2027) and all settings of the run, with the exact command |
| `data/multi_user_multi_link_10x10_deep.csv.scenarios.json` | Definition of all 500 networks (links, capacities, delays, buffers, flow-start seed) |
| `data/multi_user_multi_link_10x10_deep.csv.runtimes.csv` | Wall time of each of the 24,000 simulations |
| `data/inputs/` | Measurement data the networks are sampled from (see Data sources) |
| `analysis/` | Utility, cross-validation, compared methods, statistics, all tables and figures |
| `results/` | Outputs of `analysis/` as used in the paper |
| `figures/` | All figures of the paper: PDF (used in the paper), EPS (vector, text as outlines) and 600-dpi PNG |

## Reproducing the paper

Python 3.11+; ghostscript for the EPS figures.

```bash
pip install -r requirements.txt
./run_all.sh            # recomputes results/ and figures/ from data/multi_user_multi_link_10x10_deep.csv
```

`analysis/analysis.py` is the slow step (DQN pretraining, about 3 minutes on one CPU core). All seeds are fixed, so the outputs match `results/`.

| Script | Produces |
|---|---|
| `analysis.py` | CRITIC weights, 5-fold cross-validation grouped by network, every compared method → `results/per_network.csv`, `summary.csv`, `online_curves.csv`, `meta.json` |
| `weights_and_lemma.py` | KPI weights, share of utility variance explained by β and C (Section VI-C), decision time and model size (Table II) |
| `significance.py` | Wilcoxon signed-rank tests, time for each online learner to match our method |
| `table_main.py` | Rows of Table I with bootstrap CIs → `results/tab_main_rows.tex` |
| `fig_delay_scaling.py` | Utility vs scenario size (Fig. 3); also a mean-RTT bar chart not used in the paper |
| `fig_convergence.py` | Improvement over default CUBIC over time |
| `fig_kpi_corr_beta_bdp.py` | KPI correlation matrix, best β and RTT reduction vs buffer/BDP |

## Regenerating the dataset (optional)

Generated with ns-3.48 (development tree, commit `413c5dbd0`) and the patch in `sim/ns3-patch/`.

```bash
cd ~/ns-3 && patch -p1 < /path/to/repo/sim/ns3-patch/tcp-cubic-delta-guard.patch
cp /path/to/repo/sim/multi-user-multi-link-cubic-generalized.cc scratch/ && ./ns3 build && cd -
python3 sim/generate_multi_user_multi_link_dataset.py --ns3-root ~/ns-3 --preset deep --seed 2027 \
  --capacity-csv data/inputs/cleaned_capacity_mbps.csv \
  --rtt-csv data/inputs/LearningDataset_RTT_RipeAtlasEU.csv \
  --out regenerated.csv --workers 8
```

`--preset deep` means 5 networks per (N, M) cell, the 48-pair grid (16 β × C ∈ {0.05, 0.20, 0.40}), 60 s runs, and each flow starting at 0.1 s + U(0, 1 s), drawn once per network so all 48 pairs of a network see the same starts. With seed 2027 it produces the same 500 networks as `data/…scenarios.json`. The 24,000 runs take about 103 CPU-hours in total (median 6.6 s per run, see `runtimes.csv`); with 8 workers that is roughly 13 hours.

The generator first checks that the patch is applied (a low-β canary run) and stops if it is not. `--resume` continues an interrupted run with the seed saved in `<out>.run.json`.

## Dataset columns

`scenario_id, n_users, n_links`, then per link i = 1..10 `cap<i>` (Mb/s), `delay<i>` (one-way ms), `buffer<i>` (packets), `loss<i>` (always 0, loss is from queue overflow only; unused links are 0), then `beta, cubic_c`, and the measured KPIs: `aggregate_throughput_mbps, per_user_throughput_mbps, jains_fairness_index, rtt_mean_ms, rtt_min_ms, loss_events_per_sec, loss_packet_ratio, bottleneck_capacity_mbps, jitter_mean_ms, availability, retransmission_rate, per_link_loss_events`.

The utility uses throughput, availability, queuing delay against the propagation RTT, packet loss ratio and jitter (see the paper, Section III). All raw KPIs are kept, so the utility can be recomputed with other KPIs or weights.

## Data sources

- **RTT:** RIPE Atlas anchor measurements in Europe, Zenodo DOI [10.5281/zenodo.14881720](https://doi.org/10.5281/zenodo.14881720). See the Zenodo record for its license.
- **Capacity:** Speedtest by Ookla Global Fixed and Mobile Network Performance Maps, [Registry of Open Data on AWS](https://registry.opendata.aws/speedtest-global-performance/), CC BY-NC-SA 4.0. The file here is a cleaned sample (tiles with at least five tests, 1 Mb/s to 2 Gb/s).

## Citation

TODO (added after acceptance)

## License

Code: MIT (see `LICENSE`). The files in `data/inputs/` keep the licenses of their sources.
