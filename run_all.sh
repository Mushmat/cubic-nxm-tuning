#!/usr/bin/env bash
# Reproduce every number, table and figure of the paper from data/multi_user_multi_link_10x10_deep.csv.
set -euo pipefail
cd "$(dirname "$0")"
python3 analysis/analysis.py                  # cross-validation, all compared methods -> results/ (slowest step: DQN pretraining)
python3 analysis/weights_and_lemma.py         # CRITIC weights, beta-vs-C variance split (Lemma 1, Table II), decision cost
python3 analysis/significance.py              # Wilcoxon tests, time for online learners to match ours
python3 analysis/table_main.py                # Table I rows -> results/tab_main_rows.tex
python3 analysis/fig_delay_scaling.py         # Fig. delay, Fig. utility vs scenario size
python3 analysis/fig_convergence.py           # Fig. convergence over time
python3 analysis/fig_kpi_corr_beta_bdp.py     # Fig. KPI correlation, Fig. best beta vs buffer/BDP
bash analysis/make_eps.sh                     # EPS copies of all figures, text as outlines (needs ghostscript)
echo "done: see results/ and figures/"
