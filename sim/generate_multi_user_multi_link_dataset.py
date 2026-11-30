#!/usr/bin/env python3
"""
generate_multi_user_multi_link_dataset.py

Drives multi-user-multi-link-cubic-generalized.cc across the full
Users x Links matrix (1-10 x 1-10 = 100 cells, extended from the original
1-5 x 1-5 = 25), sweeping the project's
existing (beta, C) grid per scenario, exactly like generate_dataset.py /
generate_multi_user_dataset.py do for the fixed-topology cases.

Methodology carried over UNCHANGED from the existing project (verified
against multi_link_multi_user_dataset_new.csv before writing this):
  - Loss is ORGANIC only (real DropTail queue-overflow contention) --
    loss1..loss5 are left at 0 for every run, matching the fact that
    100% of rows in multi_link_multi_user_dataset_new.csv have
    loss1_prob = loss2_prob = 0. No artificial loss is layered on.
  - Capacity is bootstrapped from cleaned_capacity_mbps.csv (Ookla),
    capped at --max-capacity-mbps, same as every earlier stage.
  - Delay is bootstrapped from the RIPE Atlas RTT csv, split evenly
    across the nLinks hops of that scenario's path (so total round-trip
    propagation delay stays comparable across different nLinks).
  - Buffer is sampled the same way as the existing scripts (70%
    well-managed 15-30ms, 30% bufferbloated 100-900ms, converted to
    packets via that link's own capacity, capped at 2000 pkts).
  - The (beta, C) grid is the project's existing 16 x 9 = 144 grid.

USAGE
-----
# size check only (no ns-3 needed):
python3 generate_multi_user_multi_link_dataset.py --dry-run --scenarios-per-cell 2

# random seed (printed, and saved to <out>.run.json):
python3 generate_multi_user_multi_link_dataset.py --ns3-root ~/ns-3 \
    --scenarios-per-cell 2 --out multi_user_multi_link_10x10.csv --workers 8

# fixed seed / continue an interrupted run:
python3 generate_multi_user_multi_link_dataset.py --ns3-root ~/ns-3 --seed 100 ...
python3 generate_multi_user_multi_link_dataset.py --ns3-root ~/ns-3 --resume --out <same file> ...

# reproduce the old 5x5 sweep and column layout exactly:
python3 generate_multi_user_multi_link_dataset.py --ns3-root ~/ns-3 --seed 100 \
    --users 1 2 3 4 5 --links 1 2 3 4 5 --max-links-out 5 --scenarios-per-cell 2

COST WARNING (read before running)
-----------------------------------
100 cells x N scenarios/cell x 144 (beta,C) combos = 14,400*N total ns-3 runs
(N=2 -> 28,800; N=4 -> 57,600). 10-user cells are also the slowest per run. At ~5-90s/run (scales ~quadratically with
capacity, same as the existing pipeline) this can take many hours even
with --workers 8. Recommendations:
  - Start with --scenarios-per-cell 2 and --max-capacity-mbps 150 for a
    smoke test across all 25 cells before committing to a full run.
  - Consider trimming the (beta,C) grid for this sweep specifically
    (e.g. every other C value) if the full grid proves impractical --
    but that IS a methodological change from the existing project, so
    flag it rather than doing it silently (master-prompt section 25/28).
  - Nothing stops you from running cells in separate batches (e.g. one
    per --users value) across multiple sessions; --resume-style logic
    is now supported via --resume (keys on scenario tag + beta + C, and
    reuses the seed saved in <out>.run.json).
"""

import argparse
import csv
import json
import os
import random
import secrets
import subprocess
import sys
import time
import zlib
import pandas as pd
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

BETA_VALUES = [round(0.10 + 0.05 * i, 2) for i in range(16)]   # 0.10 .. 0.85
C_VALUES = [round(0.05 + 0.05 * i, 2) for i in range(9)]       # 0.05 .. 0.45
MAX_USERS = 10
MAX_LINKS = 10   # was 5; --max-links-out 5 reproduces the old 5x5 column layout
BASELINE = (0.7, 0.4)  # default CUBIC (beta, C) used as the baseline in the analysis

# --preset 12h: all 100 cells, 1 scenario/cell, all 16 beta, 6 of the 9 C values.
# Chosen on the existing 5x5 results: this C subset keeps the baseline and loses only
# ~0.006 utility vs the full grid's per-scenario optimum (same optimum in 82% of scenarios),
# far less than thinning beta or other C subsets. 100 x 1 x 96 = 9,600 runs.
PRESET_12H_C = [0.05, 0.15, 0.25, 0.35, 0.40, 0.45]
# --preset 6h: same, but C in {0.05, 0.20, 0.40} -> 48/scenario, 4,800 runs. Best 3-value C subset on
# the 5x5 results (mean utility loss 0.012 vs full grid, ~1% of the best-vs-median gap); keeps baseline.
PRESET_6H_C = [0.05, 0.20, 0.40]
# --preset deep: paper run. 5 networks per cell (500 networks), same 48-pair grid as 6h,
# random flow start offsets (U(0, 1 s), one draw per network shared by all its pairs),
# no deadline. 500 x 48 = 24,000 runs (~5x the 6h run). Stop/continue any time with --resume.
PRESETS = {"12h": {"c": PRESET_12H_C, "deadline": 12.0, "timeout_cap": 600.0, "spc": 1},
           "6h": {"c": PRESET_6H_C, "deadline": 6.0, "timeout_cap": 300.0, "spc": 1},
           "deep": {"c": PRESET_6H_C, "deadline": None, "timeout_cap": 300.0, "spc": 5,
                    "jitter": 1.0}}

# Runtime model fitted on 12 measured 60 s runs (2-core sandbox, 2 in parallel, R^2=0.89):
#   seconds/run ~= RUNTIME_COEF * bottleneck_mbps * (n_links + 2)
# Re-calibrate on your machine with tests/measure_runtime.py and pass --est-coef.
RUNTIME_COEF = 0.113

# Canary for the ns-3 TcpCubic hang (see ns3-patch/tcp-cubic-delta-guard.patch): with Beta <= 0.2
# and a 1-2 segment window, TcpCubic::Update's TCP-friendliness loop never terminates on unpatched
# ns-3. This case hangs within 15 simulated seconds on unpatched ns-3.43 and finishes in seconds when
# patched. All 281 rows missing from the old 5x5 dataset are beta 0.10/0.15/0.20 -- this bug.
CANARY = {"scenario_id": "canary", "n_users": 2, "n_links": 4,
          "links": [{"cap": 5.47, "delay": 2.24, "buffer": 11, "loss": 0.0},
                    {"cap": 117.32, "delay": 2.24, "buffer": 174, "loss": 0.0},
                    {"cap": 3.4, "delay": 2.24, "buffer": 7, "loss": 0.0},
                    {"cap": 30.85, "delay": 2.24, "buffer": 59, "loss": 0.0}]}


def cubic_guard_ok(exe_path, timeout_s=90):
    """True if the low-beta canary finishes (ns-3 patched / unaffected); False if it hangs."""
    args = [str(exe_path), "--nUsers=2", "--nLinks=4"]
    for i, lk in enumerate(CANARY["links"], 1):
        args += [f"--cap{i}={lk['cap']}", f"--delay{i}={lk['delay']}", f"--buffer{i}={lk['buffer']}",
                 f"--loss{i}=0"]
    args += ["--beta=0.1", "--cubicC=0.05", "--simTime=15", "--tag=canary"]
    try:
        r = subprocess.run(args, capture_output=True, text=True, timeout=timeout_s)
        return r.returncode == 0
    except subprocess.TimeoutExpired:
        return False


def make_csv_header(max_links_out=MAX_LINKS):
    return (
        ["scenario_id", "n_users", "n_links"]
        + [f"{p}{i}" for i in range(1, max_links_out + 1) for p in ["cap", "delay", "buffer", "loss"]]
        + ["beta", "cubic_c", "aggregate_throughput_mbps", "per_user_throughput_mbps",
           "jains_fairness_index", "rtt_mean_ms", "rtt_min_ms", "loss_events_per_sec",
           "loss_packet_ratio", "bottleneck_capacity_mbps", "jitter_mean_ms", "availability",
           "retransmission_rate", "per_link_loss_events"]
    )


CSV_HEADER = make_csv_header(MAX_LINKS)
# NOTE: the columns above are grouped cap1,delay1,buffer1,loss1,cap2,delay2,...
# which matches the .cc's own print order (see its final std::cout block).


def sample_scenario(rng, n_links, capacity_pool, rtt_pool, max_capacity_mbps):
    rtt_total_ms = rng.choice(rtt_pool) if rtt_pool else rng.uniform(5, 200)
    per_link_delay_ms = round(rtt_total_ms / (2.0 * n_links), 2)  # split round-trip evenly across hops

    links = []
    for _ in range(n_links):
        capacity_mbps = round(rng.choice(capacity_pool), 2)
        if rng.random() < 0.7:
            buffer_ms = rng.uniform(15, 30)
        else:
            buffer_ms = rng.uniform(100, 900)
        segment_bytes = 1460
        buffer_pkts = int((buffer_ms / 1000.0) * (capacity_mbps * 1e6) / (8 * segment_bytes))
        buffer_pkts = max(4, min(2000, buffer_pkts))
        links.append({"cap": capacity_mbps, "delay": per_link_delay_ms, "buffer": buffer_pkts, "loss": 0.0})
    return links


_POOL_CACHE = {}


def load_pools(capacity_csv, rtt_csv, max_capacity_mbps):
    """Read the capacity/RTT pools once per run instead of once per cell (100 cells
    at 10x10). Same pools, same order, as the per-cell reads they replace."""
    key = (capacity_csv, rtt_csv, max_capacity_mbps)
    if key not in _POOL_CACHE:
        _POOL_CACHE[key] = _load_pools_uncached(capacity_csv, rtt_csv, max_capacity_mbps)
    return _POOL_CACHE[key]


def sample_all_scenarios(n_users, n_links, n_scenarios, seed, capacity_csv, rtt_csv, max_capacity_mbps):
    # Per-cell stream, unchanged from the 5x5 driver so old cells reproduce exactly.
    # n_users*10 + n_links is unique for 1..10 x 1..10 (values 11..110 < 1000).
    rng = random.Random(seed * 1000 + n_users * 10 + n_links)
    capacity_pool, rtt_pool = load_pools(capacity_csv, rtt_csv, max_capacity_mbps)
    scenarios = []
    for i in range(n_scenarios):
        links = sample_scenario(rng, n_links, capacity_pool, rtt_pool, max_capacity_mbps)
        scenarios.append({"scenario_id": i, "n_users": n_users, "n_links": n_links, "links": links})
    return scenarios


def _load_pools_uncached(capacity_csv, rtt_csv, max_capacity_mbps):
    cap_df = pd.read_csv(capacity_csv)
    capacity_pool = cap_df.loc[cap_df["capacity_mbps"] <= max_capacity_mbps, "capacity_mbps"].tolist()
    if not capacity_pool:
        raise ValueError(f"No capacity samples <= {max_capacity_mbps} Mbps in {capacity_csv}")

    rtt_pool = None
    if rtt_csv is not None:
        rtt_df = pd.read_csv(rtt_csv)
        lat_cols = [c for c in ["latency_m1", "latency_m2", "latency_m3", "latency_m4"] if c in rtt_df.columns]
        if lat_cols:
            def _min_positive(row):
                vals = [row[c] for c in lat_cols if row[c] > 0]
                return min(vals) if vals else None
            rtt_pool = rtt_df[lat_cols].apply(_min_positive, axis=1).dropna().tolist()
        else:
            rtt_col = "base_rtt" if "base_rtt" in rtt_df.columns else rtt_df.columns[0]
            rtt_pool = rtt_df[rtt_col].dropna()
            rtt_pool = rtt_pool[rtt_pool > 0].tolist()
    return capacity_pool, rtt_pool


def scenario_tag(scenario):
    return f"u{scenario['n_users']}_l{scenario['n_links']}_s{scenario['scenario_id']}"


def run_one(ns3_root, exe_path, scenario, beta, c, sim_time, max_links_out=MAX_LINKS,
            timeout_cap_s=None, start_jitter=0.0):
    tag = scenario_tag(scenario)
    args = [str(exe_path), f"--nUsers={scenario['n_users']}", f"--nLinks={scenario['n_links']}"]
    for idx, link in enumerate(scenario["links"], start=1):
        args += [f"--cap{idx}={link['cap']}", f"--delay{idx}={link['delay']}",
                 f"--buffer{idx}={link['buffer']}", f"--loss{idx}={link['loss']}"]
    args += [f"--beta={beta}", f"--cubicC={c}", f"--simTime={sim_time}", f"--tag={tag}",
             f"--maxLinksOut={max_links_out}"]
    if start_jitter > 0:
        args += [f"--startJitter={start_jitter}", f"--runSeed={scenario['run_seed']}"]
    expected_cols = len(make_csv_header(max_links_out))

    baseline_capacity_mbps = 100.0
    baseline_timeout_s = 90.0
    max_cap_in_scenario = max(l["cap"] for l in scenario["links"])
    scale = max(1.0, (max_cap_in_scenario / baseline_capacity_mbps) ** 2)
    scale *= max(1.0, scenario["n_users"] / 2.0)  # more concurrent flows = more per-run bookkeeping
    CONTENTION_FACTOR = 3.0
    timeout_s = min(2400.0, baseline_timeout_s * scale * CONTENTION_FACTOR)
    if timeout_cap_s:
        timeout_s = min(timeout_s, timeout_cap_s)

    try:
        result = subprocess.run(args, capture_output=True, text=True, timeout=timeout_s, cwd=ns3_root)
    except subprocess.TimeoutExpired:
        sys.stderr.write(f"[timeout] {tag} beta={beta} c={c} exceeded {timeout_s:.0f}s\n")
        return None
    line = result.stdout.strip().splitlines()[-1] if result.stdout.strip() else ""
    parts = line.split(",")
    if len(parts) != expected_cols:
        sys.stderr.write(f"[warn] unexpected output for {tag} beta={beta} c={c}: "
                          f"{result.stdout!r} {result.stderr[-300:]!r}\n")
        return None
    return parts


def timed_run_one(*a, **kw):
    t = time.time()
    row = run_one(*a, **kw)
    return row, time.time() - t


def find_built_binary(ns3_root: Path) -> Path:
    name = "multi-user-multi-link-cubic-generalized"
    candidates = (list(ns3_root.glob(f"build/scratch/ns3-dev-{name}-*"))
                  # release builds are named e.g. ns3.43-<name>-optimized / -default
                  + list(ns3_root.glob(f"build/scratch/ns3*-{name}-*"))
                  + list(ns3_root.glob(f"build/scratch/{name}"))
                  + list(ns3_root.glob(f"cmake-cache/scratch/{name}")))
    for c in candidates:
        if c.is_file():
            return c
    raise FileNotFoundError(
        "Could not find the built binary under {}/build/scratch/. Did you copy "
        "{}.cc into scratch/ and run ./ns3 build?".format(ns3_root, name))


def manifest_path(out_path: Path) -> Path:
    return out_path.with_name(out_path.name + ".run.json")


def scenarios_path(out_path: Path) -> Path:
    return out_path.with_name(out_path.name + ".scenarios.json")


# Settings that define WHICH scenarios/jobs exist; a resumed run must match them.
MANIFEST_KEYS = ["seed", "users", "links", "scenarios_per_cell", "max_capacity_mbps",
                 "sim_time", "max_links_out", "capacity_csv", "rtt_csv", "beta_values", "c_values",
                 "start_jitter"]


def estimate_hours(scenarios, n_grid, workers, coef=RUNTIME_COEF):
    secs = sum(coef * min(l["cap"] for l in sc["links"]) * (sc["n_links"] + 2) for sc in scenarios)
    return secs * n_grid / max(1, workers) / 3600


def build_all_scenarios(users, links, scenarios_per_cell, seed, capacity_csv, rtt_csv, max_capacity_mbps):
    all_scenarios = []
    for n_users in users:
        for n_links in links:
            all_scenarios += sample_all_scenarios(
                n_users, n_links, scenarios_per_cell, seed,
                capacity_csv, rtt_csv, max_capacity_mbps)
    return all_scenarios


def network_run_seed(seed, tag):
    """Stable per-network ns-3 run number: every (beta, C) of one network gets the same
    flow start offsets (fair comparison between pairs); different networks get different ones."""
    return zlib.crc32(f"{seed}:{tag}".encode()) % (2**31 - 2) + 1


def job_key(tag, beta, c):
    return (tag, round(float(beta), 4), round(float(c), 4))


def read_completed_keys(out_path: Path, header):
    keys = set()
    with out_path.open(newline="") as f:
        reader = csv.reader(f)
        existing_header = next(reader, None)
        if existing_header != header:
            raise SystemExit(f"[error] {out_path} has a different header than this run expects "
                             f"({len(existing_header or [])} vs {len(header)} columns); "
                             "check --max-links-out or use a new --out.")
        bi, ci = header.index("beta"), header.index("cubic_c")
        for row in reader:
            if len(row) != len(header):
                continue  # partial line from an interrupted write
            try:
                keys.add(job_key(row[0], row[bi], row[ci]))
            except ValueError:
                continue
    return keys


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ns3-root", help="Required unless --dry-run")
    ap.add_argument("--scenarios-per-cell", type=int, default=None,
                     help="Network scenarios sampled PER (users,links) cell (100 cells at 10x10); "
                          "default 4, or 1 with --preset 12h")
    ap.add_argument("--preset", choices=sorted(PRESETS), default=None,
                     help="all 100 cells, all 16 beta, and a C subset. deep: 5 scenarios/cell, "
                          f"C={PRESET_6H_C}, random flow starts, no deadline (24,000 runs). "
                          "12h/6h: 1 scenario/cell. "
                          f"12h: C={PRESET_12H_C} (9,600 runs, deadline 12 h); "
                          f"6h: C={PRESET_6H_C} (4,800 runs, deadline 6 h)")
    ap.add_argument("--beta-values", type=float, nargs="+", default=None,
                     help="Subset of the 16 beta values to run (default: all)")
    ap.add_argument("--c-values", type=float, nargs="+", default=None,
                     help="Subset of the 9 C values to run (default: all, or the preset's)")
    ap.add_argument("--deadline-hours", type=float, default=None,
                     help="Stop starting new simulations after this many hours (in-flight runs "
                          "finish and are saved); continue later with --resume")
    ap.add_argument("--run-timeout-cap", type=float, default=None,
                     help="Upper bound (s) on the per-run timeout from the original formula "
                          "(max 2400 s); --preset 12h uses 600")
    ap.add_argument("--skip-ns3-check", action="store_true",
                     help="Do not run the TcpCubic hang canary before the sweep")
    ap.add_argument("--est-coef", type=float, default=RUNTIME_COEF,
                     help="Runtime model coefficient (s per Mbps-hop); calibrate with tests/measure_runtime.py")
    ap.add_argument("--start-jitter", type=float, default=None,
                     help="Each flow starts at 0.1 s + U(0, J) s, one draw per network (default 0 = "
                          "synchronized start as before; --preset deep uses 1.0)")
    ap.add_argument("--out", default="multi_user_multi_link_10x10.csv")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--sim-time", type=float, default=60.0)
    ap.add_argument("--seed", type=int, default=None,
                     help="Base seed; each cell derives its own sub-seed from this. "
                          "Omit to draw a random seed (printed and saved to <out>.run.json). "
                          "The old 5x5 driver's default was 100.")
    ap.add_argument("--capacity-csv", default="cleaned_capacity_mbps.csv")
    ap.add_argument("--rtt-csv", default="LearningDataset_RTT_RipeAtlasEU.csv")
    ap.add_argument("--max-capacity-mbps", type=float, default=200.0,
                     help="Lower than the single-topology stages' 250 by default -- more concurrent "
                          "flows/links means more per-run cost; raise if your machine can take it.")
    ap.add_argument("--users", type=int, nargs="+", default=list(range(1, MAX_USERS + 1)))
    ap.add_argument("--links", type=int, nargs="+", default=list(range(1, MAX_LINKS + 1)))
    ap.add_argument("--max-links-out", type=int, default=MAX_LINKS,
                     help="Link column groups in the CSV (10 by default; 5 = old 5x5 layout, "
                          "only valid when every --links value <= 5)")
    ap.add_argument("--resume", action="store_true",
                     help="Append to an existing --out, skipping (scenario, beta, C) rows already "
                          "present; reuses the seed saved in <out>.run.json")
    ap.add_argument("--overwrite", action="store_true", help="Allow replacing an existing --out")
    ap.add_argument("--dry-run", action="store_true",
                     help="Generate scenarios, print the experiment size and exit without running ns-3")
    ap.add_argument("--est-sec-per-run", type=float, default=None,
                     help="Optional measured seconds per simulation, to print a wall-clock estimate")
    args = ap.parse_args()

    # ---- presets / grid selection ----
    if args.preset:
        pr = PRESETS[args.preset]
        if args.scenarios_per_cell is None:
            args.scenarios_per_cell = pr["spc"]
        if args.start_jitter is None:
            args.start_jitter = pr.get("jitter", 0.0)
        if args.c_values is None:
            args.c_values = list(pr["c"])
        if args.deadline_hours is None:
            args.deadline_hours = pr["deadline"]
        if args.run_timeout_cap is None:
            args.run_timeout_cap = pr["timeout_cap"]
    if args.scenarios_per_cell is None:
        args.scenarios_per_cell = 4
    if args.start_jitter is None:
        args.start_jitter = 0.0
    beta_values = sorted({round(b, 2) for b in (args.beta_values or BETA_VALUES)})
    c_values = sorted({round(c, 2) for c in (args.c_values or C_VALUES)})
    if not set(beta_values) <= set(BETA_VALUES) or not set(c_values) <= set(C_VALUES):
        ap.error(f"--beta-values/--c-values must be subsets of the existing grid "
                 f"beta={BETA_VALUES} C={C_VALUES}")
    if BASELINE[0] not in beta_values or BASELINE[1] not in c_values:
        print(f"[warn] baseline (beta, C) = {BASELINE} is not in the selected grid", flush=True)

    # ---- validate topology ranges ----
    for name, vals, hi in (("--users", args.users, MAX_USERS), ("--links", args.links, MAX_LINKS)):
        bad = [v for v in vals if v < 1 or v > hi]
        if bad:
            ap.error(f"{name} values must be in 1..{hi}; got {bad}")
    if not 1 <= args.max_links_out <= MAX_LINKS or max(args.links) > args.max_links_out:
        ap.error(f"--max-links-out must be in max(--links)..{MAX_LINKS}")
    if not args.dry_run and not args.ns3_root:
        ap.error("--ns3-root is required unless --dry-run")

    out_path = Path(args.out)
    man_path = manifest_path(out_path)
    header = make_csv_header(args.max_links_out)

    # ---- seed: explicit > saved manifest (resume) > fresh random ----
    old_manifest = None
    if args.resume and man_path.exists():
        old_manifest = json.loads(man_path.read_text())
    if args.seed is not None:
        seed, seed_source = args.seed, "user (--seed)"
    elif old_manifest is not None:
        seed, seed_source = int(old_manifest["seed"]), f"resumed from {man_path}"
    else:
        seed, seed_source = secrets.randbelow(2**31 - 1) + 1, "random"
    print(f"Effective seed: {seed}  [{seed_source}]", flush=True)

    settings = {"seed": seed, "users": args.users, "links": args.links,
                "scenarios_per_cell": args.scenarios_per_cell,
                "max_capacity_mbps": args.max_capacity_mbps, "sim_time": args.sim_time,
                "max_links_out": args.max_links_out,
                "capacity_csv": args.capacity_csv, "rtt_csv": args.rtt_csv,
                "beta_values": beta_values, "c_values": c_values,
                "start_jitter": args.start_jitter}

    if args.resume:
        if not out_path.exists():
            print(f"[info] --resume given but {out_path} does not exist; starting a new run.")
        elif old_manifest is None:
            if args.seed is None:
                raise SystemExit(f"[error] cannot resume: {man_path} not found, so the original seed is "
                                 "unknown. Pass the original --seed explicitly.")
        else:
            diffs = {k: (old_manifest.get(k), settings[k]) for k in MANIFEST_KEYS
                     if old_manifest.get(k) != settings[k]}
            if diffs:
                raise SystemExit(f"[error] resume settings differ from {man_path}: {diffs}")
    elif out_path.exists() and not args.overwrite and not args.dry_run:
        raise SystemExit(f"[error] {out_path} already exists. Use --resume to continue it, "
                         "--overwrite to replace it, or a different --out.")

    all_scenarios = build_all_scenarios(args.users, args.links, args.scenarios_per_cell, seed,
                                        args.capacity_csv, args.rtt_csv, args.max_capacity_mbps)
    for sc in all_scenarios:
        sc["run_seed"] = network_run_seed(seed, scenario_tag(sc))
    if args.start_jitter > 0:
        print(f"Random flow starts: 0.1 s + U(0, {args.start_jitter} s), one draw per network", flush=True)
    all_jobs = [(sc, b, c) for sc in all_scenarios for b in beta_values for c in c_values]
    n_grid = len(beta_values) * len(c_values)

    n_cells = len(args.users) * len(args.links)
    print(f"Cells: {len(args.users)}x{len(args.links)}={n_cells}  "
          f"Scenarios: {len(all_scenarios)} ({args.scenarios_per_cell}/cell)  "
          f"Grid: {len(beta_values)} beta x {len(c_values)} C = {n_grid}  "
          f"Total runs: {len(all_jobs)}", flush=True)
    if (beta_values, c_values) != (BETA_VALUES, C_VALUES):
        print(f"  beta={beta_values}\n  C={c_values}", flush=True)
    flows = sum(sc["n_users"] for sc in all_scenarios) * n_grid
    print(f"Simulated TCP flows across all runs: {flows} "
          f"(per-run cost grows with bottleneck capacity and hops)", flush=True)
    est = estimate_hours(all_scenarios, n_grid, args.workers, args.est_coef)
    print(f"Model estimate for these scenarios: {est:.1f} h with {args.workers} workers "
          f"(coef {args.est_coef}; calibrate on your machine with tests/measure_runtime.py)", flush=True)
    if args.deadline_hours:
        print(f"Deadline: no new simulations start after {args.deadline_hours} h"
              + ("  [WARNING: model estimate exceeds the deadline]" if est > args.deadline_hours else ""),
              flush=True)
    if args.est_sec_per_run:
        hours = len(all_jobs) * args.est_sec_per_run / max(1, args.workers) / 3600
        print(f"Wall-clock estimate: {hours:.1f} h at {args.est_sec_per_run}s/run with "
              f"{args.workers} workers", flush=True)

    if args.dry_run:
        scenarios_path(out_path).write_text(json.dumps(
            {"seed": seed, "scenarios": all_scenarios}, indent=1))
        print(f"[dry-run] scenario definitions written to {scenarios_path(out_path)}; no simulations run.")
        return

    ns3_root = Path(args.ns3_root).expanduser().resolve()
    exe_path = find_built_binary(ns3_root)
    print(f"Using binary: {exe_path}")
    if not args.skip_ns3_check:
        print("Checking ns-3 TcpCubic low-beta hang (canary run)...", flush=True)
        if not cubic_guard_ok(exe_path):
            raise SystemExit(
                "[error] the canary simulation hung: this ns-3 build has the TcpCubic low-beta "
                "infinite loop, so beta 0.10-0.20 runs would stall until timeout and be dropped "
                "(as happened to all 281 missing rows of the 5x5 dataset).\n"
                "Fix: cd <ns-3> && patch -p1 < ns3-patch/tcp-cubic-delta-guard.patch && ./ns3 build\n"
                "(or pass --skip-ns3-check to run anyway)")
        print("  OK: canary finished (TcpCubic guard present)", flush=True)

    done_keys = set()
    resuming = args.resume and out_path.exists()
    if resuming:
        done_keys = read_completed_keys(out_path, header)
        print(f"Resume mode: {len(done_keys)} completed runs found in {out_path}", flush=True)
    jobs = [j for j in all_jobs if job_key(scenario_tag(j[0]), j[1], j[2]) not in done_keys]
    print(f"Jobs remaining: {len(jobs)}", flush=True)

    manifest = dict(settings, seed_source=seed_source, total_runs=len(all_jobs),
                    total_scenarios=len(all_scenarios), preset=args.preset,
                    deadline_hours=args.deadline_hours, run_timeout_cap=args.run_timeout_cap,
                    binary=str(exe_path), started=time.strftime("%Y-%m-%d %H:%M:%S"),
                    reproduce=("python3 generate_multi_user_multi_link_dataset.py --seed {} "
                               "--users {} --links {} --scenarios-per-cell {} --max-capacity-mbps {} "
                               "--sim-time {} --max-links-out {} --capacity-csv {} --rtt-csv {} "
                               "--beta-values {} --c-values {} --start-jitter {}").format(
                        seed, " ".join(map(str, args.users)), " ".join(map(str, args.links)),
                        args.scenarios_per_cell, args.max_capacity_mbps, args.sim_time,
                        args.max_links_out, args.capacity_csv, args.rtt_csv,
                        " ".join(map(str, beta_values)), " ".join(map(str, c_values)),
                        args.start_jitter))
    if old_manifest:
        manifest["started"] = old_manifest.get("started", manifest["started"])
        manifest["resumed"] = old_manifest.get("resumed", []) + [time.strftime("%Y-%m-%d %H:%M:%S")]
    man_path.write_text(json.dumps(manifest, indent=1))
    scenarios_path(out_path).write_text(json.dumps({"seed": seed, "scenarios": all_scenarios}, indent=1))
    print(f"Run manifest (seed + settings): {man_path}", flush=True)

    with out_path.open("a" if resuming else "w", newline="") as f:
        if resuming:
            # make sure a partial last line from an interrupted write does not merge with new rows
            f.seek(0, os.SEEK_END)
            if f.tell() > 0:
                with out_path.open("rb") as rf:
                    rf.seek(-1, os.SEEK_END)
                    if rf.read(1) != b"\n":
                        f.write("\n")
        writer = csv.writer(f)
        if not resuming:
            writer.writerow(header)
        rt_path = out_path.with_name(out_path.name + ".runtimes.csv")
        rt_new = not rt_path.exists()
        rt_file = rt_path.open("a", newline="")
        rt_writer = csv.writer(rt_file)
        if rt_new:
            rt_writer.writerow(["scenario_id", "beta", "cubic_c", "wall_seconds", "status"])
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futures = {pool.submit(timed_run_one, ns3_root, exe_path, sc, b, c, args.sim_time,
                                   args.max_links_out, args.run_timeout_cap,
                                   args.start_jitter): (sc, b, c)
                       for sc, b, c in jobs}
            done = 0
            t0 = time.time()
            deadline_hit = False
            for fut in as_completed(futures):
                if (args.deadline_hours and not deadline_hit
                        and time.time() - t0 > args.deadline_hours * 3600):
                    deadline_hit = True
                    n_cancel = sum(f2.cancel() for f2 in futures)
                    print(f"[deadline] {args.deadline_hours} h reached: cancelled {n_cancel} queued runs; "
                          "letting in-flight runs finish. Continue later with --resume.", flush=True)
                if fut.cancelled():
                    continue
                row, secs = fut.result()
                sc_, b_, c_ = futures[fut]
                rt_writer.writerow([scenario_tag(sc_), b_, c_, f"{secs:.2f}", "ok" if row else "failed"])
                rt_file.flush()
                if row is not None:
                    writer.writerow(row)
                    f.flush()
                    os.fsync(f.fileno())
                done += 1
                if done % 100 == 0 or done == len(jobs):
                    el = time.time() - t0
                    eta = el / done * (len(jobs) - done)
                    print(f"  {done}/{len(jobs)} runs complete  elapsed {el / 3600:.2f} h  "
                          f"ETA {eta / 3600:.2f} h", flush=True)

        rt_file.close()
    print(f"Done. Dataset written to {out_path}  (seed {seed}); per-run wall times in {rt_path}")

    counts = {}
    with out_path.open() as f:
        reader = csv.DictReader(f)
        for row in reader:
            counts[row["scenario_id"]] = counts.get(row["scenario_id"], 0) + 1
    expected = n_grid
    incomplete = {scenario_tag(sc): counts.get(scenario_tag(sc), 0) for sc in all_scenarios
                  if counts.get(scenario_tag(sc), 0) < expected}
    print(f"\n{len(all_scenarios) - len(incomplete)}/{len(all_scenarios)} scenarios complete "
          f"({expected} rows each).")
    if incomplete:
        print(f"[warn] {len(incomplete)} scenario(s) incomplete -- rerun with --resume to retry:")
        for k, n in sorted(incomplete.items()):
            print(f"  {k}: {n}/{expected}")
    else:
        print("All scenarios completed with full grids.")


if __name__ == "__main__":
    main()
