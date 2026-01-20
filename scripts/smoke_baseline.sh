#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_root"

results_dir="$repo_root/results/smoke_baseline"
mkdir -p "$results_dir"

run_dir="$results_dir/run_$(date +%Y%m%d_%H%M%S)"
episodes=5
seed=0
rho=0
config_name="$(basename "$run_dir")"

python train_ppo.py --episodes "$episodes" --seed "$seed" --rho "$rho" --run_dir "$run_dir"

python - <<PY
import csv
import json
import math
import os
import glob
from scipy.io import loadmat

run_dir = r"""$run_dir"""
seed = $seed
config_name = r"""$config_name"""
csv_path = os.path.join(run_dir, "train_logs.csv")
if not os.path.isfile(csv_path):
    raise SystemExit("Missing train_logs.csv at %s" % csv_path)

with open(csv_path, newline="") as f:
    rows = list(csv.DictReader(f))
if not rows:
    raise SystemExit("No rows found in %s" % csv_path)
last = rows[-1]

results_dir = os.path.join(run_dir, "results")
mats = sorted(glob.glob(os.path.join(results_dir, "ppo_results_*.mat")))
if not mats:
    raise SystemExit("No ppo_results_*.mat in %s" % results_dir)
mat = loadmat(mats[-1])
rl = mat.get("rl")
gt = mat.get("gt")
if rl is None or gt is None:
    raise SystemExit("Missing rl/gt in %s" % mats[-1])
rl = rl.squeeze()
gt = gt.squeeze()
if rl.shape[0] != gt.shape[0]:
    n = min(rl.shape[0], gt.shape[0])
    rl = rl[:n]
    gt = gt[:n]
rmse = math.sqrt(((rl - gt) ** 2).mean())

summary = {
    "Empc": float(last["Evaluation Jmpc"]),
    "Af": float(last["action_freq"]),
    "tracking_rmse": float(rmse),
    "mean_solve_time_ms": float(last.get("mean_solve_time_ms", 0.0)),
    "p95_solve_time_ms": float(last.get("p95_solve_time_ms", 0.0)),
    "solve_fail_rate": float(last.get("solve_fail_rate", 0.0)),
    "seed": int(seed),
    "config_name": config_name,
}
out_path = os.path.join(r"""$results_dir""", "summary.json")
with open(out_path, "w", encoding="utf-8") as f:
    json.dump(summary, f, indent=2, sort_keys=True)
print(out_path)
PY
