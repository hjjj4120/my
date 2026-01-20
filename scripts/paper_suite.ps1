param(
    [int]$full = 0
)

$ErrorActionPreference = "Stop"

$repoRoot = Resolve-Path (Join-Path $PSScriptRoot "..")
Set-Location $repoRoot

$episodes = 1
$episodeT = 1
if ($full -eq 1) {
    $episodes = 500
    $episodeT = 20
}

$seeds = @(0, 1, 2)
$paths = @(0, 1, 2, 3)
$methods = @(
    @{ name = "baseline"; sph = 0 },
    @{ name = "sph"; sph = 1 }
)

$python = $null
$candidates = @()
if ($Env:PAPER_PYTHON) {
    $candidates += $Env:PAPER_PYTHON
}
if ($Env:CONDA_PREFIX) {
    $candidates += Join-Path $Env:CONDA_PREFIX "python.exe"
}
try {
    $candidates += (Get-Command python).Path
} catch {}
try {
    $candidates += (where.exe python)
} catch {}
$candidates = $candidates | Where-Object { $_ -and (Test-Path $_) } | Select-Object -Unique

foreach ($candidate in $candidates) {
    & $candidate -c "import sys; print(sys.executable); import torch, scipy; print('torch', torch.__version__); print('scipy', scipy.__version__)"
    if ($LASTEXITCODE -eq 0) {
        $python = $candidate
        break
    }
}

if (-not $python) {
    throw "Python environment missing torch/scipy"
}

foreach ($method in $methods) {
    foreach ($seed in $seeds) {
        foreach ($pathId in $paths) {
            $runDir = Join-Path $repoRoot ("results\\paper\\runs\\{0}\\seed_{1}\\path_{2}" -f $method.name, $seed, $pathId)
            New-Item -ItemType Directory -Force -Path $runDir | Out-Null

            & $python train_ppo.py --episodes $episodes --seed $seed --rho 0 `
                --run_dir $runDir --sph $method.sph --np_eco 10 --np_pro 30 `
                --path_id $pathId --path_seed 0 --scenario_seed 123 `
                --scenario_train_set 3 --scenario_eval_set 1 --eval_freq 1 --episode_T $episodeT `
                --rho_min 0 --rho_max 0.02 --x0_noise_std 0.05
            if ($LASTEXITCODE -ne 0) {
                throw "train_ppo.py failed for $($method.name) seed $seed path $pathId"
            }

            $pyCode = @"
import csv
import json
import math
import os
import glob
from scipy.io import loadmat

run_dir = r"""$runDir"""
method = r"""$($method.name)"""
seed = $seed
path_id = $pathId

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
    "method": method,
    "seed": int(seed),
    "path_id": int(last.get("path_id", path_id)),
    "split": last.get("split", ""),
    "scenario_id": int(last.get("scenario_id", 0)),
    "Empc": float(last["Evaluation Jmpc"]),
    "action_freq": float(last["action_freq"]),
    "tracking_rmse": float(rmse),
    "mean_solve_time_ms": float(last.get("mean_solve_time_ms", 0.0)),
    "p95_solve_time_ms": float(last.get("p95_solve_time_ms", 0.0)),
    "solve_fail_rate": float(last.get("solve_fail_rate", 0.0)),
}
if "freq_hold" in last:
    summary["freq_hold"] = float(last.get("freq_hold", 0.0))
    summary["freq_eco"] = float(last.get("freq_eco", 0.0))
    summary["freq_pro"] = float(last.get("freq_pro", 0.0))

out_path = os.path.join(run_dir, "summary.json")
with open(out_path, "w", encoding="utf-8") as f:
    json.dump(summary, f, indent=2, sort_keys=True)
print(out_path)
"@

            $pyCode | & $python -
            if ($LASTEXITCODE -ne 0) {
                throw "Failed to write summary for $($method.name) seed $seed path $pathId"
            }
        }
    }
}

& $python scripts\\collect_results.py
if ($LASTEXITCODE -ne 0) {
    throw "collect_results.py failed"
}
