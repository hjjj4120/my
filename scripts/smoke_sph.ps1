$ErrorActionPreference = "Stop"

$repoRoot = Resolve-Path (Join-Path $PSScriptRoot "..")
Set-Location $repoRoot

$resultsDir = Join-Path $repoRoot "results\\smoke_sph"
New-Item -ItemType Directory -Force -Path $resultsDir | Out-Null

$runDir = Join-Path $resultsDir ("run_" + (Get-Date -Format "yyyyMMdd_HHmmss"))
$episodes = 5
$seed = 0
$rho = 0
$configName = Split-Path $runDir -Leaf
$npEco = 10
$npPro = 30

$python = $null
$candidates = @()
if ($Env:SMOKE_PYTHON) {
    $candidates += $Env:SMOKE_PYTHON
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
& $python train_ppo.py --episodes $episodes --seed $seed --rho $rho --run_dir $runDir --sph 1 --np_eco $npEco --np_pro $npPro
if ($LASTEXITCODE -ne 0) {
    throw "train_ppo.py failed with exit code $LASTEXITCODE"
}

$pyCode = @"
import csv
import json
import math
import os
import glob
from scipy.io import loadmat

run_dir = r"""$runDir"""
seed = $seed
config_name = r"""$configName"""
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
    "freq_hold": float(last.get("freq_hold", 0.0)),
    "freq_eco": float(last.get("freq_eco", 0.0)),
    "freq_pro": float(last.get("freq_pro", 0.0)),
    "path_id": int(last.get("path_id", 0)),
    "split": last.get("split", ""),
    "scenario_id": int(last.get("scenario_id", 0)),
    "seed": int(seed),
    "config_name": config_name,
}
out_path = os.path.join(r"""$resultsDir""", "summary.json")
with open(out_path, "w", encoding="utf-8") as f:
    json.dump(summary, f, indent=2, sort_keys=True)
print(out_path)
"@

$pyCode | & $python -
if ($LASTEXITCODE -ne 0) {
    throw "Failed to write smoke summary"
}
