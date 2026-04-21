param(
    [string]$ProjectDir = "C:\python_workspace\CPSC440_Regime_Clustering",
    [string]$PythonBin = "C:\Users\mitch\.conda\envs\cpsc340\python.exe",

    # Light training controls
    [string]$OnlyConfigs = "baseline.yaml,pca_gmm.yaml,qda.yaml",
    [int]$NSeeds = 2,
    [int]$BaseSeed = 42,

    # Optional toggles
    [bool]$RunEval = $true,
    [bool]$BuildSummaries = $true,
    [bool]$BuildKSensitivity = $true,
    [bool]$RunQdaSmoke = $true,
    [int]$QdaSeed = 44,
    [bool]$RunTrustworthinessSmoke = $false
)

$ErrorActionPreference = "Stop"

function Run-Step {
    param(
        [string]$Title,
        [scriptblock]$Action
    )
    Write-Host ""
    Write-Host "============================================================"
    Write-Host $Title
    Write-Host "============================================================"
    & $Action
}

Set-Location $ProjectDir

Write-Host "Project: $ProjectDir"
Write-Host "Python : $PythonBin"
Write-Host "Configs: $OnlyConfigs"
Write-Host "Seeds  : n=$NSeeds base=$BaseSeed"

Run-Step "Light training run" {
    & $PythonBin -m src.run_all `
        --only $OnlyConfigs `
        --n-seeds $NSeeds `
        --base-seed $BaseSeed
}

if ($RunEval) {
    Run-Step "Evaluate all runs" {
        & $PythonBin -m src.run_evaluation --all
    }
} else {
    Write-Host "[skip] RunEval=false"
}

if ($BuildSummaries) {
    Run-Step "Build summary files" {
        & $PythonBin -m src.aggregate_eval --split --format csv --output results/summary_split.csv
        & $PythonBin -m src.aggregate_eval --format csv --output results/summary.csv
    }
} else {
    Write-Host "[skip] BuildSummaries=false"
}

if ($BuildKSensitivity) {
    Run-Step "Build k-sensitivity markdown" {
        & $PythonBin -m src.aggregate_eval --k-sensitivity --output k_sensitivity.md
    }
} else {
    Write-Host "[skip] BuildKSensitivity=false"
}

if ($RunQdaSmoke) {
    Run-Step "QDA smoke test (diagnostics)" {
        & $PythonBin -m src.run_experiment --config configs/qda.yaml --seed $QdaSeed
    }
} else {
    Write-Host "[skip] RunQdaSmoke=false"
}

if ($RunTrustworthinessSmoke) {
    Run-Step "Trustworthiness curve smoke test (headless)" {
        $py = @"
import matplotlib
matplotlib.use('Agg')
import sys
sys.path.insert(0, 'src')
from run_visualizations import plot_trustworthiness_curves
plot_trustworthiness_curves()
print('trustworthiness_curves plotted OK')
"@
        & $PythonBin -c $py
    }
} else {
    Write-Host "[skip] RunTrustworthinessSmoke=false"
}

Write-Host ""
Write-Host "Done."
Write-Host "Outputs:"
Write-Host "  results/summary.csv"
Write-Host "  results/summary_split.csv"
Write-Host "  k_sensitivity.md"