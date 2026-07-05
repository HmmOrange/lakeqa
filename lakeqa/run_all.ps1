[CmdletBinding()]
param(
    [string]$Lake = "Data-Lake",
    [string]$Questions = "0.Sample_Data - Sample Data.csv",
    [string]$Workdir = ".lakeqa",
    [string]$Output = "submission.csv",
    [string]$Config = "lakeqa/config.yaml",
    [switch]$SkipInstall,
    [switch]$SkipIngest,
    [switch]$SkipEvaluate
)

$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $PSScriptRoot

function Invoke-LakeQAStep {
    param(
        [string]$Name,
        [scriptblock]$Command
    )

    Write-Host "`n==> $Name" -ForegroundColor Cyan
    & $Command
    if ($LASTEXITCODE -ne 0) {
        throw "$Name failed with exit code $LASTEXITCODE"
    }
}

Push-Location $ProjectRoot
try {
    if (-not $SkipInstall) {
        Invoke-LakeQAStep "Installing LakeQA" {
            py -m pip install -e .
        }
    }

    if (-not $SkipIngest) {
        Invoke-LakeQAStep "Indexing data lake" {
            py -m lakeqa ingest --lake $Lake --workdir $Workdir --config $Config
        }
    }

    Invoke-LakeQAStep "Answering questions" {
        py -m lakeqa answer `
            --questions $Questions `
            --lake $Lake `
            --workdir $Workdir `
            --config $Config `
            --output $Output
    }

    Invoke-LakeQAStep "Validating submission" {
        py -m lakeqa validate `
            --questions $Questions `
            --lake $Lake `
            --submission $Output
    }

    if (-not $SkipEvaluate) {
        Invoke-LakeQAStep "Evaluating sample submission" {
            py -m lakeqa evaluate `
                --questions $Questions `
                --submission $Output
        }
    }

    Write-Host "`nFull run completed: $Output" -ForegroundColor Green
}
finally {
    Pop-Location
}

