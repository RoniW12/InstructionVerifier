# Runs the TeachBack pilot on this PC: sample records, generate texts, verify, build rows.
# Everything it prints goes to Data\pilot\run-<date>-<time>.log
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$Code = Join-Path $Root "Code"
$LogDir = Join-Path $Root "Data\pilot"
New-Item -ItemType Directory -Force -Path $LogDir | Out-Null
$Log = Join-Path $LogDir ("run-" + (Get-Date -Format "yyyyMMdd-HHmm") + ".log")
Start-Transcript -Path $Log | Out-Null
try {
    # 1. Keys come from .env (KEY=VALUE per line), because a scheduled task does not see $env: values set in a window.
    $EnvFile = Join-Path $Root ".env"
    if (Test-Path $EnvFile) {
        Get-Content $EnvFile | Where-Object { $_ -match '^\s*([A-Z_]+)\s*=\s*(.+?)\s*$' } | ForEach-Object {
            [Environment]::SetEnvironmentVariable($Matches[1], $Matches[2].Trim('"'), "Process") }
    }
    if (-not $env:AZURE_OPENAI_API_KEY) { throw "AZURE_OPENAI_API_KEY is not set. Copy .env.example to .env and fill it in." }

    # 2. Python environment (Python 3.10+; created on first run, packages kept up to date)
    $Py = Join-Path $Code ".venv\Scripts\python.exe"
    if (-not (Test-Path $Py)) {
        $Base = Join-Path $env:LOCALAPPDATA "Programs\Python\Python311\python.exe"
        if (-not (Test-Path $Base)) { $Base = "python" }
        Write-Host "Creating the Python environment with $Base ..."
        & $Base -m venv (Join-Path $Code ".venv")
    }
    & $Py -m pip install -q -r (Join-Path $Code "requirements.txt")
    Set-Location $Code

    # 3. Does the generator answer? (Azure gpt-5-mini, see Code\configs\gen.yaml)
    & $Py -m data_gen.check_models generator
    if ($LASTEXITCODE) { throw "The generator did not answer. Check the key in .env and models.generator in Code\configs\gen.yaml." }

    # 4. Is the local verifier (Qwen) running? If not, generate now and verify later.
    $VerifyFlag = @()
    & $Py -m data_gen.check_models verifier
    if ($LASTEXITCODE) {
        Write-Host "Verifier not reachable. Generating without verification."
        Write-Host "Later, with the verifier running: python -m data_gen.generate --pilot --verify-only; python -m data_gen.build_rows --pilot"
        $VerifyFlag = @("--no-verify")
    }

    # 5. The pilot
    & $Py -m pytest -q;                              if ($LASTEXITCODE) { throw "tests failed" }
    & $Py -m data_gen.sample_records --pilot;        if ($LASTEXITCODE) { throw "sample_records failed" }
    & $Py -m data_gen.generate --pilot @VerifyFlag;  if ($LASTEXITCODE) { throw "generate failed" }
    if ($VerifyFlag.Count -eq 0) {
        & $Py -m data_gen.build_rows --pilot;        if ($LASTEXITCODE) { throw "build_rows failed" }
    }
    Write-Host "PILOT FINISHED. Outputs in Data\pilot, EDA in Results. Log: $Log"
} catch {
    Write-Host "PILOT STOPPED: $_"
} finally {
    Stop-Transcript | Out-Null
}
