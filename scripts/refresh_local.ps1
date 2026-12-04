# Refresh the sources that block GitHub's cloud runners (data.gov.in mandi prices and wheat procurement, agriwelfare.gov.in CWWG reports,
# IMD gridded rainfall from imdpune.gov.in, the CWC weekly reservoir bulletin from rsms.cwc.gov.in)
# from this PC in India, then push them. The 6-hourly cloud job keeps these files as "last good copy".
#
# One-time setup:   setx DATA_GOV_IN_API_KEY "your-key"      (then open a new PowerShell window)
# Run by hand:      powershell -ExecutionPolicy Bypass -File scripts\refresh_local.ps1
#
# Works in its own clone under %LOCALAPPDATA% so it never touches your working copy.
# -DryRun fetches and commits in that clone but does not push.
param([switch]$DryRun)

$ErrorActionPreference = "Stop"
$Repo = "https://github.com/akashjara146-hub/harvest-resilience.git"
$Work = Join-Path $env:LOCALAPPDATA "harvest-resilience-refresh"
$Log  = Join-Path $env:LOCALAPPDATA "harvest-resilience-refresh.log"

function Write-Log($msg) {
    $line = "{0}  {1}" -f (Get-Date -Format "yyyy-MM-dd HH:mm:ss"), $msg
    Write-Host $line; Add-Content -Path $Log -Value $line
}
function Invoke-Git { & git @args; if ($LASTEXITCODE -ne 0) { throw "git $($args -join ' ') failed ($LASTEXITCODE)" } }

if (-not $env:DATA_GOV_IN_API_KEY) {
    $env:DATA_GOV_IN_API_KEY = [Environment]::GetEnvironmentVariable("DATA_GOV_IN_API_KEY", "User")
}
if (-not $env:DATA_GOV_IN_API_KEY) { Write-Log "DATA_GOV_IN_API_KEY is not set (run: setx DATA_GOV_IN_API_KEY `"your-key`")"; exit 1 }

$env:GIT_LFS_SKIP_SMUDGE = "1"   # the 17 MB training CSV is not needed for fetching
if (-not (Test-Path (Join-Path $Work ".git"))) {
    Write-Log "cloning into $Work"
    Invoke-Git clone -q $Repo $Work
}
Set-Location $Work
& git config user.name "local refresh (India)"
& git config user.email "bot@users.noreply.github.com"

# imdlib and pdfplumber live in their own venv (not under AppData\Local: Microsoft Store Python redirects writes there)
$Venv = Join-Path $env:USERPROFILE ".venvs\harvest-resilience"
$VenvPy = Join-Path $Venv "Scripts\python.exe"

for ($try = 1; $try -le 3; $try++) {
    try {
        # start from the newest remote state each attempt (this clone holds no work of its own)
        Invoke-Git fetch -q origin main
        Invoke-Git reset -q --hard origin/main

        $out = & python fetch/run.py mandi reports wheat 2>&1
        if ($LASTEXITCODE -ne 0) { throw "fetch failed: $out" }
        Write-Log ("fetch: " + (($out | Out-String).Trim() -replace "\r?\n", " | "))

        # IMD gridded rainfall needs imdlib: keep it in its own venv (baseline cache: %USERPROFILE%\.cache\harvest-imd)
        try {
            $ErrorActionPreference = "Continue"   # pip/imdlib write progress to stderr; that is not a failure
            $Py = $VenvPy
            if (-not (Test-Path $Py)) { Write-Log "creating venv for imdlib and pdfplumber"; & python -m venv $Venv }
            & $Py -c "import imdlib" 2>$null
            if ($LASTEXITCODE -ne 0) { & $Py -m pip install -q --disable-pip-version-check imdlib 2>&1 | Out-Null }
            $imd = & $Py fetch/imd_rain.py 2>&1 | Where-Object { $_ -match "^imd " }
            Write-Log ("fetch: " + (($imd | Out-String).Trim()))
            # district seasonal rainfall for the ML model: changes only when IMD publishes a new archive year
            $rf = & $Py scripts/build_rain_features.py 2>&1 | Where-Object { $_ -match "^wrote|^IMD" } | Select-Object -Last 1
            Write-Log ("rain features: " + (($rf | Out-String).Trim()))
        } catch { Write-Log "imd step skipped: $_" } finally { $ErrorActionPreference = "Stop" }

        # CWC weekly reservoir storage (PDF bulletin, read with pdfplumber in the same venv)
        try {
            $ErrorActionPreference = "Continue"
            $Py = $VenvPy
            if (-not (Test-Path $Py)) { Write-Log "creating venv for imdlib and pdfplumber"; & python -m venv $Venv }
            & $Py -c "import pdfplumber" 2>$null
            if ($LASTEXITCODE -ne 0) { & $Py -m pip install -q --disable-pip-version-check pdfplumber 2>&1 | Out-Null }
            $cwc = & $Py fetch/cwc.py 2>&1 | Where-Object { $_ -match "^cwc " }
            Write-Log ("fetch: " + (($cwc | Out-String).Trim()))
        } catch { Write-Log "cwc step skipped: $_" } finally { $ErrorActionPreference = "Stop" }

        Invoke-Git add site/data data/derived
        & git diff --cached --quiet
        if ($LASTEXITCODE -eq 0) { Write-Log "no changes to push"; exit 0 }
        Invoke-Git commit -q -m ("local refresh mandi+reports+wheat+imd+cwc " + (Get-Date).ToUniversalTime().ToString("yyyy-MM-ddTHH:mm:ssZ"))
        if ($DryRun) { Write-Log "dry run: committed locally, not pushed"; & git show --stat --oneline HEAD; exit 0 }
        Invoke-Git push -q origin HEAD:main
        Write-Log "pushed"
        exit 0
    } catch {
        Write-Log "attempt $try failed: $_"
        Start-Sleep -Seconds (20 * $try)
    }
}
exit 1
