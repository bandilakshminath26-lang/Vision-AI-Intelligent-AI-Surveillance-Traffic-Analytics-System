# VisionGuard AI - Windows Hardware-Aware Local Engine Installer
[CmdletBinding()]
param(
    [ValidateSet("auto", "cpu-openvino", "cuda", "amd")]
    [string]$Profile = "auto",
    [switch]$CheckOnly,
    [switch]$SkipModelDownload
)

$ErrorActionPreference = "Stop"

$RepoRoot = Split-Path -Parent $PSScriptRoot
Set-Location $RepoRoot

function Resolve-Python310Plus {
    $candidates = @("python", "python3", "py")
    foreach ($cmd in $candidates) {
        $info = Get-Command $cmd -ErrorAction SilentlyContinue
        if (-not $info) { continue }
        $argsPrefix = @()
        if ($cmd -eq "py") { $argsPrefix = @("-3") }
        try {
            & $info.Source @argsPrefix -c "import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)" 2>$null
            if ($LASTEXITCODE -eq 0) {
                $ver = & $info.Source @argsPrefix -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}')"
                return @{
                    Exe = $info.Source
                    Prefix = $argsPrefix
                    Version = ($ver | Select-Object -First 1).Trim()
                }
            }
        } catch {
            continue
        }
    }
    return $null
}

$PyInfo = Resolve-Python310Plus
if (-not $PyInfo) {
    Write-Error "Python 3.10 or newer is required (checked python, python3, py -3). Install Python 3.10+ from https://www.python.org/downloads/ and rerun."
    exit 1
}

if ($Profile -eq "auto") {
    $HasNvidia = $false
    if (Get-Command nvidia-smi -ErrorAction SilentlyContinue) {
        & nvidia-smi 2>$null | Out-Null
        if ($LASTEXITCODE -eq 0) { $HasNvidia = $true }
    }
    if ($HasNvidia) {
        $Profile = "cuda"
    } else {
        $Profile = "cpu-openvino"
    }
}

$ReqFile = Join-Path $RepoRoot "local_engine\requirements\$Profile.txt"
if (-not (Test-Path $ReqFile)) {
    Write-Error "Requirements profile not found: $ReqFile"
    exit 1
}

$VenvDir = Join-Path $RepoRoot ".venv-visionguard"
$VenvPy = Join-Path $VenvDir "Scripts\python.exe"
$VerifyScript = Join-Path $RepoRoot "scripts\verify_cloud_models.py"
$VerifyArgs = @($VerifyScript, "--strict")
if (-not $SkipModelDownload) {
    $VerifyArgs += "--download-uvh26"
}

Write-Host "[VisionGuard Installer] Python: $($PyInfo.Version) ($($PyInfo.Exe))"
Write-Host "[VisionGuard Installer] Selected profile: $Profile"
Write-Host "[VisionGuard Installer] Requirements file: $ReqFile"
if ($Profile -eq "cuda") {
    Write-Host "[VisionGuard Installer] Planned PyTorch pre-install: --index-url https://download.pytorch.org/whl/cu124 torch torchvision"
}
Write-Host "[VisionGuard Installer] Planned model verification: $($VerifyArgs -join ' ')"

if ($CheckOnly) {
    Write-Host "[VisionGuard Installer] CheckOnly mode active - no packages installed or downloaded."
    exit 0
}

if (-not (Test-Path $VenvDir)) {
    Write-Host "[1/4] Creating isolated runtime at $VenvDir ..."
    & $PyInfo.Exe @($PyInfo.Prefix) -m venv $VenvDir
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}

if (-not (Test-Path $VenvPy)) {
    Write-Error "Virtual environment Python missing at $VenvPy"
    exit 1
}

& $VenvPy -m pip install --upgrade pip
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "[2/4] Installing isolated '$Profile' runtime profile (no conflicting +cpu overwrite) ..."
if ($Profile -eq "cuda") {
    & $VenvPy -m pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cu124
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}
& $VenvPy -m pip install --no-cache-dir -r $ReqFile
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "[3/4] Verifying required production checkpoints and SHA-256 integrity ..."
& $VenvPy @VerifyArgs
if ($LASTEXITCODE -ne 0) {
    Write-Error "Required production model verification failed (exit $LASTEXITCODE). Check network access or place verified weights in models/ before launching."
    exit $LASTEXITCODE
}

Write-Host "[4/4] Install complete! Launch VisionGuard Local Engine with:"
Write-Host ("  `"{0}`" -m local_engine.launcher" -f $VenvPy)
