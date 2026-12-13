<#
.SYNOPSIS
  Builds the LOFOP Studio Windows installer: venv -> CUDA PyTorch -> app ->
  PyInstaller folder -> self-test -> Inno Setup installer.

.EXAMPLE
  powershell -ExecutionPolicy Bypass -File packaging\build_windows.ps1
  powershell -ExecutionPolicy Bypass -File packaging\build_windows.ps1 -Cuda cu126 -Python 3.12
  powershell -ExecutionPolicy Bypass -File packaging\build_windows.ps1 -SkipInstaller

.NOTES
  Run from the repository root (the folder with pyproject.toml). Needs Python
  3.10-3.12 (py launcher), Inno Setup 6 for the installer step, ~15 GB of free
  disk, and internet access for the packages.
#>
param(
    [string]$Python = "3.12",          # py launcher version
    [string]$Cuda = "cu124",           # PyTorch wheel index: cu118, cu121, cu124, cu126 ...
    [string]$Venv = ".build-venv",
    [switch]$SkipInstaller,            # stop after the PyInstaller folder
    [switch]$Reuse                     # keep an existing venv (faster rebuilds)
)

$ErrorActionPreference = "Stop"
Set-StrictMode -Version Latest

function Step($text) { Write-Host "`n==> $text" -ForegroundColor Cyan }
function Run {
    param([string]$Exe, [Parameter(ValueFromRemainingArguments = $true)][string[]]$Arguments)
    & $Exe @Arguments
    if ($LASTEXITCODE -ne 0) { throw "failed ($LASTEXITCODE): $Exe $($Arguments -join ' ')" }
}

if (-not (Test-Path "pyproject.toml")) { throw "Run this from the repository root." }

# 1. a clean virtual environment -------------------------------------------------------
if ((Test-Path $Venv) -and -not $Reuse) {
    Step "Removing the old $Venv"
    Remove-Item -Recurse -Force $Venv
}
if (-not (Test-Path $Venv)) {
    Step "Creating $Venv with Python $Python"
    Run py "-$Python" -m venv $Venv
}
$Py = Join-Path $Venv "Scripts\python.exe"
Run $Py -m pip install --upgrade pip wheel setuptools

# 2. PyTorch with CUDA first, so nothing later pulls the CPU-only wheel -----------------
Step "Installing PyTorch ($Cuda)"
Run $Py -m pip install torch torchvision --index-url "https://download.pytorch.org/whl/$Cuda"
Run $Py -c "import torch, sys; v = torch.version.cuda; print('torch', torch.__version__, 'CUDA', v); sys.exit(0 if v else 'this is a CPU-only PyTorch build')"

# 3. LOFOP, the app and PyInstaller ----------------------------------------------------
Step "Installing LOFOP, the app and PyInstaller"
Run $Py -m pip install --upgrade lofop
Run $Py -m pip install . "pyinstaller>=6.10"
Run $Py -c "import torch; assert torch.version.cuda, 'PyTorch was replaced by a CPU-only build'"
$Version = (& $Py -c "import lmg; print(lmg.__version__)").Trim()
Write-Host "App version $Version"

# 4. the one-folder app -----------------------------------------------------------------
Step "Building dist\LOFOP-Studio with PyInstaller"
Run (Join-Path $Venv "Scripts\pyinstaller.exe") --noconfirm --clean packaging\lofop-studio.spec
$Exe = "dist\LOFOP-Studio\LOFOP-Studio.exe"
if (-not (Test-Path $Exe)) { throw "PyInstaller did not produce $Exe" }

# 5. self-test the frozen app: window, GPU probe, worker process ------------------------
Step "Self-testing $Exe"
$Report = Join-Path (Resolve-Path "dist") "self-test.json"
if (Test-Path $Report) { Remove-Item $Report }
$proc = Start-Process -FilePath $Exe -ArgumentList "--self-test", "`"$Report`"" -Wait -PassThru
if (-not (Test-Path $Report)) { throw "the self-test wrote no report (exit code $($proc.ExitCode))" }
$result = Get-Content $Report -Raw | ConvertFrom-Json
Get-Content $Report
if (-not $result.ok) { throw "self-test failed: $($result.error)" }
if (-not $result.gpu.cuda) {
    Write-Warning "No CUDA GPU on this build machine: the app works, but training stays disabled here."
}

# 6. the installer -----------------------------------------------------------------------
if ($SkipInstaller) { Write-Host "`nDone: $Exe"; exit 0 }
Step "Compiling the installer with Inno Setup"
$Iscc = (Get-Command iscc.exe -ErrorAction SilentlyContinue).Source
if (-not $Iscc) {
    foreach ($candidate in @("${env:ProgramFiles(x86)}\Inno Setup 6\ISCC.exe",
                             "$env:ProgramFiles\Inno Setup 6\ISCC.exe",
                             "$env:LOCALAPPDATA\Programs\Inno Setup 6\ISCC.exe")) {
        if (Test-Path $candidate) { $Iscc = $candidate; break }
    }
}
if (-not $Iscc) { throw "Inno Setup 6 (ISCC.exe) not found: install it from https://jrsoftware.org/isdl.php" }
Run $Iscc "/DAppVersion=$Version" packaging\installer.iss

Write-Host "`nDone. Ship everything in dist\installer\ together:" -ForegroundColor Green
Get-ChildItem dist\installer | Format-Table Name, @{n = "Size (MB)"; e = { [math]::Round($_.Length / 1MB) } }
