<#
.SYNOPSIS
  Builds the LOFOP Models Generator Windows installer: venv -> CUDA PyTorch -> app ->
  PyInstaller folder -> self-test -> Inno Setup installer -> SHA256 checksums.

.EXAMPLE
  powershell -ExecutionPolicy Bypass -File packaging\build_windows.ps1
  powershell -ExecutionPolicy Bypass -File packaging\build_windows.ps1 -Cuda cu126 -Python 3.12
  powershell -ExecutionPolicy Bypass -File packaging\build_windows.ps1 -SkipInstaller

.NOTES
  Run from the repository root (the folder with pyproject.toml). Needs Python
  3.10-3.12 (py launcher), Inno Setup 6 for the installer step
  (winget install -e --id JRSoftware.InnoSetup), ~20 GB of free disk, and internet
  access for the packages. The version comes from src\lmg\__init__.py only.
#>
param(
    [string]$Python = "3.12",          # py launcher version
    [string]$Cuda = "cu126",           # PyTorch wheel index: cu118, cu126, cu128 ... or cpu
    [string]$Venv = ".build-venv",
    [switch]$SkipInstaller,            # stop after the PyInstaller folder
    [switch]$Reuse,                    # keep an existing venv (faster rebuilds)
    [switch]$Split                     # always split the installer payload into .bin parts
)

$ErrorActionPreference = "Stop"
Set-StrictMode -Version Latest

$AppName = "LOFOP-Models-Generator"
$MaxSingleFile = 1900000000            # bytes: under the setup and GitHub asset limits

function Step($text) { Write-Host "`n==> $text" -ForegroundColor Cyan }
function Run {
    param([string]$Exe, [Parameter(ValueFromRemainingArguments = $true)][string[]]$Arguments)
    & $Exe @Arguments
    if ($LASTEXITCODE -ne 0) { throw "failed ($LASTEXITCODE): $Exe $($Arguments -join ' ')" }
}

if (-not (Test-Path "pyproject.toml")) { throw "Run this from the repository root." }

# 0. the version, from the one place it is written ------------------------------------
$Match = Select-String -Path src\lmg\__init__.py -Pattern '^__version__ = "([^"]+)"'
$Version = if ($Match) { $Match.Matches[0].Groups[1].Value } else { $null }
if (-not $Version) { throw "no __version__ in src\lmg\__init__.py" }
Write-Host "LOFOP Models Generator v$Version" -ForegroundColor Green

# 1. a clean virtual environment -------------------------------------------------------
if ((Test-Path $Venv) -and -not $Reuse) {
    Step "Removing the old $Venv"
    Remove-Item -Recurse -Force $Venv
}
if (-not (Test-Path $Venv)) {
    Step "Creating $Venv with Python $Python"
    if (Get-Command py -ErrorAction SilentlyContinue) { Run py "-$Python" -m venv $Venv }
    else { Run python -m venv $Venv }
}
$Py = Join-Path $Venv "Scripts\python.exe"
Run $Py -m pip install --upgrade pip wheel setuptools

# 2. PyTorch first, so nothing later pulls a different build ---------------------------
Step "Installing PyTorch ($Cuda)"
Run $Py -m pip install torch torchvision --index-url "https://download.pytorch.org/whl/$Cuda"
if ($Cuda -ne "cpu") {
    Run $Py -c "import torch, sys; v = torch.version.cuda; print('torch', torch.__version__, 'CUDA', v); sys.exit(0 if v else 'this is a CPU-only PyTorch build')"
}

# 3. LOFOP, the app and PyInstaller ----------------------------------------------------
Step "Installing LOFOP, the app and PyInstaller"
Run $Py -m pip install --upgrade lofop
Run $Py -m pip install . "pyinstaller>=6.10"
if ($Cuda -ne "cpu") {
    Run $Py -c "import torch; assert torch.version.cuda, 'PyTorch was replaced by a CPU-only build'"
}
$Installed = (& $Py -c "import lmg; print(lmg.__version__)").Trim()
if ($Installed -ne $Version) { throw "installed lmg is $Installed, source says $Version" }

# 4. the one-folder app -----------------------------------------------------------------
Step "Building dist\$AppName with PyInstaller"
Run (Join-Path $Venv "Scripts\pyinstaller.exe") --noconfirm --clean packaging\lofop_models_generator.spec
$Exe = "dist\$AppName\$AppName.exe"
if (-not (Test-Path $Exe)) { throw "PyInstaller did not produce $Exe" }
Copy-Item LICENSE, NOTICE "dist\$AppName\" -Force
$FileVersion = (Get-Item $Exe).VersionInfo.ProductVersion
if ($FileVersion -ne $Version) { throw "$Exe carries version '$FileVersion', expected $Version" }
$Size = (Get-ChildItem "dist\$AppName" -Recurse | Measure-Object Length -Sum).Sum
Write-Host ("App folder: {0:N1} GB" -f ($Size / 1GB))

# 5. self-test the frozen app: window, GPU probe, worker process ------------------------
Step "Self-testing $Exe"
$Report = Join-Path (Resolve-Path "dist") "self-test.json"
if (Test-Path $Report) { Remove-Item $Report }
$proc = Start-Process -FilePath $Exe -ArgumentList "--self-test", "`"$Report`"" -Wait -PassThru
if (-not (Test-Path $Report)) { throw "the self-test wrote no report (exit code $($proc.ExitCode))" }
Get-Content $Report
$result = Get-Content $Report -Raw | ConvertFrom-Json
if (-not $result.ok) { throw "self-test failed: $($result.error)" }
if ($result.app -ne $Version) { throw "the frozen app reports v$($result.app), expected v$Version" }
if (-not $result.gpu.cuda) {
    Write-Warning "No CUDA GPU on this build machine: the app works, but training stays disabled here."
}

# 6. the installer -----------------------------------------------------------------------
if ($SkipInstaller) { Write-Host "`nDone: $Exe"; exit 0 }
Step "Compiling the installer with Inno Setup"
$Iscc = (Get-Command iscc.exe -ErrorAction SilentlyContinue)
$Iscc = if ($Iscc) { $Iscc.Source } else { $null }
if (-not $Iscc) {
    foreach ($candidate in @("${env:ProgramFiles(x86)}\Inno Setup 6\ISCC.exe",
                             "$env:ProgramFiles\Inno Setup 6\ISCC.exe",
                             "$env:LOCALAPPDATA\Programs\Inno Setup 6\ISCC.exe")) {
        if (Test-Path $candidate) { $Iscc = $candidate; break }
    }
}
if (-not $Iscc) {
    throw "Inno Setup 6 (ISCC.exe) not found. Install it with: winget install -e --id JRSoftware.InnoSetup"
}
$Out = "dist\installer"
if (Test-Path $Out) { Remove-Item -Recurse -Force $Out }
$Base = "$AppName-v$Version-win64-setup"
$single = $false
if (-not $Split) {
    & $Iscc "/DAppVersion=$Version" packaging\lofop_setup.iss
    $single = ($LASTEXITCODE -eq 0) -and (Test-Path "$Out\$Base.exe") -and `
              ((Get-Item "$Out\$Base.exe").Length -lt $MaxSingleFile)
    if (-not $single) {
        Write-Warning "The payload does not fit one setup file: compiling a split installer."
        if (Test-Path $Out) { Remove-Item -Recurse -Force $Out }
    }
}
if (-not $single) { Run $Iscc "/DAppVersion=$Version" "/DSplitPayload" packaging\lofop_setup.iss }

# 7. checksums ----------------------------------------------------------------------------
Step "Writing SHA256 checksums"
$sums = @()
foreach ($file in Get-ChildItem $Out -File | Where-Object { $_.Extension -in ".exe", ".bin" } | Sort-Object Name) {
    $hash = (Get-FileHash $file.FullName -Algorithm SHA256).Hash.ToLower()
    $line = "$hash *$($file.Name)"
    Set-Content -Path "$($file.FullName).sha256" -Value $line -Encoding ascii -NoNewline
    $sums += $line
}
Set-Content -Path "$Out\SHA256SUMS.txt" -Value ($sums -join "`n") -Encoding ascii

Write-Host "`nDone. Ship everything in $Out together:" -ForegroundColor Green
Get-ChildItem $Out | Format-Table Name, @{n = "Size (MB)"; e = { [math]::Round($_.Length / 1MB) } }
