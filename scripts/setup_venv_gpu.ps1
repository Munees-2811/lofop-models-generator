<#
.SYNOPSIS
  Creates (once) and activates venv_gpu: CUDA PyTorch, LOFOP and LOFOP Studio.

.DESCRIPTION
  Run it dot-sourced from the repository root, so the environment stays
  active in your PowerShell window afterwards:

      . .\scripts\setup_venv_gpu.ps1

  The first run creates venv_gpu and installs everything (a few GB). Later
  runs only activate it and check the GPU. Add -Update to upgrade LOFOP and
  reinstall the app after a git pull, -Cuda to pick another PyTorch CUDA
  build, -Start to launch the app at the end.

.EXAMPLE
  . .\scripts\setup_venv_gpu.ps1
  . .\scripts\setup_venv_gpu.ps1 -Update -Start
  . .\scripts\setup_venv_gpu.ps1 -Cuda cu128
#>
param(
    [string]$Venv = "venv_gpu",
    [string]$Python = "3.12",   # py launcher version used to create the venv
    [string]$Cuda = "cu126",    # PyTorch wheel index: cu118, cu126, cu128 ...
    [switch]$Update,            # upgrade lofop and reinstall the app
    [switch]$Start              # run lofop-studio at the end
)

# No $ErrorActionPreference change: the script is dot-sourced into your session.
function Step($text) { Write-Host "==> $text" -ForegroundColor Cyan }
function Check($what) { if ($LASTEXITCODE -ne 0) { throw "$what failed (exit code $LASTEXITCODE)" } }

if (-not (Test-Path "pyproject.toml")) {
    throw "Run this from the lofop-models-generator folder (the one with pyproject.toml)."
}

# 1. create the environment once ---------------------------------------------------------
$fresh = -not (Test-Path "$Venv\Scripts\python.exe")
if ($fresh) {
    Step "Creating $Venv with Python $Python"
    py "-$Python" -m venv $Venv; Check "creating $Venv"
}

# 2. activate it (stays active when this script is dot-sourced) --------------------------
Step "Activating $Venv"
try {
    . "$Venv\Scripts\Activate.ps1"
} catch {
    Write-Warning "PowerShell blocked the activation script. Run this once, then try again:"
    Write-Host "    Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned"
    throw
}

# 3. install: CUDA PyTorch first, so nothing later pulls the CPU-only build ---------------
if ($fresh -or $Update) {
    # Windows cannot replace lofop-studio.exe while the app runs from it.
    $running = Get-Process -Name "lofop-studio", "lofop-models-generator" -ErrorAction SilentlyContinue
    if ($running) {
        Write-Warning ("LOFOP Studio is running. Pause any training run (Pause now), close the " +
                       "app, then run this again. Or stop it with:")
        Write-Host '    Get-Process lofop-studio, lofop-models-generator -ErrorAction SilentlyContinue | Stop-Process'
        throw "close LOFOP Studio before updating"
    }
    python -m pip install --upgrade pip wheel setuptools; Check "pip upgrade"
    # CUDA build and PyTorch >= 2.6 (the teachers' transformers library needs 2.6)
    python -c "import torch, sys; v = tuple(int(x) for x in torch.__version__.split('+')[0].split('.')[:2]); sys.exit(0 if torch.version.cuda and v >= (2, 6) else 1)" 2>$null
    if ($fresh -or $LASTEXITCODE -ne 0) {
        Step "Installing PyTorch with CUDA ($Cuda)"
        pip install --upgrade torch torchvision --index-url "https://download.pytorch.org/whl/$Cuda"
        Check "PyTorch install"
    }
    Step "Installing LOFOP and LOFOP Studio"
    pip install --upgrade lofop; Check "lofop install"
    pip install --upgrade .; Check "app install"
}

# 4. check the GPU -----------------------------------------------------------------------
Step "Checking the GPU"
python -c "import sys, torch, lofop, lmg; ok = torch.cuda.is_available(); print('env   :', sys.prefix); print('torch :', torch.__version__, '(CUDA build', str(torch.version.cuda) + ')'); print('GPU   :', torch.cuda.get_device_name(0) if ok else 'NOT AVAILABLE'); print('lofop :', lofop.__version__, '  app:', lmg.__version__)"
Check "GPU check"
python -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)"
if ($LASTEXITCODE -ne 0) {
    Write-Warning ("PyTorch cannot see the GPU. Update the NVIDIA driver, or rerun with an older " +
                   "CUDA build: . .\scripts\setup_venv_gpu.ps1 -Update -Cuda cu118")
} else {
    Write-Host "Ready: training will run on the GPU. Start the app with: lofop-studio" -ForegroundColor Green
}

if ($Start) { lofop-studio }
