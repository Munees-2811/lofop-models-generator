# Building the Windows installer

These steps turn the source into **`LOFOP-Studio-<version>-Setup.exe`**, a normal
Windows installer with Start-menu and desktop shortcuts and an uninstaller. People who
install it need no Python.

There are two stages:

1. **PyInstaller** freezes the app, Python, PyTorch with CUDA, LOFOP and Qt into the
   folder `dist\LOFOP-Studio\`.
2. **Inno Setup** packs that folder into an installer in `dist\installer\`.

`packaging\build_windows.ps1` runs both stages and tests the result.

## What you need (build machine)

| | |
|---|---|
| Windows 10 or 11, 64-bit | the installer targets the machine type it is built on |
| [Python](https://www.python.org/downloads/windows/) 3.10, 3.11 or 3.12, 64-bit | with the `py` launcher (the installer's default) |
| [Inno Setup 6](https://jrsoftware.org/isdl.php) | the default install; `ISCC.exe` is found automatically |
| [Git](https://git-scm.com/download/win) | to clone the repository |
| ~15 GB free disk | PyTorch with CUDA is about 2.5 GB to download and 5 GB installed |
| An NVIDIA GPU with a current driver | optional for building, but needed to confirm that training works |

The CUDA Toolkit is **not** needed: the PyTorch wheels bring their own CUDA runtime.
If `nvcc` is installed, the app also builds LOFOP's native CUDA kernels at startup.

## Quick build (one command)

Open **PowerShell** in a folder of your choice:

```powershell
git clone https://github.com/tedo001/lofop-models-generator
cd lofop-models-generator
powershell -ExecutionPolicy Bypass -File packaging\build_windows.ps1
```

The script:

1. creates a fresh virtual environment, `.build-venv`;
2. installs PyTorch **with CUDA** (`cu126` by default), then LOFOP, the app and
   PyInstaller, and stops if PyTorch is a CPU-only build;
3. builds `dist\LOFOP-Studio\LOFOP-Studio.exe`;
4. **self-tests** the built app: it builds every page, probes the GPU and starts a
   background worker process. The report goes to `dist\self-test.json`;
5. compiles the installer with Inno Setup.

Options:

| Option | Effect |
|---|---|
| `-Cuda cu126` | another PyTorch CUDA build (`cu118`, `cu126`, `cu128`, ...). PyTorch 2.6 or newer is required. Use one your driver supports: see `nvidia-smi`, top right. |
| `-Python 3.11` | another Python version for the build |
| `-SkipInstaller` | stop after `dist\LOFOP-Studio\` (no Inno Setup needed) |
| `-Reuse` | keep the existing `.build-venv` for a faster rebuild |

The first build takes 20 to 40 minutes. Most of that is downloading PyTorch and
compressing it.

## What you get

```
dist\
  LOFOP-Studio\                     the app folder (runs without installing)
    LOFOP-Studio.exe
    _internal\...
  self-test.json                    the self-test report
  installer\
    LOFOP-Studio-0.2.0-Setup.exe    the installer
    LOFOP-Studio-0.2.0-Setup-1.bin  installer data, part 1
    LOFOP-Studio-0.2.0-Setup-2.bin  installer data, part 2 (if needed)
```

PyTorch with CUDA is bigger than the 2 GB one setup `.exe` can hold, so Inno Setup
splits the data into `.bin` files. **Ship the `.exe` and every `.bin` together**, in one
folder or one zip. The installer looks for its `.bin` files next to itself.

## Installing and using it

1. Put the `.exe` and the `.bin` files in one folder and run
   `LOFOP-Studio-<version>-Setup.exe`.
2. Choose **Install for me only** (no administrator rights) or **for all users**.
3. If the PC has no NVIDIA driver, the installer warns that training will be
   disabled. Preparing datasets, validation, prediction and export still work.
4. Start **LOFOP Studio** from the Start menu or the desktop.

The app keeps its work in `%USERPROFILE%\LOFOP-Studio\`:

| Folder | Contents |
|---|---|
| `runs\<name>\` | `session.json`, `best.pt`, `last.pt`, `telemetry.json` of each training run |
| `logs\studio.log` | the app's log; look here first if something goes wrong |

Hub datasets download to `%USERPROFILE%\.cache\lofop\datasets\` (LOFOP's dataset
folder). Set the environment variable `LOFOP_DATASETS_DIR` to put them on another drive.

Uninstalling (Settings > Apps, or the Start-menu entry) removes the program and keeps
these folders. Delete them by hand to remove your runs and datasets too.

To check an installed copy from a terminal:

```powershell
& "$env:LOCALAPPDATA\Programs\LOFOP Studio\LOFOP-Studio.exe" --self-test "$env:TEMP\lofop-check.json"
Get-Content "$env:TEMP\lofop-check.json"
```

(For an all-users install the program is in `C:\Program Files\LOFOP Studio\`.)
`"ok": true` means the app, the GPU probe and the worker processes all work.
`"gpu": {"cuda": true, ...}` means training is available.

## Building step by step (without the script)

```powershell
py -3.12 -m venv .build-venv
.build-venv\Scripts\activate
python -m pip install --upgrade pip wheel setuptools
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
pip install --upgrade lofop
pip install . "pyinstaller>=6.10"
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"
pyinstaller --noconfirm --clean packaging\lofop-studio.spec
dist\LOFOP-Studio\LOFOP-Studio.exe --self-test dist\self-test.json
"C:\Program Files (x86)\Inno Setup 6\ISCC.exe" /DAppVersion=0.2.0 packaging\installer.iss
```

`torch.version.cuda` must print a version such as `12.4`, not `None`.

The Inno Setup step also works from the Inno Setup IDE: open `packaging\installer.iss`
and press **Compile**. The version then defaults to the one written in the script.

## Files in `packaging\`

| File | Purpose |
|---|---|
| `build_windows.ps1` | the whole build, with the self-test |
| `lofop-studio.spec` | PyInstaller: one folder, windowed, no UPX (UPX breaks CUDA DLLs), all of `lmg`, `lofop` and `rfdetr` collected |
| `lofop_studio.py` | the frozen entry point; calls `multiprocessing.freeze_support()` first, because background jobs run in worker processes that re-start the `.exe` |
| `installer.iss` | Inno Setup: per-user or all-users install, shortcuts, NVIDIA driver check, LZMA2 compression split into 2 GB parts |
| `lofop-studio.ico` | the app icon (made by `make_icon.py` from the logo the app draws) |

For a new release, change the version in `pyproject.toml` and `src/lmg/__init__.py`,
then build again. The script passes the version to Inno Setup. Keep the `AppId` in
`installer.iss` unchanged: it lets a new installer upgrade an old installation in place.

## Troubleshooting

| Problem | Fix |
|---|---|
| `this is a CPU-only PyTorch build` | Another package replaced PyTorch. Rebuild without `-Reuse`, or rerun the `pip install torch ... --index-url` line, then `pip install .` again. |
| The self-test reports `"cuda": false` on a PC with an NVIDIA GPU | Update the NVIDIA driver, or build with an older `-Cuda` (for example `cu118`) that the driver supports. |
| `ISCC.exe not found` | Install Inno Setup 6, or pass `-SkipInstaller` and ship `dist\LOFOP-Studio\` as a zip. |
| The app does not start, or closes at once | Read `%USERPROFILE%\LOFOP-Studio\logs\studio.log`. Run the self-test above for a report. |
| Antivirus quarantines `LOFOP-Studio.exe` | Unsigned PyInstaller apps sometimes trigger this. Sign the `.exe` and the installer with a code-signing certificate (Inno Setup `SignTool=`), or add an exception. |
| `Setup-1.bin` not found during install | Copy every `.bin` file next to the `Setup.exe`. |
