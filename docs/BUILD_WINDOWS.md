# Building the Windows installer

These steps turn the source into **`LOFOP-Models-Generator-v<version>-win64-setup.exe`**,
a normal Windows installer with a Start-menu shortcut, an optional desktop shortcut and
an uninstaller. People who
install it need no Python.

There are two stages:

1. **PyInstaller** freezes the app, Python, PyTorch with CUDA, LOFOP and Qt into the
   folder `dist\LOFOP-Models-Generator\`.
2. **Inno Setup** packs that folder into an installer in `dist\installer\`.

`packaging\build_windows.ps1` runs both stages, tests the result and writes SHA256
checksums. Pushing a version tag runs the same script on GitHub (see
[Releases](#releases-github-actions)).

## What you need (build machine)

| | |
|---|---|
| Windows 10 or 11, 64-bit | the installer targets the machine type it is built on |
| [Python](https://www.python.org/downloads/windows/) 3.10, 3.11 or 3.12, 64-bit | with the `py` launcher (the installer's default) |
| [Inno Setup 6](https://jrsoftware.org/isdl.php) | `winget install -e --id JRSoftware.InnoSetup`; `ISCC.exe` is found automatically |
| [Git](https://git-scm.com/download/win) | to clone the repository |
| ~20 GB free disk | PyTorch with CUDA is about 2.5 GB to download and 5 GB installed |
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
3. builds `dist\LOFOP-Models-Generator\LOFOP-Models-Generator.exe`, with the version
   from `src\lmg\__init__.py` in its Windows version resource;
4. **self-tests** the built app: it builds every page, probes the GPU and starts a
   background worker process, and checks the reported version. The report goes to
   `dist\self-test.json`;
5. compiles the installer with Inno Setup, as one `.exe` when it fits and otherwise
   split into `.bin` parts;
6. writes a `.sha256` file next to each installer file and `SHA256SUMS.txt`.

Options:

| Option | Effect |
|---|---|
| `-Cuda cu126` | another PyTorch CUDA build (`cu118`, `cu126`, `cu128`, ...). PyTorch 2.6 or newer is required. Use one your driver supports: see `nvidia-smi`, top right. |
| `-Python 3.11` | another Python version for the build |
| `-SkipInstaller` | stop after `dist\LOFOP-Models-Generator\` (no Inno Setup needed) |
| `-Split` | always split the installer payload into `.bin` parts |
| `-Reuse` | keep the existing `.build-venv` for a faster rebuild |

The first build takes 20 to 40 minutes. Most of that is downloading PyTorch and
compressing it.

## What you get

```
dist\
  LOFOP-Models-Generator\                                the app folder (runs without installing)
    LOFOP-Models-Generator.exe
    LICENSE, NOTICE
    _internal\...
  self-test.json                                         the self-test report
  installer\
    LOFOP-Models-Generator-v0.4.0-win64-setup.exe        the installer
    LOFOP-Models-Generator-v0.4.0-win64-setup.exe.sha256 its checksum
    LOFOP-Models-Generator-v0.4.0-win64-setup-1.bin      installer data (only if split)
    SHA256SUMS.txt                                       every checksum
```

One setup `.exe` holds at most about 2 GB, and so does a GitHub release asset. If the
compressed app is larger (PyTorch with CUDA can be), the script splits the data into
`.bin` files of under 1.9 GB. **Ship the `.exe` and every `.bin` together**, in one
folder. The installer looks for its `.bin` files next to itself.

To check a download, compare its hash with the `.sha256` file:

```powershell
(Get-FileHash .\LOFOP-Models-Generator-v0.4.0-win64-setup.exe -Algorithm SHA256).Hash.ToLower()
Get-Content .\LOFOP-Models-Generator-v0.4.0-win64-setup.exe.sha256
```

## Installing and using it

1. Run `LOFOP-Models-Generator-v<version>-win64-setup.exe` (with any `.bin` files next
   to it).
2. Choose **Install for me only** (no administrator rights) or **for all users**.
3. If the PC has no NVIDIA driver, the installer warns that training will be
   disabled. Preparing datasets, validation, prediction and export still work.
4. Start **LOFOP Models Generator** from the Start menu (or the desktop, if you chose
   that shortcut). The window title shows the version.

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
& "$env:LOCALAPPDATA\Programs\LOFOP Models Generator\LOFOP-Models-Generator.exe" --self-test "$env:TEMP\lofop-check.json"
Get-Content "$env:TEMP\lofop-check.json"
```

(For an all-users install the program is in `C:\Program Files\LOFOP Models Generator\`.)
An earlier LOFOP Studio installation is upgraded in place (same AppId); its old
program folder may stay as the install location.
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
pyinstaller --noconfirm --clean packaging\lofop_models_generator.spec
dist\LOFOP-Models-Generator\LOFOP-Models-Generator.exe --self-test dist\self-test.json
"C:\Program Files (x86)\Inno Setup 6\ISCC.exe" /DAppVersion=0.3.0 packaging\lofop_setup.iss
```

`torch.version.cuda` must print a version such as `12.4`, not `None`.

`lofop_setup.iss` has no version of its own and stops with an error if `AppVersion` is
not passed; add `/DSplitPayload` if the single installer is too large.

## Files in `packaging\`

| File | Purpose |
|---|---|
| `build_windows.ps1` | the whole build, with the self-test |
| `lofop_models_generator.spec` | PyInstaller: one folder, windowed, no UPX (UPX breaks CUDA DLLs), all of `lmg`, `lofop` and `rfdetr` collected, version resource embedded |
| `make_version_info.py` | writes the executable's version resource from `src/lmg/__init__.py` |
| `lofop_studio.py` | the frozen entry point; calls `multiprocessing.freeze_support()` first, because background jobs run in worker processes that re-start the `.exe` |
| `lofop_setup.iss` | Inno Setup 6: per-user or all-users install, Start-menu and optional desktop shortcuts, NVIDIA driver check, LZMA2 ultra64 solid compression, optional split payload |
| `lofop-studio.ico` | the app icon (made by `make_icon.py` from the logo the app draws) |

## Releases (GitHub Actions)

The version is written in one place, `src/lmg/__init__.py`. `pyproject.toml`, the window
title, the executable's version resource and the installer all read it. To release:

1. change `__version__` and add a section to `CHANGELOG.md` and
   `docs/release-notes/v<version>.md`;
2. commit, then tag and push: `git tag -a v0.3.0 -m "v0.3.0"` and
   `git push origin main v0.3.0`.

The tag runs `.github/workflows/release-windows.yml` on a Windows runner. It refuses a tag
that does not match `__version__`, runs `build_windows.ps1`, and publishes the installer
files and their checksums as the GitHub Release `v<version>`, with the release notes
file as its description. **Actions → Release (Windows installer) → Run workflow** builds
without releasing; the files are kept as a workflow artifact for 14 days.

Keep the `AppId` in `lofop_setup.iss` unchanged: it lets a new installer upgrade an old
installation in place.

## Troubleshooting

| Problem | Fix |
|---|---|
| `this is a CPU-only PyTorch build` | Another package replaced PyTorch. Rebuild without `-Reuse`, or rerun the `pip install torch ... --index-url` line, then `pip install .` again. |
| The self-test reports `"cuda": false` on a PC with an NVIDIA GPU | Update the NVIDIA driver, or build with an older `-Cuda` (for example `cu118`) that the driver supports. |
| `ISCC.exe not found` | `winget install -e --id JRSoftware.InnoSetup`, or pass `-SkipInstaller` and ship `dist\LOFOP-Models-Generator\` as a zip. |
| The app does not start, or closes at once | Read `%USERPROFILE%\LOFOP-Studio\logs\studio.log`. Run the self-test above for a report. |
| Antivirus quarantines `LOFOP-Models-Generator.exe` | Unsigned PyInstaller apps sometimes trigger this. Sign the `.exe` and the installer with a code-signing certificate (Inno Setup `SignTool=`), or add an exception. |
| `setup-1.bin` not found during install | Copy every `.bin` file next to the setup `.exe`. |
