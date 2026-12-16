# PyInstaller spec for the LOFOP Models Generator desktop app.
#
#   pyinstaller --noconfirm --clean packaging/lofop_models_generator.spec
#
# Builds a one-folder, windowed app in dist/LOFOP-Models-Generator/
# (LOFOP-Models-Generator.exe on Windows). One folder, not one file: PyTorch with CUDA is several GB, and a
# one-file build would unpack all of it to a temp folder on every start.
# Inno Setup (packaging/lofop_setup.iss) then turns the folder into an installer.

import sys
from pathlib import Path

from PyInstaller.utils.hooks import (
    collect_data_files,
    collect_dynamic_libs,
    collect_submodules,
    copy_metadata,
)

ROOT = Path(SPECPATH).parent  # noqa: F821 - defined by PyInstaller
NAME = "LOFOP-Models-Generator"
ICON = ROOT / "packaging" / "lofop-studio.ico"
sys.path.insert(0, str(ROOT / "packaging"))
import make_version_info  # noqa: E402 - the version resource comes from lmg.__version__

VERSION_FILE = make_version_info.write(ROOT / "build" / "version_info.txt")
print(f"[spec] {NAME} {make_version_info.app_version()}")
SKIP = {"tests", "test", "examples", "benchmarks"}

datas, binaries, hiddenimports = [], [], []
pathex = [str(ROOT / "src")]


def installed(package):
    try:
        __import__(package)
    except Exception:  # noqa: BLE001 - optional package not installed
        print(f"[spec] skipping {package} (not installed)")
        return False
    return True


def wanted(module):
    return not SKIP.intersection(module.split("."))


# The app and the framework, every module: background tasks run in spawned
# worker processes and are imported by name; LOFOP builds models from its
# registries and configs, and keeps the native CUDA sources for build_native.
for name in ("lmg", "lofop", "rfdetr"):
    if installed(name):
        # An editable install (pip install -e) is found through an import hook
        # PyInstaller cannot follow: search the package's real folder directly.
        pathex.append(str(Path(sys.modules[name].__file__).resolve().parent.parent))
        hiddenimports += collect_submodules(name, filter=wanted, on_error="ignore")
        datas += collect_data_files(name, excludes=["**/tests/**", "**/__pycache__/**"])
        binaries += collect_dynamic_libs(name)

# Data files only (PyInstaller's own hooks find their code): model configs,
# Qt plugins and colour maps, ONNX op schemas, exporter runtimes.
for name in ("transformers", "pyqtgraph", "onnx", "onnxruntime", "openvino"):
    if installed(name):
        datas += collect_data_files(name, excludes=["**/examples/**", "**/tests/**"])
        binaries += collect_dynamic_libs(name)

# packages that read their own version from installed metadata at import time
for dist in ("lofop", "lofop-models-generator", "torch", "torchvision", "transformers",
             "tokenizers", "safetensors", "huggingface-hub", "rfdetr", "numpy", "tqdm",
             "regex", "requests", "packaging", "filelock", "pyyaml", "onnx", "onnxruntime",
             "pyside6", "pyqtgraph", "pillow", "opencv-python", "opencv-python-headless"):
    try:
        datas += copy_metadata(dist)
    except Exception:  # noqa: BLE001 - not installed under that name
        print(f"[spec] no metadata for {dist}")

hiddenimports += ["lmg.tasks", "lmg.workers.process", "lmg.distill"]

a = Analysis(  # noqa: F821
    [str(ROOT / "packaging" / "lofop_studio.py")],
    pathex=pathex,
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    excludes=["tkinter", "matplotlib", "IPython", "jupyter", "notebook", "pytest",
              "PySide6.Qt3DCore", "PySide6.QtWebEngineCore", "PySide6.QtWebEngineWidgets"],
    noarchive=False,
)
pyz = PYZ(a.pure)  # noqa: F821
exe = EXE(  # noqa: F821
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name=NAME,
    console=False,  # windowed: logs go to ~/LOFOP-Studio/logs/studio.log
    icon=str(ICON) if sys.platform == "win32" else None,
    version=str(VERSION_FILE) if sys.platform == "win32" else None,
    upx=False,  # UPX corrupts CUDA DLLs
)
coll = COLLECT(  # noqa: F821
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    name=NAME,
)
