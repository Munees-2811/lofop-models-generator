"""The version is written once (src/lmg/__init__.py) and every consumer reads it."""

from __future__ import annotations

import re
import sys
from pathlib import Path

import pytest

import lmg

ROOT = Path(__file__).resolve().parents[1]
PACKAGING = ROOT / "packaging"


def test_version_is_semantic():
    assert re.fullmatch(r"\d+\.\d+\.\d+", lmg.__version__)


def test_pyproject_reads_the_package_version():
    tomllib = pytest.importorskip("tomllib")  # Python 3.11+
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert "version" not in project["project"]
    assert "version" in project["project"]["dynamic"]
    attr = project["tool"]["setuptools"]["dynamic"]["version"]["attr"]
    assert attr == "lmg.__version__"


def test_installer_script_takes_the_version_from_the_build():
    iss = (PACKAGING / "lofop_setup.iss").read_text(encoding="utf-8")
    assert "#error" in iss  # no fallback version that could drift
    assert re.search(r"^AppVersion=\{#AppVersion\}$", iss, re.MULTILINE)
    assert "OutputBaseFilename=LOFOP-Models-Generator-v{#AppVersion}-win64-setup" in iss
    assert not re.search(r"\d+\.\d+\.\d+", iss.split("[Setup]")[1].split("[Code]")[0])
    assert "PrivilegesRequiredOverridesAllowed=dialog" in iss
    assert "Compression=lzma2/ultra64" in iss and "SolidCompression=yes" in iss
    assert "DefaultDirName={autopf}\\{#AppName}" in iss


def test_version_resource_matches(tmp_path):
    sys.path.insert(0, str(PACKAGING))
    try:
        import make_version_info
    finally:
        sys.path.remove(str(PACKAGING))
    assert make_version_info.app_version() == lmg.__version__
    text = make_version_info.write(tmp_path / "version_info.txt").read_text(encoding="utf-8")
    assert f"StringStruct('ProductVersion', '{lmg.__version__}')" in text
    major, minor, patch = (int(p) for p in lmg.__version__.split("."))
    assert f"filevers=({major}, {minor}, {patch}, 0)" in text
    assert "LOFOP-Models-Generator.exe" in text


def test_window_title_shows_the_version(qtbot):
    from lmg.state import AppState
    from lmg.ui.window import MainWindow

    window = MainWindow(AppState(poll_ms=0))
    qtbot.addWidget(window)
    assert window.windowTitle() == f"LOFOP Models Generator v{lmg.__version__}"


def test_release_notes_exist_for_this_version():
    notes = ROOT / "docs" / "release-notes" / f"v{lmg.__version__}.md"
    assert notes.is_file()
    assert f"## {lmg.__version__}" in (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
