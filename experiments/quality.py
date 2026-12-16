"""Software-quality figures quoted in the paper: test counts and what "lines of code" means.

    python quality.py [--engine PATH_TO_LOFOP_CHECKOUT]

Runs the studio's test suite headless (``QT_QPA_PLATFORM=offscreen``) with a JUnit
report and counts its outcome; counts test files; counts Python lines in ``src/``
as non-blank lines that are not comments (docstrings count as code). With
``--engine`` it also collects (does not run) the LOFOP engine's tests. Writes
``results/quality.json``.
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

sys.path.insert(0, os.path.dirname(__file__))
from common import save  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent


def python_lines(folder: Path) -> dict:
    files = sorted(folder.rglob("*.py"))
    physical = code = 0
    for path in files:
        lines = path.read_text(encoding="utf-8").splitlines()
        physical += len(lines)
        code += sum(1 for line in lines if line.strip() and not line.strip().startswith("#"))
    return {"files": len(files), "physical_lines": physical, "code_lines": code}


def run_suite() -> dict:
    with tempfile.TemporaryDirectory() as tmp:
        report = Path(tmp) / "junit.xml"
        env = dict(os.environ, QT_QPA_PLATFORM="offscreen")
        code = subprocess.run([sys.executable, "-m", "pytest", "-p", "no:cacheprovider",
                               "-o", "addopts=", "-q", f"--junitxml={report}"],
                              cwd=ROOT, env=env).returncode
        suite = ET.parse(report).getroot()
        suite = suite if suite.tag == "testsuite" else suite.find("testsuite")
        counts = {k: int(suite.get(k, 0)) for k in ("tests", "failures", "errors", "skipped")}
    counts["passed"] = counts["tests"] - counts["failures"] - counts["errors"] - counts["skipped"]
    counts["exit_code"] = code
    return counts


def collect(path: Path) -> int:
    out = subprocess.run([sys.executable, "-m", "pytest", "--collect-only", "-q", "-o", "addopts=",
                          "-p", "no:cacheprovider"], cwd=path, capture_output=True,
                         text=True).stdout
    found = re.search(r"(\d+) tests? collected", out)
    if not found:
        raise RuntimeError(f"could not count tests in {path}")
    return int(found[1])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--engine", type=Path, default=os.environ.get("LOFOP_CHECKOUT") or None,
                        help="a LOFOP checkout, to count its tests (or $LOFOP_CHECKOUT)")
    args = parser.parse_args()
    out = {"studio_tests": run_suite(),
           "studio_test_files": len(list((ROOT / "tests").glob("test_*.py"))),
           "src": python_lines(ROOT / "src"), "tests": python_lines(ROOT / "tests"),
           "lines_rule": "non-blank lines that are not '#' comments; docstrings count"}
    if args.engine:
        out["engine_tests_collected"] = collect(args.engine)
    print(save("quality.json", out))


if __name__ == "__main__":
    main()
