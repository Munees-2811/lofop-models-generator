"""Dataset download progress, end to end against a local HTTP server."""

import functools
import http.server
import threading
import zipfile

import pytest

pytest.importorskip("torch")

from lofop.data import DATASETS, hub, save_dataset  # noqa: E402
from lofop.data.hub import prepared_dataset  # noqa: E402
from lofop.data.synthetic import generate_shapes_dataset  # noqa: E402

from lmg import tasks  # noqa: E402
from lmg.ui.pages.datasets import Rate, describe_download  # noqa: E402


@pytest.fixture
def served(tmp_path, monkeypatch):
    """A tiny COCO dataset as two zips, served over HTTP and registered as ``lmgtest``."""
    for name in ("NO_PROXY", "no_proxy"):
        monkeypatch.setenv(name, "127.0.0.1,localhost")
    build = tmp_path / "build"
    dataset = generate_shapes_dataset(build / "train2017", num_images=6, image_size=64, seed=1)
    save_dataset(dataset, "coco", build / "instances_train2017.json")
    www = tmp_path / "www"
    www.mkdir()
    with zipfile.ZipFile(www / "ann.zip", "w") as bundle:
        bundle.write(build / "instances_train2017.json", "annotations/instances_train2017.json")
    with zipfile.ZipFile(www / "imgs.zip", "w") as bundle:
        for image in sorted((build / "train2017").iterdir()):
            bundle.write(image, f"train2017/{image.name}")
    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(www))
    handler.log_message = lambda *args: None
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    saved = {name: DATASETS[name] for name in DATASETS.names()}
    DATASETS.register({
        "name": "lmgtest", "num_classes": 2, "size_gb": 0.001, "builder": "coco",
        "base_url": f"http://127.0.0.1:{server.server_address[1]}/",
        "files": [{"path": "ann.zip", "splits": ["train"], "size": "1 KB"},
                  {"path": "imgs.zip", "splits": ["train"]}],
        "splits": {"train": {"annotations": "annotations/instances_train2017.json",
                             "images": "train2017"}},
    }, override=True)
    yield tmp_path / "datasets"
    server.shutdown()
    DATASETS._specs.pop("lmgtest", None)
    for spec in saved.values():
        DATASETS.register(spec, override=True)


def test_download_reports_bytes_and_phases(served):
    events = []
    assert tasks.download_dataset("lmgtest", root=served, splits=("train",),
                                  progress=events.append) == "lmgtest"
    assert prepared_dataset("lmgtest", served) is not None
    reports = [e for e in events if isinstance(e, dict)]
    phases = [e["phase"] for e in reports]
    assert phases[0] == "starting" and phases[-1] == "done"
    assert "download" in phases and "extracting" in phases and "preparing" in phases
    final = reports[-1]
    assert final["done_bytes"] == final["all_bytes"] > 0
    done = [e["done_bytes"] for e in reports if e["phase"] == "download"]
    assert done == sorted(done)
    assert {e["files"] for e in reports} == {2}
    # LOFOP's own hooks are restored afterwards.
    assert hub._Progress.__name__ == "_Progress"
    assert hub.extract_archive.__name__ == "extract_archive"


def test_second_download_counts_finished_files(served):
    tasks.download_dataset("lmgtest", root=served, splits=("train",), progress=lambda e: None)
    events = []
    tasks.download_dataset("lmgtest", root=served, splits=("train",), progress=events.append)
    final = [e for e in events if isinstance(e, dict)][-1]
    assert final["phase"] == "done"


def test_describe_download():
    info = {"phase": "download", "file": "zips/train2017.zip", "index": 2, "files": 3,
            "received": 4 * 1024 ** 3, "total": 18 * 1024 ** 3,
            "done_bytes": 5 * 1024 ** 3, "all_bytes": 20 * 1024 ** 3}
    fraction, pill, text = describe_download(info, rate=10 * 1024 ** 2)
    assert fraction == pytest.approx(0.25)
    assert pill == "downloading 25%"
    assert "5.0 GB of 20.0 GB" in text and "10.0 MB/s" in text and "left" in text
    assert "file 2 of 3" in text and "train2017.zip 4.0 GB / 18.0 GB" in text
    fraction, pill, text = describe_download(dict(info, phase="extracting"), None)
    assert fraction is None and "extracting train2017.zip" in text


def test_rate_smoothing():
    rate = Rate()
    assert rate.add(0, now=0.0) is None
    assert rate.add(100, now=1.0) == pytest.approx(100)
    assert rate.add(300, now=2.0) == pytest.approx(0.8 * 100 + 0.2 * 200)
