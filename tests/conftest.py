"""Shared fixtures: offscreen Qt, a throwaway studio home, a tiny COCO dataset."""

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest  # noqa: E402

from lmg.gpu import GpuStatus  # noqa: E402

NO_CUDA = GpuStatus(cuda=False, torch_version="2.x+cpu", reason="PyTorch is a CPU-only build")
FAKE_CUDA = GpuStatus(cuda=True, name="Test GPU", total_mb=8192.0, allocated_mb=1024.0,
                      reserved_mb=2048.0, capability="8.6", torch_version="2.x",
                      cuda_version="12.4", ops_backend="cuda")


@pytest.fixture(autouse=True)
def studio_home(tmp_path, monkeypatch):
    home = tmp_path / "studio"
    monkeypatch.setenv("LMG_HOME", str(home))
    return home


@pytest.fixture(scope="session")
def shapes_coco(tmp_path_factory):
    """A 16-image COCO dataset on disk, as a LOFOP ``data:`` mapping."""
    from lofop.data import save_dataset
    from lofop.data.synthetic import generate_shapes_dataset

    root = tmp_path_factory.mktemp("shapes")
    dataset = generate_shapes_dataset(root / "images", num_images=16, image_size=64, seed=3)
    save_dataset(dataset, "coco", root / "train.json")
    images = str(root / "images")
    return {"format": "coco", "train_source": str(root / "train.json"),
            "train_image_root": images, "val_source": str(root / "train.json"),
            "val_image_root": images}


@pytest.fixture(scope="session")
def shapes_names(shapes_coco):
    from lmg.ui.pages.common import class_names, load_split

    return class_names(load_split(shapes_coco, "train"))


@pytest.fixture(scope="session")
def tiny_checkpoint(tmp_path_factory, shapes_names):
    """An (untrained) lofop-n checkpoint for the shapes classes, image size 64."""
    from lofop import LOFOP

    path = tmp_path_factory.mktemp("ckpt") / "run" / "best.pt"
    path.parent.mkdir(parents=True, exist_ok=True)
    LOFOP("lofop-n", device="cpu", image_size=64, class_names=shapes_names).save(path)
    return path


def make_state(status=NO_CUDA):
    from lmg.state import AppState

    return AppState(poll_ms=0, probe=lambda: status)
