"""E4: training data-loader throughput (images/s) on the 500-image COCO val2017
subset at 640x640, batch 16, for the three pipelines Train & Distill uses.

One warm-up pass (spawns workers, fills the page cache), then three timed
passes; the median pass rate is reported with the min-max range.
"""

from __future__ import annotations

import os
import statistics
import sys
import time

import torch
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(__file__))
from common import WORK, machine, save  # noqa: E402

COCO = WORK / "coco"
SPEC = {"format": "coco", "train_source": str(COCO / "val500.json"),
        "val_source": str(COCO / "val500.json"), "image_root": str(COCO / "val500")}
PIPELINES = (("Letterbox", {}), ("Letterbox + flip", {"augment": True}),
             ("Mosaic + colour jitter", {"augment": True, "strong_augment": True}))
WORKERS = (0, 1, 2, 4)


def main() -> None:
    from lmg.data import load_split
    from lofop.training.torch_data import DetectionTorchDataset, detection_collate

    torch.set_num_threads(4)
    dataset = load_split(SPEC, "train")
    rows = []
    for label, kwargs in PIPELINES:
        for workers in WORKERS:
            torch.manual_seed(0)
            tds = DetectionTorchDataset(dataset, image_size=640, **kwargs)
            loader = DataLoader(tds, batch_size=16, num_workers=workers, shuffle=False,
                                collate_fn=detection_collate,
                                persistent_workers=workers > 0)
            for _ in loader:  # warm-up pass
                pass
            rates = []
            for _ in range(3):
                start, n = time.perf_counter(), 0
                for images, _targets in loader:
                    n += images.shape[0] if hasattr(images, "shape") else len(images)
                rates.append(n / (time.perf_counter() - start))
            rows.append({"pipeline": label, "workers": workers,
                         "img_s": statistics.median(rates), "min": min(rates),
                         "max": max(rates)})
            print(rows[-1], flush=True)
            save("e4_loader.json", {"machine": machine(), "images": len(dataset), "rows": rows})


if __name__ == "__main__":
    main()
