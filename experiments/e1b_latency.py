"""E1b: end-to-end CPU latency of the E1 detectors, measured with nothing else running.

E1 records accuracy; its in-run timings shared the CPU with E2 and are
replaced here. Each model: ``predict`` on 20 distinct val images (decode
excluded), 5 warm-up calls, then 50 timed calls; median and IQR in ms.
"""

from __future__ import annotations

import json
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(__file__))
from common import RESULTS, WORK, machine, save, timed  # noqa: E402
from e1_coco_zoo import SYNONYMS  # noqa: E402


def main() -> None:
    from lofop import LOFOP
    from PIL import Image

    torch.set_num_threads(4)
    path = RESULTS / "e1_coco_zoo.json"
    data = json.loads(path.read_text())
    gt = json.loads((WORK / "coco" / "val500.json").read_text())
    images = [Image.open(WORK / "coco" / "val500" / i["file_name"]).convert("RGB")
              for i in gt["images"][:20]]
    for name, row in data["models"].items():
        model = LOFOP(name, device="cpu")
        renamed = [SYNONYMS.get(n, n) for n in model.class_names]
        if renamed != list(model.class_names):
            model = LOFOP(name, device="cpu", class_names=renamed)
        row["latency_contended"] = row.get("latency")
        row["latency"] = timed(lambda im, m=model: m.predict(im, conf=0.25), images,
                               warmup=5, runs=50)
        row["cpu_fps"] = 1000.0 / row["latency"]["median_ms"]
        print(name, round(row["latency"]["median_ms"], 1), "ms", flush=True)
        del model
    data["latency_machine"] = machine()
    save("e1_coco_zoo.json", data)


if __name__ == "__main__":
    main()
