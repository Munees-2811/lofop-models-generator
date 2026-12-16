"""Build the fixed COCO val2017 subset used by E1, E4 and the figures.

The subset is the first 500 val2017 images by image id, with all of their
annotations and the full 80-class category list.

Usage::

    # instances_val2017.json from annotations_trainval2017.zip (cocodataset.org)
    python prepare_coco_val500.py path/to/instances_val2017.json

Writes ``work/coco/val500.json`` and downloads the 500 images into
``work/coco/val500/`` (set ``SX_WORK`` to use another work directory).
"""

from __future__ import annotations

import concurrent.futures as cf
import json
import os
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, os.path.dirname(__file__))
from common import WORK  # noqa: E402

N = 500
URL = "http://images.cocodataset.org/val2017/"


def main(annotations: str) -> None:
    src = json.loads(Path(annotations).read_text(encoding="utf-8"))
    images = sorted(src["images"], key=lambda i: i["id"])[:N]
    ids = {i["id"] for i in images}
    anns = [a for a in src["annotations"] if a["image_id"] in ids]
    out_dir = WORK / "coco"
    (out_dir / "val500").mkdir(parents=True, exist_ok=True)
    subset = {"info": src.get("info", {}), "licenses": src.get("licenses", []),
              "images": images, "annotations": anns, "categories": src["categories"]}
    (out_dir / "val500.json").write_text(json.dumps(subset), encoding="utf-8")

    def fetch(image: dict) -> None:
        path = out_dir / "val500" / image["file_name"]
        if not path.exists():
            urllib.request.urlretrieve(URL + image["file_name"], path)

    with cf.ThreadPoolExecutor(16) as pool:
        list(pool.map(fetch, images))
    print(len(images), "images", len(anns), "annotations")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(sys.argv[1])
