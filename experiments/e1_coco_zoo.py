"""E1: Apache-2.0 pretrained detectors on a fixed 500-image COCO val2017 subset.

mAP comes from LOFOP's evaluator (the one the studio's Measure and Evaluate
use) and, independently, from pycocotools on the same predictions' images.
"""

from __future__ import annotations

import json
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(__file__))
from common import WORK, footprint, machine, save, timed, torch_module  # noqa: E402

MODELS = os.environ.get("E1_MODELS", "rtdetr-r18,rtdetr-v2-s,dfine-n,dfine-s,rfdetr-nano").split(",")
LIMIT = int(os.environ.get("E1_LIMIT", "500"))
COCO = WORK / "coco"
#: Hugging Face RT-DETR / D-FINE checkpoints name six COCO classes the VOC way.
#: LOFOP matches classes by name, so without this they would score 0 AP.
SYNONYMS = {"motorbike": "motorcycle", "aeroplane": "airplane", "sofa": "couch",
            "pottedplant": "potted plant", "diningtable": "dining table", "tvmonitor": "tv"}


def subset_json(limit: int):
    src = json.load(open(COCO / "val500.json"))
    if limit >= len(src["images"]):
        return COCO / "val500.json", src
    imgs = src["images"][:limit]
    ids = {i["id"] for i in imgs}
    src = dict(src, images=imgs, annotations=[a for a in src["annotations"] if a["image_id"] in ids])
    path = COCO / f"val{limit}.json"
    json.dump(src, open(path, "w"))
    return path, src


def coco_eval(gt_path, results):
    from pycocotools.coco import COCO as Api
    from pycocotools.cocoeval import COCOeval

    gt = Api(str(gt_path))
    if not results:
        return {"stats": [0.0] * 12, "per_category": {}}
    dt = gt.loadRes(results)
    ev = COCOeval(gt, dt, "bbox")
    ev.evaluate(); ev.accumulate(); ev.summarize()
    per_cat = {}
    precision = ev.eval["precision"]  # T, R, K, A, M
    for k, cat_id in enumerate(ev.params.catIds):
        p = precision[:, :, k, 0, -1]
        p = p[p > -1]
        per_cat[int(cat_id)] = float(p.mean()) if p.size else None
    return {"stats": [float(s) for s in ev.stats], "per_category": per_cat}


def main():
    from lofop import LOFOP
    from lofop.utils.benchmark import count_flops
    from PIL import Image

    torch.set_num_threads(4)
    gt_path, gt = subset_json(LIMIT)
    spec = {"format": "coco", "train_source": str(gt_path), "val_source": str(gt_path),
            "image_root": str(COCO / "val500")}
    name_to_cat = {c["name"]: c["id"] for c in gt["categories"]}
    images = [COCO / "val500" / i["file_name"] for i in gt["images"]]
    out = {"machine": machine(), "subset_images": len(images),
           "subset_boxes": len(gt["annotations"]), "models": {}}
    for name in MODELS:
        print("==", name, flush=True)
        row = {"name": name}
        t0 = time.perf_counter()
        model = LOFOP(name, device="cpu")
        renamed = [SYNONYMS.get(n, n) for n in model.class_names]
        row["renamed_classes"] = sum(a != b for a, b in zip(renamed, model.class_names))
        if row["renamed_classes"]:
            model = LOFOP(name, device="cpu", class_names=renamed)
        row["load_s"] = time.perf_counter() - t0
        module = torch_module(model)
        row.update(footprint(module))
        row["image_size"] = int(getattr(model, "image_size", 640))
        try:
            row["gflops"] = count_flops(module, row["image_size"]) / 1e9
        except Exception as error:  # noqa: BLE001
            row["gflops"] = None
            row["gflops_error"] = repr(error)[:200]
        t0 = time.perf_counter()
        metrics = model.evaluate(spec, verbose=False)
        row["eval_s"] = time.perf_counter() - t0
        row["map50"], row["map50_95"] = float(metrics.map50), float(metrics.map50_95)
        row["precision"], row["recall"] = float(metrics.precision), float(metrics.recall)
        # Independent pycocotools pass on the same images.
        results = []
        for info, path in zip(gt["images"], images, strict=True):
            res = model.predict(str(path), conf=0.05)[0]
            for box, label, score in zip(res.boxes, res.labels, res.scores, strict=True):
                cname = model.class_names[int(label)]
                if cname not in name_to_cat:
                    continue
                x1, y1, x2, y2 = (float(v) for v in box)
                results.append({"image_id": info["id"], "category_id": name_to_cat[cname],
                                "bbox": [x1, y1, x2 - x1, y2 - y1], "score": float(score)})
        row["pycoco"] = coco_eval(gt_path, results)
        pil = [Image.open(p).convert("RGB") for p in images[:20]]
        row["latency"] = timed(lambda im: model.predict(im, conf=0.25), pil, warmup=3, runs=30)
        row["cpu_fps"] = 1000.0 / row["latency"]["median_ms"]
        out["models"][name] = row
        print(name, {k: row[k] for k in ("map50", "map50_95", "params", "gflops", "cpu_fps")},
              "pycoco AP", row["pycoco"]["stats"][:2], flush=True)
        save(os.environ.get("E1_OUT", "e1_coco_zoo.json"), out)
        del model, module


if __name__ == "__main__":
    main()
