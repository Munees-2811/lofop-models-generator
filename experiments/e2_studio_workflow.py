"""E2: the studio's train -> distil -> evaluate -> error analysis -> hard-example
fine-tune loop on the controlled shapes-hard task, through the studio's own code.

The GUI refuses to train without CUDA. This machine has no GPU, so the script
calls the same functions the Train & Distill page runs on its worker thread
(``TrainingConfig.train_kwargs``, ``fine_tune_model``, ``TeacherGuide``), the
Validate & Predict page's ``evaluate_with_records`` and the Error Analysis
panel's ``analyze`` / ``export_hard_examples``, with the model on the CPU.

Splits: models train on ``train`` (600 images) and pick their best epoch on
``pool`` (200). Hard examples are mined from ``train`` only, and every reported
score is on ``test`` (200), which no stage trains on, selects on or mines from;
an assertion checks that the three splits share no image id, file or pixels.

Run names follow the studio's convention (``lmg.naming``); ``runs.json`` maps
each stage to its run folder. Stages are cached in results/e2/*.json, so the
script can be re-run to resume.
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(__file__))
from common import RESULTS, WORK, machine  # noqa: E402
from shapes_hard import CLASSES, build  # noqa: E402

SHAPES = WORK / "shapes"
RUNS = Path(os.environ.get("E2_RUNS", WORK / "e2_runs"))
OUT = Path(os.environ.get("E2_OUT", RESULTS / "e2"))
SIZE = 160
EPOCHS = int(os.environ.get("E2_EPOCHS", "40"))
TEACHER_EPOCHS = int(os.environ.get("E2_TEACHER_EPOCHS", "100"))
FT_EPOCHS = int(os.environ.get("E2_FT_EPOCHS", "10"))
SEEDS = [int(s) for s in os.environ.get("E2_SEEDS", "0,1,2").split(",")]
THREADS = int(os.environ.get("E2_THREADS", "4"))
#: "cpu" for the paper's run; the Colab notebook sets "cuda".
DEVICE = os.environ.get("E2_DEVICE", "cpu")


def spec(train: str, val: str | None) -> dict:
    data = {"format": "coco", "train_source": str(SHAPES / f"{train}.json"),
            "image_root": str(SHAPES / "images")}
    data["val_source"] = str(SHAPES / f"{val}.json") if val else data["train_source"]
    return data


def plain(value):
    """Numbers, strings, lists and dicts only (tensors and arrays become floats/lists)."""
    if isinstance(value, dict):
        return {str(k): plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(v) for v in value]
    if hasattr(value, "tolist"):
        return plain(value.tolist())
    if isinstance(value, (bool, int, float, str)) or value is None:
        return value
    return str(value)


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def cached(name: str, fn):
    path = OUT / f"{name}.json"
    if path.is_file():
        return json.loads(path.read_text())
    result = fn()
    OUT.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=1, default=float))
    return result


def metrics_dict(m) -> dict:
    return {k: float(getattr(m, k)) for k in ("map50", "map50_95", "precision", "recall")}


def train_run(stage: str, *, student: str, seed: int, epochs: int, data: dict, lr: float = 0.01,
              base: str | None = None, teacher: str | None = None) -> dict:
    """One Train & Distill run, as the page's worker thread performs it (minus the CUDA gate).

    The run folder is named as the page names it: ``<variant>-DD-MM-YYYY`` for a new
    model, ``<base run>-ft-DD-MM-YYYY`` for a fine-tune (``lmg.naming``).
    """
    from lofop import LOFOP

    from lmg import naming
    from lmg.distill import TeacherGuide
    from lmg.workers.training import TrainingConfig, fine_tune_model

    RUNS.mkdir(parents=True, exist_ok=True)
    name = naming.run_name(student, RUNS,
                           fine_tune_of=Path(base).parent.name if base else "")
    assert naming.is_run_name(name), name
    run_dir = RUNS / name
    record_run(stage, name)
    cfg = TrainingConfig(student=student, data=data, class_names=list(CLASSES),
                         run_dir=str(run_dir), epochs=epochs, image_size=SIZE, batch_size=16,
                         lr=lr, amp=False, workers=2, strong_augment=True,
                         close_mosaic_epochs=max(1, epochs // 4), base_checkpoint=base)
    cfg.save()
    seed_all(seed)
    if base:
        model = fine_tune_model(base, list(CLASSES), SIZE, DEVICE)
    else:
        model = LOFOP(student, device=DEVICE, image_size=SIZE, class_names=list(CLASSES))
    epochs_log, evals = [], []
    model.add_callback("train.epoch_end", lambda e: epochs_log.append(dict(e.payload)))
    model.add_callback("eval.end", lambda e: evals.append(dict(e.payload).get("metrics", {})))
    kwargs = cfg.train_kwargs(resume=False)
    guide = None
    if teacher:
        teacher_model = LOFOP(teacher, device=DEVICE).eval()
        guide = TeacherGuide(teacher_model, list(CLASSES), device=DEVICE, conf=cfg.teacher_conf,
                             box=cfg.distill_box, soft=cfg.distill_soft,
                             soft_weight=cfg.distill_weight)
        guide.attach(model.model)
        kwargs.update(target_hook=guide.target_hook, loss_hook=guide.loss_hook)
    start = time.perf_counter()
    try:
        model.train(**kwargs)
    finally:
        if guide is not None:
            guide.detach()
    seconds = time.perf_counter() - start

    return {"name": name, "stage": stage, "seed": seed, "epochs": epochs, "seconds": seconds,
            "best": str(run_dir / "best.pt"), "epoch_log": plain(epochs_log), "evals": plain(evals),
            "pseudo_labels": guide.pseudo_labels if guide else 0}


def record_run(stage: str, name: str) -> None:
    """Add ``stage -> run folder`` to runs.json."""
    path = OUT / "runs.json"
    runs = json.loads(path.read_text()) if path.is_file() else {}
    runs[stage] = name
    OUT.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(runs, indent=1))


def split_images(split: str) -> list[dict]:
    return json.loads((SHAPES / f"{split}.json").read_text())["images"]


def check_disjoint() -> dict:
    """Assert that train, pool and test share no image id, file name or pixel content."""
    seen: dict[str, dict[str, set]] = {}
    for split in ("train", "pool", "test"):
        images = split_images(split)
        seen[split] = {
            "ids": {i["id"] for i in images},
            "files": {i["file_name"] for i in images},
            "pixels": {hashlib.sha256((SHAPES / "images" / i["file_name"]).read_bytes())
                       .hexdigest() for i in images},
        }
    for a, b in (("train", "pool"), ("train", "test"), ("pool", "test")):
        for key in ("ids", "files", "pixels"):
            shared = seen[a][key] & seen[b][key]
            assert not shared, f"{a} and {b} share {len(shared)} {key}"
    return {split: len(v["ids"]) for split, v in seen.items()}


def score(checkpoint: str, split: str) -> tuple[dict, list]:
    """Validate & Predict -> Evaluate: metrics plus the per-image records."""
    from lofop import LOFOP

    from lmg.data import load_split
    from lmg.tasks import evaluate_with_records

    model = LOFOP(checkpoint, device=DEVICE)
    dataset = load_split(spec(split, split), "val")
    metrics, records = evaluate_with_records(model, dataset)
    return metrics_dict(metrics), records


def error_analysis(records) -> dict:
    """Error Analysis counts at the panel defaults, plus threshold sweeps."""
    from lmg import analysis

    base = analysis.analyze(records)
    out = {"counts": base.counts(), "sweep_conf": [], "sweep_iou": [], "scores": {}}
    for conf in (0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.7):
        out["sweep_conf"].append({"conf": conf, **analysis.analyze(records, conf=conf).counts()})
    for iou in (0.3, 0.4, 0.5, 0.6, 0.7, 0.75, 0.8, 0.9):
        out["sweep_iou"].append({"iou": iou, **analysis.analyze(records, iou=iou).counts()})
    for kind in analysis.KINDS:
        found = base.select(kind)
        out["scores"][kind] = [f.score for f in found if f.score is not None]
        out.setdefault("ious", {})[kind] = [f.iou for f in found if f.iou is not None]
    # Matched (true-positive) scores for the separation panel.
    tp_scores, tp_ious = [], []
    for record in records:
        pred = np.asarray(record.pred_boxes).reshape(-1, 4) if len(record.pred_boxes) else \
            np.zeros((0, 4))
        gt = np.asarray(record.gt_boxes).reshape(-1, 4) if len(record.gt_boxes) else \
            np.zeros((0, 4))
        if not len(pred) or not len(gt):
            continue
        iou = analysis.box_iou(pred, gt)
        for i in np.argsort(-np.asarray(record.pred_scores)):
            s = float(record.pred_scores[i])
            if s < base.conf:
                continue
            j = int(np.argmax(iou[i]))
            if iou[i, j] >= base.iou and record.pred_labels[i] == record.gt_labels[j]:
                tp_scores.append(s)
                tp_ious.append(float(iou[i, j]))
                iou[:, j] = -1
    out["scores"]["True positives"] = tp_scores
    out["ious"]["True positives"] = tp_ious
    findings_by_image = {}
    for f in base.findings:
        if f.kind != analysis.LOW_CONFIDENCE:
            findings_by_image[f.image_index] = findings_by_image.get(f.image_index, 0) + 1
    out["errors_per_image"] = sorted(findings_by_image.values(), reverse=True)
    out["images"] = len(records)
    hard = analysis.image_order([f for f in base.findings if f.kind != analysis.LOW_CONFIDENCE])
    out["hard_images"] = hard
    return out


def export(name: str, indices: list[int]) -> dict:
    """Error Analysis -> Export hard examples (COCO), from the train split.

    The exported folder becomes the fine-tune's train set; ``pool`` stays its
    validation set, so ``test`` is never touched before the final score.
    """
    from lmg import analysis
    from lmg.data import load_split

    dataset = load_split(spec("train", "train"), "val")
    out = analysis.unique_dir(WORK / "e2_exports", name)
    exported = analysis.export_hard_examples(dataset, indices, out, fmt="coco",
                                             summary={"experiment": f"E2 {name}"})
    chosen = {Path(dataset.image_path(dataset.samples[i])).name for i in indices}
    train_files = {i["file_name"] for i in split_images("train")}
    held_out = {i["file_name"] for s in ("pool", "test") for i in split_images(s)}
    assert chosen <= train_files and not chosen & held_out, "hard examples left the train split"
    exported["data"] = {"format": "coco", "train_source": exported["data"]["train_source"],
                        "train_image_root": exported["data"]["train_image_root"],
                        "val_source": str(SHAPES / "pool.json"),
                        "val_image_root": str(SHAPES / "images")}
    return exported


def main() -> None:
    torch.set_num_threads(THREADS)
    if not (SHAPES / "test.json").is_file():
        build(SHAPES)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "machine.json").write_text(json.dumps(machine(), indent=1))
    (OUT / "splits.json").write_text(json.dumps(
        {"images": check_disjoint(), "train_on": "train", "select_on": "pool",
         "mine_from": "train", "report_on": "test",
         "disjoint": "no shared image id, file name or pixel content (SHA-256)"}, indent=1))

    teacher = cached("teacher", lambda: train_run(
        "teacher", student="lofop-s", seed=0, epochs=TEACHER_EPOCHS,
        data=spec("train", "pool")))
    cached("teacher_test", lambda: score(teacher["best"], "test")[0])

    for seed in SEEDS:
        base = cached(f"student_seed{seed}", lambda s=seed: train_run(
            f"student_seed{s}", student="lofop-n", seed=s, epochs=EPOCHS,
            data=spec("train", "pool")))
        cached(f"student_seed{seed}_test", lambda b=base: score(b["best"], "test")[0])
        kd = cached(f"kd_seed{seed}", lambda s=seed: train_run(
            f"kd_seed{s}", student="lofop-n", seed=s, epochs=EPOCHS,
            data=spec("train", "pool"), teacher=teacher["best"]))
        cached(f"kd_seed{seed}_test", lambda k=kd: score(k["best"], "test")[0])

        def mine(b=base):
            metrics, records = score(b["best"], "train")
            return {"mined_split": "train", "train_metrics": metrics, **error_analysis(records)}

        ea = cached(f"analysis_seed{seed}", mine)
        hard = ea["hard_images"]
        rng = random.Random(1000 + seed)
        randoms = sorted(rng.sample(range(ea["images"]), len(hard)))
        arms = {"hard": hard, "random": randoms, "all": list(range(ea["images"]))}
        for arm, indices in arms.items():
            def tune(arm=arm, indices=indices, b=base, s=seed):
                exported = export(f"shapes-s{s}-{arm}", indices)
                run = train_run(f"ft_{arm}_seed{s}", student="lofop-n", seed=s,
                                epochs=FT_EPOCHS, data=exported["data"], lr=0.001,
                                base=b["best"])
                run["exported"] = {k: exported[k] for k in ("images", "boxes", "path")}
                run["selected"] = {"from_split": "train", "images": len(indices),
                                   "of": ea["images"]}
                return run
            ft = cached(f"ft_{arm}_seed{seed}", tune)
            cached(f"ft_{arm}_seed{seed}_test", lambda f=ft: score(f["best"], "test")[0])
    print("E2 done", flush=True)


if __name__ == "__main__":
    main()
