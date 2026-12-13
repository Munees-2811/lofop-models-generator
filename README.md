# LOFOP Models Generator

A desktop studio for building [LOFOP](https://github.com/tedo001/LOFOP) detection
models. It covers datasets, CUDA training with optional teacher distillation, live
telemetry, validation, export and publishing to the LOFOP weights hub, all in one
PySide6 app.

```bash
git clone https://github.com/tedo001/lofop-models-generator
cd lofop-models-generator
pip install .
lofop-studio            # or: python -m lmg
```

Requires **LOFOP ≥ 1.3.1** (resumable stops, per-batch events and training hooks).

## Training needs an NVIDIA GPU

Training runs **only on CUDA** (`device="cuda"`). It never falls back to the CPU.

- The app checks `torch.cuda.is_available()` at startup and again right before every run.
- Without CUDA, **Start training** and **Resume** stay disabled. A red banner explains
  why and shows the `lofop doctor` report.
- If `nvcc` is on `PATH` (or in `CUDA_HOME`), the app builds LOFOP's native CUDA kernels
  at startup (`build_native(cuda=True)`). The header badge shows the active ops backend.
- CUDA mixed precision (AMP, FP16) is on by default.

Validation, prediction and export use CUDA when it is present. Otherwise they run on
the CPU, and the page says so.

Install a CUDA build of PyTorch first, for example:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu124
```

## Workspaces

| Workspace | What it does |
|---|---|
| **Datasets** | One-click download and preparation of `coco128`, `coco` 2017, `voc` and `objects365`. Also loads local COCO, YOLO or VOC folders. Each dataset gets health cards (`validate_dataset`, `compute_stats`), a class-distribution chart and an augmented `preview_batch`. |
| **Train & Distill** | Students: `lofop-n/s/m/ex/seg/pos`, `lofop-mb-n/s`, `lf-detr-n/s/ex/seg`. Settings: image size, batch, gradient accumulation (effective batch shown), learning rate, AMP, epoch presets 30/100/300 or custom. Optional teacher: `rtdetr-l`, `rtdetr-x`, `rfdetr-medium` or `rfdetr-large` (Apache-2.0), running in FP16 under `no_grad`. Pause after the epoch, pause now, and resume. |
| **Live Dashboard** | Charts: mAP@50:95, mAP@50, precision, recall and F1; total, box, cls, DFL and distillation losses; learning rate, CUDA VRAM and img/s. Also shows ETA and a benchmark table: params, GFLOPs, CUDA FPS, FP32 and INT8 size. |
| **Validate & Predict** | `evaluate()` with per-class AP, a confusion matrix and an optional teacher-vs-student comparison. Playground for photos, folders, videos and webcam 0, with a confidence slider, class filter, play/pause and scrub bar, and an annotated view side by side with the original. |
| **Export & Publish** | Optional `fuse()`, then ONNX, TensorRT (FP16/INT8, calibrated on your dataset), OpenVINO, LiteRT or TorchScript. Publishing builds a checked fused `.pt` + `.onnx` release with SHA-256 sums and uploads it to `tedo001/LOFOPV1-WEIGHTS` (or your own repository). |

### Pause and resume

**Pause after this epoch** finishes the epoch, validates and saves `last.pt`.
**Pause now** stops after the current optimizer step.

Either way, `last.pt` holds everything needed to continue:

- weights, optimizer, learning-rate schedule, AMP scaler and EMA;
- the position in the epoch and the shuffling seed.

**Resume** continues from that exact step. The resumed weights equal those of an
uninterrupted run: LOFOP's test suite checks this. The one exception is random
augmentation, which is not replayed. Dashboard curves continue across the pause.

Every run lives in `~/LOFOP-Studio/runs/<name>/`, or under `$LMG_HOME` if set. Each
run folder holds `session.json`, `last.pt`, `best.pt` and `telemetry.json`.

### Teacher distillation

Choosing a teacher adds two terms:

- **Box distillation** (detection students): confident teacher boxes that the ground
  truth does not already cover become extra targets.
- **Soft-logit distillation** (dense-head `lofop-*` students): a `distill` loss
  pulls the student's class logits inside each teacher box towards the teacher's
  score.

Only classes whose names the teacher and student share are distilled. Non-Apache
RF-DETR weights (`atto`, `femto`, `pico`, `xl`, `2xl`) are never offered, and LOFOP's
own guardrail refuses them as well.

## Development

```bash
pip install -e ".[dev]"
QT_QPA_PLATFORM=offscreen pytest
ruff check src tests
```

The tests need no GPU. They replace the CUDA checks and train a tiny model on the CPU
to exercise the worker thread, pause and resume. The app itself never does this.

## License

Apache-2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE) (bundled OFL fonts).
