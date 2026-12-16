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

**Windows, from source:** `. .\scripts\setup_venv_gpu.ps1` creates and activates a
GPU environment (`venv_gpu`) and checks the GPU; [docs/WINDOWS_SETUP.md](docs/WINDOWS_SETUP.md)
also covers how to make training fit the time you have.

**Windows installer:** [docs/BUILD_WINDOWS.md](docs/BUILD_WINDOWS.md) shows how to build
`LOFOP-Models-Generator-v<version>-win64-setup.exe` with PyInstaller and Inno Setup
(one script, `packaging\build_windows.ps1`). The installed app needs no Python. Ready-made
installers are attached to each [GitHub Release](https://github.com/tedo001/lofop-models-generator/releases).

<p align="center">
  <img src="docs/images/fine-tune.png" width="49%" alt="Train & Distill: fine-tuning a trained model">
  <img src="docs/images/dashboard.png" width="49%" alt="Live Dashboard">
</p>

## Google Colab notebooks

No GPU at home? Four notebooks in [`notebooks/`](notebooks/) run in Google Colab's free
GPU runtime (*Runtime → Change runtime type → T4 GPU*). They use LOFOP and the studio's
headless helpers (the CUDA gate and teacher distillation); the desktop UI is not needed.

| Notebook | What it does | Open |
|---|---|---|
| [`train_coco128_colab.ipynb`](notebooks/train_coco128_colab.ipynb) | Downloads and previews **COCO128**, trains a student (`lofop-n/s/m/ex`, `lofop-mb-n/s`, `lf-detr-n/s`, `lf-backv3-t/s`) with optional RT-DETR / RF-DETR teacher distillation, plots the curves, evaluates, shows predictions, exports a fused ONNX model and checks it on the torch-free runtime, then saves the run to Google Drive or a zip. | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/tedo001/lofop-models-generator/blob/main/notebooks/train_coco128_colab.ipynb) |
| [`model_zoo_test_colab.ipynb`](notebooks/model_zoo_test_colab.ipynb) | Tests **every model in `lofop.list_models()`**: opens it, runs it on COCO images (OCR models on a rendered text page, Grounding DINO with your text prompts), times it, counts parameters, exports the native models to ONNX and checks them torch-free, and writes one report table (`zoo_report.csv`) plus a latency chart. A failing model is recorded and the run continues. | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/tedo001/lofop-models-generator/blob/main/notebooks/model_zoo_test_colab.ipynb) |
| [`train_and_finetune_colab.ipynb`](notebooks/train_and_finetune_colab.ipynb) | **Trains a model, then fine-tunes it**, in one project folder on Google Drive, **safe against Colab disconnects**: every epoch saves the full training state (`last.pt`: weights, optimizer, learning-rate schedule, AMP scaler, EMA, position) and `best.pt` atomically to Drive, long epochs also save every `SAVE_EVERY_MINUTES`, and the run saves and stops by itself before `SESSION_HOURS`. Reconnect and *Run all*: finished stages are skipped and the stage in progress resumes at the saved epoch and batch. Ends with curves across all sessions, evaluation, predictions and an ONNX export. | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/tedo001/lofop-models-generator/blob/main/notebooks/train_and_finetune_colab.ipynb) |
| [`finetune_colab.ipynb`](notebooks/finetune_colab.ipynb) | Fine-tunes **every model you trained** (each `best.pt` under a folder, such as the training notebook's Drive runs: `lofop-*`, `lf-detr-*`, `lf-backv3-*`, `-v1`, detection, segmentation and pose) and the **pretrained RT-DETR / RF-DETR / D-FINE / DEIMv2** models you name, on a COCO128 demo subset with new classes or your own COCO / YOLO dataset (zip upload or Drive folder, Roboflow exports included). With new classes each native model gets a new class head and keeps every other weight plus the rows of the classes both datasets share. Scores each model before and after, exports to ONNX, and writes one comparison table (`finetune_report.csv`). | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/tedo001/lofop-models-generator/blob/main/notebooks/finetune_colab.ipynb) |

Training in the notebook follows the studio's rule: it runs only on CUDA and stops with
an explanation on a CPU runtime. COCO128 has 128 images: it checks the pipeline end to
end; train on `coco` for a real model. The native LOFOP models have no published COCO
weights yet, so the zoo test runs them with random weights (it proves they build,
predict and export, not their accuracy). `lf-backv3-*` weights are Meta's DINOv3 weights
(DINOv3 License, not Apache-2.0, gated on the Hugging Face Hub): set `HF_TOKEN` after
accepting the licence to train them; without it, the zoo test builds them from random weights.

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
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
```

## Workspaces

| Workspace | What it does |
|---|---|
| **Datasets** | One-click download and preparation of `coco128`, `coco` 2017, `voc` and `objects365`, with live progress (bytes done of the total, speed, time left, current file) and **Cancel**; a cancelled download resumes where it stopped. Also loads local COCO, YOLO or VOC folders. Each dataset gets health cards (`validate_dataset`, `compute_stats`), a class-distribution chart and an augmented `preview_batch`. |
| **Train & Distill** | Students: `lofop-n/s/m/ex/seg/pos`, `lofop-mb-n/s`, `lf-detr-n/s/ex/seg`. Settings: image size, batch, gradient accumulation (effective batch shown), learning rate, AMP, epoch presets 30/100/300 or custom. Optional teacher: `rtdetr-l`, `rtdetr-x`, `rfdetr-medium` or `rfdetr-large` (Apache-2.0), running in FP16 under `no_grad`. Pause after the epoch, pause now, and resume. **Fine-tune** a model you trained before, optionally with a frozen backbone. |
| **Live Dashboard** | Charts: mAP@50:95, mAP@50, precision, recall and F1; total, box, cls, DFL and distillation losses; learning rate, CUDA VRAM and img/s. Also shows ETA and a benchmark table: params, GFLOPs, CUDA FPS, FP32 and INT8 size. |
| **Validate & Predict** | `evaluate()` with per-class AP, a confusion matrix and an optional teacher-vs-student comparison. Playground for photos, folders, videos and webcam 0, with a confidence slider, class filter, play/pause and scrub bar, and an annotated view side by side with the original. |
| **Export & Publish** | Optional `fuse()`, then ONNX, TensorRT (FP16/INT8, calibrated on your dataset), OpenVINO, LiteRT or TorchScript. Publishing builds a checked fused `.pt` + `.onnx` release with SHA-256 sums and uploads it to `tedo001/LOFOPV1-WEIGHTS` (or your own repository). |

### Screenshots

| | |
|---|---|
| ![Dataset download with progress](docs/images/datasets-download.png) | ![Dataset health and preview](docs/images/datasets.png) |
| Download progress, speed and time left, with Cancel | Health cards, class distribution, augmented preview |
| ![Train & Distill](docs/images/train.png) | ![Training finished](docs/images/train-finished.png) |
| A new model: student, settings, teacher | A finished run offers **Fine-tune this model** and **Validate** |
| ![Fine-tune](docs/images/fine-tune.png) | ![Live Dashboard](docs/images/dashboard.png) |
| Fine-tuning a trained `best.pt` | Live Dashboard |
| ![Validate & Predict](docs/images/validate.png) | ![Export & Publish](docs/images/export.png) |
| Validate & Predict | Export & Publish |
| ![Dark theme dashboard](docs/images/dark-dashboard.png) | ![Dark theme fine-tune](docs/images/dark-fine-tune.png) |
| Dark theme | Dark theme |

### Fine-tuning a trained model

On **Train & Distill**, switch **Start from** to **Fine-tune a trained model**, or press
**Fine-tune this model** when a run finishes. Then:

1. Pick a `best.pt` or `last.pt` (any run in the studio, or **Browse…**). The card shows
   its variant, classes, image size, epochs and best mAP.
2. Choose the dataset to fine-tune on. If its classes match the checkpoint's, the whole
   model keeps its training. If they differ, a new classification head is built for the
   new classes and every weight that still fits (backbone, neck, box layers) is copied.
3. Optionally **Freeze the backbone**: only neck and head train. This is faster, uses
   less GPU memory and suits small datasets.
4. The learning rate drops to 0.001 and the epochs to 30 (switching back to **New
   model** restores your values unless you changed them). Teacher distillation still
   works.

A fine-tune writes a new run, `<original>-ft-DD-MM-YYYY`. The original run is never
changed. Fused (inference-only) checkpoints are refused. Fine-tuning runs on CUDA only,
like all training.

### Cancel anything that takes time

Dataset downloads, health checks, preview rendering, evaluation, benchmarks, exports
and uploads run in a separate worker process with a progress bar and a **Cancel**
button. Cancel stops the worker at once and leaves the app ready for the next job.
Closing the window stops every worker. Training has its own **Pause** buttons (below).

### Pause and resume

**Pause after this epoch** finishes the epoch, validates and saves `last.pt`.
**Pause now** stops after the current optimizer step.

Either way, `last.pt` holds everything needed to continue:

- weights, optimizer, learning-rate schedule, AMP scaler and EMA;
- the position in the epoch and the shuffling seed.

**Resume** continues from that exact step. The resumed weights equal those of an
uninterrupted run: LOFOP's test suite checks this. The one exception is random
augmentation, which is not replayed. Dashboard curves continue across the pause.

Runs are named `<variant>-DD-MM-YYYY`, with the `lofop-` prefix dropped (`lofop-n` trained on
16 December 2026 is `n-16-12-2026`; a second run that day is `n-16-12-2026-2`), and a
fine-tune of run `R` is `R-ft-DD-MM-YYYY`. A typed name must follow the same pattern, and
an existing run is never overwritten. Every run lives in `~/LOFOP-Studio/runs/<name>/`, or
under `$LMG_HOME` if set. Each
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
to exercise the worker thread, pause, resume and fine-tuning. The app itself never
does this.

`lofop-studio --self-test report.json` starts the app without a window, probes the GPU,
runs one background worker and writes a JSON report (exit code 0 when everything works).
The Windows build script runs it on the frozen app.

The screenshots in `docs/images` come from the app itself, rendered offscreen.

## License

Apache-2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE) (bundled OFL fonts).
