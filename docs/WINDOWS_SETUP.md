# Windows setup: the `venv_gpu` environment and fast training

How to run LOFOP Studio from source on a Windows PC with an NVIDIA GPU, and how to make
training fit the time you have. To build an installer instead, see
[BUILD_WINDOWS.md](BUILD_WINDOWS.md).

## One command

Open **PowerShell** in the `lofop-models-generator` folder and run (mind the leading
dot and space):

```powershell
. .\scripts\setup_venv_gpu.ps1
```

- **First time:** it creates `venv_gpu`, installs PyTorch with CUDA, LOFOP and the app,
  activates the environment and checks the GPU. That takes a few GB of downloads.
- **Every later time:** it only activates `venv_gpu` and checks the GPU (seconds).

The leading `. ` keeps the environment active in your window afterwards. Without it,
the script installs and checks, but your prompt is not left in `venv_gpu`.

| Option | Effect |
|---|---|
| `-Start` | launch the app at the end |
| `-Update` | after a `git pull`: upgrade LOFOP and reinstall the app |
| `-Cuda cu128` | another PyTorch CUDA build (default `cu126`; `cu118` for older drivers) |
| `-Python 3.11` | another Python version when creating the environment |

Updating to the newest app version:

```powershell
git pull
. .\scripts\setup_venv_gpu.ps1 -Update -Start
```

Close LOFOP Studio before `-Update`: Windows cannot replace `lofop-studio.exe` while the app
runs, and pip stops with *WinError 32 ... being used by another process*. The script
checks this and tells you.

If PowerShell says *running scripts is disabled on this system*, allow local scripts
once and run the command again:

```powershell
Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned
```

## The same, by hand

```powershell
cd C:\Users\<you>\lofop-models-generator

# create once
py -3.12 -m venv venv_gpu
.\venv_gpu\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
pip install --upgrade lofop
pip install --upgrade .

# every time
.\venv_gpu\Scripts\Activate.ps1
lofop-studio
```

In Command Prompt (cmd), activate with `venv_gpu\Scripts\activate.bat`.
`deactivate` leaves the environment.

Check that the environment has the GPU build of PyTorch:

```powershell
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"
```

It should print something like `2.7.1+cu126 12.6 True`. `None` or `False` means a
CPU-only PyTorch, or a driver that is too old for this CUDA build. The version must be
**2.6 or newer**: the teacher models (`rtdetr-*`, `rfdetr-*`) load through the
`transformers` library, which refuses older PyTorch. Older versions fail when training
starts with *AutoModelForObjectDetection requires PyTorch >= 2.6*. Fix:

```powershell
pip install --upgrade torch torchvision --index-url https://download.pytorch.org/whl/cu126
```

## Does the environment make training faster?

No. It makes sure training runs on the GPU (the app refuses to train otherwise), but
how fast a run is depends on its settings. Measured on an RTX 4060 Laptop GPU (8 GB) with
full COCO (118,287 images, batch 16, so 7,392 batches per epoch), lofop-n at 640 with the
`rtdetr-l` teacher ran at about **1.3 s per batch: 2.7 h per epoch**.

What makes it faster, biggest effect first:

| Change | Effect |
|---|---|
| **Teacher off** (untick *Distil from a teacher*) | the teacher is a large model run on every batch; the biggest speed-up |
| **Image size 512** instead of 640 | about 35% less work per image |
| **lofop-n** | the smallest, fastest student |
| **Data workers 6 to 8**, dataset on an SSD | keeps the GPU busy on Windows |
| **Fewer images or classes** | a small custom dataset trains in minutes per epoch |
| **Fine-tune** instead of training from scratch | reuses a trained model; few epochs needed |

Keep **CUDA AMP (FP16)** on: it is the default and is fast on RTX GPUs.

### Fitting a time budget

Read the ETA after about 200 batches and work out the seconds per batch:
ETA ÷ batches left. Then:

```
epochs that fit = hours × 3600 ÷ (seconds per batch × batches per epoch)
```

For full COCO at batch 16 (7,392 batches per epoch) and 6 hours:

| Seconds per batch | One epoch | Epochs in 6 h |
|---|---|---|
| 0.3 | 37 min | 9 |
| 0.5 | 62 min | 5 |
| 0.8 | 99 min | 3 |
| 1.3 | 2.7 h | 2 |

Set **Epochs** to *Custom* with that number, and **Mosaic off for the last N epochs** to
1 for runs of a few epochs (the default 10 would switch mosaic off for the whole run).
Decide early: a paused run resumes with the epoch count it started with.

### Is the GPU the bottleneck?

Task Manager > Performance > GPU, set one graph to **Cuda** (or run `nvidia-smi`):

- **90 to 100%:** the GPU is the limit; only the changes above help.
- **Low and jumping:** image loading is the limit; raise *Data workers* and keep the
  dataset on an SSD.

### "ops python" in the header

The header shows `ops cuda` only when the CUDA Toolkit compiler (`nvcc`) is installed,
so LOFOP can build its native CUDA kernels. Training runs on the GPU either way; the
native kernels speed up only some operations, so expect a modest gain, not a multiple.
The settings above matter far more.

## Where things are

| What | Where |
|---|---|
| Hub datasets | `%USERPROFILE%\.cache\lofop\datasets\` (or `LOFOP_DATASETS_DIR`) |
| Training runs | `%USERPROFILE%\LOFOP-Studio\runs\<run name>\` (`best.pt`, `last.pt`, ...) |
| App log | `%USERPROFILE%\LOFOP-Studio\logs\studio.log` |
