# Actor-Independent Emotion Recognition on RAVDESS

CS 466 Deep Learning term project, Özyeğin University, Fall 2026.
Emirhan Mansur, Eren Sina Kızmaz, Onur Alp Yaran.

We classify the acted emotion (8 classes) of RAVDESS speech clips from video, from audio and from both, and we
evaluate every model on actors that were never seen during training. Selected models are also evaluated on a random
clip split of the same size, to measure how much a random split inflates the results.

All models use the same folds (`splits/splits.csv`) and the same training loop (`src/train.py`).

## Repository layout

```
src/            all code (see the table below)
splits/         cross-validation folds and per-fold normalization statistics (shared by all experiments)
results/        one folder per experiment, one subfolder per fold:
                predictions.csv (per-clip test predictions and class probabilities),
                metrics.json, history.csv (per-epoch training curves), config.json (all settings);
                results/analysis/ holds the summary table, the McNemar tests and the report figures
data/           not in the repository: raw and preprocessed data (created by the scripts below)
checkpoints/    not in the repository: trained weights
```

| File | Purpose |
|---|---|
| `src/download_ravdess.py` | Downloads the 25 RAVDESS speech archives from Zenodo, checks MD5, extracts to `data/raw/` |
| `src/inspect_data.py` | Read-only check of the raw files: names, counts, resolution, frame rate, durations, stereo files, mismatches |
| `src/extract_frames.py` | 16 evenly spaced frames per video-only (02) clip, center crop 720×720, resized to 224×224, cached as `.npy`; writes `data/processed/index.csv` |
| `src/make_splits.py` | Builds `splits/splits.csv`: 4 actor-independent folds (gender-balanced, 14/4/6 actors) and 4 random clip folds of the same size (840/240/360 clips) |
| `src/dataset.py` | `RavdessFrames` dataset; computes `splits/norm_stats.json` (per-fold training statistics) |
| `src/train.py` | Shared training and evaluation loop (AdamW, cross-entropy, cosine schedule, early stopping on validation accuracy) |
| `src/models_scratch.py` | Video models trained from scratch: early fusion, late fusion, 3D CNN, CNN-LSTM |
| `src/models_pretrained.py` | Pretrained video models: ResNet-18 (mean or GRU over frames), R(2+1)D-18 |
| `src/extract_audio.py` | Log-mel spectrograms (16 kHz, 4 s) and per-fold audio normalization statistics |
| `src/audio_dataset.py` | `RavdessAudio` and `RavdessAudioVisual` datasets |
| `src/audio_models.py`, `src/train_audio.py` | Audio models (CNN from scratch, ImageNet-pretrained ResNet-18) and their training script |
| `src/fusion_models.py`, `src/train_fusion.py` | Audio-visual feature fusion model and its training script |
| `src/late_fusion.py` | Probability averaging of a video and an audio experiment |
| `src/eval_analysis.py` | McNemar tests, 7-class (neutral + calm merged) analysis, confusion matrices |
| `src/generate_report_artifacts.py` | Summary table of all models, all McNemar tests and the report figures in `results/analysis/` |

## Setup

Python 3.11 or newer. From the repository root:

```
python -m venv .venv
.\.venv\Scripts\Activate.ps1          (Windows PowerShell; on Linux/macOS: source .venv/bin/activate)
pip install -r requirements.txt
```

PyTorch must match your GPU. For example, with an NVIDIA GPU and CUDA 13 drivers we used:

```
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu132
```

## Reproducing the results

Run all commands from the repository root.

**1. Data** (about 13 GB download):

```
python src/download_ravdess.py
python src/inspect_data.py
python src/extract_frames.py
python src/make_splits.py
python src/dataset.py
python src/extract_audio.py
```

`splits/splits.csv`, `splits/norm_stats.json` and `splits/audio_norm_stats.json` are already in the repository, so the
last three steps only recreate them.

**2. Video models trained from scratch** (`--folds random` runs the same model on the random clip folds):

```
python src/train.py --model models_scratch:early_fusion --exp scratch_early_fusion --folds actor
python src/train.py --model models_scratch:early_fusion --exp scratch_early_fusion --folds random
python src/train.py --model models_scratch:early_fusion --exp scratch_early_fusion_aug --folds actor --augment
python src/train.py --model models_scratch:early_fusion --exp scratch_early_fusion_aug --folds random --augment
python src/train.py --model models_scratch:late_fusion --exp scratch_late_fusion_aug --folds actor --augment
python src/train.py --model models_scratch:c3d_small --exp scratch_c3d_aug --folds actor --augment
python src/train.py --model models_scratch:cnn_lstm --exp scratch_cnn_lstm_aug --folds actor --augment
```

**3. Pretrained video models** (ImageNet statistics for ResNet-18, Kinetics statistics for R(2+1)D-18):

```
python src/train.py --model models_pretrained:resnet18_mean --exp pretrained_resnet18_mean_224 --folds actor --size 224 --lr 1e-4 --mean 0.485 0.456 0.406 --std 0.229 0.224 0.225 --preload
python src/train.py --model models_pretrained:resnet18_mean --exp pretrained_resnet18_mean_224_aug --folds actor --size 224 --lr 1e-4 --augment --mean 0.485 0.456 0.406 --std 0.229 0.224 0.225 --preload
python src/train.py --model models_pretrained:resnet18_mean --exp pretrained_resnet18_mean_112_aug --folds actor --size 112 --lr 1e-4 --augment --mean 0.485 0.456 0.406 --std 0.229 0.224 0.225 --preload
python src/train.py --model models_pretrained:resnet18_gru --exp pretrained_resnet18_gru_224_aug --folds actor --size 224 --lr 1e-4 --augment --mean 0.485 0.456 0.406 --std 0.229 0.224 0.225 --preload
python src/train.py --model models_pretrained:r2plus1d18_partial --exp pretrained_r2plus1d18_112_aug --folds actor --size 112 --lr 1e-4 --augment --mean 0.43216 0.394666 0.37645 --std 0.22803 0.22145 0.216989 --preload
```

The R(2+1)D-18 run was repeated with `--folds random`.

**4. Audio and audio-visual models:**

```
python src/train_audio.py --model audio_models:audio_cnn --exp audio_cnn_scratch --folds actor --channels 1 --augment --preload --epochs 60 --lr 5e-4 --patience 15
python src/train_audio.py --model audio_models:audio_resnet18 --exp audio_resnet18_pretrained --folds actor --channels 3 --augment --preload --epochs 40 --lr 3e-4 --patience 10
python src/train_fusion.py --model fusion_models:av_resnet18_fusion --exp av_resnet18_fusion --folds actor --frame-size 112 --lr 1e-4 --batch-size 8 --epochs 30 --patience 8 --augment
python src/late_fusion.py --video-exp pretrained_r2plus1d18_112_aug --audio-exp audio_resnet18_pretrained --out-exp av_late_fusion_r2plus1d_audio
```

**5. Analysis:**

```
python src/eval_analysis.py --exp audio_cnn_scratch --scheme actor
python src/eval_analysis.py --compare audio_cnn_scratch audio_resnet18_pretrained --scheme actor
python src/generate_report_artifacts.py
```

The exact settings of every run are stored in `results/<experiment>/<fold>/config.json`. Each fold of each experiment
was trained once with seed 0.

## Data and license

The RAVDESS dataset is not included. It is available at https://zenodo.org/records/1188976 under the
CC BY-NC-SA 4.0 license. Please cite: S. R. Livingstone and F. A. Russo, The Ryerson Audio-Visual Database of
Emotional Speech and Song (RAVDESS), PLoS ONE 13(5): e0196391, 2018.

The code was written by the team with PyTorch and torchvision, with help from AI assistants (Claude and ChatGPT)
for writing and debugging code. No external code base was used. Pretrained weights come from torchvision
(ResNet-18 on ImageNet, R(2+1)D-18 on Kinetics-400).
