# ViT-Experiments

[![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

A PyTorch-based Vision Transformer (ViT) experiment framework built from scratch. Supports systematic comparison of positional encodings, architecture ablations, knowledge distillation, CutMix augmentation, and attention visualization — all config-driven and reproducible.

> **Goal**: Not just "train a ViT," but build a clean, configurable pipeline for comparing architectural and training choices on small-scale vision datasets.

---

## Highlights

- **ViT from scratch** — Patch embedding, multi-head self-attention, encoder blocks, and classification head, all hand-written in PyTorch
- **Three positional encoding schemes** — Learned PE, Sinusoidal PE, and Rotary Position Embedding (RoPE)
- **Multiple model variants** — Hand-written ViT, `nn.TransformerEncoder`-based ViT, ConViT (with GPSA), and CNN baseline
- **Knowledge distillation** — Teacher-student training with soft label distillation
- **CutMix augmentation** — Mixup-based data augmentation for regularization
- **Attention visualization** — Heatmap overlays, multi-layer/head inspection, and error analysis
- **Config-driven** — All hyperparameters in JSON; CLI overrides for quick experimentation

---

## Results Overview

| Experiment | Dataset | Accuracy | Params | Notes |
|---|---|---|---|---|
| CNN Baseline | CIFAR-10 | **83.59%** | 374K | Conv-BN-ReLU-MaxPool |
| ViT Teacher | CIFAR-10 | 82.51% | ~900K | 192d, 6 layers |
| Student + Distillation | CIFAR-10 | 81.16% | ~450K | Distilled from teacher |
| Student (direct) | CIFAR-10 | 80.35% | ~450K | Trained from scratch |
| ViT + Learned PE | CIFAR-10 | 74.23% | 210K | ViT paper baseline |
| ViT + CutMix | CIFAR-10 | 72.27% | 210K | CutMix augmentation |
| Ablation: Single Head | CIFAR-10 | 72.27% | — | 1 attention head |
| ViT + RoPE | CIFAR-10 | 70.89% | 210K | Rotary position encoding |
| Ablation: Fewer Layers | CIFAR-10 | 68.29% | — | 2 encoder layers |
| ViT + Sinusoidal PE | CIFAR-10 | 66.62% | 142K | Fixed sinusoidal encoding |
| ViT + Learned PE | MNIST | **99.14%** | 210K | Near-perfect on simple data |

> **Key insight**: On small datasets, CNNs still benefit from their inductive bias (83.59% vs 74.23%). Positional encoding choice significantly impacts ViT performance (Learned > RoPE > Sinusoidal). Layer count matters more than head count for ViT capacity.

---

## Project Structure

```
ViT-Experiments/
├── src/
│   ├── main.py                       # Entry point: loads config, merges CLI, runs Solver
│   ├── model.py                      # ViT core: EmbedLayer, SelfAttention, Encoder, Classifier
│   ├── solver.py                     # Training loop, AdamW + warmup + cosine decay, distillation
│   ├── data_loader.py               # Dataset loaders (MNIST, CIFAR-10/100, SVHN, FashionMNIST)
│   ├── cnn_model.py                 # SimpleCNN baseline
│   ├── convit_model.py              # ConViT with GPSA attention blocks
│   ├── run_all.py                   # Batch runner for all experiments
│   │
│   ├── visualize_attention.py       # MNIST attention heatmaps
│   ├── visualize_attention_cifar10.py  # CIFAR-10 attention heatmaps
│   ├── visualize_attention_v2.py    # Multi-layer/head attention visualization
│   ├── error_analysis.py            # Confusion matrix and per-class error breakdown
│   ├── analyze_attention.py         # Wrong-prediction attention analysis
│   ├── test_predictions.py          # MNIST random sample predictions
│   ├── test_cifar10_predictions.py  # CIFAR-10 random sample predictions
│   ├── compare_experiments.py       # Auto-discover results and plot comparison curves
│   ├── generate_report_summary.py   # Generate formatted summary tables
│   │
│   └── configs/                     # JSON config files (20 experiments)
│       ├── baseline.json            # MNIST default
│       ├── vit_learned_pe.json      # CIFAR-10 + Learned PE
│       ├── vit_sinusoidal.json      # CIFAR-10 + Sinusoidal PE
│       ├── vit_rope.json            # CIFAR-10 + RoPE
│       └── ...                      # See configs/README.md for full listing
│
├── assets/
│   └── figures/                     # Result figures (comparison, attention maps, etc.)
├── docs/
│   ├── experiment_summary.md        # Experiment conclusions
│   └── reproduction.md              # Detailed reproduction guide
├── report.md                        # Full experiment report (Chinese)
├── requirements.txt                 # Python dependencies
├── LICENSE                          # MIT
└── .gitignore
```

---

## Installation

```bash
# Clone the repo
git clone https://github.com/YOUR_USERNAME/ViT-Experiments.git
cd ViT-Experiments

# Install dependencies
pip install -r requirements.txt
```

**Dependencies**: `torch >= 2.0`, `torchvision`, `numpy`, `matplotlib`, `scikit-learn`, `seaborn`

---

## Quick Start

### Training

All experiments are launched via `src/main.py` with a JSON config:

```bash
# MNIST baseline (20 epochs, fast)
python src/main.py --config src/configs/baseline.json

# CIFAR-10 with Learned PE (50 epochs)
python src/main.py --config src/configs/vit_learned_pe.json

# CIFAR-10 with RoPE
python src/main.py --config src/configs/vit_rope.json

# CNN baseline for comparison
python src/main.py --config src/configs/cnn_baseline.json

# Knowledge distillation
python src/main.py --config src/configs/teacher_cifar10.json      # Step 1: train teacher
python src/main.py --config src/configs/distill_cifar10.json      # Step 2: distill to student
python src/main.py --config src/configs/student_cifar10.json      # Step 3: baseline comparison

# CutMix augmentation
python src/main.py --config src/configs/cifar10_cutmix.json

# CLI overrides (any JSON key)
python src/main.py --config src/configs/baseline.json --epochs 100 --batch_size 64
```

### Batch Run

```bash
python src/run_all.py              # Full experiment suite
python src/run_all.py --quick      # Quick subset (5 experiments)
```

### Analysis (post-training)

```bash
# Attention visualization
python src/visualize_attention.py --config src/configs/baseline.json
python src/visualize_attention_cifar10.py --config src/configs/vit_learned_pe.json
python src/visualize_attention_v2.py --config src/configs/baseline.json --cols 0:all 2:1 5:3

# Error analysis
python src/error_analysis.py --config src/configs/baseline.json

# Prediction samples
python src/test_predictions.py --config src/configs/baseline.json
python src/test_cifar10_predictions.py --config src/configs/vit_learned_pe.json

# Compare experiments
python src/compare_experiments.py
python src/compare_experiments.py --experiments cifar10_vit_learned_pe cifar10_vit_rope

# Report summary
python src/generate_report_summary.py
```

---

## Features

### 1. Vision Transformer from Scratch

`src/model.py` implements the full ViT pipeline:
- **Patch Embedding** — Conv2D-based patch extraction and linear projection
- **Multi-Head Self-Attention** — Hand-written with optional RoPE integration
- **Encoder Block** — Pre-LayerNorm, residual connections, MLP with GELU
- **CLS Token Classification** — Extract CLS token, apply Tanh + Linear for logits

Two variants: hand-written `VisionTransformer` and `VisionTransformer_pytorch` (using `nn.TransformerEncoderLayer`).

### 2. Positional Encoding Comparison

| Method | Config Key | Description |
|---|---|---|
| Learned PE | `pos_enc_type: "learned"` | Learnable position embeddings (ViT paper) |
| Sinusoidal PE | `pos_enc_type: "sinusoidal"` | Fixed sinusoidal encoding (Transformer paper) |
| RoPE | `pos_enc_type: "rope"` | Rotary position embeddings applied to Q/K (RoFormer) |

### 3. Knowledge Distillation

Teacher-student training with soft label distillation (inspired by DeiT):
1. Train a larger teacher model (192d, 6 layers, ~900K params)
2. Train a smaller student (128d, 4 layers, ~450K params) with combined hard + soft loss
3. Compare against student trained from scratch

### 4. Data Augmentation

- **Standard**: RandomCrop, RandomHorizontalFlip, RandAugment (CIFAR-10/100)
- **CutMix**: Patch-level mixing with beta-distributed mixing ratio

### 5. Interpretability

- **Attention heatmaps** — Visualize CLS token attention on input images
- **Multi-layer/head inspection** — Examine any layer or head combination
- **Error analysis** — Confusion matrices, per-class accuracy, misclassification patterns

---

## Experiments

| Config | Dataset | PE Type | Epochs | Key Feature |
|--------|---------|---------|--------|-------------|
| `baseline.json` | MNIST | learned | 20 | Default baseline |
| `lightweight.json` | MNIST | learned | 20 | Smaller/faster variant |
| `vit_learned_pe.json` | CIFAR-10 | learned | 50 | PE comparison baseline |
| `vit_sinusoidal.json` | CIFAR-10 | sinusoidal | 50 | PE comparison |
| `vit_rope.json` | CIFAR-10 | rope | 50 | PE comparison |
| `vit_struct_impulse.json` | CIFAR-10 | learned | 50 | Structured init (impulse) |
| `vit_struct_mimetic.json` | CIFAR-10 | learned | 50 | Structured init (mimetic) |
| `convit_cifar10.json` | CIFAR-10 | — | 50 | ConViT with GPSA blocks |
| `ablation_single_head.json` | CIFAR-10 | learned | 50 | 1 attention head |
| `ablation_fewer_layers.json` | CIFAR-10 | learned | 50 | 2 encoder layers |
| `cnn_baseline.json` | CIFAR-10 | — | 50 | CNN vs ViT comparison |
| `teacher_cifar10.json` | CIFAR-10 | learned | 50 | Teacher (192d, 6 layers) |
| `student_cifar10.json` | CIFAR-10 | learned | 50 | Student (128d, 4 layers) |
| `distill_cifar10.json` | CIFAR-10 | learned | 50 | Distillation training |
| `cifar10_cutmix.json` | CIFAR-10 | learned | 50 | CutMix augmentation |

See `src/configs/README.md` for additional configs and details.

---

## Results Gallery

### Experiment Comparison
![Comparison](assets/figures/comparison.png)

### CIFAR-10 Predictions
![Predictions](assets/figures/predictions_cifar10.png)

### Attention Heatmap
![Attention](assets/figures/attention_heatmap.png)

### Confusion Matrix (ViT + Learned PE)
![Confusion Matrix](assets/figures/confusion_matrix_cifar10.png)

### CNN Baseline Confusion Matrix
![CNN Confusion](assets/figures/confusion_matrix_cnn.png)

---

## Reproduction

1. Install dependencies: `pip install -r requirements.txt`
2. Choose a config from `src/configs/`
3. Run training: `python src/main.py --config src/configs/<name>.json`
4. Results are saved to `results/<dataset>_<name>/` (logs, model checkpoints, figures)

See `docs/reproduction.md` for detailed steps.

---

## License

MIT — feel free to use this code for learning, research, or portfolio purposes.
