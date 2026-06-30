# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

Vision Transformer (ViT) from scratch in PyTorch for image classification. Two implementations: a hand-written multi-head self-attention and a variant using `nn.TransformerEncoder`. Supports three positional encoding methods: learned, sinusoidal, and RoPE. Includes CNN baseline, knowledge distillation, and CutMix augmentation.

## Running Experiments

All commands run from the repo root.

```bash
# Config-driven (primary — loads JSON, CLI overrides)
python src/main.py                                                  # baseline.json (MNIST)
python src/main.py --config src/configs/vit_rope.json               # CIFAR-10 + RoPE
python src/main.py --config src/configs/cnn_baseline.json           # CNN baseline
python src/main.py --config src/configs/distill_cifar10.json        # Knowledge distillation
python src/main.py --config src/configs/cifar10_cutmix.json         # +CutMix augmentation
python src/main.py --dataset cifar10 --epochs 50                    # CLI override

# Batch run all experiments
python src/run_all.py                                               # Full suite
python src/run_all.py --quick                                       # Quick subset
```

## Analysis Scripts (post-training)

All scripts accept `--config` to locate the model checkpoint and read architecture params:

```bash
# MNIST (trained with baseline.json)
python src/test_predictions.py --config src/configs/baseline.json
python src/error_analysis.py --config src/configs/baseline.json
python src/visualize_attention.py --config src/configs/baseline.json

# CIFAR-10 (trained with vit_learned_pe.json)
python src/test_cifar10_predictions.py --config src/configs/vit_learned_pe.json
python src/visualize_attention_cifar10.py --config src/configs/vit_learned_pe.json

# Advanced attention viz (config-driven, arbitrary layers/heads)
python src/visualize_attention_v2.py --config src/configs/baseline.json --cols 0:all 2:1 5:3

# Wrong prediction analysis
python src/analyze_attention.py --config src/configs/baseline.json --num_samples 5

# Compare experiments
python src/compare_experiments.py
python src/compare_experiments.py --experiments cifar10_vit_learned_pe cifar10_vit_rope
python src/generate_report_summary.py
```

## Architecture

```
src/
├── main.py                  # Entry: loads JSON config → merges CLI → runs Solver
├── model.py                 # ViT modules: EmbedLayer (3 PE types), SelfAttention (RoPE),
│                            #   Encoder, Classifier, VisionTransformer, VisionTransformer_pytorch
├── solver.py                # Train/test loop, AdamW + warmup + cosine decay,
│                            #   optional distillation loss, CutMix, experiment logging
├── data_loader.py           # Dataset loaders with augmentations + CutMix
├── cnn_model.py             # SimpleCNN baseline (Conv-BN-ReLU-MaxPool ×2 + GAP)
├── convit_model.py          # ConViT with GPSA attention blocks
├── configs/                 # JSON configs (see below)
│
├── analyze_attention.py           # Wrong-prediction analysis with attention
├── compare_experiments.py          # Auto-discover results/ → plot comparison curves
├── generate_report_summary.py      # Final report summary table
├── run_all.py                      # Batch runner for all experiments
│
├── visualize_attention.py          # MNIST attention heatmaps (last layer)
├── visualize_attention_v2.py       # CLI-driven, any layer/head combination
├── visualize_attention_cifar10.py  # CIFAR-10 attention heatmaps
├── error_analysis.py               # Confusion matrix & per-class breakdown
├── test_predictions.py             # Random sample predictions (MNIST)
└── test_cifar10_predictions.py     # Random sample predictions (CIFAR-10)
```

**Model pipeline**: `EmbedLayer` (Conv2D patchify + positional encoding + CLS token → patch embeddings) → `Encoder` blocks (Pre-LN → SelfAttention → residual → Pre-LN → MLP GELU → residual) → final LayerNorm → `Classifier` (CLS token → Tanh → Linear → logits).

**Three positional encoding methods**: `pos_enc_type` in config (`"learned"` / `"sinusoidal"` / `"rope"`):
- **Learned**: standard learnable position embeddings (ViT paper)
- **Sinusoidal**: fixed sinusoidal encoding (Transformer paper)
- **RoPE**: rotary position embeddings applied to Q/K inside attention (RoFormer paper)

**Two ViT variants**: `VisionTransformer` (hand-written multi-head attention with optional RoPE) and `VisionTransformer_pytorch` (uses `nn.TransformerEncoderLayer`). Toggle via `use_torch_transformer_layers` in config.

**Config system**: `src/main.py` loads a JSON file, CLI arguments override matching keys. Every JSON key can be overridden via CLI.

**Checkpoints & outputs**: Per experiment under `./results/<dataset>_<name>/`:
```
results/<dataset>_<name>/
├── logs/experiment_log.json    # Full training record
├── models/ViT_model.pt         # Model checkpoint
└── figures/                    # Loss/accuracy curves, confusion matrices
```

## Experiments

| Config | Dataset | PE Type | Epochs | Key Feature |
|--------|---------|---------|--------|-------------|
| `baseline.json` | MNIST | learned | 20 | Default |
| `lightweight.json` | MNIST | learned | 20 | Smaller, faster |
| `optimization.json` | MNIST | learned | 30 | Larger model |
| `cifar10.json` | CIFAR-10 | learned | 100 | Full CIFAR-10 |
| `vit_learned_pe.json` | CIFAR-10 | learned | 50 | PE comparison baseline |
| `vit_sinusoidal.json` | CIFAR-10 | sinusoidal | 50 | PE comparison |
| `vit_rope.json` | CIFAR-10 | rope | 50 | PE comparison |
| `ablation_single_head.json` | CIFAR-10 | learned | 50 | 1 attention head |
| `ablation_fewer_layers.json` | CIFAR-10 | learned | 50 | 2 encoder layers |
| `cnn_baseline.json` | CIFAR-10 | — | 50 | CNN vs ViT |
| `teacher_cifar10.json` | CIFAR-10 | learned | 50 | Teacher (192d, 6 layers) |
| `student_cifar10.json` | CIFAR-10 | learned | 50 | Student (128d, 4 layers) |
| `distill_cifar10.json` | CIFAR-10 | learned | 50 | Distill from teacher |
| `cifar10_cutmix.json` | CIFAR-10 | learned | 50 | +CutMix augmentation |

## Knowledge Distillation

Run in order:
```bash
# 1. Train teacher
python src/main.py --config src/configs/teacher_cifar10.json

# 2. Train student with distillation (loads teacher checkpoint automatically)
python src/main.py --config src/configs/distill_cifar10.json

# 3. Train student from scratch (baseline for comparison)
python src/main.py --config src/configs/student_cifar10.json

# 4. Compare results
python src/compare_experiments.py --experiments cifar10_teacher cifar10_student cifar10_student_distill
```

## Dependencies

`torch`, `torchvision`, `numpy`, `matplotlib`, `scikit-learn`, `seaborn`. Install via `pip install -r requirements.txt`.

## Config Reference

See `src/configs/README.md` for a complete listing of all config files with dataset, PE type, and notes.
