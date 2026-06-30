# Config Files

All configs are loaded by `src/main.py --config <path>`. CLI arguments override matching JSON keys.

## Naming Convention

- `vit_*.json` — ViT variants with different positional encodings or initializations
- `ablation_*.json` — Architecture ablation studies
- `cifar10*.json` — CIFAR-10 experiments
- `teacher_*` / `student_*` / `distill_*` — Knowledge distillation pipeline

## Primary Experiments (used in `run_all.py`)

| Config | Dataset | PE Type | Epochs | Notes |
|--------|---------|---------|--------|-------|
| `baseline.json` | MNIST | learned | 20 | Default MNIST baseline |
| `lightweight.json` | MNIST | learned | 20 | Smaller/faster variant |
| `vit_learned_pe.json` | CIFAR-10 | learned | 50 | PE comparison baseline |
| `vit_sinusoidal.json` | CIFAR-10 | sinusoidal | 50 | PE comparison |
| `vit_rope.json` | CIFAR-10 | rope | 50 | PE comparison |
| `vit_struct_impulse.json` | CIFAR-10 | learned | 50 | Structured init (impulse) |
| `vit_struct_mimetic.json` | CIFAR-10 | learned | 50 | Structured init (mimetic) |
| `convit_cifar10.json` | CIFAR-10 | — | 50 | ConViT with GPSA |
| `ablation_single_head.json` | CIFAR-10 | learned | 50 | 1 attention head |
| `ablation_fewer_layers.json` | CIFAR-10 | learned | 50 | 2 encoder layers |
| `cnn_baseline.json` | CIFAR-10 | — | 50 | CNN baseline |
| `cifar10_cutmix.json` | CIFAR-10 | learned | 50 | CutMix augmentation |
| `teacher_cifar10.json` | CIFAR-10 | learned | 50 | Teacher (192d, 6 layers) |
| `student_cifar10.json` | CIFAR-10 | learned | 50 | Student (128d, 4 layers) |
| `distill_cifar10.json` | CIFAR-10 | learned | 50 | Knowledge distillation |

## Additional Configs

Can be used directly with `python src/main.py --config <path>`:

| Config | Dataset | Notes |
|--------|---------|-------|
| `cifar10.json` | CIFAR-10 | Full 100-epoch CIFAR-10 run |
| `cifar10_efficient.json` | CIFAR-10 | Efficient CIFAR-10 variant |
| `cifar100_efficient.json` | CIFAR-100 | CIFAR-100 experiment |
| `optimization.json` | MNIST | Larger model, more epochs |
| `optimization_adamw.json` | MNIST | AdamW optimization variant |
