#!/usr/bin/env python3
"""
Batch runner for all experiments. Run from repo root.

Usage:
    python src/run_all.py                        # Run all experiments
    python src/run_all.py --quick                # Quick subset only
    python src/run_all.py --skip-distill         # Skip distillation (requires teacher)
"""
import argparse
import subprocess
import sys
import time


EXPERIMENTS = {
    # Phase 1: Ablation baselines (CIFAR-10, 50 epochs)
    'cifar10_learned_pe': [sys.executable, 'src/main.py', '--config', 'src/configs/vit_learned_pe.json'],
    'cifar10_sinusoidal': [sys.executable, 'src/main.py', '--config', 'src/configs/vit_sinusoidal.json'],
    'cifar10_rope': [sys.executable, 'src/main.py', '--config', 'src/configs/vit_rope.json'],
    'cifar10_struct_impulse': [sys.executable, 'src/main.py', '--config', 'src/configs/vit_struct_impulse.json'],
    'cifar10_struct_mimetic': [sys.executable, 'src/main.py', '--config', 'src/configs/vit_struct_mimetic.json'],
    'cifar10_convit': [sys.executable, 'src/main.py', '--config', 'src/configs/convit_cifar10.json'],

    # Phase 2: Architecture ablations
    'cifar10_ablation_single_head': [sys.executable, 'src/main.py', '--config', 'src/configs/ablation_single_head.json'],
    'cifar10_ablation_fewer_layers': [sys.executable, 'src/main.py', '--config', 'src/configs/ablation_fewer_layers.json'],

    # Phase 3: CNN baseline
    'cifar10_cnn': [sys.executable, 'src/main.py', '--config', 'src/configs/cnn_baseline.json'],

    # Phase 4: CutMix
    'cifar10_cutmix': [sys.executable, 'src/main.py', '--config', 'src/configs/cifar10_cutmix.json'],

    # Phase 5: MNIST baselines (quick)
    'mnist_baseline': [sys.executable, 'src/main.py', '--config', 'src/configs/baseline.json'],
    'mnist_lightweight': [sys.executable, 'src/main.py', '--config', 'src/configs/lightweight.json'],
}

QUICK_EXPERIMENTS = [
    'cifar10_learned_pe',
    'cifar10_struct_impulse',
    'cifar10_struct_mimetic',
    'cifar10_convit',
    'cifar10_rope',
]


def run_experiment(name, cmd):
    print(f"\n{'=' * 70}")
    print(f"Starting: {name}")
    print(f"Command: {' '.join(cmd)}")
    print(f"{'=' * 70}\n")

    start = time.time()
    result = subprocess.run(cmd, capture_output=False)
    elapsed = time.time() - start

    if result.returncode == 0:
        print(f"\n  Completed: {name} ({elapsed:.1f}s)")
    else:
        print(f"\n  FAILED: {name} ({elapsed:.1f}s)")
    return result.returncode == 0


def main():
    parser = argparse.ArgumentParser(description='Run all ViT experiments')
    parser.add_argument('--quick', action='store_true', help='Run a quick subset only')
    parser.add_argument('--skip-distill', action='store_true', help='Skip distillation')
    args = parser.parse_args()

    if args.quick:
        to_run = {k: EXPERIMENTS[k] for k in QUICK_EXPERIMENTS if k in EXPERIMENTS}
    else:
        to_run = dict(EXPERIMENTS)

    if args.skip_distill:
        pass  # No distillation in the default set (requires teacher to be trained first)

    print(f"Total experiments to run: {len(to_run)}")
    successful = 0
    failed = 0

    for name, cmd in to_run.items():
        ok = run_experiment(name, cmd)
        if ok:
            successful += 1
        else:
            failed += 1

    print(f"\n{'=' * 70}")
    print(f"Summary: {successful} succeeded, {failed} failed out of {len(to_run)} total")
    print(f"{'=' * 70}")

    if successful > 0:
        print("\nGenerate comparison:")
        print("  python src/compare_experiments.py")
        print("  python src/generate_report_summary.py")

    return 0 if failed == 0 else 1


if __name__ == '__main__':
    sys.exit(main())
