"""
Compare results from different experiments.
Auto-scans ./results/ for experiment logs and plots comparison curves.

Usage:
    python src/compare_experiments.py
    python src/compare_experiments.py --experiments cifar10_vit_learned_pe cifar10_vit_rope
"""
import argparse
import json
import os
import matplotlib.pyplot as plt


def pretty_experiment_name(exp_name, log):
    """Build a concise label for plots/tables from config metadata when available."""
    config = log.get('config', {})
    model_type = config.get('model_type', 'vit')
    pos_enc_type = config.get('pos_enc_type')
    init_scheme = config.get('init_scheme', 'default')

    if model_type == 'cnn':
        return 'CNN Baseline'

    if init_scheme == 'impulse':
        return 'Struct Init (Impulse)'
    if init_scheme == 'mimetic':
        return 'Struct Init (Mimetic)'

    if pos_enc_type == 'rope':
        return 'ViT (RoPE)'
    if pos_enc_type == 'sinusoidal':
        return 'ViT (Sinusoidal PE)'
    if pos_enc_type == 'learned':
        return 'ViT (Learned PE)'

    return exp_name


def infer_comparison_title(experiments):
    """Infer a human-readable title for the comparison figure."""
    labels = [pretty_experiment_name(name, log) for name, log in experiments.items()]
    if any(label.startswith('Struct Init') for label in labels):
        return 'Structured Initialization Comparison'
    return 'Experiment Comparison'


def discover_experiments():
    """Auto-discover all experiments with logs in ./results/."""
    results_dir = './results'
    if not os.path.isdir(results_dir):
        print(f"No results directory found at {results_dir}")
        return {}

    experiments = {}
    for exp_name in os.listdir(results_dir):
        log_path = os.path.join(results_dir, exp_name, 'logs', 'experiment_log.json')
        if os.path.exists(log_path):
            with open(log_path) as f:
                experiments[exp_name] = json.load(f)
    return experiments


def plot_comparison(experiments, metric='test_accuracies', save_path='comparison.png'):
    """Plot comparison of multiple experiments."""
    if not experiments:
        print("No experiments to compare.")
        return

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    figure_title = infer_comparison_title(experiments)
    fig.suptitle(figure_title, fontsize=16)

    for metric_key, label, ylabel, filename in [
        ('test_accuracies', 'Test Accuracy', 'Accuracy', 'comparison_accuracy.png'),
        ('test_losses', 'Test Loss', 'Loss', 'comparison_loss.png'),
    ]:
        ax = axes[0] if metric_key == 'test_accuracies' else axes[1]
        ax.set_title(f'{label} Comparison', fontsize=14)

        for name, log in experiments.items():
            values = log.get(metric_key, [])
            if values:
                display_name = pretty_experiment_name(name, log)
                ax.plot(values, label=display_name, linewidth=1.5)

        ax.set_xlabel('Epoch', fontsize=12)
        ax.set_ylabel(ylabel, fontsize=12)
        ax.legend(fontsize=9, loc='best')
        ax.grid(True, alpha=0.3)

    plt.tight_layout(rect=(0, 0, 1, 0.95))
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"Saved comparison plot to {save_path}")
    plt.close()


def print_table(experiments):
    """Print a summary table of all experiments."""
    if not experiments:
        return

    print(f"\n{'Experiment':<40} {'Best Acc (%)':<15} {'Final Loss':<15} {'Epochs':<10}")
    print("=" * 80)

    for exp_name, log in sorted(experiments.items()):
        display_name = pretty_experiment_name(exp_name, log)
        best_acc = log.get('best_test_accuracy', 0) * 100
        test_losses = log.get('test_losses', [])
        final_loss = test_losses[-1] if test_losses else 0
        epochs = len(log.get('train_losses', []))
        print(f"{display_name:<40} {best_acc:<15.2f} {final_loss:<15.4f} {epochs:<10}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Compare experiment results')
    parser.add_argument('--experiments', nargs='*', default=None,
                        help='Specific experiments to compare (default: auto-discover all)')
    parser.add_argument('--output', type=str, default='comparison.png',
                        help='Output comparison plot path')
    args = parser.parse_args()

    if args.experiments:
        experiments = {}
        for name in args.experiments:
            log_path = f'./results/{name}/logs/experiment_log.json'
            if os.path.exists(log_path):
                with open(log_path) as f:
                    experiments[name] = json.load(f)
            else:
                print(f"Warning: No log found for {name}")
    else:
        experiments = discover_experiments()

    if not experiments:
        print("No experiments found. Train some models first:\n"
              "  python src/main.py --config src/configs/baseline.json\n"
              "  python src/main.py --config src/configs/vit_learned_pe.json\n"
              "  python src/main.py --config src/configs/vit_rope.json")
    else:
        print(f"\nFound {len(experiments)} experiment(s):")
        print_table(experiments)
        plot_comparison(experiments, args.output)
        print("\nTip: Compare specific experiments with:\n"
              f"  python {__file__} --experiments exp1_name exp2_name")
