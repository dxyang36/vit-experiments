"""
Generate summary table for final report.
Compares all discovered experiments or specified ones.

Usage:
    python src/generate_report_summary.py
    python src/generate_report_summary.py cifar10_vit_learned_pe cifar10_vit_rope
"""
import argparse
import json
import os


def load_experiment_log(experiment_name):
    log_path = f'./results/{experiment_name}/logs/experiment_log.json'
    if os.path.exists(log_path):
        with open(log_path) as f:
            return json.load(f)
    return None


def pretty_experiment_name(exp_name, log):
    config = log.get('config', {})
    model_type = config.get('model_type', 'vit')
    pos_enc_type = config.get('pos_enc_type')
    init_scheme = config.get('init_scheme', 'default')

    if model_type == 'cnn':
        return 'CNN Baseline'
    if model_type == 'convit':
        return 'ConViT'
    if init_scheme == 'impulse':
        return 'Struct Init (Impulse)'
    if init_scheme == 'mimetic':
        return 'Struct Init (Mimetic)'
    if pos_enc_type == 'rope':
        return 'ViT (RoPE)'
    if pos_enc_type == 'sinusoidal':
        return 'ViT (Sinusoidal PE)'
    return 'ViT (Learned PE)'


def build_config_label(config):
    model_type = config.get('model_type', 'vit')
    init_scheme = config.get('init_scheme', 'default')
    pos_enc_type = config.get('pos_enc_type', 'learned')
    embed_dim = config.get('embed_dim', '-')
    cutmix = config.get('cutmix_alpha', '-')

    if model_type == 'cnn':
        return f"cnn | {cutmix} | {embed_dim}d"
    if model_type == 'convit':
        locality_strength = config.get('locality_strength', '-')
        locality_heads = config.get('n_gpsa_layers', '-')
        return f"convit | loc={locality_strength} | gpsa={locality_heads}"
    if init_scheme != 'default':
        return f"{pos_enc_type} | {init_scheme} | {embed_dim}d"
    return f"{pos_enc_type} | {cutmix} | {embed_dim}d"


def generate_comparison_table(experiments):
    print(f"{'Experiment':<40} {'Best Acc (%)':<15} {'Final Loss':<15} {'Epochs':<10} {'Config':<26}")
    print("=" * 110)

    for exp_name in experiments:
        log = load_experiment_log(exp_name)
        if log:
            best_acc = log['best_test_accuracy'] * 100
            final_loss = log['test_losses'][-1] if log['test_losses'] else 0
            epochs = len(log['train_losses'])
            config = log.get('config', {})
            display_name = pretty_experiment_name(exp_name, log)
            label = build_config_label(config)
            print(f"{display_name:<40} {best_acc:<15.2f} {final_loss:<15.4f} {epochs:<10} {label:<26}")
        else:
            print(f"{exp_name:<40} {'No data':<15}")


def filter_structured_init_experiments(experiments):
    selected = []
    for exp_name in experiments:
        log = load_experiment_log(exp_name)
        if not log:
            continue
        config = log.get('config', {})
        init_scheme = config.get('init_scheme', 'default')
        pos_enc_type = config.get('pos_enc_type', 'learned')
        model_type = config.get('model_type', 'vit')
        if model_type == 'vit' and (init_scheme in ('impulse', 'mimetic') or pos_enc_type == 'learned'):
            selected.append(exp_name)
    return selected


def print_structured_init_section(experiments):
    structured = filter_structured_init_experiments(experiments)
    if not structured:
        return

    print("\n" + "=" * 110)
    print("STRUCTURED INIT COMPARISON")
    print("=" * 110 + "\n")
    print("This section isolates CIFAR-10 learned-PE ViT runs from the structured initialization study.")
    print("Recommended report framing: default init vs impulse prior vs mimetic prior.\n")
    generate_comparison_table(structured)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Generate report summary table')
    parser.add_argument('experiments', nargs='*', default=None,
                        help='Experiments to include (default: auto-discover all)')
    args = parser.parse_args()

    if args.experiments:
        experiments = args.experiments
    else:
        results_dir = './results'
        experiments = sorted([
            d for d in os.listdir(results_dir)
            if os.path.isdir(os.path.join(results_dir, d))
            and os.path.exists(os.path.join(results_dir, d, 'logs', 'experiment_log.json'))
        ]) if os.path.isdir(results_dir) else []

    if not experiments:
        print("No experiments found. Train some models first.")
    else:
        print("\n" + "=" * 100)
        print("EXPERIMENT COMPARISON TABLE")
        print("=" * 100 + "\n")
        generate_comparison_table(experiments)
        print_structured_init_section(experiments)
        print("\n" + "=" * 100)
        print("Copy this table into your report.")
        print("=" * 100 + "\n")
