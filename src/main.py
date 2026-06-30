#!/usr/bin/env python3
"""Config-driven Vision Transformer training script."""
import os
import json
import torch
import argparse
import datetime
from types import SimpleNamespace
from solver import Solver


def load_config(config_path):
    """Load JSON config file."""
    with open(config_path, 'r') as f:
        return json.load(f)


def merge_config_and_cli(config, cli_args):
    """
    Merge CLI overrides on top of JSON config.
    CLI args take precedence where provided (non-None).
    """
    for key, value in vars(cli_args).items():
        if value is not None:
            config[key] = value
    return config


def dict_to_namespace(d):
    """Recursively convert dict to SimpleNamespace for attribute-style access."""
    for k, v in d.items():
        if isinstance(v, dict):
            d[k] = dict_to_namespace(v)
    return SimpleNamespace(**d)


def update_args(args):
    """Compute derived fields needed by Solver."""
    args.model_path  = os.path.join(args.model_path, args.dataset)
    args.output_path = os.path.join(args.output_path, args.dataset)
    args.is_cuda = torch.cuda.is_available()

    if args.is_cuda:
        print("Using GPU")
    else:
        print("CUDA not available. Using CPU.")

    return args


def main(cfg):
    os.makedirs(cfg.model_path,  exist_ok=True)
    os.makedirs(cfg.output_path, exist_ok=True)

    solver = Solver(cfg)
    solver.train()
    solver.plot_graphs()
    solver.test(train=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Config-driven Vision Transformer')
    parser.add_argument('--config', type=str, default='src/configs/baseline.json',
                        help='Path to JSON config file')
    parser.add_argument('--epochs', type=int, default=None)
    parser.add_argument('--batch_size', type=int, default=None)
    parser.add_argument('--lr', type=float, default=None)
    parser.add_argument('--dataset', type=str, default=None,
                        choices=['mnist', 'fashionmnist', 'svhn', 'cifar10', 'cifar100'])
    parser.add_argument('--experiment_name', type=str, default=None)
    parser.add_argument('--load_model', type=bool, default=None)
    parser.add_argument('--model_type', type=str, default=None,
                        choices=['vit', 'cnn'], help='Model type: vit or cnn')
    cli_args = parser.parse_args()

    # Load base config from JSON
    config = load_config(cli_args.config)

    # CLI overrides on top
    config = merge_config_and_cli(config, cli_args)

    # Convert to namespace for backward compat with Solver/DataLoader
    cfg = dict_to_namespace(config)
    cfg = update_args(cfg)

    experiment_name = cli_args.experiment_name or f"{cfg.name}_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}"
    print(f"Experiment: {experiment_name}")
    print(f"Config: {config}")

    start_time = datetime.datetime.now()
    print(f"Started at {start_time.strftime('%Y-%m-%d %H:%M:%S')}")

    main(cfg)

    end_time = datetime.datetime.now()
    print(f"Ended at {end_time.strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Duration: {end_time - start_time}")
