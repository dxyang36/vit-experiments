"""
Analyze attention maps quantitatively.
Extract attention weights and compute statistics.
"""
import json
import argparse
import torch
import matplotlib.pyplot as plt
import numpy as np
from model import VisionTransformer
from data_loader import get_loader
from types import SimpleNamespace


def analyze_wrong_predictions(model, data_loader, args, num_samples=5):
    """
    Find and analyze samples where the model makes wrong predictions.
    """
    model.eval()
    wrong_samples = []

    with torch.no_grad():
        for x, y in data_loader:
            if args.is_cuda:
                x = x.cuda()

            logits = model(x)
            preds = logits.max(1)[1]

            wrong_mask = (preds.cpu() != y)
            wrong_indices = wrong_mask.nonzero(as_tuple=True)[0]

            for idx in wrong_indices[:3]:
                wrong_samples.append({
                    'image': x[idx].cpu(),
                    'true_label': y[idx].item(),
                    'pred_label': preds[idx].item(),
                })

            if len(wrong_samples) >= num_samples:
                break

    return wrong_samples


def plot_wrong_samples(wrong_samples, save_path='wrong_predictions.png'):
    n_samples = len(wrong_samples)
    fig, axes = plt.subplots(n_samples, 1, figsize=(8, 3 * n_samples))

    if n_samples == 1:
        axes = [axes]

    for i, sample in enumerate(wrong_samples):
        img = sample['image']
        true_label = sample['true_label']
        pred_label = sample['pred_label']

        if img.shape[0] == 1:
            img_display = img.squeeze(0)
        else:
            img_display = img.permute(1, 2, 0)

        axes[i].imshow(img_display, cmap='gray' if len(img_display.shape) == 2 else None)
        axes[i].set_title(f'True: {true_label}, Pred: {pred_label}', fontsize=12)
        axes[i].axis('off')

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"Saved wrong predictions to {save_path}")
    plt.show()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Analyze attention on wrong predictions')
    parser.add_argument('--config', type=str, required=True,
                        help='Path to JSON config (required)')
    parser.add_argument('--num_samples', type=int, default=5,
                        help='Number of wrong samples to analyze')
    parser.add_argument('--output', type=str, default='wrong_predictions.png',
                        help='Output image path')
    args_cli = parser.parse_args()

    with open(args_cli.config) as f:
        cfg_dict = json.load(f)

    # Build SimpleNamespace with required fields
    cfg = SimpleNamespace(**cfg_dict)
    cfg.model_path = f"./results/{cfg.dataset}_{cfg.name}/models/ViT_model.pt"
    cfg.output_path = "./outputs"
    cfg.is_cuda = torch.cuda.is_available()
    cfg.load_model = True
    if not hasattr(cfg, 'n_workers'):
        cfg.n_workers = 0

    # Get data loader
    train_loader, test_loader = get_loader(cfg)

    # Build model
    model = VisionTransformer(
        n_channels=cfg.n_channels, embed_dim=cfg.embed_dim,
        n_layers=cfg.n_layers, n_attention_heads=cfg.n_attention_heads,
        forward_mul=cfg.forward_mul, image_size=cfg.image_size,
        patch_size=cfg.patch_size, n_classes=cfg.n_classes,
        dropout=getattr(cfg, 'dropout', 0.1),
    )
    model.load_state_dict(torch.load(cfg.model_path, map_location='cpu'))
    if cfg.is_cuda:
        model = model.cuda()

    # Analyze
    wrong = analyze_wrong_predictions(model, test_loader, cfg, args_cli.num_samples)
    print(f"Found {len(wrong)} wrong predictions")
    plot_wrong_samples(wrong, args_cli.output)
