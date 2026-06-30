#!/usr/bin/env python3
"""
Vision Transformer Attention Visualization v2.

Enhanced version that supports:
  - Specifying any encoder layer and head to visualize
  - Config-driven model loading and architecture
  - Red-gradient heatmap overlay on the original image

Usage:
  python src/visualize_attention_v2.py --config src/configs/baseline.json
  python src/visualize_attention_v2.py --cols 0:all 2:1 5:3 --samples 4
"""
import argparse
import json
import os
import torch
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from torchvision import datasets, transforms
from model import VisionTransformer


def make_red_cmap():
    colors = [(0.0, 0.0, 0.0, 0.0), (1.0, 0.5, 0.5, 0.15),
              (1.0, 0.1, 0.1, 0.55), (0.5, 0.0, 0.0, 0.85)]
    positions = [0.0, 0.3, 0.6, 1.0]
    return LinearSegmentedColormap.from_list('red_gradient', list(zip(positions, colors)), N=256)


def load_config(config_path):
    with open(config_path) as f:
        return json.load(f)


def parse_args():
    parser = argparse.ArgumentParser(description='ViT attention viz v2')
    parser.add_argument('--config', type=str, default=None, help='JSON config')
    parser.add_argument('--model_path', type=str, default='./model/mnist/ViT_model.pt')
    parser.add_argument('--cols', nargs='+', default=['0:all', '2:all', '4:all'],
                        help='Column specs as layer:head (default: 0:all 2:all 4:all)')
    parser.add_argument('--samples', type=int, default=3)
    parser.add_argument('--digits', type=int, nargs='*', default=None)
    parser.add_argument('--output', type=str, default='./results/figures/attention_v2.png')
    return parser.parse_args()


def parse_col_specs(specs, n_layers, n_heads):
    parsed = []
    for spec in specs:
        if ':' not in spec:
            layer, head = int(spec), 'all'
        else:
            l_str, h_str = spec.split(':', 1)
            layer = int(l_str)
            head = 'all' if h_str.lower() == 'all' else int(h_str)
        if not (0 <= layer < n_layers):
            raise ValueError(f'Layer {layer} out of range [0, {n_layers - 1}]')
        if isinstance(head, int) and not (0 <= head < n_heads):
            raise ValueError(f'Head {head} out of range [0, {n_heads - 1}]')
        parsed.append((layer, head))
    return parsed


args = parse_args()

# Load config or use defaults
if args.config:
    cfg = load_config(args.config)
    model_path = f"./results/{cfg['dataset']}_{cfg['name']}/models/ViT_model.pt"
    N_CHANNELS = cfg.get('n_channels', 1)
    EMBED_DIM = cfg.get('embed_dim', 64)
    N_LAYERS = cfg.get('n_layers', 6)
    N_HEADS = cfg.get('n_attention_heads', 4)
    PATCH_SIZE = cfg.get('patch_size', 4)
    IMAGE_SIZE = cfg.get('image_size', 28)
    N_CLASSES = cfg.get('n_classes', 10)
    FORWARD_MUL = cfg.get('forward_mul', 2)
    DROPOUT = cfg.get('dropout', 0.1)
    data_path = cfg['data_path'] + '/' + cfg['dataset']
    mean_std = [0.5] * N_CHANNELS
else:
    model_path = args.model_path
    N_CHANNELS, EMBED_DIM, N_LAYERS = 1, 64, 6
    N_HEADS, PATCH_SIZE, IMAGE_SIZE = 4, 4, 28
    N_CLASSES, FORWARD_MUL, DROPOUT = 10, 2, 0.1
    data_path = './data/mnist/'
    mean_std = [0.5]

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
HEAD_EMBED_DIM = EMBED_DIM // N_HEADS
N_PATCHES = (IMAGE_SIZE // PATCH_SIZE) ** 2
GRID_SIZE = IMAGE_SIZE // PATCH_SIZE
SEQ_LEN = N_PATCHES + 1

# Re-parse col specs with model's actual layer/head count
col_specs = parse_col_specs(args.cols, N_LAYERS, N_HEADS)
n_cols = len(col_specs)
n_rows = args.samples

os.makedirs(os.path.dirname(args.output) or '.', exist_ok=True)


# --- Dataset ---
def get_dataset():
    transform = transforms.Compose([
        transforms.Resize([IMAGE_SIZE, IMAGE_SIZE]),
        transforms.ToTensor(),
        transforms.Normalize(mean_std, mean_std),
    ])
    ds_cls = datasets.MNIST if N_CHANNELS == 1 else datasets.CIFAR10
    return ds_cls(data_path, train=False, download=False, transform=transform)


def pick_samples(dataset, n, digits=None):
    images, labels = [], []
    if digits is not None:
        needed = list(digits)
        for idx in range(len(dataset)):
            img, lbl = dataset[idx]
            if lbl in needed:
                images.append(img)
                labels.append(lbl)
                needed.remove(lbl)
            if len(images) == n:
                break
    else:
        indices = torch.randperm(len(dataset))[:n].tolist()
        for idx in indices:
            img, lbl = dataset[idx]
            images.append(img)
            labels.append(lbl)
    return torch.stack(images), torch.tensor(labels)


dataset = get_dataset()
images, labels = pick_samples(dataset, n_rows, args.digits)


# --- Model ---
model = VisionTransformer(
    n_channels=N_CHANNELS, embed_dim=EMBED_DIM, n_layers=N_LAYERS,
    n_attention_heads=N_HEADS, forward_mul=FORWARD_MUL,
    image_size=IMAGE_SIZE, patch_size=PATCH_SIZE,
    n_classes=N_CLASSES, dropout=DROPOUT,
)
model.load_state_dict(torch.load(model_path, map_location=DEVICE))
model.to(DEVICE)
model.eval()


# --- Patch attention ---
def patch_attention_for_capture(model):
    attention_maps = {}
    restore_list = []
    for layer_idx, block in enumerate(model.encoder):
        original_forward = block.attention.forward
        restore_list.append((layer_idx, original_forward))

        def make_patched_forward(l_idx):
            def patched_forward(self, x):
                b, s, e = x.shape
                xq = self.queries(x).reshape(b, s, self.n_attention_heads, self.head_embed_dim)
                xq = xq.permute(0, 2, 1, 3)
                xk = self.keys(x).reshape(b, s, self.n_attention_heads, self.head_embed_dim)
                xk = xk.permute(0, 2, 1, 3)
                xv = self.values(x).reshape(b, s, self.n_attention_heads, self.head_embed_dim)
                xv = xv.permute(0, 2, 1, 3)
                xk_t = xk.permute(0, 1, 3, 2)
                score = torch.matmul(xq, xk_t) / float(self.head_embed_dim) ** 0.5
                attn = torch.softmax(score, dim=-1)
                attention_maps[l_idx] = attn.detach().cpu()
                x = torch.matmul(attn, xv)
                x = x.permute(0, 2, 1, 3).reshape(b, s, e)
                x = self.out_projection(x)
                return x
            return patched_forward

        block.attention.forward = make_patched_forward(layer_idx).__get__(
            block.attention, type(block.attention))
    return attention_maps, restore_list


def restore_attention(restore_list, model):
    for layer_idx, original_fn in restore_list:
        model.encoder[layer_idx].attention.forward = original_fn


attn_maps, restore_list = patch_attention_for_capture(model)

batch = images.to(DEVICE)
with torch.no_grad():
    logits = model(batch)
    preds = logits.max(1)[1].cpu().numpy()

restore_attention(restore_list, model)


# --- Visualization ---
def extract_attention_heatmap(attn_tensor, img_idx, head_spec):
    if head_spec == 'all':
        cls_attn = attn_tensor[img_idx, :, 0, 1:].mean(dim=0)
    else:
        cls_attn = attn_tensor[img_idx, head_spec, 0, 1:]
    heatmap = cls_attn.reshape(GRID_SIZE, GRID_SIZE).numpy()
    h_min, h_max = heatmap.min(), heatmap.max()
    return (heatmap - h_min) / (h_max - h_min + 1e-8) if h_max > h_min else np.zeros_like(heatmap)


def resize_heatmap(heatmap):
    return np.kron(heatmap, np.ones((PATCH_SIZE, PATCH_SIZE)))


red_cmap = make_red_cmap()
fig, axes = plt.subplots(n_rows, n_cols, figsize=(4 * n_cols, 4 * n_rows))
if n_rows == 1:
    axes = axes.reshape(1, -1)
if n_cols == 1:
    axes = axes.reshape(-1, 1)

for row_idx in range(n_rows):
    # Denormalize
    img_np = images[row_idx].squeeze().numpy()
    if N_CHANNELS == 1:
        img_display = img_np * 0.5 + 0.5
    else:
        img_display = img_np.transpose(1, 2, 0) * 0.5 + 0.5

    for col_idx, (layer, head) in enumerate(col_specs):
        ax = axes[row_idx, col_idx]
        heatmap = extract_attention_heatmap(attn_maps[layer], row_idx, head)
        heatmap_resized = resize_heatmap(heatmap)
        ax.imshow(img_display, cmap='gray' if N_CHANNELS == 1 else None)
        ax.imshow(heatmap_resized, cmap=red_cmap, alpha=0.7)
        true_label = labels[row_idx].item()
        pred_label = preds[row_idx]
        mark = '✓' if true_label == pred_label else '✗'
        head_label = f'H{head}' if isinstance(head, int) else 'Avg'
        ax.set_title(f'L{layer} {head_label}  |  T:{true_label} P:{pred_label} {mark}', fontsize=10)
        ax.axis('off')

plt.suptitle('ViT Attention Maps — CLS Token to Patches', fontsize=14, y=1.01)
plt.tight_layout()
plt.savefig(args.output, dpi=200, bbox_inches='tight')
plt.close()

print(f'Saved to {args.output}')
print(f'Col specs: {args.cols}')
print(f'Labels: {labels.tolist()}')
print(f'Predictions: {preds.tolist()}')
